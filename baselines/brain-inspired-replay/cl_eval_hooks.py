"""
cl_eval_hooks.py
Unified Continual Learning Evaluation Hooks for 4MAS and Baselines.
Computes:
1. Few-Shot Adaptation / 1-Epoch FWT (FWT^(1-ep))
2. Representation Linear Probe FWT (FWT_rep)
3. Learning Curve Area (LCA & ΔLCA)
4. Hemispheric Plasticity per task (R_{k,k}^left vs R_{k,k}^right)
5. Hemispheric Plasticity Drop (ΔP_left vs ΔP_right)
6. Sleep Consolidation Deltas (Δ_sleep)
7. Latent Representational Drift (MSE on anchor set)
8. Backward Transfer (BWT) & Forgetting (F)
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SCRATCH_BASELINES = {
    "mnist": {
        "probe": 0.9718,
        "1ep": 0.9864,
        "chance": 0.5000,
    },
    "fmnist": {
        "probe": 0.8450,
        "1ep": 0.8800,
        "chance": 0.5000,
    },
    "cifar100": {
        "probe": 0.1850,
        "1ep": 0.2200,
        "chance": 0.1000,
    }
}

class ContinualLearningEvaluator:
    def __init__(self, results_dir, n_tasks=10, n_classes=100, device="cuda", is_bilateral=True, dataset_name=None):
        self.results_dir = results_dir
        self.n_tasks = n_tasks
        self.n_classes = n_classes
        self.device = device if torch.cuda.is_available() else "cpu"
        self.is_bilateral = is_bilateral

        # Infer dataset name
        res_str = str(results_dir).lower()
        if dataset_name:
            self.dataset_name = dataset_name.lower()
        elif "cifar100" in res_str or n_classes == 100:
            self.dataset_name = "cifar100"
        elif "fmnist" in res_str or "fashion" in res_str:
            self.dataset_name = "fmnist"
        else:
            self.dataset_name = "mnist"

        # Evaluation accuracy matrix R[i, j]: acc on task j after training task i
        self.R = np.full((n_tasks, n_tasks), np.nan, dtype=np.float32)

        # FWT 1: Few-shot / 1-Epoch accuracy on task k
        self.acc_1ep = {}       # task_idx -> acc after 1 epoch
        self.fwt_1ep = {}       # task_idx -> acc_1ep - scratch_1ep

        # FWT 2: Representation Linear Probe accuracy
        self.fwt_probe = {}     # task_idx -> {"left": float, "right": float, "bilateral": float}

        # FWT 3: Learning Curve Area per task
        self.epoch_trajectories = {}  # task_idx -> [acc_epoch_1, acc_epoch_2, ...]
        self.lca = {}                 # task_idx -> mean(acc_epoch)

        # Hemispheric Plasticity on task k alone (pre-sleep)
        self.plasticity_left = {}      # task_idx -> R_{k,k}^left
        self.plasticity_right = {}     # task_idx -> R_{k,k}^right
        self.plasticity_ensemble = {}  # task_idx -> R_{k,k}^ensemble

        # Sleep Consolidation Deltas
        self.sleep_deltas = {}         # task_idx -> {"delta_all", "delta_past", "delta_new"}

        # Latent Representational Drift
        self.anchor_features_t1 = None
        self.drift_mse = {}            # task_idx -> MSE drift relative to Task 1

        # Scratch baselines for relative calculations
        self.scratch_1ep = {}
        self.scratch_lca = {}

    def log_task_epoch_acc(self, task_idx, epoch, acc):
        """Records accuracy during training of task k at each epoch."""
        if task_idx not in self.epoch_trajectories:
            self.epoch_trajectories[task_idx] = []
        self.epoch_trajectories[task_idx].append(acc)

        # If Epoch 1, record for 1-Epoch FWT
        if epoch == 0 or len(self.epoch_trajectories[task_idx]) == 1:
            self.acc_1ep[task_idx] = acc
            scratch_baseline = self.scratch_1ep.get(task_idx, 0.0)
            self.fwt_1ep[task_idx] = acc - scratch_baseline

    def finalize_task_lca(self, task_idx):
        """Calculates LCA for task k once its training epochs conclude."""
        if task_idx in self.epoch_trajectories and len(self.epoch_trajectories[task_idx]) > 0:
            self.lca[task_idx] = float(np.mean(self.epoch_trajectories[task_idx]))

    def evaluate_linear_probe(self, models, train_loader, test_loader, n_task_classes, probe_epochs=5, lr=1e-2):
        """
        Trains a fast linear probe on frozen representations of novel Task k data.
        If models is a list [left_hemi, right_hemi], evaluates LH, RH, and Bilateral concatenation.
        """
        def get_features(model, loader, max_samples=5000):
            feats, targets = [], []
            if hasattr(model, 'eval'):
                model.eval()
            elif hasattr(model, 'v') and hasattr(model.v, 'eval'):
                model.v.eval()
            collected = 0
            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, (tuple, list)):
                        x, y = batch[0], batch[1]
                    else:
                        x, y = batch, None
                    x = x.to(self.device)
                    if hasattr(model, 'v') and hasattr(model.v, 'get_features'):
                        z = model.v.get_features(x)
                    elif hasattr(model, 'v') and hasattr(model.v, 'encode'):
                        mu, _ = model.v.encode(x.view(x.size(0), -1))
                        z = mu
                    elif hasattr(model, 'feature_extractor'):
                        z = model.feature_extractor(x)
                    else:
                        z = x.view(x.size(0), -1)
                    feats.append(z.cpu())
                    if y is not None:
                        if len(y.shape) > 1 and y.shape[1] > 1:
                            targets.append(y.argmax(dim=1).cpu())
                        else:
                            targets.append(y.cpu())
                    collected += x.size(0)
                    if max_samples is not None and collected >= max_samples:
                        break
            return torch.cat(feats, dim=0), (torch.cat(targets, dim=0) if targets else None)

        def train_and_eval_probe(train_z, train_y, test_z, test_y):
            dim = train_z.shape[1]
            probe = nn.Linear(dim, n_task_classes).to(self.device)
            opt = torch.optim.Adam(probe.parameters(), lr=lr)
            
            # Map unique labels to 0 .. n_task_classes-1
            unique_labels = torch.unique(train_y).sort()[0]
            label_map = {lbl.item(): idx for idx, lbl in enumerate(unique_labels)}
            mapped_train_y = torch.tensor([label_map.get(l.item(), 0) for l in train_y])
            mapped_test_y = torch.tensor([label_map.get(l.item(), 0) for l in test_y], device=self.device)
            
            # Keep dataset on CPU and transfer batches to GPU to minimize peak VRAM/RAM
            ds = TensorDataset(train_z, mapped_train_y)
            dl = DataLoader(ds, batch_size=128, shuffle=True)
            
            probe.train()
            for _ in range(probe_epochs):
                for b_z, b_y in dl:
                    b_z, b_y = b_z.to(self.device), b_y.to(self.device)
                    opt.zero_grad()
                    loss = F.cross_entropy(probe(b_z), b_y)
                    loss.backward()
                    opt.step()
                    
            probe.eval()
            with torch.no_grad():
                preds = probe(test_z.to(self.device)).argmax(dim=1)
                acc = (preds == mapped_test_y).float().mean().item()
            del probe, opt, ds, dl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return acc

        if isinstance(models, list) and len(models) == 2:
            left_model, right_model = models[0], models[1]
            tr_z_l, tr_y = get_features(left_model, train_loader)
            te_z_l, te_y = get_features(left_model, test_loader)
            tr_z_r, _ = get_features(right_model, train_loader)
            te_z_r, _ = get_features(right_model, test_loader)
            
            acc_l = train_and_eval_probe(tr_z_l, tr_y, te_z_l, te_y)
            acc_r = train_and_eval_probe(tr_z_r, tr_y, te_z_r, te_y)
            
            # Concatenated bilateral probe
            tr_z_bilat = torch.cat([tr_z_l, tr_z_r], dim=1)
            te_z_bilat = torch.cat([te_z_l, te_z_r], dim=1)
            acc_bilat = train_and_eval_probe(tr_z_bilat, tr_y, te_z_bilat, te_y)
            del tr_z_l, tr_z_r, te_z_l, te_z_r, tr_z_bilat, te_z_bilat
            return {"left": acc_l, "right": acc_r, "bilateral": acc_bilat}
        else:
            model = models if not isinstance(models, list) else models[0]
            tr_z, tr_y = get_features(model, train_loader)
            te_z, te_y = get_features(model, test_loader)
            acc = train_and_eval_probe(tr_z, tr_y, te_z, te_y)
            del tr_z, te_z
            return {"bilateral": acc}

    def log_task_awake_plasticity(self, task_idx, left_hemi, right_hemi, task_test_loader, mode="conf"):
        """Evaluates immediate accuracy on Task k alone right after awake phase."""
        from train import calc_accuracy
        r_left = calc_accuracy(left_hemi, task_test_loader)
        r_right = calc_accuracy(right_hemi, task_test_loader)
        r_ensemble = calc_accuracy([left_hemi, right_hemi], task_test_loader, mode=mode)
        
        def _to_float(v):
            while isinstance(v, (tuple, list)):
                v = v[0]
            if hasattr(v, 'item'):
                return float(v.item())
            return float(v)

        r_left_f = _to_float(r_left)
        r_right_f = _to_float(r_right)
        r_ensemble_f = _to_float(r_ensemble)

        self.plasticity_left[task_idx] = r_left_f
        self.plasticity_right[task_idx] = r_right_f
        self.plasticity_ensemble[task_idx] = r_ensemble_f
        self.R[task_idx, task_idx] = r_ensemble_f
        return {"R_left": r_left_f, "R_right": r_right_f, "R_ensemble": r_ensemble_f}

    def log_sleep_consolidation(self, task_idx, r_pre_all, r_post_all, r_pre_past, r_post_past, r_pre_curr, r_post_curr):
        """Records sleep consolidation deltas."""
        def _to_float(v):
            while isinstance(v, (tuple, list)):
                v = v[0]
            if hasattr(v, 'item'):
                return float(v.item())
            return float(v)
        self.sleep_deltas[task_idx] = {
            "delta_all": float(_to_float(r_post_all) - _to_float(r_pre_all)),
            "delta_past": float(_to_float(r_post_past) - _to_float(r_pre_past)),
            "delta_new": float(_to_float(r_post_curr) - _to_float(r_pre_curr))
        }

    def evaluate_latent_drift(self, model, anchor_loader, task_idx):
        """Measures representational drift on anchor Task 1 samples."""
        model_eval = model[0] if isinstance(model, list) else model
        if hasattr(model_eval, 'eval'):
            model_eval.eval()
        elif hasattr(model_eval, 'v') and hasattr(model_eval.v, 'eval'):
            model_eval.v.eval()
        feats = []
        with torch.no_grad():
            for batch in anchor_loader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device)
                if hasattr(model_eval, 'v') and hasattr(model_eval.v, 'get_features'):
                    z = model_eval.v.get_features(x)
                elif hasattr(model_eval, 'v') and hasattr(model_eval.v, 'encode'):
                    mu, _ = model_eval.v.encode(x.view(x.size(0), -1))
                    z = mu
                else:
                    z = x.view(x.size(0), -1)
                feats.append(z.cpu())
                if len(feats) * x.size(0) >= 1000:
                    break
        current_features = torch.cat(feats, dim=0)[:1000]

        if self.anchor_features_t1 is None:
            self.anchor_features_t1 = current_features
            self.drift_mse[task_idx] = 0.0
        else:
            mse = torch.mean((current_features - self.anchor_features_t1) ** 2).item()
            self.drift_mse[task_idx] = float(mse)

    def record_task_completion_accuracies(self, trained_task_idx, test_loaders, model, mode="conf", task_keys=None):
        """Evaluates model across ALL tasks 0..n_tasks-1 and fills row trained_task_idx of R."""
        from train import calc_accuracy
        keys = task_keys if task_keys is not None else list(test_loaders.keys())
        for j in range(self.n_tasks):
            if j < len(keys):
                task_key = keys[j]
                if task_key in test_loaders:
                    loader = test_loaders[task_key]
                    acc = calc_accuracy(model, loader, mode=mode)
                    acc_val = acc[0] if isinstance(acc, (tuple, list)) else acc
                    self.R[trained_task_idx, j] = float(acc_val)

    def _backfill_from_accuracy_csv(self):
        """Parses accuracy.csv if present in results_dir to reconstruct full R matrix, sleep deltas, and plasticity."""
        csv_path = os.path.join(self.results_dir, "accuracy.csv")
        if not os.path.exists(csv_path):
            return
        try:
            import csv
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if not rows:
                    return
                task_cols = [c for c in reader.fieldnames if c.startswith("joint_acc") and c not in ("joint_accuracy", "joint_accuracy_sum", "joint_accuracy_mul")]
                
                presleep_by_k = {}
                postsleep_by_k = {}

                for row in rows:
                    label = row.get("task_label", "")
                    
                    # Post-sleep task evaluation
                    if label.endswith("_postsleep"):
                        prefix = label.split("_")[0]
                        k = (len(prefix) // 2) - 1
                        postsleep_by_k[k] = row
                        if 0 <= k < self.n_tasks:
                            for j in range(k + 1):
                                if j < len(task_cols):
                                    val_str = row.get(task_cols[j], "")
                                    if val_str:
                                        try:
                                            v = float(val_str)
                                            if v > 0:
                                                self.R[k, j] = v
                                        except ValueError:
                                            pass

                    # Pre-sleep task evaluation
                    elif label.endswith("_presleep"):
                        prefix = label.split("_")[0]
                        k = (len(prefix) // 2) - 1
                        presleep_by_k[k] = row
                        # Fallback if postsleep not yet present
                        if k not in postsleep_by_k and 0 <= k < self.n_tasks:
                            for j in range(k + 1):
                                if j < len(task_cols):
                                    val_str = row.get(task_cols[j], "")
                                    if val_str:
                                        try:
                                            v = float(val_str)
                                            if v > 0:
                                                self.R[k, j] = v
                                        except ValueError:
                                            pass

                    # Plasticity (immediate accuracy on task k)
                    if "_plasticity" in label:
                        prefix = label.split("_")[0]
                        try:
                            start_digit = int(prefix[0])
                            k = start_digit // 2
                            if row.get("right_accuracy"):
                                self.plasticity_right[k] = float(row.get("right_accuracy"))
                            if row.get("left_accuracy"):
                                self.plasticity_left[k] = float(row.get("left_accuracy"))
                            if row.get("joint_accuracy"):
                                self.plasticity_ensemble[k] = float(row.get("joint_accuracy"))
                        except Exception:
                            pass
                    elif label.endswith("_presleep"):
                        prefix = label.split("_")[0]
                        k = (len(prefix) // 2) - 1
                        try:
                            if k not in self.plasticity_right and row.get("right_accuracy"):
                                self.plasticity_right[k] = float(row.get("right_accuracy"))
                            if k not in self.plasticity_left and row.get("left_accuracy"):
                                self.plasticity_left[k] = float(row.get("left_accuracy"))
                            if k not in self.plasticity_ensemble and row.get("joint_accuracy"):
                                self.plasticity_ensemble[k] = float(row.get("joint_accuracy"))
                        except Exception:
                            pass

                    # Probe FWT
                    elif "_probefwt" in label:
                        prefix = label.split("_")[0]
                        try:
                            start_digit = int(prefix[0])
                            k = start_digit // 2
                            probe_acc = float(row.get("joint_accuracy", 0.0))
                            lh_acc = float(row.get("right_accuracy", 0.0))
                            rh_acc = float(row.get("left_accuracy", 0.0))
                            self.fwt_probe[k] = {"left": lh_acc, "right": rh_acc, "bilateral": probe_acc}
                        except Exception:
                            pass

                    # Drift
                    elif "_drift" in label:
                        prefix = label.split("_")[0]
                        k = (len(prefix) // 2) - 1
                        try:
                            drift_val = float(row.get("joint_accuracy", 0.0))
                            self.drift_mse[k] = drift_val
                        except Exception:
                            pass

                # Compute sleep deltas between presleep and postsleep
                for k in set(presleep_by_k.keys()).intersection(postsleep_by_k.keys()):
                    pre_row = presleep_by_k[k]
                    post_row = postsleep_by_k[k]
                    try:
                        pre_joint = float(pre_row.get("joint_accuracy", 0.0))
                        post_joint = float(post_row.get("joint_accuracy", 0.0))
                        delta_all = post_joint - pre_joint

                        # Past tasks only: j < k
                        past_deltas = []
                        for j in range(k):
                            if j < len(task_cols):
                                c = task_cols[j]
                                if pre_row.get(c) and post_row.get(c):
                                    past_deltas.append(float(post_row[c]) - float(pre_row[c]))
                        delta_past = float(np.mean(past_deltas)) if past_deltas else 0.0
                        self.sleep_deltas[k] = {
                            "delta_all": delta_all,
                            "delta_past": delta_past
                        }
                    except Exception:
                        pass
        except Exception as e:
            print("[CL Evaluator CSV Backfill Warning]:", e)

    def compute_final_summary(self):
        """Computes all summary continual learning metrics and dumps JSON."""
        T = self.n_tasks
        
        # Backfill from accuracy.csv if available
        self._backfill_from_accuracy_csv()

        # Backfill diagonal from plasticity_ensemble if R[j,j] is NaN
        for j in range(T):
            if np.isnan(self.R[j, j]) and j in self.plasticity_ensemble:
                self.R[j, j] = self.plasticity_ensemble[j]

        # 1. Final Accuracy
        valid_final = [self.R[T - 1, j] for j in range(T) if not np.isnan(self.R[T - 1, j])]
        A_T = float(np.mean(valid_final)) if valid_final else 0.0
        
        # 2. Backward Transfer
        bwt_vals = [self.R[T - 1, j] - self.R[j, j] for j in range(T - 1) if not np.isnan(self.R[j, j]) and not np.isnan(self.R[T - 1, j])]
        avg_bwt = float(np.mean(bwt_vals)) if bwt_vals else 0.0
        
        # 3. Forgetting
        forg_vals = []
        for j in range(T - 1):
            if not np.isnan(self.R[j, j]):
                peak = float(np.nanmax(self.R[:T - 1, j]))
                final = float(self.R[T - 1, j])
                forg_vals.append(peak - final)
        avg_forg = float(np.mean(forg_vals)) if forg_vals else 0.0
        
        # 4. FWT 1: Few-Shot / 1-Epoch FWT (Raw & Delta)
        base_1ep = SCRATCH_BASELINES.get(self.dataset_name, {}).get("1ep", 0.0)
        fwt_1ep_raw_vals = [v for k, v in self.acc_1ep.items() if k > 0]
        if not fwt_1ep_raw_vals and self.fwt_1ep:
            fwt_1ep_raw_vals = [v for k, v in self.fwt_1ep.items() if k > 0]
        fwt_1ep_raw = float(np.mean(fwt_1ep_raw_vals)) if fwt_1ep_raw_vals else 0.0
        fwt_1ep_delta = (fwt_1ep_raw - base_1ep) if fwt_1ep_raw > 0 else 0.0

        # 5. FWT 2: Representation Linear Probe FWT (Raw & Delta)
        base_probe = SCRATCH_BASELINES.get(self.dataset_name, {}).get("probe", 0.0)
        probe_vals = [v['bilateral'] if isinstance(v, dict) else v for k, v in self.fwt_probe.items() if k > 0]
        fwt_probe_raw = float(np.mean(probe_vals)) if probe_vals else 0.0
        fwt_probe_delta = (fwt_probe_raw - base_probe) if fwt_probe_raw > 0 else 0.0

        # 6. FWT 3: Relative Learning Curve Area (ΔLCA)
        lca_vals = [v for k, v in self.lca.items() if k > 0]
        delta_lca_avg = float(np.mean(lca_vals)) if lca_vals else 0.0

        # 7. Plasticity Drops
        p_left_start = self.plasticity_left.get(0, 0.0)
        p_left_end = self.plasticity_left.get(T - 1, 0.0)
        delta_p_left = float(p_left_start - p_left_end)

        p_right_start = self.plasticity_right.get(0, 0.0)
        p_right_end = self.plasticity_right.get(T - 1, 0.0)
        delta_p_right = float(p_right_start - p_right_end)

        # Monolithic / Ensemble Plasticity Drop: R_0,0 - R_{T-1, T-1}
        p_ens_start = self.R[0, 0] if not np.isnan(self.R[0, 0]) else self.plasticity_ensemble.get(0, 0.0)
        p_ens_end = self.R[T - 1, T - 1] if not np.isnan(self.R[T - 1, T - 1]) else self.plasticity_ensemble.get(T - 1, 0.0)
        delta_p_ens = float(p_ens_start - p_ens_end) if (p_ens_start is not None and p_ens_end is not None) else 0.0

        plas_vals = [self.R[j, j] for j in range(T) if not np.isnan(self.R[j, j])]
        mean_plasticity_ens = float(np.mean(plas_vals)) if plas_vals else (float(np.mean(list(self.plasticity_ensemble.values()))) if self.plasticity_ensemble else 0.0)
        mean_plasticity_left = float(np.mean(list(self.plasticity_left.values()))) if self.plasticity_left else 0.0
        mean_plasticity_right = float(np.mean(list(self.plasticity_right.values()))) if self.plasticity_right else 0.0

        # 8. Sleep Deltas
        sleep_delta_all = float(np.mean([v['delta_all'] for v in self.sleep_deltas.values()])) if self.sleep_deltas else 0.0
        sleep_delta_past = float(np.mean([v['delta_past'] for v in self.sleep_deltas.values()])) if self.sleep_deltas else 0.0

        # 9. Latent Drift
        final_drift = float(self.drift_mse.get(T - 1, 0.0))

        summary = {
            "Final_Accuracy": A_T,
            "BWT": avg_bwt,
            "Forgetting": avg_forg,
            "FWT_probe_raw": fwt_probe_raw,
            "FWT_probe_delta": fwt_probe_delta,
            "FWT_probe": fwt_probe_raw,
            "FWT_1ep_raw": fwt_1ep_raw,
            "FWT_1ep_delta": fwt_1ep_delta,
            "FWT_1ep": fwt_1ep_raw,
            "Delta_LCA": delta_lca_avg,
            "Plasticity_Ensemble_Mean": mean_plasticity_ens,
            "Plasticity_Drop": delta_p_ens,
            "Plasticity_Left_Mean": mean_plasticity_left,
            "Plasticity_Right_Mean": mean_plasticity_right,
            "Plasticity_Drop_Left": delta_p_left,
            "Plasticity_Drop_Right": delta_p_right,
            "Sleep_Delta_All": sleep_delta_all,
            "Sleep_Delta_Past": sleep_delta_past,
            "Latent_Drift_MSE": final_drift,
            "Baseline_Probe": base_probe,
            "Baseline_1ep": base_1ep,
            "R_matrix": [[float(x) if not np.isnan(x) else None for x in row] for row in self.R]
        }

        os.makedirs(self.results_dir, exist_ok=True)
        summary_path = os.path.join(self.results_dir, "continual_learning_metrics.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[CL Evaluator] Saved comprehensive continual learning metrics to {summary_path}")
        return summary
