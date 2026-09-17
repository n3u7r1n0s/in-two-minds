#!/usr/bin/env python3
"""
reproduce_table1.py
===================
Reproduce the experimental results in Table 1 of the manuscript:
"Class-IL evaluation across Split-MNIST, Split-Fashion-MNIST, and Split-CIFAR-100 benchmarks"

Evaluates:
- 4MAS (Our method): 145M on MNIST/FMNIST, 140M on CIFAR-100
- Comparative baselines: Joint, B-IR, GR, LwF, EWC, oEWC, SI, Fine-Tuning

Usage:
    # Print the manuscript reference table:
    python scripts/reproduce_table1.py --manuscript-table

    # Dry-run mode: show exact reproduction commands:
    python scripts/reproduce_table1.py --dataset mnist --dry-run

    # Quick smoke test (verify execution in ~30 seconds):
    python scripts/reproduce_table1.py --dataset mnist --method 4mas --smoke

    # Run 4MAS on Split-MNIST:
    python scripts/reproduce_table1.py --dataset mnist --method 4mas --seed 1

    # Run all baselines on Split-CIFAR-100 across 5 seeds:
    python scripts/reproduce_table1.py --dataset cifar100 --seeds 1,2,3,4,5
"""

import argparse
import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STANDALONE_DIR = REPO_ROOT / "standalone"
BASELINES_DIR = REPO_ROOT / "baselines" / "brain-inspired-replay"

# -----------------------------------------------------------------------------
# Manuscript Table 1 Reference Data
# -----------------------------------------------------------------------------
TABLE1_BENCHMARKS = {
    # --- Split-MNIST ---
    ("mnist", "joint"): {
        "dataset_display": "Split-MNIST",
        "method_display": "Joint",
        "params": "145M",
        "reference": {"acc": "98.14 ± 0.12", "forg": "1.02 ± 0.13", "bwt": "-1.02 ± 0.13", "fwt": "—", "drift": "1.0"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-layers", "4", "--fc-units", "16608", "--replay", "offline"]
    },
    ("mnist", "4mas"): {
        "dataset_display": "Split-MNIST",
        "method_display": "4MAS (Our method)",
        "params": "145M",
        "reference": {"acc": "98.30 ± 0.04", "forg": "1.2", "bwt": "-1.2", "fwt": "91.5 (-5.7)", "drift": "1.0"},
        "runner": "4mas",
        "flags": ["--dataset", "mnist", "--modelsize", "13", "--latentsize", "16", "--stmsize", "50", "--epochs", "10", "--max_epochs", "60", "--sleep_epochs", "2", "--no_checkpoints"]
    },
    ("mnist", "bir"): {
        "dataset_display": "Split-MNIST",
        "method_display": "B-IR",
        "params": "5M",
        "reference": {"acc": "93.5 ± 0.2", "forg": "6.4 ± 0.2", "bwt": "-6.4 ± 0.2", "fwt": "98.7 (+1.5)", "drift": "0.2 ± 0.0"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--replay", "generative", "--brain-inspired"]
    },
    ("mnist", "gr"): {
        "dataset_display": "Split-MNIST",
        "method_display": "GR",
        "params": "186M",
        "reference": {"acc": "94.50 ± 0.49", "forg": "8.9 ± 0.4", "bwt": "-8.9 ± 0.4", "fwt": "97.6 (+0.5)", "drift": "42.1 ± 1.8"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-layers", "4", "--fc-units", "16608", "--replay", "generative"]
    },
    ("mnist", "lwf"): {
        "dataset_display": "Split-MNIST",
        "method_display": "LwF",
        "params": "1.9M",
        "reference": {"acc": "24.2 ± 0.4", "forg": "0.1", "bwt": "0.1", "fwt": "96.7 (-0.5)", "drift": "15.2"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--replay", "current", "--distill"]
    },
    ("mnist", "ewc"): {
        "dataset_display": "Split-MNIST",
        "method_display": "EWC",
        "params": "1.9M",
        "reference": {"acc": "19.9 ± 0.0", "forg": "79.2", "bwt": "-79.2", "fwt": "97.1 (-0.1)", "drift": "61.3"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--ewc"]
    },
    ("mnist", "oewc"): {
        "dataset_display": "Split-MNIST",
        "method_display": "oEWC",
        "params": "1.9M",
        "reference": {"acc": "19.9 ± 0.0", "forg": "79.2", "bwt": "-79.2", "fwt": "97.1 (-0.1)", "drift": "58.1"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--ewc", "--online", "--gamma", "1.0"]
    },
    ("mnist", "si"): {
        "dataset_display": "Split-MNIST",
        "method_display": "SI",
        "params": "1.9M",
        "reference": {"acc": "19.9 ± 0.0", "forg": "79.3", "bwt": "-79.3", "fwt": "94.3 (-2.9)", "drift": "33.5"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--si"]
    },
    ("mnist", "finetune"): {
        "dataset_display": "Split-MNIST",
        "method_display": "Fine-Tuning",
        "params": "1.9M",
        "reference": {"acc": "19.7 ± 0.1", "forg": "79.5 ± 0.1", "bwt": "-79.5 ± 0.1", "fwt": "92.9 (-4.3)", "drift": "84.2 ± 2.8"},
        "runner": "baseline",
        "flags": ["--experiment", "splitMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1450", "--replay", "none"]
    },

    # --- Split-Fashion-MNIST ---
    ("fmnist", "joint"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "Joint",
        "params": "78M",
        "reference": {"acc": "88.87 ± 0.18", "forg": "7.5 ± 0.2", "bwt": "-7.5 ± 0.2", "fwt": "—", "drift": "1.0"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-layers", "4", "--fc-units", "12597", "--replay", "offline"]
    },
    ("fmnist", "4mas"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "4MAS (Our method)",
        "params": "145M",
        "reference": {"acc": "84.9 ± 0.3", "forg": "10.6", "bwt": "-10.6", "fwt": "96.5 (+12.0)", "drift": "1.0"},
        "runner": "4mas",
        "flags": ["--dataset", "fmnist", "--modelsize", "13", "--latentsize", "16", "--stmsize", "50", "--epochs", "10", "--max_epochs", "60", "--sleep_epochs", "2", "--no_checkpoints"]
    },
    ("fmnist", "bir"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "B-IR",
        "params": "11M",
        "reference": {"acc": "74.6 ± 0.4", "forg": "30.2 ± 0.3", "bwt": "-30.2 ± 0.3", "fwt": "97.3 (+12.8)", "drift": "0.2 ± 0.0"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "2000", "--replay", "generative", "--brain-inspired"]
    },
    ("fmnist", "gr"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "GR",
        "params": "11M",
        "reference": {"acc": "74.53 ± 0.43", "forg": "25.4 ± 0.3", "bwt": "-25.4 ± 0.3", "fwt": "96.8 (+12.3)", "drift": "48.5 ± 2.3"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "2000", "--replay", "generative"]
    },
    ("fmnist", "lwf"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "LwF",
        "params": "1.2M",
        "reference": {"acc": "20.1 ± 0.2", "forg": "0.3", "bwt": "0.3", "fwt": "95.8 (+11.3)", "drift": "12.9"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1000", "--replay", "current", "--distill"]
    },
    ("fmnist", "ewc"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "EWC",
        "params": "1.2M",
        "reference": {"acc": "19.9 ± 0.0", "forg": "79.2", "bwt": "-79.2", "fwt": "96.4 (+11.9)", "drift": "55.5"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1000", "--ewc"]
    },
    ("fmnist", "oewc"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "oEWC",
        "params": "1.2M",
        "reference": {"acc": "19.8 ± 0.4", "forg": "79.2", "bwt": "-79.2", "fwt": "96.3 (+11.8)", "drift": "50.3"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1000", "--ewc", "--online", "--gamma", "1.0"]
    },
    ("fmnist", "si"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "SI",
        "params": "1.2M",
        "reference": {"acc": "19.9 ± 0.0", "forg": "79.3", "bwt": "-79.3", "fwt": "96.1 (+11.6)", "drift": "30.4"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1000", "--si"]
    },
    ("fmnist", "finetune"): {
        "dataset_display": "Split-Fashion-MNIST",
        "method_display": "Fine-Tuning",
        "params": "1.2M",
        "reference": {"acc": "20.0 ± 0.0", "forg": "79.4 ± 0.0", "bwt": "-79.4 ± 0.0", "fwt": "95.6 (+11.1)", "drift": "77.3 ± 2.3"},
        "runner": "baseline",
        "flags": ["--experiment", "splitFMNIST", "--scenario", "class", "--tasks", "5", "--iters", "5000", "--fc-units", "1000", "--replay", "none"]
    },

    # --- Split-CIFAR-100 ---
    ("cifar100", "joint"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "Joint",
        "params": "35M",
        "reference": {"acc": "51.9 ± 0.4", "forg": "16.2 ± 0.4", "bwt": "-16.2 ± 0.4", "fwt": "—", "drift": "2.4"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2900", "--g-fc-uni", "2900", "--pre-convE", "--freeze-convE", "--replay", "offline"]
    },
    ("cifar100", "4mas"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "4MAS (Our method)",
        "params": "140M",
        "reference": {"acc": "29.29 ± 0.29", "forg": "25.8 ± 1.2", "bwt": "-25.8 ± 1.2", "fwt": "70.8 (+52.3)", "drift": "0.43 ± 0.07"},
        "runner": "4mas",
        "flags": [
            "--dataset", "split_cifar100", "--model_type", "resnet_featuregen", "--modelsize", "5",
            "--feature_layer", "3", "--latentsize", "192", "--stmsize", "1000", "--sector_weight", "300",
            "--lr", "0.0003", "--batchsize", "64", "--epochs", "12", "--max_epochs", "90", "--sleep_epochs", "3",
            "--pretrain_tasks", "5", "--over_sampling", "20", "--mid_conf_centroid_right", "0.5",
            "--mid_conf_centroid_left", "-1.0", "--new_old_weight_end", "30.0", "--no_checkpoints"
        ]
    },
    ("cifar100", "bir"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "B-IR",
        "params": "140M",
        "reference": {"acc": "27.85 ± 0.55", "forg": "52.9", "bwt": "-52.9", "fwt": "69.7 (+51.2)", "drift": "5.1"},
        "runner": "baseline",
        "flags": [
            "--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000",
            "--fc-units", "7000", "--g-fc-uni", "7000", "--z-dim", "100", "--replay", "generative",
            "--pre-convE", "--freeze-convE", "--hidden", "--prior", "GMM", "--per-class",
            "--feedback", "--dg-gates", "--dg-prop", "0.7", "--distill"
        ]
    },
    ("cifar100", "lwf"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "LwF",
        "params": "11M",
        "reference": {"acc": "10.8 ± 0.2", "forg": "4.6 ± 0.3", "bwt": "-3.9 ± 0.3", "fwt": "67.8 (+49.3)", "drift": "1.9"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2000", "--pre-convE", "--freeze-convE", "--replay", "current", "--distill"]
    },
    ("cifar100", "si"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "SI",
        "params": "11M",
        "reference": {"acc": "9.39 ± 0.27", "forg": "79.4 ± 0.4", "bwt": "-79.4 ± 0.4", "fwt": "55.4 (+36.9)", "drift": "3.1"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2000", "--pre-convE", "--freeze-convE", "--si"]
    },
    ("cifar100", "gr"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "GR",
        "params": "11M",
        "reference": {"acc": "7.9 ± 0.1", "forg": "66.1 ± 0.5", "bwt": "-66.1 ± 0.5", "fwt": "56.7 (+38.2)", "drift": "10.3"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2000", "--pre-convE", "--freeze-convE", "--replay", "generative"]
    },
    ("cifar100", "finetune"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "Fine-Tuning",
        "params": "11M",
        "reference": {"acc": "7.73 ± 0.15", "forg": "81.5 ± 0.3", "bwt": "-81.5 ± 0.3", "fwt": "53.5 (+35.0)", "drift": "3.6"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2000", "--pre-convE", "--freeze-convE", "--replay", "none"]
    },
    ("cifar100", "ewc"): {
        "dataset_display": "Split-CIFAR-100",
        "method_display": "EWC",
        "params": "11M",
        "reference": {"acc": "8.1 ± 0.1", "forg": "81.6 ± 0.4", "bwt": "-81.6 ± 0.4", "fwt": "52.7 (+34.2)", "drift": "4.2"},
        "runner": "baseline",
        "flags": ["--experiment", "CIFAR100", "--scenario", "class", "--tasks", "10", "--iters", "5000", "--fc-units", "2000", "--pre-convE", "--freeze-convE", "--ewc"]
    }
}


def print_manuscript_table():
    """Prints Table 1 formatted as in the manuscript."""
    print("\n" + "=" * 110)
    print("MANUSCRIPT TABLE 1: Class-IL evaluation across Split-MNIST, Split-Fashion-MNIST, and Split-CIFAR-100")
    print("=" * 110)
    header = f"{'Dataset':<20} | {'Method':<20} | {'Params':<8} | {'Final Acc (%)':<16} | {'Forg. (%)':<14} | {'BWT (%)':<14} | {'FWT_probe (%)':<16} | {'Drift':<10}"
    print(header)
    print("-" * 110)

    current_ds = None
    for (dset_key, method_key), info in TABLE1_BENCHMARKS.items():
        if current_ds != info["dataset_display"]:
            if current_ds is not None:
                print("-" * 110)
            current_ds = info["dataset_display"]
            ds_col = current_ds
        else:
            ds_col = ""

        ref = info["reference"]
        row = f"{ds_col:<20} | {info['method_display']:<20} | {info['params']:<8} | {ref['acc']:<16} | {ref['forg']:<14} | {ref['bwt']:<14} | {ref['fwt']:<16} | {ref['drift']:<10}"
        print(row)
    print("=" * 110 + "\n")


def build_command(entry_key, seed, smoke=False, results_dir=None):
    """Builds the exact CLI command list for a specific benchmark and seed."""
    info = TABLE1_BENCHMARKS[entry_key]
    runner_type = info["runner"]
    flags = list(info["flags"])

    if runner_type == "4mas":
        script_path = STANDALONE_DIR / "main.py"
        cwd = STANDALONE_DIR
        cmd = [sys.executable, str(script_path)]
        cmd.extend(flags)
        cmd.extend(["--seed", str(seed)])
        
        if smoke:
            # Modify epochs for fast smoke testing
            for i in range(len(cmd)):
                if cmd[i] == "--epochs": cmd[i+1] = "1"
                elif cmd[i] == "--max_epochs": cmd[i+1] = "1"
                elif cmd[i] == "--sleep_epochs": cmd[i+1] = "1"
            cmd.extend(["--epoch_length", "50", "--maxsamplesperclass", "20"])
            if "--no_checkpoints" not in cmd:
                cmd.append("--no_checkpoints")

        if results_dir:
            cmd.extend(["--results-path", str(results_dir)])

    else:
        script_path = BASELINES_DIR / "main_cl.py"
        cwd = BASELINES_DIR
        cmd = [sys.executable, str(script_path)]
        cmd.extend(flags)
        cmd.extend(["--seed", str(seed)])

        if smoke:
            # Modify iters for fast smoke testing
            for i in range(len(cmd)):
                if cmd[i] == "--iters": cmd[i+1] = "2"
                elif cmd[i] == "--batch": cmd[i+1] = "16"

        if results_dir:
            cmd.extend(["--results-dir", str(results_dir)])

    return cmd, cwd


def parse_results(results_base_dir):
    """Parses computed metrics from results directories and outputs a summary table."""
    results_base = Path(results_base_dir)
    if not results_base.exists():
        print(f"[Warning] Results directory {results_base} not found.")
        return

    print("\n" + "=" * 110)
    print("REPRODUCTION RESULTS SUMMARY (Computed vs Reference Table 1)")
    print("=" * 110)
    header = f"{'Dataset':<20} | {'Method':<20} | {'Params':<8} | {'Measured Acc (%)':<18} | {'Table 1 Ref Acc':<16} | {'Status':<10}"
    print(header)
    print("-" * 110)

    for (dset_key, method_key), info in TABLE1_BENCHMARKS.items():
        run_tag = f"{dset_key}_{method_key}"
        run_dir = results_base / run_tag

        accs = []
        # Check metrics json files in run_dir
        if run_dir.exists():
            for f in run_dir.glob("**/continual_learning_metrics*.json"):
                try:
                    with open(f) as jf:
                        d = json.load(jf)
                        if "Final_Accuracy" in d:
                            accs.append(d["Final_Accuracy"] * 100.0)
                except Exception:
                    pass

            # Also check 4MAS accuracy.csv
            acc_csv = run_dir / "accuracy.csv"
            if acc_csv.exists():
                try:
                    df = pd.read_csv(acc_csv, on_bad_lines='skip')
                    if "joint_accuracy" in df.columns:
                        final_acc = df["joint_accuracy"].dropna().iloc[-1]
                        accs.append(float(final_acc))
                except Exception:
                    pass

        if accs:
            mean_acc = np.mean(accs)
            sem_acc = np.std(accs) / np.sqrt(len(accs)) if len(accs) > 1 else 0.0
            acc_str = f"{mean_acc:.2f} ± {sem_acc:.2f}% (N={len(accs)})"
            status = "COMPLETED"
        else:
            acc_str = "Not yet run"
            status = "PENDING"

        row = f"{info['dataset_display']:<20} | {info['method_display']:<20} | {info['params']:<8} | {acc_str:<18} | {info['reference']['acc']:<16} | {status:<10}"
        print(row)
    print("=" * 110 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce benchmarks and 4MAS results from manuscript Table 1."
    )
    parser.add_argument(
        "--dataset", type=str, default="all",
        choices=["all", "mnist", "fmnist", "cifar100"],
        help="Dataset benchmark to run. Default: all"
    )
    parser.add_argument(
        "--method", type=str, default="all",
        choices=["all", "4mas", "bir", "joint", "gr", "lwf", "ewc", "oewc", "si", "finetune"],
        help="Specific continual learning method to run. Default: all"
    )
    parser.add_argument(
        "--seed", type=int, default=1,
        help="Random seed for single run. Default: 1"
    )
    parser.add_argument(
        "--seeds", type=str, default=None,
        help="Comma-separated list of random seeds (e.g. '1,2,3,4,5') for full reproduction"
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Fast smoke test mode: runs with minimal iterations/epochs to verify execution"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print exact reproduction commands without executing them"
    )
    parser.add_argument(
        "--manuscript-table", action="store_true",
        help="Display reference Table 1 from the manuscript and exit"
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Summarize existing experiment metrics without launching new runs"
    )
    parser.add_argument(
        "--results-dir", type=str, default=str(REPO_ROOT / "results" / "table1"),
        help="Root directory for saving reproduced results and metrics"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.manuscript_table:
        print_manuscript_table()
        return

    if args.report_only:
        parse_results(args.results_dir)
        return

    # Filter benchmarks to run
    selected_keys = []
    for (dset, method) in TABLE1_BENCHMARKS.keys():
        if args.dataset != "all" and dset != args.dataset:
            continue
        if args.method != "all" and method != args.method:
            continue
        selected_keys.append((dset, method))

    if not selected_keys:
        print(f"[Error] No benchmarks match dataset={args.dataset}, method={args.method}")
        sys.exit(1)

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]

    print(f"\n[Table 1 Reproducer] Selected {len(selected_keys)} benchmark(s) across {len(seed_list)} seed(s):")
    for (dset, method) in selected_keys:
        info = TABLE1_BENCHMARKS[(dset, method)]
        print(f"  * {info['dataset_display']:<20} - {info['method_display']:<18} ({info['params']})")
    print()

    base_results_dir = Path(args.results_dir)
    base_results_dir.mkdir(parents=True, exist_ok=True)

    for (dset, method) in selected_keys:
        info = TABLE1_BENCHMARKS[(dset, method)]
        target_results_dir = base_results_dir / f"{dset}_{method}"
        target_results_dir.mkdir(parents=True, exist_ok=True)

        for seed in seed_list:
            cmd, cwd = build_command((dset, method), seed=seed, smoke=args.smoke, results_dir=target_results_dir)
            cmd_str = " ".join(cmd)

            print(f"\n================================================================================")
            print(f"Running: {info['dataset_display']} | {info['method_display']} ({info['params']}) | Seed {seed}")
            print(f"Directory: {cwd}")
            print(f"Command:\n  {cmd_str}")
            print(f"================================================================================")

            if args.dry_run:
                print("[Dry run mode] Skipped execution.")
                continue

            ret = subprocess.run(cmd, cwd=cwd)
            if ret.returncode != 0:
                print(f"\n[Error] Command failed with return code {ret.returncode}: {cmd_str}")
                sys.exit(ret.returncode)

    print("\n[Table 1 Reproducer] All requested experiments finished.")
    if not args.dry_run:
        parse_results(args.results_dir)


if __name__ == "__main__":
    main()
