# Brain-Inspired Replay (B-IR): Modifications & Scaling Notes

This directory contains a minimally modified version of the **Brain-Inspired Replay (B-IR)** codebase, originally published by van de Ven et al. (*Nature Communications* 2020).

## 1. Upstream Provenance & Attribution

* **Original Repository**: [https://github.com/GMvandeVen/brain-inspired-replay](https://github.com/GMvandeVen/brain-inspired-replay)
* **Upstream Commit**: `1a030f75666c656416e1ca02466758ca32cf2fe4`
* **Original License**: MIT License &copy; 2020 Gido van de Ven (see [LICENSE](LICENSE))
* **Original Citation**:
  ```bibtex
  @article{vandeven2020brain,
    title={Brain-inspired replay for continual learning with artificial neural networks},
    author={van de Ven, Gido M. and Siegelmann, Hava T. and Tolias, Andreas S.},
    journal={Nature Communications},
    volume={11},
    number={1},
    pages={4069},
    year={2020},
    publisher={Nature Publishing Group},
    doi={10.1038/s41467-020-17866-2}
  }
  ```

---

## 2. Motivation for Modifications

In our study (*"In Two Minds About Continual Learning: Brain-Inspired Dual-Hemisphere Awake-Sleep Dynamics"*, 4MAS), we evaluate continual learning models across several benchmarks under parameter-matched capacity conditions and unified continual learning metrics.

The original B-IR implementation was configured for an ~11M parameter architecture (2000 fully-connected hidden units). To perform a fair, rigorous comparative evaluation against 4MAS at scaled capacities (35M, 70M, and 140M parameters), the following challenges arose:
1. **Numerical stability at scale**: Training deep generative replay networks with 5,000–7,000 hidden units per layer led to occasional gradient explosion and BCE loss numerical underflow/overflow.
2. **Unified evaluation metrics**: B-IR originally reported task test accuracy at completion, but did not measure representation forward transfer ($\text{FWT}_{\text{probe}}$), few-shot adaptation ($\text{FWT}^{(1\text{-ep})}$), or representational plasticity drops.
3. **Benchmarking on additional datasets**: Adding Split Fashion-MNIST (`splitFMNIST`) support under the same regime as Split-MNIST.

We attempted to keep all modifications to the original code minimal, targeted, and backward-compatible.

---

## 3. Detailed Summary of Modifications

### 1) Numerical Stability at Scale (`models/vae.py`)

When scaling B-IR to 35M–140M parameters, the generative VAE optimisation required two stability improvements:

* **BCE Loss Clamping** (line 414):
  ```python
  # Original:
  reconL = F.binary_cross_entropy(input=x_recon.view(batch_size, -1), target=x.view(batch_size, -1), reduction='none')

  # Modified:
  reconL = F.binary_cross_entropy(input=x_recon.view(batch_size, -1).clamp(1e-7, 1-1e-7), target=x.view(batch_size, -1), reduction='none')
  ```
  *Rationale*: Prevents `log(0)` / NaN instabilities when reconstructed probabilities saturate at 0.0 or 1.0 during large-scale VAE training.

* **Gradient Clipping** (lines 907–908):
  ```python
  # Added before self.optimizer.step():
  torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
  ```
  *Rationale*: Prevents exploding gradients during joint solver-generator training in high-capacity models (5,000–7,000 hidden units).

---

### 2) Capacity Configurations & Dataset Options (`options.py`)

* **Split Fashion-MNIST (`splitFMNIST`)**: Added `'splitFMNIST'` alongside `'splitMNIST'` in task choices and default argument settings so that Fashion-MNIST follows identical continual learning protocols.
* **Capacity Scaling**: `--fc-units` and `--g-fc-uni` support arbitrarily large hidden layer sizes (e.g. 2900 for 35M, 5000 for 70M, 7000 for 140M).

---

### 3) Continual Learning Evaluation Hooks (`train.py`, `main_cl.py`, `cl_eval_hooks.py`)

To standardise evaluation across 4MAS and B-IR:

* **`cl_eval_hooks.py`**: Added a standalone `ContinualLearningEvaluator` module computing:
  - $\text{FWT}_{\text{probe}}$: Representation linear probe on unencountered task data (frozen features + fast linear classifier).
  - $\text{FWT}^{(1\text{-ep})}$: Few-shot adaptation accuracy after 1 epoch (100 iterations) on each new task.
  - Backward Transfer ($\text{BWT}$) and Forgetting ($F$).
  - Task Plasticity ($R_{k,k}$) and Plasticity Drop ($\Delta P = R_{1,1} - R_{T,T}$).
  - Full task-by-task accuracy matrix $R_{i,j}$.
  - Serialises all metrics to `continual_learning_metrics.json`.
* **`train.py`**:
  - Hook at task boundaries: evaluates representation linear probe on unencountered task data.
  - Hook at iteration `min(100, iters_main)`: records 1-epoch few-shot adaptation accuracy.
  - Hook after task completion: evaluates all test tasks to populate the full accuracy matrix $R_{i,j}$ and immediate plasticity.
  - Portable relative path import for `ContinualLearningEvaluator`.
* **`main_cl.py`**:
  - Passed `test_datasets=test_datasets` to `train_cl()` to enable evaluator hooks during multi-task loops.

---

### 4) Portability & Optional Dependencies (`visual/visdom.py`)

* **Optional Visdom**: Wrapped `from visdom import Visdom` in a try/except block. If `visdom` is not installed, the code runs normally unless `--visdom` plotting is explicitly requested.

---

### 5) Runner Script for Scaled Experiments (`run_scaled_bir.py`)

Added `run_scaled_bir.py` to easily launch parameter-matched runs:
```bash
# 35M parameters (~2900 FC units)
python run_scaled_bir.py --scale 35M --seed 12

# 70M parameters (~5000 FC units)
python run_scaled_bir.py --scale 70M --seed 12

# 140M parameters (~7000 FC units)
python run_scaled_bir.py --scale 140M --seed 12
```

---

## 4. File Modification Summary

| File | Type | Lines Changed | Description |
|---|---|---|---|
| `models/vae.py` | Modified | ~6 lines | Clamped BCE loss input; added `clip_grad_norm_` |
| `options.py` | Modified | ~10 lines | Added `splitFMNIST` task option and defaults |
| `train.py` | Modified | ~75 lines | Integrated `ContinualLearningEvaluator` hooks (FWT, BWT, Plasticity) |
| `main_cl.py` | Modified | ~2 lines | Passed `test_datasets` to `train_cl` |
| `visual/visdom.py` | Modified | ~6 lines | Graceful fallback when `visdom` is not installed |
| `cl_eval_hooks.py` | New | 520 lines | Standalone continual learning metric evaluation suite |
| `run_scaled_bir.py` | New | 140 lines | CLI runner for capacity-scaled experiments |
| `calculate_cifar100_benchmarks.py` | New | 260 lines | Summary script for CIFAR-100 benchmark tables |
| `MODIFICATIONS.md` | New | - | This documentation file |

---

## 5. Parameter Matching Reference

Parameter counts matching the 4MAS architecture on Split-CIFAR-100 (Class-IL, 10 tasks, ResNet-18 features):

| Scale | Solver FC Units (`--fc-units`) | Generator FC Units (`--g-fc-uni`) | Total Parameter Budget |
|---|---|---|---|
| **35M** | 2,900 | 2,900 | $\approx 35 \times 10^6$ |
| **70M** | 5,000 | 5,000 | $\approx 70 \times 10^6$ |
| **140M** | 7,000 | 7,000 | $\approx 140 \times 10^6$ |

All scaled runs utilise:
`--scenario=class --iters=5000 --z-dim=100 --replay=generative --hidden --prior=GMM --per-class --feedback --dg-gates --dg-prop=0.7 --distill --pre-convE --freeze-convE`
