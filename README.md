# In Two Minds About Continual Learning (4MAS)

This repository contains the official implementation of **4MAS (4-Module Awake/Sleep)**, a bilateral continual learning model inspired by the dual-hemisphere structure and sleep-phase memory consolidation of the mammalian brain.

4MAS coordinates a functional division of labour between two mildly asymmetric autoassociative neural network hemispheres (left/right long-term memory) coupled with local rehearsal buffers (short-term memory). The model alternates between an **awake phase** for learning new tasks and a **sleep phase** (consisting of slow-wave sleep and rapid eye movement sleep) for consolidating representations and preventing representational drift.

---

## Repository Structure

* **`standalone/`**: A self-contained implementation runnable directly with standard PyTorch. Ideal for inspection of the core dual-hemisphere awake/sleep loop, quick prototyping, and debugging.
* **`mammoth_plugin/`**: An integration plugin designed to run within the **MAMMOTH** continual learning framework, allowing direct comparison against standard baselines (such as EWC, SI, LwF, GR, and B-IR) under identical benchmarking pipelines.
* **`baselines/`**: Modified and capacity-scaled comparative baselines used in the paper, including **Brain-Inspired Replay (B-IR)** (van de Ven et al., *Nat Commun* 2020) with numerical stability fixes and unified continual learning metrics.

---

## Standalone Implementation

### Setup

Install the required dependencies using `pip`:

```bash
pip install -r standalone/requirements.txt
```

### Running Unit Tests

Run the full automated test suite using `pytest`:

```bash
pytest
```

### Execution Examples

#### 1. Split-MNIST
To run the model on Split-MNIST with default parameters:
```bash
python standalone/main.py --dataset mnist --modelsize 8 --latentsize 16 --stmsize 50
```

#### 2. Split-Fashion-MNIST
To run the model on Split-Fashion-MNIST:
```bash
python standalone/main.py --dataset fmnist --modelsize 8 --latentsize 16 --stmsize 50
```

#### 3. Split-CIFAR-100
To run the model on Split-CIFAR-100 (using pre-trained ResNet feature extractor representation):
```bash
python standalone/main.py \
    --dataset split_cifar100 \
    --model_type resnet_featuregen \
    --modelsize 3 \
    --feature_layer 3 \
    --latentsize 192 \
    --stmsize 1500 \
    --sector_weight 300 \
    --lr 0.0003 \
    --batchsize 64 \
    --epochs 10 \
    --max_epochs 60 \
    --sleep_epochs 3 \
    --pretrain_tasks 1 \
    --over_sampling 20 \
    --mid_conf_centroid_right 0.5 \
    --mid_conf_centroid_left -1.0 \
    --new_old_weight_end 30.0 \
    --no_checkpoints
```

---

## MAMMOTH Plugin Integration

To evaluate 4MAS inside the MAMMOTH framework, copy the plugin files into the MAMMOTH codebase.

### Installation

Copy the plugin files into your local copy of the MAMMOTH repository:

```bash
# Copy the model file
cp mammoth_plugin/models/fourmas.py /path/to/mammoth/models/

# Copy the configuration file
cp mammoth_plugin/models/config/fourmas.yaml /path/to/mammoth/models/config/
```

Since MAMMOTH supports legacy autodiscovery via `ContinualModel` subclass detection, copying these files is sufficient to register `fourmas` as a runnable model.

### Execution

Run the 4MAS model using the MAMMOTH command-line interface:

```bash
# Run fourmas on Split-CIFAR-100 class-IL setting
python main.py \
    --model fourmas \
    --dataset seq-cifar100 \
    --buffer_size 2000 \
    --model_config default
```

---
 
## Baselines & Capacity-Matched Benchmarks

To enable rigorous, parameter-matched empirical comparisons against existing continual learning algorithms, the repository vendors modified baseline implementations in `baselines/`.

### Brain-Inspired Replay (B-IR)

Located in [`baselines/brain-inspired-replay/`](baselines/brain-inspired-replay/).

This is a minimally modified version of the original PyTorch implementation by van de Ven et al. (*Nature Communications* 2020) supporting:
* Capacity scaling to 35M, 70M, and 140M parameters matching the 4MAS parameter budgets.
* Numerical stability fixes (BCE loss clamping and gradient clipping) preventing divergence during large-scale generative replay.
* Unified continual learning metrics ($\text{FWT}_{\text{probe}}$, $\text{FWT}^{(1\text{-ep})}$, $\text{BWT}$, and plasticity drops).

See [`baselines/brain-inspired-replay/MODIFICATIONS.md`](baselines/brain-inspired-replay/MODIFICATIONS.md) for full provenance, diffs, and scaling details.

#### Quick execution:
```bash
cd baselines/brain-inspired-replay

# Run 35M capacity baseline (Split-CIFAR-100 Class-IL)
python run_scaled_bir.py --scale 35M --seed 12

# Run 140M capacity baseline
python run_scaled_bir.py --scale 140M --seed 12
```

---

## Reproducing Manuscript Results (Table 1)

We provide a unified reproduction script, [`reproduce_table1.py`](reproduce_table1.py), that automates running benchmarks and evaluating 4MAS across all 26 Class-IL configurations from **Table 1** of the manuscript:
* **Split-MNIST**: Joint (145M), 4MAS (145M), B-IR (5M), GR (186M), LwF (1.9M), EWC (1.9M), oEWC (1.9M), SI (1.9M), Fine-Tuning (1.9M)
* **Split-Fashion-MNIST**: Joint (78M), 4MAS (145M), B-IR (11M), GR (11M), LwF (1.2M), EWC (1.2M), oEWC (1.2M), SI (1.2M), Fine-Tuning (1.2M)
* **Split-CIFAR-100**: Joint (35M), 4MAS (140M), B-IR (140M), LwF (11M), SI (11M), GR (11M), Fine-Tuning (11M), EWC (11M)

### View Manuscript Reference Table

Display the full manuscript Table 1 with reference parameters and metrics:
```bash
python reproduce_table1.py --manuscript-table
```

### Inspect Commands (Dry Run)

Inspect exact CLI invocations and parameters without executing training:
```bash
# Split-MNIST baselines & 4MAS
python reproduce_table1.py --dataset mnist --dry-run

# Split-CIFAR-100 baselines & 4MAS
python reproduce_table1.py --dataset cifar100 --dry-run
```

### Fast Smoke Testing

Verify end-to-end execution of a benchmark in seconds (minimal iterations/epochs):
```bash
# Smoke test 4MAS on Split-MNIST
python reproduce_table1.py --dataset mnist --method 4mas --smoke

# Smoke test B-IR on Split-MNIST
python reproduce_table1.py --dataset mnist --method bir --smoke
```

### Full Benchmark Execution

```bash
# Run 4MAS on Split-MNIST (single seed)
python reproduce_table1.py --dataset mnist --method 4mas --seed 1

# Run all Split-MNIST baselines across 5 seeds
python reproduce_table1.py --dataset mnist --seeds 1,2,3,4,5

# Run 140M capacity Split-CIFAR-100 experiments
python reproduce_table1.py --dataset cifar100 --method 4mas --seed 1
python reproduce_table1.py --dataset cifar100 --method bir --seed 1

# Compare measured metrics against Table 1 reference values
python reproduce_table1.py --report-only
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
