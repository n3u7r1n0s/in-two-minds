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

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
