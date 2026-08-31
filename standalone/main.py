"""
Algorithm Name: 
    In Two Minds About Continual Learning: Exploring Hemispheric Redundancy and Specialisation in Neural Models

Description:
    This paper attempts to build a high-level framework for how animals learn and preserve knowledge by modelling 
    neural components and states that are known to be related to memory consolidation. We focus on three concepts: 
    experience replay, REM sleep, and bilaterality. Further, we propose a novel macroarchitecture demonstrating 
    how machine learning models might benefit from two mildly asymmetric hemispheres, each with their own long- 
    and short-term memory mechanisms, and how a period of REM sleep between incremental learning tasks might 
    benefit memory consolidation.

Reference:
    Benjamin Smith, Gideon Kowadlo, Levin Kuhlmann. "In Two Minds About Continual Learning: Exploring Hemispheric 
    Redundancy and Specialisation in Neural Models." TODO: [Conference/Journal], [Year].  Available at: [Paper URL or DOI]

Author(s): Benjamin Smith
Date: 2025-12-01
"""

import argparse
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import random
import itertools
import math
import copy
import time
import torchvision.transforms.v2 as transforms_v2
import torchvision.transforms.functional as TF
import gc
from torchvision import datasets, transforms
from datetime import datetime
from torch.utils.data import DataLoader, Subset, Dataset, TensorDataset
from sklearn.cluster import KMeans
from itertools import chain
from sklearn.cluster import DBSCAN
from collections import defaultdict
from tqdm import tqdm
from typing import Dict, Tuple, Any
from torch.utils.data import DataLoader, TensorDataset
import sys
from datasets import load_dataset
from train import run_trial
from helper import ts

def in_two_minds(train_loaders, test_loaders, batch_size, dataset_name, vae_dim=2500, stmsize=50, latent_dim=16, joint=False, joint_tasks=False, epochs=10, static_epochs=False, resume=False, max_epochs=0, results_path="./results", checkpoint_path="./checkpoints", resnet_path=None, lr=2e-4, model_type="auto", pretrained=False, sleep_epochs=2, modelsize=1, feature_layer=2, pretrain_tasks=1, cfg_scale=1.5, sample_steps=1, use_log_normal=True, over_sampling=100, mid_conf_centroid_right=-1.0, mid_conf_centroid_left=-1.0, freeze_classifier_sleep=False, feature_noise_std=0.0, bias_right="none", bias_left="old", new_old_weight_end=10.0, no_checkpoints=False, classifier_hidden=1024, classifier_blocks=4, classifier_hidden_left=None, classifier_hidden_right=None, classifier_blocks_left=None, classifier_blocks_right=None, epochs_left=None, epochs_right=None, max_epochs_left=None, max_epochs_right=None, pretrain_dataset="none", decorrelation_lambda=0.0, free_bits=2.0, max_beta=20.0, beta_gamma=0.95, lr_sleep=None, gen_temp_left=1.0, gen_temp_right=3.0):
    """
    Setup and run the two-hemispheres trial with specific parameters.
    """
    # Configure calculation device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(ts(), f"using device: {device}; batch size: {batch_size}")

    # Configure Class-IL tasks (5 tasks, each containing 2 classes)
    num_classes = 100 if "cifar100" in dataset_name else 10
    
    # Build task definitions based on dataset
    if dataset_name == "cifar100" or dataset_name == "cifar100_raw":
        all_tasks = [[f"{i*2}{i*2+1}", [i*2, i*2+1]] for i in range(50)]
    elif dataset_name == "split_cifar100":
        # 10 tasks of 10 classes
        all_tasks = [[f"{i*10}-{i*10+9}", list(range(i*10, (i+1)*10))] for i in range(10)]
    else:
        all_tasks = [["01", [0,1]], ["23", [2,3]], ["45", [4,5]], ["67", [6,7]], ["89", [8,9]]]

    # Hyperparameters:
    split_mode = "none"
    sleep_cycles = 1
    sws_epochs = 0
    rem_epochs = sleep_epochs
    novelty_centroid_r = mid_conf_centroid_right
    novelty_centroid_l = mid_conf_centroid_left
    mask = ("none", "none")
    bias_r = bias_right
    bias_l = bias_left
    we = new_old_weight_end
    lr_awake = lr
    lr_sleep = (lr / 10.0) if lr_sleep is None else lr_sleep
    sw = [1, 0, 0, 0.156, 1]
    num_seeds = 1

    # Memory Protection: feature-generator models with high-dim features are very RAM intensive
    # during consolidation (find_weak_balanced). Reduce default epoch_length if needed.
    effective_epoch_length = getattr(args, 'epoch_length', 10000)
    if model_type in ["class_informed_resnet", "resnet50_featuregen"] and effective_epoch_length == 10000:
        if feature_layer == 1:
            effective_epoch_length = 2000
        elif feature_layer == 2:
            effective_epoch_length = 4000
        elif feature_layer == 3:
            effective_epoch_length = 8000
        
        if effective_epoch_length < getattr(args, 'epoch_length', 10000):
            print(ts(), f"[Memory Protection] Auto-reducing default epoch_length to {effective_epoch_length} for safety ({model_type}, layer {feature_layer}).")

    if joint_tasks:
        # Cumulative joint training: train independently on [0..1], [0..3], [0..5], etc.
        # Each run starts from scratch with a single task containing all classes up to that point
        print(ts(), f"JOINT_TASKS ({dataset_name}): Will run {len(all_tasks)} independent training sessions")
        
        for task_idx in range(len(all_tasks)):
            # Accumulate classes from task 0 to task_idx
            cumulative_classes = []
            cumulative_key = ""
            for t in range(task_idx + 1):
                cumulative_key += all_tasks[t][0]
                cumulative_classes.extend(all_tasks[t][1])
            
            tasks = [[cumulative_key, cumulative_classes]]
            joint_label = f"cumulative_{len(cumulative_classes)}"
            print(ts(), f"JOINT_TASKS run {task_idx+1}/{len(all_tasks)}: {len(cumulative_classes)} classes ({joint_label})")
            
            for _ in range(num_seeds):
                run_trial(tasks, train_loaders=train_loaders, test_loaders=test_loaders, device=device, debug=False, be_quiet=True, source_weights_right=sw,
                            source_weights_left=sw, mid_conf_centroid_right=novelty_centroid_r, mid_conf_centroid_left=novelty_centroid_l, augment_max_rotate=0, 
                           augment_min_scale=1, augment_max_scale=1, vae_dim=vae_dim, diversity_oversampling=8, patience=999, epochs=epochs, 
                            over_sampling=over_sampling, class_prototype=stmsize, latent_dim=latent_dim, lr_sleep=lr_sleep, lr_awake=lr_awake, gen_temp_right=gen_temp_right, gen_temp_left=gen_temp_left, 
                            stop_if_below=0, dominant_hemi="right", sector_loss_lambda=getattr(args, 'sector_weight', 0.0), conf_formula="ce", stm_sources_left=[1,0,1,0,0], 
                            stm_sources_right=[1,0,1,0,0], split_mode=split_mode, mask_left=mask[0], mask_right=mask[1], sws_epochs=sws_epochs, rem_epochs=rem_epochs, 
                            sleep_cycles=sleep_cycles, bias_r=bias_r, bias_l=bias_l, new_old_weight_start=0.1, new_old_weight_end=we, dataset_name=dataset_name, 
                            num_classes=num_classes, static_epochs=static_epochs, resume=resume, max_epochs=max_epochs, results_path=results_path, checkpoint_path=checkpoint_path, resnet_path=resnet_path, joint_training=joint_label, vae_struct=model_type, pretrained=pretrained, modelsize=modelsize, feature_layer=feature_layer, epoch_length=effective_epoch_length, pretrain_tasks=pretrain_tasks, cfg_scale=cfg_scale, sample_steps=sample_steps, use_log_normal=use_log_normal,
                            freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std, no_checkpoints=no_checkpoints,
                            classifier_hidden=classifier_hidden, classifier_blocks=classifier_blocks, classifier_hidden_left=classifier_hidden_left, classifier_hidden_right=classifier_hidden_right, classifier_blocks_left=classifier_blocks_left, classifier_blocks_right=classifier_blocks_right, epochs_left=epochs_left, epochs_right=epochs_right,
                             max_epochs_left=max_epochs_left, max_epochs_right=max_epochs_right, pretrain_dataset=pretrain_dataset, decorrelation_lambda=decorrelation_lambda, free_bits=free_bits, max_beta=max_beta, beta_gamma=beta_gamma)
        return

    if joint:
        # Joint training: Single task with all classes
        cumulative_key = ""
        cumulative_classes = []
        for t in all_tasks:
            cumulative_key += t[0]
            cumulative_classes.extend(t[1])
        tasks = [[cumulative_key, cumulative_classes]]
        joint_label = "all"
        print(ts(), f"JOINT TRAINING ({dataset_name}): Created 1 task with {len(tasks[0][1])} classes")
    else:
        tasks = all_tasks
        joint_label = "none"

    for _ in range(num_seeds):

        run_trial(tasks, train_loaders=train_loaders, test_loaders=test_loaders, device=device, debug=False, be_quiet=True, source_weights_right=sw,
                    source_weights_left=sw, mid_conf_centroid_right=novelty_centroid_r, mid_conf_centroid_left=novelty_centroid_l, augment_max_rotate=0, 
                    augment_min_scale=1, augment_max_scale=1, vae_dim=vae_dim, diversity_oversampling=8, patience=999, epochs=epochs, 
                    over_sampling=over_sampling, class_prototype=stmsize, latent_dim=latent_dim, lr_sleep=lr_sleep, lr_awake=lr_awake, gen_temp_right=gen_temp_right, gen_temp_left=gen_temp_left, 
                    stop_if_below=0, dominant_hemi="right", sector_loss_lambda=getattr(args, 'sector_weight', 0.0), conf_formula="ce", stm_sources_left=[1,0,1,0,0], 
                    stm_sources_right=[1,0,1,0,0], split_mode=split_mode, mask_left=mask[0], mask_right=mask[1], sws_epochs=sws_epochs, rem_epochs=rem_epochs, 
                    sleep_cycles=sleep_cycles, bias_r=bias_r, bias_l=bias_l, new_old_weight_start=0.1, new_old_weight_end=we, dataset_name=dataset_name, 
                    num_classes=num_classes, static_epochs=static_epochs, resume=resume, max_epochs=max_epochs, results_path=results_path, checkpoint_path=checkpoint_path, resnet_path=resnet_path, joint_training=joint_label, vae_struct=model_type, pretrained=pretrained, modelsize=modelsize, feature_layer=feature_layer, epoch_length=effective_epoch_length, pretrain_tasks=pretrain_tasks, cfg_scale=cfg_scale, sample_steps=sample_steps, use_log_normal=use_log_normal,
                    freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std, no_checkpoints=no_checkpoints,
                    classifier_hidden=classifier_hidden, classifier_blocks=classifier_blocks, classifier_hidden_left=classifier_hidden_left, classifier_hidden_right=classifier_hidden_right, classifier_blocks_left=classifier_blocks_left, classifier_blocks_right=classifier_blocks_right, epochs_left=epochs_left, epochs_right=epochs_right,
                    max_epochs_left=max_epochs_left, max_epochs_right=max_epochs_right, pretrain_dataset=pretrain_dataset, decorrelation_lambda=decorrelation_lambda, free_bits=free_bits, max_beta=max_beta, beta_gamma=beta_gamma)


if __name__ == "__main__":

    print(ts(), "Class incremental learning test: In two minds v0.00")

    parser = argparse.ArgumentParser()

    # TODO: extra params
    parser.add_argument(
        "--batchsize",
        type=int,
        default=128,
        help="Batch size for training (default: 128)"
    )
    parser.add_argument(
        "--maxsamplesperclass",
        type=int,
        default=0,
        help="Maximum samples per class (default: no maximum)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        required=True,
        help="Dataset, either 'mnist' or 'fmnist'"
    )
    parser.add_argument(
        "--modelsize",
        type=int,
        default=7,
        help="Model parameter size threshold (1: 250k ... 7: 11M, 8+: larger)"
    )
    parser.add_argument(
        "--latentsize",
        type=int,
        default=16,
        help="Latent space dimension"
    )
    parser.add_argument(
        "--stmsize",
        type=int,
        default=50,
        help="STM buffer size (0-1000)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs per task (default: 10)"
    )
    parser.add_argument(
        "--epoch_length",
        type=int,
        default=10000,
        help="Number of samples per epoch (default: 10000)"
    )
    parser.add_argument(
        "--classifier_hidden",
        type=int,
        default=1024,
        help="Classifier hidden dimension (default: 1024)"
    )
    parser.add_argument(
        "--classifier_hidden_left",
        type=int,
        default=None,
        help="Left hemisphere classifier hidden dimension"
    )
    parser.add_argument(
        "--classifier_hidden_right",
        type=int,
        default=None,
        help="Right hemisphere classifier hidden dimension"
    )
    parser.add_argument(
        "--classifier_blocks",
        type=int,
        default=4,
        help="Number of residual classifier blocks (default: 4)"
    )
    parser.add_argument(
        "--classifier_blocks_left",
        type=int,
        default=None,
        help="Left hemisphere residual classifier blocks"
    )
    parser.add_argument(
        "--classifier_blocks_right",
        type=int,
        default=None,
        help="Right hemisphere residual classifier blocks"
    )
    parser.add_argument(
        "--epochs_left",
        type=int,
        default=None,
        help="Left hemisphere task epochs"
    )
    parser.add_argument(
        "--epochs_right",
        type=int,
        default=None,
        help="Right hemisphere task epochs"
    )
    
    parser.add_argument(
        "--sleep_epochs",
        type=int,
        default=2,
        help="Number of sleep epochs (default: 2, 0 to turn off sleep mode)"
    )
    
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=0,
        help="Maximum number of epochs regardless of class count (default: 0 = no limit)"
    )
    
    parser.add_argument(
        "--max_epochs_left",
        type=int,
        default=None,
        help="Maximum number of epochs for Left Hemisphere (default: None = use max_epochs)"
    )
    
    parser.add_argument(
        "--max_epochs_right",
        type=int,
        default=None,
        help="Maximum number of epochs for Right Hemisphere (default: None = use max_epochs)"
    )
    
    parser.add_argument(
        "--static_epochs",
        action="store_true",
        default=False,
        help="If set, epochs are not scaled by the number of classes"
    )
    parser.add_argument(
        "--sector_weight",
        type=float,
        default=100.0,
        help="Weight for classification loss (default: 100.0)"
    )

    parser.add_argument(
        "--joint",
        action="store_true",
        default=False,
        help="Train on all classes simultaneously (joint training)"
    )

    parser.add_argument(
        "--joint_tasks",
        action="store_true",
        default=False,
        help="Cumulative joint training: independently train on [0..1], [0..3], [0..5], etc. to measure upper bound"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume training from latest checkpoint if available"
    )
    
    parser.add_argument(
        "--data-path",
        type=str,
        default="./data",
        help="Path to data directory (default: ./data)"
    )
    
    parser.add_argument(
        "--results-path",
        type=str,
        default="./results",
        help="Path to results directory (default: ./results)"
    )
        help="Disable automatic epoch scaling by number of accumulated classes"
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=0,
        help="Maximum upper cap on epochs per task (0 = no cap)"
    )
    parser.add_argument(
        "--sleep_epochs",
        type=int,
        default=2,
        help="Number of SWS/REM sleep consolidation epochs per task cycle (default: 2)"
    )
    parser.add_argument(
        "--lr_sleep",
        type=float,
        default=None,
        help="Sleep phase learning rate (default: None, defaults to lr/10)"
    )
    parser.add_argument(
        "--gen_temp_left",
        type=float,
        default=1.0,
        help="Left hemisphere generator temperature (default: 1.0)"
    )
    parser.add_argument(
        "--gen_temp_right",
        type=float,
        default=3.0,
        help="Right hemisphere generator temperature (default: 3.0)"
    )

    # Asymmetry and confidence gating
    parser.add_argument(
        "--bias_right",
        type=str,
        default="none",
        choices=["none", "old", "new"],
        help="Class age bias applied to the right hemisphere loss (default: none)"
    )
    parser.add_argument(
        "--bias_left",
        type=str,
        default="old",
        choices=["none", "old", "new"],
        help="Class age bias applied to the left hemisphere loss (default: old)"
    )
    parser.add_argument(
        "--new_old_weight_end",
        type=float,
        default=10.0,
        help="End weight multiplier for class-age weighting schedule (default: 10.0)"
    )
    parser.add_argument(
        "--mid_conf_centroid",
        type=float,
        default=-1.0,
        help="Midpoint confidence centroid for sample selection (-1 to disable, default: -1)"
    )
    parser.add_argument(
        "--mid_conf_centroid_right",
        type=float,
        default=None,
        help="Right hemisphere midpoint confidence centroid (defaults to --mid_conf_centroid)"
    )
    parser.add_argument(
        "--mid_conf_centroid_left",
        type=float,
        default=None,
        help="Left hemisphere midpoint confidence centroid (defaults to --mid_conf_centroid)"
    )
    parser.add_argument(
        "--over_sampling",
        type=int,
        default=100,
        help="Oversampling ratio during synthetic generative replay (default: 100)"
    )

    # Regularization and stability
    parser.add_argument(
        "--decorrelation_lambda",
        type=float,
        default=0.0,
        help="Cross-hemisphere feature decorrelation penalty weight (default: 0.0)"
    )
    parser.add_argument(
        "--free_bits",
        type=float,
        default=2.0,
        help="Free bits threshold for KL divergence per dimension (default: 2.0)"
    )
    parser.add_argument(
        "--max_beta",
        type=float,
        default=20.0,
        help="Maximum beta value for KL divergence loss weighting (default: 20.0)"
    )
    parser.add_argument(
        "--beta_gamma",
        type=float,
        default=0.95,
        help="Gamma decay/growth rate for exponential beta schedule (default: 0.95)"
    )
    parser.add_argument(
        "--freeze_classifier_sleep",
        action="store_true",
        help="Freeze classifier head weights during sleep consolidation"
    )
    parser.add_argument(
        "--feature_noise_std",
        type=float,
        default=0.0,
        help="Standard deviation of Gaussian noise injected into features during sleep (default: 0.0)"
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Disable saving intermediate task checkpoints to save disk space"
    )

    # Architectural parameters
    parser.add_argument(
        "--classifier_hidden",
        type=int,
        default=1024,
        help="Hidden units in classifier MLP head (default: 1024)"
    )
    parser.add_argument(
        "--classifier_blocks",
        type=int,
        default=4,
        help="Number of residual MLP blocks in classifier head (default: 4)"
    )
    parser.add_argument(
        "--classifier_hidden_left",
        type=int,
        default=None,
        help="Hidden units in left classifier head (defaults to --classifier_hidden)"
    )
    parser.add_argument(
        "--classifier_hidden_right",
        type=int,
        default=None,
        help="Hidden units in right classifier head (defaults to --classifier_hidden)"
    )
    parser.add_argument(
        "--classifier_blocks_left",
        type=int,
        default=None,
        help="Number of residual MLP blocks in left classifier (defaults to --classifier_blocks)"
    )
    parser.add_argument(
        "--classifier_blocks_right",
        type=int,
        default=None,
        help="Number of residual MLP blocks in right classifier (defaults to --classifier_blocks)"
    )
    parser.add_argument(
        "--epochs_left",
        type=int,
        default=None,
        help="Epochs per task for left hemisphere (defaults to --epochs)"
    )
    parser.add_argument(
        "--epochs_right",
        type=int,
        default=None,
        help="Epochs per task for right hemisphere (defaults to --epochs)"
    )
    parser.add_argument(
        "--max_epochs_left",
        type=int,
        default=None,
        help="Max epochs cap for left hemisphere (defaults to --max_epochs)"
    )
    parser.add_argument(
        "--max_epochs_right",
        type=int,
        default=None,
        help="Max epochs cap for right hemisphere (defaults to --max_epochs)"
    )
    parser.add_argument(
        "--pretrain_tasks",
        type=int,
        default=1,
        help="Number of tasks trained jointly before incremental learning starts (default: 1)"
    )
    parser.add_argument(
        "--pretrain_dataset",
        type=str,
        default="none",
        choices=["none", "cifar10", "stl10", "places"],
        help="Out-of-distribution dataset for warm-start backbone pre-training (default: none)"
    )
    parser.add_argument(
        "--sector_weight",
        type=float,
        default=0.0,
        help="Angular sector loss weight for latent space separation (default: 0.0)"
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=1.5,
        help="Classifier-free guidance scale for diffusion models (default: 1.5)"
    )
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=1,
        help="Diffusion sampling steps (default: 1)"
    )
    parser.add_argument(
        "--no_log_normal",
        action="store_true",
        help="Disable log-normal time weighting in diffusion training"
    )
    parser.add_argument(
        "--maxsamplesperclass",
        type=int,
        default=0,
        help="Subsample dataset to at most N samples per class (0 = full dataset)"
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Run offline joint training on all tasks simultaneously as upper baseline"
    )
    parser.add_argument(
        "--joint_tasks",
        action="store_true",
        help="Run cumulative joint training on increasing task subsets"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume execution from latest saved checkpoint in checkpoint_path"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--results_path",
        type=str,
        default="./results",
        help="Directory to save output metrics and accuracy CSVs (default: ./results)"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./checkpoints",
        help="Directory to save model checkpoints (default: ./checkpoints)"
    )

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    # Validate stmsize
    if not (0 <= args.stmsize <= 10000):
        print(f"Error: --stmsize must be between 0 and 10000 (got {args.stmsize})")
        sys.exit(1)

    # Map modelsize threshold to vae_dim (for MLP-based models)
    size_mapping = {
        0: 100,
        1: 140,   # ~250k
        2: 250,   # ~500k
        3: 360,   # ~750k
        4: 450,   # ~1M
        5: 1450,  # ~5M
        6: 2250,  # ~10M
        7: 2500,  # ~11M
        8: 3000,
        9: 4000,
        10: 5000,
        11: 6000,
        12: 7000,
        13: 8000
    }

    # If modelsize is in the map, use it. If larger than max key, treat as raw vae_dim.
    if args.modelsize in size_mapping:
        vae_dim = size_mapping[args.modelsize]
    else:
        if args.modelsize > 20:
             vae_dim = args.modelsize
             print(ts(), f"Using custom vae_dim: {vae_dim}")
        else:
             print(f"Error: modelsize {args.modelsize} not defined in mapping (1-13).")
             sys.exit(1)
    
    # Load input data
    train_loaders, test_loaders = load_dataset(name=args.dataset, batch_size=args.batchsize, max_samples_per_class=args.maxsamplesperclass, data_path=args.data_path)
    
    # Run algorithm with CLI parameters
    in_two_minds(train_loaders, test_loaders, args.batchsize, args.dataset, vae_dim=vae_dim, stmsize=args.stmsize, latent_dim=args.latentsize, joint=args.joint, joint_tasks=args.joint_tasks, epochs=args.epochs, static_epochs=args.static_epochs, resume=args.resume, max_epochs=args.max_epochs, results_path=args.results_path, checkpoint_path=args.checkpoint_path, resnet_path=args.resnet_path, lr=args.lr, model_type=args.model_type, pretrained=args.pretrained, sleep_epochs=args.sleep_epochs, modelsize=args.modelsize, feature_layer=args.feature_layer, pretrain_tasks=args.pretrain_tasks, cfg_scale=args.cfg_scale, sample_steps=args.sample_steps, use_log_normal=not args.no_log_normal, over_sampling=args.over_sampling, mid_conf_centroid_right=args.mid_conf_centroid_right if args.mid_conf_centroid_right is not None else args.mid_conf_centroid, mid_conf_centroid_left=args.mid_conf_centroid_left if args.mid_conf_centroid_left is not None else args.mid_conf_centroid, freeze_classifier_sleep=args.freeze_classifier_sleep, feature_noise_std=args.feature_noise_std, bias_right=args.bias_right, bias_left=args.bias_left, new_old_weight_end=args.new_old_weight_end, no_checkpoints=args.no_checkpoints, classifier_hidden=args.classifier_hidden, classifier_blocks=args.classifier_blocks, classifier_hidden_left=args.classifier_hidden_left, classifier_hidden_right=args.classifier_hidden_right, classifier_blocks_left=args.classifier_blocks_left, classifier_blocks_right=args.classifier_blocks_right, epochs_left=args.epochs_left, epochs_right=args.epochs_right, max_epochs_left=args.max_epochs_left, max_epochs_right=args.max_epochs_right, pretrain_dataset=args.pretrain_dataset, decorrelation_lambda=args.decorrelation_lambda, free_bits=args.free_bits, max_beta=args.max_beta, beta_gamma=args.beta_gamma, lr_sleep=args.lr_sleep, gen_temp_left=args.gen_temp_left, gen_temp_right=args.gen_temp_right)


    
    #print("Input:", sample_input)
    #print("Output:", output)