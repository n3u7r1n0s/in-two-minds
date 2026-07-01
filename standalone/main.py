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

def in_two_minds(train_loaders, test_loaders, batch_size, dataset_name, vae_dim=2500, stmsize=50, latent_dim=16, joint=False, joint_tasks=False, epochs=10, static_epochs=False, resume=False, max_epochs=0, results_path="./results", checkpoint_path="./checkpoints", resnet_path=None, lr=2e-4, model_type="auto", pretrained=False, sleep_epochs=2, modelsize=1, feature_layer=2, pretrain_tasks=1, cfg_scale=1.5, sample_steps=1, use_log_normal=True, over_sampling=100, mid_conf_centroid_right=-1.0, mid_conf_centroid_left=-1.0, freeze_classifier_sleep=False, feature_noise_std=0.0, bias_right="none", bias_left="old", new_old_weight_end=10.0, no_checkpoints=False, si_c=0.0, si_xi=0.1, si_c_left=None, si_c_right=None):
    """
    Setup and run the two-hemispheres trial with specific parameters.

    Args:
        train_loaders: Dictionary of training DataLoaders
        test_loaders: Dictionary of test DataLoaders
        batch_size: Minibatch size
        dataset_name: Dataset label for logging
        vae_dim: Hidden dimension for VAE layers
        stmsize: Samples per class in STM buffer
        latent_dim: Latent space dimension
        joint: Train on all classes simultaneously
        joint_tasks: Cumulative joint training
        epochs: Number of epochs per task
        static_epochs: If True, epochs are not scaled by number of classes
        resume: Resume training from latest checkpoint
        max_epochs: Maximum number of epochs
        results_path: Path to results directory
        checkpoint_path: Path to checkpoints directory
        resnet_path: Path to custom pretrained ResNet weights
        lr: Learning rate for awake phase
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
    lr_sleep = lr / 10.0
    sw = [1, 0, 0, 0.156, 1]
    num_seeds = 1

    # Memory Protection: feature-generator models with high-dim features are very RAM intensive
    # during consolidation (find_weak_balanced). Reduce default epoch_length if needed.
    effective_epoch_length = args.epoch_length
    if model_type in ["class_informed_resnet", "resnet50_featuregen"] and effective_epoch_length == 10000:
        if feature_layer == 1:
            effective_epoch_length = 2000
        elif feature_layer == 2:
            effective_epoch_length = 4000
        elif feature_layer == 3:
            effective_epoch_length = 8000
        
        if effective_epoch_length < args.epoch_length:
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
                            over_sampling=over_sampling, class_prototype=stmsize, latent_dim=latent_dim, lr_sleep=lr_sleep, lr_awake=lr_awake, gen_temp_right=3, gen_temp_left=1, 
                            stop_if_below=0, dominant_hemi="right", sector_loss_lambda=args.sector_weight, conf_formula="ce", stm_sources_left=[1,0,1,0,0], 
                            stm_sources_right=[1,0,1,0,0], split_mode=split_mode, mask_left=mask[0], mask_right=mask[1], sws_epochs=sws_epochs, rem_epochs=rem_epochs, 
                            sleep_cycles=sleep_cycles, bias_r=bias_r, bias_l=bias_l, new_old_weight_start=0.1, new_old_weight_end=we, dataset_name=dataset_name, 
                            num_classes=num_classes, static_epochs=static_epochs, resume=resume, max_epochs=max_epochs, results_path=results_path, checkpoint_path=checkpoint_path, resnet_path=resnet_path, joint_training=joint_label, vae_struct=model_type, pretrained=pretrained, modelsize=modelsize, feature_layer=feature_layer, epoch_length=effective_epoch_length, pretrain_tasks=pretrain_tasks, cfg_scale=cfg_scale, sample_steps=sample_steps, use_log_normal=use_log_normal,
                            freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std, no_checkpoints=no_checkpoints, si_c=si_c, si_xi=si_xi, si_c_left=si_c_left, si_c_right=si_c_right,
                            classifier_hidden=args.classifier_hidden, classifier_blocks=args.classifier_blocks)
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
                    over_sampling=over_sampling, class_prototype=stmsize, latent_dim=latent_dim, lr_sleep=lr_sleep, lr_awake=lr_awake, gen_temp_right=3, gen_temp_left=1, 
                    stop_if_below=0, dominant_hemi="right", sector_loss_lambda=args.sector_weight, conf_formula="ce", stm_sources_left=[1,0,1,0,0], 
                    stm_sources_right=[1,0,1,0,0], split_mode=split_mode, mask_left=mask[0], mask_right=mask[1], sws_epochs=sws_epochs, rem_epochs=rem_epochs, 
                    sleep_cycles=sleep_cycles, bias_r=bias_r, bias_l=bias_l, new_old_weight_start=0.1, new_old_weight_end=we, dataset_name=dataset_name, 
                    num_classes=num_classes, static_epochs=static_epochs, resume=resume, max_epochs=max_epochs, results_path=results_path, checkpoint_path=checkpoint_path, resnet_path=resnet_path, joint_training=joint_label, vae_struct=model_type, pretrained=pretrained, modelsize=modelsize, feature_layer=feature_layer, epoch_length=effective_epoch_length, pretrain_tasks=pretrain_tasks, cfg_scale=cfg_scale, sample_steps=sample_steps, use_log_normal=use_log_normal,
                    freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std, no_checkpoints=no_checkpoints, si_c=si_c, si_xi=si_xi, si_c_left=si_c_left, si_c_right=si_c_right,
                    classifier_hidden=args.classifier_hidden, classifier_blocks=args.classifier_blocks)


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
        "--classifier_blocks",
        type=int,
        default=4,
        help="Number of residual classifier blocks (default: 4)"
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
    
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="./checkpoints",
        help="Path to checkpoints directory (default: ./checkpoints)"
    )

    parser.add_argument(
        "--resnet-path",
        type=str,
        default=None,
        help="Path to custom pretrained ResNet weights (default: None)"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate for awake phase (default: 2e-4)"
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="auto",
        help="VAE model type: 'auto', 'resnet18', 'resnet34', 'resnet50', 'mlp', 'custom_cnn', 'diffusion', 'latent_diffusion', 'integrated_diffusion', 'unified_diffusion', 'dinov2_featuregen', 'simclr_featuregen', 'resnet50_featuregen', 'class_informed_resnet' (default: auto). Pixel diffusion, DINOv2, and SimCLR types only supported for split_cifar100 and cifar100_raw."
    )

    parser.add_argument(
        "--feature_layer",
        type=int,
        default=2,
        help="Feature tap layer for resnet_featuregen and resnet50_featuregen (default: 2)"
    )

    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet pretrained weights for ResNet backbone"
    )
    
    parser.add_argument(
        "--pretrain_tasks",
        type=int,
        default=1,
        help="Number of tasks to pretrain on (default: 1)"
    )
    
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=1.5,
        help="Classifier-Free Guidance scale for consistency models (default: 1.5)"
    )
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=1,
        help="Number of iterative steps for consistency sampling (default: 1)"
    )
    parser.add_argument(
        "--no_log_normal",
        action="store_true",
        default=False,
        help="Disable log-normal noise schedule for consistency models"
    )
    parser.add_argument(
        "--over_sampling",
        type=int,
        default=100,
        help="VAE oversampling multiplier (default: 100)"
    )
    parser.add_argument(
        "--mid_conf_centroid",
        type=float,
        default=-1.0,
        help="Default centroid confidence select value (CCS >= 0, LSCC = -1; default: -1)"
    )
    parser.add_argument(
        "--mid_conf_centroid_right",
        type=float,
        default=None,
        help="Right hemisphere centroid confidence select value (defaults to --mid_conf_centroid)"
    )
    parser.add_argument(
        "--mid_conf_centroid_left",
        type=float,
        default=None,
        help="Left hemisphere centroid confidence select value (defaults to --mid_conf_centroid)"
    )
    parser.add_argument(
        "--freeze_classifier_sleep",
        action="store_true",
        default=False,
        help="Freeze classification weights during sleep phases"
    )
    parser.add_argument(
        "--feature_noise_std",
        type=float,
        default=0.0,
        help="Standard deviation of Gaussian noise injected into sleep training features"
    )
    parser.add_argument(
        "--bias_right",
        type=str,
        default="none",
        help="Bias for right hemisphere (default: none)"
    )
    parser.add_argument(
        "--bias_left",
        type=str,
        default="old",
        help="Bias for left hemisphere (default: old)"
    )
    parser.add_argument(
        "--new_old_weight_end",
        type=float,
        default=10.0,
        help="End weight for new/old classes (default: 10.0)"
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        default=False,
        help="Disable saving PyTorch checkpoints during training to save disk space"
    )
    parser.add_argument(
        "--si_c",
        type=float,
        default=0.0,
        help="Synaptic Intelligence (SI) surrogate loss weight c (default: 0.0, disabled)"
    )
    parser.add_argument(
        "--si_c_left",
        type=float,
        default=None,
        help="Synaptic Intelligence (SI) weight for the left hemisphere (defaults to --si_c)"
    )
    parser.add_argument(
        "--si_c_right",
        type=float,
        default=None,
        help="Synaptic Intelligence (SI) weight for the right hemisphere (defaults to --si_c)"
    )
    parser.add_argument(
        "--si_xi",
        type=float,
        default=0.1,
        help="Synaptic Intelligence (SI) xi parameter (default: 0.1)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    # Validate stmsize
    if not (0 <= args.stmsize <= 2000):
        print(f"Error: --stmsize must be between 0 and 2000 (got {args.stmsize})")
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
    in_two_minds(train_loaders, test_loaders, args.batchsize, args.dataset, vae_dim=vae_dim, stmsize=args.stmsize, latent_dim=args.latentsize, joint=args.joint, joint_tasks=args.joint_tasks, epochs=args.epochs, static_epochs=args.static_epochs, resume=args.resume, max_epochs=args.max_epochs, results_path=args.results_path, checkpoint_path=args.checkpoint_path, resnet_path=args.resnet_path, lr=args.lr, model_type=args.model_type, pretrained=args.pretrained, sleep_epochs=args.sleep_epochs, modelsize=args.modelsize, feature_layer=args.feature_layer, pretrain_tasks=args.pretrain_tasks, cfg_scale=args.cfg_scale, sample_steps=args.sample_steps, use_log_normal=not args.no_log_normal, over_sampling=args.over_sampling, mid_conf_centroid_right=args.mid_conf_centroid_right if args.mid_conf_centroid_right is not None else args.mid_conf_centroid, mid_conf_centroid_left=args.mid_conf_centroid_left if args.mid_conf_centroid_left is not None else args.mid_conf_centroid, freeze_classifier_sleep=args.freeze_classifier_sleep, feature_noise_std=args.feature_noise_std, bias_right=args.bias_right, bias_left=args.bias_left, new_old_weight_end=args.new_old_weight_end, no_checkpoints=args.no_checkpoints, si_c=args.si_c, si_xi=args.si_xi, si_c_left=args.si_c_left, si_c_right=args.si_c_right)


    
    #print("Input:", sample_input)
    #print("Output:", output)