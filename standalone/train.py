"""
Train Module

Continual learning ML model training using two 'hemispheres' and both short (buffer) and long (generative) term memories.
"""

from helper import ts
from model import UnifiedDiffusionAEC, HyperParams, AEC, DiffusionAEC, IntegratedDiffusionAEC, LatentDiffusionAEC, ClassInformedResNet
import torch
import torch.optim as optim
import gc
import numpy as np
from torch.utils.data import DataLoader, Subset, Dataset, TensorDataset, ConcatDataset
from sklearn.cluster import KMeans
import torch.nn as nn
import torchvision.transforms.v2 as transforms_v2
import torch.nn.functional as F
import torchvision.models as models
import os
import math
import copy
import random


def select_diverse_samples(self, dataloaders, n_samples_per_class, max_gen_rounds=20):
    """
    Select diverse samples from multiple dataloaders, balanced across all trained classes.

    For any class that has fewer real samples than n_samples_per_class, the function
    generates synthetic samples via the model's generative replay path (next(iter(self)))
    until the shortfall is filled or max_gen_rounds is exhausted.

    Args:
        dataloaders: List of DataLoader objects
        n_samples_per_class: Target samples per class (total STM ≈ n_samples_per_class * n_classes)
        max_gen_rounds: Maximum generative-replay rounds to fill shortfalls (default 20)

    Returns:
        DataLoader containing the selected diverse samples, class-balanced
    """
    # 1. Collect all real data and compute latents, organised by class
    class_data = {}  # {class_id: {'latents': [], 'samples': [], 'labels': []}}

    samples_ingested_total = 0
    for dataloader in dataloaders:
        for batch in dataloader:
            data, labels = batch
            if len(labels.shape) > 1: labels = labels.argmax(dim=1)

            with torch.no_grad():
                data = data.to(self.device)

                # Feature extraction
                if self.hp.vae_struct == "dinov2_featuregen" and data[0].numel() == 3072:
                    if len(data.shape) == 2: data = data.view(-1, 3, 32, 32)
                    data = get_dinov2_features(data, self.device)
                elif self.hp.vae_struct == "simclr_featuregen" and data[0].numel() == 3072:
                    if len(data.shape) == 2: data = data.view(-1, 3, 32, 32)
                    data = get_simclr_features(data, self.device)
                elif self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and data[0].numel() == 3072:
                    if len(data.shape) == 2: data = data.view(-1, 3, 32, 32)
                    data = self.v.get_features(data.to(self.device))
                elif self.hp.input_size == 512 and data[0].numel() == 3072:
                    if len(data.shape) == 2: data = data.view(-1, 3, 32, 32)
                    data = get_resnet_features(data, self.device)

                if hasattr(self, 'reparameterize'):
                    mu, logvar = self.encode(data)
                    latents = self.reparameterize(mu, logvar)
                else:
                    mu, logvar = self.v.encode(data)
                    latents = self.v.reparameterize(mu, logvar)

            for i, label in enumerate(labels):
                label_item = label.item()
                if label_item not in class_data:
                    class_data[label_item] = {'latents': [], 'samples': [], 'labels': []}
                class_data[label_item]['latents'].append(latents[i].cpu())
                # Ensure all samples are flattened for consistency in the STM buffer
                sample_flat = data[i].cpu().flatten()
                class_data[label_item]['samples'].append(sample_flat)
                class_data[label_item]['labels'].append(label.cpu())

            samples_ingested_total += len(data)
            if samples_ingested_total >= self.hp.faux_size:
                break
        if samples_ingested_total >= self.hp.faux_size:
            break

    # 2. Top up under-represented classes with synthetic replay samples
    trained = set(self.trained_classes) if hasattr(self, 'trained_classes') else set(class_data.keys())
    shortfall_classes = [
        c for c in trained
        if len(class_data.get(c, {}).get('samples', [])) < n_samples_per_class
    ]

    if shortfall_classes:
        gen_round = 0
        while gen_round < max_gen_rounds:
            # Check remaining shortfall
            shortfall_classes = [
                c for c in trained
                if len(class_data.get(c, {}).get('samples', [])) < n_samples_per_class
            ]
            if not shortfall_classes:
                break
            gen_round += 1

            try:
                gen_imgs, gen_labels = next(iter(self))
            except Exception:
                break

            # gen_labels may be one-hot or class-index
            if len(gen_labels.shape) > 1:
                gen_class_ids = gen_labels.argmax(dim=1).cpu()
                gen_labels_idx = gen_class_ids
            else:
                gen_class_ids = gen_labels.cpu()
                gen_labels_idx = gen_class_ids

            gen_imgs = gen_imgs.cpu()

            with torch.no_grad():
                gen_imgs_dev = gen_imgs.to(self.device)
                if hasattr(self, 'reparameterize'):
                    mu, logvar = self.encode(gen_imgs_dev)
                    latents = self.reparameterize(mu, logvar)
                else:
                    mu, logvar = self.v.encode(gen_imgs_dev)
                    latents = self.v.reparameterize(mu, logvar)

            for i, cls_id in enumerate(gen_class_ids.tolist()):
                if cls_id not in trained:
                    continue
                if len(class_data.get(cls_id, {}).get('samples', [])) >= n_samples_per_class:
                    continue  # already full for this class
                if cls_id not in class_data:
                    class_data[cls_id] = {'latents': [], 'samples': [], 'labels': []}
                class_data[cls_id]['latents'].append(latents[i].cpu())
                # Ensure all samples are flattened for consistency
                sample_flat = gen_imgs[i].cpu().flatten()
                class_data[cls_id]['samples'].append(sample_flat)
                class_data[cls_id]['labels'].append(gen_labels_idx[i].cpu())

        filled = sum(1 for c in trained if len(class_data.get(c, {}).get('samples', [])) >= n_samples_per_class)
        print(ts(), f"[STM] Generative top-up complete after {gen_round} rounds. "
              f"{filled}/{len(trained)} classes at target ({n_samples_per_class} samples/class).")

    # 3. Run K-means on each class and select diverse samples
    all_selected_samples = []
    all_selected_labels = []

    for class_id, class_info in sorted(class_data.items()):
        if class_id not in trained:
            continue
        class_latents = np.array(
            [v.numpy() if isinstance(v, torch.Tensor) else v for v in class_info['latents']]
        )
        if class_latents.ndim > 2:
            class_latents = class_latents.reshape(len(class_latents), -1)
        class_samples = torch.stack(class_info['samples'])
        class_labels  = torch.stack(class_info['labels']) if isinstance(class_info['labels'][0], torch.Tensor) \
                        else torch.tensor(class_info['labels'])

        n_select = min(n_samples_per_class, len(class_latents))

        if n_select <= 0:
            continue
        elif n_select >= len(class_latents):
            selected_samples = class_samples
            selected_labels  = class_labels
        else:
            if np.isnan(class_latents).any():
                print(ts(), f"WARNING: NaNs in latents for class {class_id}. Random fallback.")
                selected_indices = list(range(n_select))
            else:
                kmeans = KMeans(n_clusters=n_select, random_state=42, n_init=10)
                kmeans.fit(class_latents)
                selected_indices = []
                for center in kmeans.cluster_centers_:
                    distances = np.linalg.norm(class_latents - center, axis=1)
                    selected_indices.append(int(np.argmin(distances)))
            selected_samples = class_samples[selected_indices]
            selected_labels  = class_labels[selected_indices]

        all_selected_samples.append(selected_samples)
        all_selected_labels.append(selected_labels)

    if not all_selected_samples:
        # Fallback: empty STM
        empty_ds = TensorDataset(torch.zeros(0, self.hp.input_size), torch.zeros(0, dtype=torch.long))
        return {"mid_conf_correct": DataLoader(empty_ds, batch_size=dataloaders[0].batch_size)}

    # 4. Combine and report
    final_samples = torch.cat(all_selected_samples, dim=0).to(self.device)
    final_labels  = torch.cat(all_selected_labels,  dim=0).to(self.device)

    counts_by_class = {}
    label_vals = final_labels.cpu().tolist() if final_labels.dim() == 1 else final_labels.cpu().argmax(dim=1).tolist()
    for lv in label_vals:
        counts_by_class[int(lv)] = counts_by_class.get(int(lv), 0) + 1
    counts_str = "  ".join(f"cls{c}:{counts_by_class.get(c,0)}" for c in sorted(trained))
    print(ts(), f"[STM] Final buffer: {len(final_samples)} samples across {len(counts_by_class)} classes | {counts_str}")

    selected_dataset   = TensorDataset(final_samples, final_labels)
    selected_dataloader = DataLoader(
        selected_dataset,
        batch_size=dataloaders[0].batch_size,
        shuffle=(len(selected_dataset) > 0)
    )
    return {"mid_conf_correct": selected_dataloader}


def remove_2_classes(samples, labels, class_labels, classes_to_remove):
    """
    Remove specified classes from a batch of samples.

    Args:
        samples: Data samples tensor
        labels: One-hot labels tensor
        class_labels: Class indices tensor
        classes_to_remove: List or tuple of class indices to exclude

    Returns:
        Filtered samples and labels.
    """
    device = samples.device
    class_labels = class_labels.to(device)
    labels = labels.to(device)
    if len(classes_to_remove) == 2:
        mask = (class_labels != classes_to_remove[0]) & (class_labels != classes_to_remove[1])
    else:
        mask = (class_labels != classes_to_remove[0])
    filtered_samples, filtered_labels = samples[mask], labels[mask]
    return filtered_samples, filtered_labels


_resnet18_model = None
_dinov2_model = None
_simclr_model = None

def load_simclr_model(device):
    global _simclr_model
    if _simclr_model is not None:
        return
    print(ts(), "Loading ResNet50-SimCLR-CIFAR100 weights from Hugging Face")
    import timm
    from huggingface_hub import hf_hub_download
    
    # SimCLR ResNet-50 for CIFAR usually has a modified conv1 and no maxpool
    # to maintain spatial resolution for 32x32 images.
    model = timm.create_model("resnet50", pretrained=False, num_classes=0)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    
    # Download weights manually as the automated timm hf_hub load might fail on architecture mismatch
    checkpoint_path = hf_hub_download(repo_id="edadaltocg/resnet50_simclr_cifar100", filename="pytorch_model.bin")
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    # Clean up state dict if it has prefixes
    if any(k.startswith('model.') for k in state_dict.keys()):
        state_dict = {k[6:]: v for k, v in state_dict.items() if k.startswith('model.')}
    elif any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k[7:]: v for k, v in state_dict.items() if k.startswith('module.')}
        
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    for param in model.parameters():
        param.requires_grad = False
    
    # Standard CIFAR-100 normalization
    model.normalization_mean = [0.5071, 0.4867, 0.4408]
    model.normalization_std = [0.2675, 0.2565, 0.2761]
    _simclr_model = model
    print(ts(), "SimCLR model loaded and initialized.")

def get_simclr_features(imgs, device):
    """
    Extract features from a batch of images using a frozen ResNet50-SimCLR.
    
    Args:
        imgs: Image tensor of shape (B, 3, 32, 32)
        device: Torch device
        
    Returns:
        Feature tensor of shape (B, 2048)
    """
    global _simclr_model
    if _simclr_model is None:
        load_simclr_model(device)
    
    norm = transforms_v2.Normalize(mean=_simclr_model.normalization_mean, std=_simclr_model.normalization_std)
    
    imgs = imgs.to(device)
    with torch.no_grad():
        x = norm(imgs)
        # timm model with num_classes=0 returns the pooled features.
        features = _simclr_model(x)
    return features.view(features.size(0), -1)

def load_dinov2_model(device):
    global _dinov2_model
    if _dinov2_model is not None:
        return
    print(ts(), "Loading DINOv2 (ViT-S/14) weights from torch.hub")
    # dinov2_vits14 has 384-dimensional features
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    model.eval()
    model.to(device)
    for param in model.parameters():
        param.requires_grad = False
    
    model.normalization_mean = [0.485, 0.456, 0.406]
    model.normalization_std = [0.229, 0.224, 0.225]
    _dinov2_model = model
    print(ts(), "DINOv2 model loaded and initialized.")

def get_dinov2_features(imgs, device):
    """
    Extract features from a batch of images using a frozen DINOv2 ViT-S/14.
    
    Args:
        imgs: Image tensor of shape (B, 3, 32, 32)
        device: Torch device
        
    Returns:
        Feature tensor of shape (B, 384)
    """
    global _dinov2_model
    if _dinov2_model is None:
        load_dinov2_model(device)
    
    # Apply appropriate normalization
    norm = transforms_v2.Normalize(mean=_dinov2_model.normalization_mean, std=_dinov2_model.normalization_std)
    
    imgs = imgs.to(device)
    with torch.no_grad():
        x = norm(imgs)
        # DINOv2 ViT models often perform better when resized to 224x224
        # if the input is very small like CIFAR (32x32).
        if x.shape[-1] < 224:
            x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        features = _dinov2_model(x)
    return features


def load_resnet_model(device, checkpoint_dir=None, resnet_path=None):
    global _resnet18_model
    if _resnet18_model is not None:
        return

    import os
    
    # Determine path to weights
    if resnet_path:
        checkpoint_path = resnet_path
        if not os.path.exists(checkpoint_path):
             print(ts(), f"Warning: Custom ResNet path {checkpoint_path} not found. Falling back to default search.")
             checkpoint_path = None
    else:
        checkpoint_path = None

    if not checkpoint_path:
        filename = 'resnet18_cifar100.pth'
        if checkpoint_dir and os.path.exists(os.path.join(checkpoint_dir, filename)):
            checkpoint_path = os.path.join(checkpoint_dir, filename)
        elif os.path.exists(filename):
            checkpoint_path = filename
        else:
            checkpoint_path = None

    if checkpoint_path:
        print(ts(), f"Loading custom ResNet-18 weights from {checkpoint_path}")
        # Recreate the architecture used in pre-training
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(512, 100)
        
        # Load weights
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Check for num_classes in checkpoint
            num_classes = 100
            if isinstance(checkpoint, dict):
                if 'num_classes' in checkpoint:
                     num_classes = checkpoint['num_classes']
                
                if 'net' in checkpoint:
                     state_dict = checkpoint['net']
                else:
                     state_dict = checkpoint
            else:
                 state_dict = checkpoint
            
            # Re-initialize FC if needed
            if num_classes != 100:
                 model.fc = nn.Linear(512, num_classes)
            
            model.load_state_dict(state_dict)
        except Exception as e:
            print(ts(), f"Error loading ResNet weights: {e}")
            raise e
        
        # Remove FC for feature extraction
        model.fc = nn.Identity()
        
        # Read normalization stats from checkpoint if available, else use CIFAR-100 defaults
        if isinstance(checkpoint, dict) and 'normalization_mean' in checkpoint:
            model.normalization_mean = checkpoint['normalization_mean']
            model.normalization_std = checkpoint['normalization_std']
            print(ts(), f"Using normalization from checkpoint: mean={model.normalization_mean}, std={model.normalization_std}")
        else:
            model.normalization_mean = [0.5071, 0.4867, 0.4408]
            model.normalization_std = [0.2675, 0.2565, 0.2761]
        
        _resnet18_model = model
    else:
        print(ts(), "Loading standard ImageNet ResNet-18 weights")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Identity()
        # ImageNet normalization
        model.normalization_mean = [0.485, 0.456, 0.406]
        model.normalization_std = [0.229, 0.224, 0.225]
        _resnet18_model = model

    _resnet18_model.eval()
    _resnet18_model.to(device)
    for param in _resnet18_model.parameters():
        param.requires_grad = False
    print(ts(), "ResNet model loaded and initialized.")




def get_resnet_features(imgs, device):
    """
    Extract features from a batch of images using a frozen ResNet-18.
    
    Args:
        imgs: Image tensor of shape (B, 3, 32, 32)
        device: Torch device
        
    Returns:
        Feature tensor of shape (B, 512)
    """
    global _resnet18_model
    if _resnet18_model is None:
        load_resnet_model(device)
    
    # Apply appropriate normalization
    norm = transforms_v2.Normalize(mean=_resnet18_model.normalization_mean, std=_resnet18_model.normalization_std)

    
    imgs = imgs.to(device)
    with torch.no_grad():
        x = norm(imgs)
        features = _resnet18_model(x)
    return features


def classify(self, imgs, detach=True):
    """
    Classify images using the AEC model.

    Args:
        imgs: Input image tensor
        detach: Whether to detach results from the computation graph

    Returns:
        Classification logits/probabilities.
    """
    # UnifiedDiffusionAEC: classify with UNet bottleneck on clean images
    if isinstance(self, UnifiedDiffusionAEC):
        self.eval_mode()
        with torch.no_grad():
            B = imgs.shape[0]
            imgs_2d = imgs.view(B, 3, 32, 32).to(self.device)
            imgs_d = self._to_diffusion_space(imgs_2d)
            t_zeros = torch.zeros((B,), device=self.device, dtype=torch.long)
            dummy_class = torch.zeros((B,), device=self.device, dtype=torch.long)
            _, logits = self.v.unet(imgs_d, t_zeros, dummy_class)
        return logits.detach() if detach else logits

    # DiffusionAEC/IntegratedDiffusionAEC: classify with the separate ClassifierHead on clean images
    if isinstance(self, DiffusionAEC):
        self.eval_mode()
        with torch.no_grad():
            imgs_2d = imgs.view(-1, 3, 32, 32).to(self.device)
            imgs_d = DiffusionAEC._to_diffusion_space(imgs_2d)
            logits = self.classifier(imgs_d)
        return logits.detach() if detach else logits

    if self.hp.vae_struct in ["dinov2_featuregen", "simclr_featuregen"]:
        if imgs[0].numel() == 3072: # Raw images
            if len(imgs.shape) == 2: imgs = imgs.view(-1, 3, 32, 32)
            if self.hp.vae_struct == "dinov2_featuregen":
                feats = get_dinov2_features(imgs, self.device)
            else:
                feats = get_simclr_features(imgs, self.device)
        else: # Already features
            feats = imgs.view(imgs.size(0), -1).to(self.device)
        
        self.eval_mode()
        if detach:
            with torch.no_grad():
                return self.v.classify_features(feats).detach()
        else:
            return self.v.classify_features(feats)

    if self.hp.input_size == 512 and imgs[0].numel() == 3072:
        if len(imgs.shape) == 2:
            imgs = imgs.view(-1, 3, 32, 32)
        imgs = get_resnet_features(imgs, self.device)
    
    self.eval_mode()
    if detach:
        with torch.no_grad():
            if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
                # Bypass VAE bottleneck: use the direct stem -> GAP classifier route.
                if imgs[0].numel() == 3072: # Raw images
                    if len(imgs.shape) == 2: imgs = imgs.view(-1, 3, 32, 32)
                    feats = self.v.get_features(imgs.to(self.device))
                else: # Already features
                    feats = imgs.view(imgs.size(0), -1).to(self.device)
                return self.v.classify_features(feats).detach()

            elif self.hp.vae_struct == "consistency":
                # For classification, we pass the image with neutral labels and sigma_min
                # to get the model's manifold-projected logits
                img_flat = imgs.view(imgs.size(0), -1).to(self.device)
                padding = torch.zeros(img_flat.size(0), self.hp.num_classes, device=self.device)
                sigma = torch.full((img_flat.size(0),), self.v.sigma_min, device=self.device)
                
                # Build the unified vector manually for the forward pass
                x = self.v._get_unified_vector(img_flat, padding)
                v = self.v(x, sigma)
                return self.v.classify_features(v).detach()

            v, _, _ = self.v(imgs.to(self.device))
            return v[:, self.hp.input_size:].detach()
    else:
        if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
            if imgs[0].numel() == 3072:
                if len(imgs.shape) == 2: imgs = imgs.view(-1, 3, 32, 32)
                feats = self.v.get_features(imgs.to(self.device))
            else:
                feats = imgs.view(imgs.size(0), -1).to(self.device)
            return self.v.classify_features(feats)
        elif self.hp.vae_struct == "consistency":
            img_flat = imgs.view(imgs.size(0), -1).to(self.device)
            padding = torch.zeros(img_flat.size(0), self.hp.num_classes, device=self.device)
            sigma = torch.full((img_flat.size(0),), self.v.sigma_min, device=self.device)
            x = self.v._get_unified_vector(img_flat, padding)
            return self.v.classify_features(self.v(x, sigma))
        
        return self.v(imgs.to(self.device))[:, self.hp.input_size:]


def batch_kurtosis(predictions, dim=-1):
    """
    Calculate kurtosis along specified dimension for batched data.

    Args:
        predictions: Batch of prediction vectors
        dim: Dimension to calculate kurtosis over

    Returns:
        Kurtosis values for each sample in the batch.
    """
    mean = torch.mean(predictions, dim=dim, keepdim=True)
    var = torch.var(predictions, dim=dim, keepdim=True, unbiased=False)
    std = torch.sqrt(var + 1e-8)  # Add small epsilon for numerical stability
    
    standardized = (predictions - mean) / std
    fourth_moment = torch.mean(standardized**4, dim=dim)
    
    return fourth_moment - 3


def get_confidence(self, prediction_vector, dim=1):
    """
    Calculate prediction confidence.

    Args:
        prediction_vector: Model prediction logits
        dim: Dimension representing classes

    Returns:
        Confidence score (lower cross-entropy implies higher confidence).
    """
    if self.hp.conf_formula == "ce":
        predictions = torch.argmax(prediction_vector, dim=dim)
        confidence = -1 * nn.CrossEntropyLoss(reduction="none")(prediction_vector, predictions)
    elif self.hp.conf_formula == "kurtosis":
        confidence = -1 * batch_kurtosis(prediction_vector, dim=dim)
    else: # self.hp.conf_formula == "linear":
        confidence = torch.max(prediction_vector, dim=dim)[0]**2 / torch.sum(prediction_vector, dim=dim)
    return confidence


def get_predictions(src, dataset, return_accuracy_only, labelset, return_individual_accuracy=False, mode=""):
    """
    Get predictions and accuracy for a dataset using one or more AEC models.

    Args:
        src: Single AEC model or list of AEC models
        dataset: PyTorch dataset or dataloader
        return_accuracy_only: If True, only returns accuracy float
        labelset: Optional explicit labels if not in dataset
        return_individual_accuracy: If True, returns a list of booleans (one per sample)
        mode: Combination mode for multiple models ('conf', 'sum', 'mul')

    Returns:
        accuracy or (predictions, accuracy) or (accuracy, usage_distribution)
    """

    if isinstance(src, list):
        for s in src: s.eval_mode()
    else:
        src.eval_mode()

    if not return_accuracy_only: predictions = []
    if return_individual_accuracy: indiv = []
    accuracy, num_samples = 0, 0
    model_percentages, model_percentage_idx = None, 0

    if isinstance(dataset, torch.Tensor):
        predicted = classify(src, dataset).squeeze()
        p = predicted.argmax(dim=1)
        lab = labelset.argmax(dim=1)
                
        if return_individual_accuracy: 
            accuracy = (predicted == lab)
        else:
            accuracy = (p == lab).sum().item() / len(dataset)

        if return_accuracy_only:
            return accuracy
        else:
            return predicted, accuracy

    for i, data_sample in enumerate(dataset):

        if len(data_sample) == 2:
            imgs, labels = data_sample
            if len(labels.shape) != 1: labels = labels.argmax(dim=1)
        else:
            imgs = data_sample.view(1, src.hp.input_size) # type: ignore
            labels = labelset[i].argmax(dim=0)

        if len(data_sample) == 2:
            
            if isinstance(src, list):
                if mode == "conf":
                    all_preds = []
                    confidences = []
                    for s in src:
                        pred = classify(s, imgs).cpu()
                        all_preds.append(pred)
                        confidences.append(get_confidence(s, pred, dim=1))

                    stacked_confidences = torch.stack(confidences, dim=1)
                    best_model_indices = torch.argmax(stacked_confidences, dim=1)
                    stacked_predictions = torch.stack(all_preds, dim=1)
                    batch_indices = torch.arange(len(best_model_indices))
                    pred_vector = stacked_predictions[batch_indices, best_model_indices]
                    model_counts = torch.bincount(best_model_indices, minlength=len(src))
                    batch_size = len(best_model_indices)
                    if model_percentages is None:
                        model_percentages = (model_counts.float() / batch_size) * 100    
                    else:
                        model_percentages += (model_counts.float() / batch_size) * 100
                    model_percentage_idx += 1
                elif mode == "sum":
                    pred_vector = None
                    for s in src:
                        pred = classify(s, imgs).cpu()
                        if pred_vector is None:
                            pred_vector = pred ** 2
                        else:
                            pred_vector += pred ** 2
                elif mode == "mul":
                    pred_vector = None
                    for s in src:
                        pred = classify(s, imgs).cpu()
                        if pred_vector is None:
                            pred_vector = pred
                        else:
                            pred_vector *= pred

            else:
                pred_vector = classify(src, imgs).cpu()
                # Ensure we only have the logit portion if the model returns [img | logits]
                if pred_vector.shape[1] > src.hp.num_classes:
                    pred_vector = pred_vector[:, -src.hp.num_classes:]
            
            preds = pred_vector.argmax(dim=1) # type: ignore
            accuracy += (preds == labels).sum().item()
            num_samples += len(imgs)
            
        else:
            predicted = classify(src, imgs).cpu().squeeze()
            
            p = predicted.argmax(dim=0)
            pred = predicted
            lab = labels
                    
            if not return_accuracy_only: predictions.append(pred) # type: ignore
            if return_individual_accuracy: indiv.append(p.item() == lab.item()) # type: ignore
            if p.item() == lab.item(): accuracy += 1
            num_samples += 1

    accuracy = accuracy / num_samples
    if return_individual_accuracy: 
        accuracy = indiv # type: ignore

    if isinstance(src, list) and mode=="conf":
        return accuracy, (model_percentages/model_percentage_idx).tolist() # type: ignore
    if return_accuracy_only:
        return accuracy
    else:
        return torch.stack(predictions), accuracy # type: ignore


def diverse_sampling(embeddings, num_samples):
    """
    Simple diverse sampling that returns only indices
    
    Args:
        embeddings: torch.Tensor of shape (N, D)
        num_samples: int, number of samples to select
    
    Returns:
        selected_indices: torch.Tensor of shape (num_samples,)
    """
    from sklearn.cluster import MiniBatchKMeans
    import numpy as np
    
    # Convert to numpy for sklearn
    embeddings_np = embeddings.cpu().numpy()
    
    # Cluster using all dimensions
    kmeans = MiniBatchKMeans(
        n_clusters=num_samples,
        random_state=42,
        batch_size=min(1000, (len(embeddings_np) // 10)+1)
    )
    cluster_labels = kmeans.fit_predict(embeddings_np)
    
    # Select closest point to each centroid
    selected_indices = []
    for i in range(num_samples):
        mask = cluster_labels == i
        if not mask.any():
            continue
            
        cluster_points = embeddings_np[mask]
        centroid = kmeans.cluster_centers_[i]
        
        # Find closest point to centroid
        distances = np.sum((cluster_points - centroid) ** 2, axis=1)
        closest_idx = distances.argmin()
        original_idx = np.where(mask)[0][closest_idx]
        selected_indices.append(original_idx)
    
    return torch.tensor(selected_indices, device=embeddings.device)


def find_weak_balanced(self, sources, num_results=6000, quiet=False, mid_conf_centroid=0.5, diversity_oversampling=5):
    """
    Search for samples where the model has weak or intermediate confidence.
    
    This function evaluates a large pool of generated/stored samples and identifies
    subsets with specific confidence profiles (high/mid/low correct/incorrect).
    It uses diverse sampling to ensure these sets are representative.

    Args:
        sources: List of data iterables/loaders to search through
        num_results: Total number of samples to return across categories
        quiet: Disable progress printouts
        mid_conf_centroid: Relative position in the sorted confidence list for 'mid' confidence
        diversity_oversampling: Internal multiplier for initial selection before diverse sampling

    Returns:
        A dictionary of DataLoaders for different confidence/correctness profiles.
    """
    
    if mid_conf_centroid<0:
        n_per_class = max(1, num_results // len(self.trained_classes))
        return select_diverse_samples(self, sources, n_per_class)
    
    self.eval_mode()
    num_class = self.hp.num_classes
    c_correct, c_incorrect, c_all = [[] for _ in range(num_class)], [[] for _ in range(num_class)], [[] for _ in range(num_class)]
    max_ce, min_ce, max_conf, min_conf = 0, 99999, 0, 99999
    for epoch in range(1):
        samples_ingested, train_lossC, train_loss = 0, 0, 0
        iters, label_counts = {}, None
        for j, source in enumerate(sources[1:]): iters[j] = iter(source)
        for i, (imgs, labels) in enumerate(sources[0]):
            # convert raw input classes into 1hot
            if len(labels.shape) == 1: labels = F.one_hot(labels, num_classes=self.hp.num_classes)

            imgs = imgs.to(self.device)
            labels = labels.to(self.device)

            # Feature extraction for CIFAR-100 if model expects features
            if self.hp.vae_struct == "dinov2_featuregen" and imgs[0].numel() == 3072:
                if len(imgs.shape) == 2:
                    imgs = imgs.view(-1, 3, 32, 32)
                imgs = get_dinov2_features(imgs, self.device)
            elif self.hp.vae_struct == "simclr_featuregen" and imgs[0].numel() == 3072:
                if len(imgs.shape) == 2:
                    imgs = imgs.view(-1, 3, 32, 32)
                imgs = get_simclr_features(imgs, self.device)
            elif self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and imgs[0].numel() == 3072:
                if len(imgs.shape) == 2:
                    imgs = imgs.view(-1, 3, 32, 32)
                # Ensure we have a valid model reference
                if hasattr(self, 'v') and hasattr(self.v, 'get_features'):
                     imgs = self.v.get_features(imgs.to(self.device))
            elif self.hp.input_size == 512 and imgs[0].numel() == 3072:
                if len(imgs.shape) == 2:
                    imgs = imgs.view(-1, 3, 32, 32)
                imgs = get_resnet_features(imgs, self.device)

            # get results from all sources and concat
            for j, _ in enumerate(sources[1:]):
                try:
                    src_imgs, src_labels = next(iters[j])
                    src_imgs = src_imgs.to(self.device)
                    src_labels = src_labels.to(self.device)

                    if len(src_labels.shape) == 1: src_labels = F.one_hot(src_labels, num_classes=self.hp.num_classes)

                    # Feature extraction for source images
                    if self.hp.vae_struct == "dinov2_featuregen" and src_imgs[0].numel() == 3072:
                        if len(src_imgs.shape) == 2:
                            src_imgs = src_imgs.view(-1, 3, 32, 32)
                        src_imgs = get_dinov2_features(src_imgs, self.device)
                    elif self.hp.vae_struct == "simclr_featuregen" and src_imgs[0].numel() == 3072:
                        if len(src_imgs.shape) == 2:
                            src_imgs = src_imgs.view(-1, 3, 32, 32)
                        src_imgs = get_simclr_features(src_imgs, self.device)
                    elif self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and src_imgs[0].numel() == 3072:
                        if len(src_imgs.shape) == 2:
                            src_imgs = src_imgs.view(-1, 3, 32, 32)
                        if hasattr(self, 'v') and hasattr(self.v, 'get_features'):
                            src_imgs = self.v.get_features(src_imgs.to(self.device))
                    elif self.hp.input_size == 512 and src_imgs[0].numel() == 3072:
                        if len(src_imgs.shape) == 2:
                            src_imgs = src_imgs.view(-1, 3, 32, 32)
                        src_imgs = get_resnet_features(src_imgs, self.device)

                    imgs, labels = torch.cat([imgs.view(-1, self.hp.input_size), src_imgs.view(-1, self.hp.input_size)], dim=0), torch.cat([labels, src_labels], dim=0)
                    
                except StopIteration:
                    pass

            # flatten, concaten, and move data to GPU
            labels = labels.to(self.device)
            imgs = imgs.view(imgs.size(0), -1).to(self.device)
            
            pred, acc = get_predictions(self, imgs, return_accuracy_only=False, labelset=labels)
            pred = pred.cpu()
            
            c_pred, c_true = pred.argmax(dim=1), labels.argmax(dim=1)
            c_actual = c_pred
            if pred.min() < 0 or pred.max() > 1:
                vae_ce = F.binary_cross_entropy_with_logits(pred.cpu(), labels.float().cpu(), reduction="none").mean(dim=1)
            else:
                vae_ce = F.binary_cross_entropy(pred.cpu(), labels.float().cpu(), reduction="none").mean(dim=1)
            vae_conf = get_confidence(self, pred, dim=1)

            for sample_i in range(len(pred)):

                if vae_ce[sample_i].item()>max_ce: max_ce = vae_ce[sample_i].item()
                if vae_ce[sample_i].item()<min_ce: min_ce = vae_ce[sample_i].item()
                if vae_conf[sample_i].item()>max_conf: max_conf = vae_conf[sample_i].item()
                if vae_conf[sample_i].item()<min_conf: min_conf = vae_conf[sample_i].item()

                # Move to CPU immediately to save GPU memory
                sample_cpu = imgs[sample_i].cpu().clone()

                if c_actual[sample_i].item() == c_true[sample_i].item():
                    c_correct[c_pred[sample_i].item()].append({"confidence": vae_conf[sample_i].item(), "loss": vae_ce[sample_i].item(), "sample": sample_cpu, "predicted": c_actual[sample_i].item(), "class": c_true[sample_i].item()})
                else:
                    c_incorrect[c_pred[sample_i].item()].append({"confidence": vae_conf[sample_i].item(), "loss": vae_ce[sample_i].item(), "predicted": c_actual[sample_i].item(), "sample": sample_cpu, "class": c_true[sample_i].item()})
                c_all[c_pred[sample_i].item()].append({"confidence": vae_conf[sample_i].item(), "loss": vae_ce[sample_i].item(), "predicted": c_actual[sample_i].item(), "sample": sample_cpu, "class": c_true[sample_i].item()})

            samples_ingested += imgs.size(0)
            if samples_ingested>=self.hp.faux_size: break

    # ── ENFORCE STRICT CLASS BALANCE ──
    trained_classes = self.trained_classes if (hasattr(self, 'trained_classes') and self.trained_classes) else list(range(num_class))
    num_class_reps = len(trained_classes)
    results_per_class = (num_results // num_class_reps) * diversity_oversampling
    target_quota = results_per_class
    
    # Establish a threshold dynamically for "high confidence"
    # Negative cross entropy values closer to 0 are higher confidence.
    min_conf_threshold = -0.7
    
    # ── GLOBAL GENERATIVE REPLAY HARVESTING ──
    # Generate globally until all classes have enough samples or we hit max global rounds.
    # This is much faster than class-by-class sequential generation.
    gen_round = 0
    max_global_rounds = 1500
    while any(len(c_correct[c]) < target_quota for c in trained_classes) and gen_round < max_global_rounds:
        gen_round += 1
        current_threshold = min_conf_threshold - (gen_round / max_global_rounds) * 2.0
        
        try:
            gen_imgs, gen_labels = next(iter(self))
        except Exception:
            break
        
        with torch.no_grad():
            gen_imgs = gen_imgs.to(self.device)
            pred = classify(self, gen_imgs).cpu()
            c_pred = pred.argmax(dim=1)
            vae_conf = get_confidence(self, pred, dim=1)
            
            labels_one_hot = F.one_hot(c_pred, num_classes=self.hp.num_classes).float()
            if pred.min() < 0 or pred.max() > 1:
                vae_ce = F.binary_cross_entropy_with_logits(pred, labels_one_hot, reduction="none").mean(dim=1)
            else:
                vae_ce = F.binary_cross_entropy(pred, labels_one_hot, reduction="none").mean(dim=1)
        
        for sample_j in range(len(pred)):
            c_id = c_pred[sample_j].item()
            if c_id in trained_classes:
                if len(c_correct[c_id]) < target_quota:
                    if vae_conf[sample_j].item() >= current_threshold:
                        c_correct[c_id].append({
                            "confidence": vae_conf[sample_j].item(),
                            "loss": vae_ce[sample_j].item(),
                            "sample": gen_imgs[sample_j].cpu().clone(),
                            "predicted": c_id,
                            "class": c_id
                        })
                        
    # ── FALLBACK TOP-UP FOR INDIVIDUAL CLASSES ──
    for i in trained_classes:
        # Fallback 1: Search sources for any real samples of class i
        if len(c_correct[i]) < target_quota:
            for source in sources:
                if not isinstance(source, AEC):
                    for imgs, labels in source:
                        if len(labels.shape) > 1: labels = labels.argmax(dim=1)
                        if imgs[0].numel() == 3072:
                            with torch.no_grad():
                                if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
                                    imgs_feat = self.v.get_features(imgs.to(self.device)).cpu()
                                elif self.hp.vae_struct == "dinov2_featuregen":
                                    imgs_feat = get_dinov2_features(imgs, self.device).cpu()
                                elif self.hp.vae_struct == "simclr_featuregen":
                                    imgs_feat = get_simclr_features(imgs, self.device).cpu()
                                else:
                                    imgs_feat = imgs.cpu()
                        else:
                            imgs_feat = imgs.cpu()
                            
                        for img, label in zip(imgs_feat, labels):
                            if label.item() == i:
                                c_correct[i].append({
                                    "confidence": 1.0,
                                    "loss": 0.0,
                                    "sample": img.clone(),
                                    "predicted": i,
                                    "class": i
                                })
                                if len(c_correct[i]) >= target_quota:
                                    break
                        if len(c_correct[i]) >= target_quota:
                            break
        
        # Fallback 2: Duplicate existing samples if still short
        if len(c_correct[i]) < target_quota and len(c_correct[i]) > 0:
            existing = list(c_correct[i])
            while len(c_correct[i]) < target_quota:
                c_correct[i].append(copy.deepcopy(random.choice(existing)))

    num_class_reps = len([1 for i in c_correct if len(i)>0])
    results_per_class = (num_results//num_class_reps) * diversity_oversampling

    for i in range(num_class): 
        c_correct[i].sort(key=lambda x: -1*x["confidence"])
        c_incorrect[i].sort(key=lambda x: -1*x["confidence"])
        c_all[i].sort(key=lambda x: -1*x["confidence"])
        
    a, al, b, bl, c, cl, d, dl, e, el, f, fl, g, gl, h, hl = [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
    for i in range(num_class):
        a = a + [x["sample"][:self.hp.input_size] for x in c_correct[i][:results_per_class]]
        al = al + [x["class"] for x in c_correct[i][:results_per_class]]
        b = b + [x["sample"][:self.hp.input_size] for x in c_correct[i][-1*results_per_class:]]
        bl = bl + [x["class"] for x in c_correct[i][-1*results_per_class:]]
        
        centre = int(len(c_correct[i]) * mid_conf_centroid)
        start = centre - results_per_class // 2
        if start+results_per_class > len(c_correct[i]): start = len(c_correct[i]) - results_per_class
        if start < 0: start = 0
        end = start + results_per_class
        
        class_imgs, class_labels = [x["sample"][:self.hp.input_size] for x in c_correct[i][start:end]], [x["class"] for x in c_correct[i][start:end]]
        if len(class_imgs)>results_per_class//diversity_oversampling:
            class_imgs_tensor = torch.stack(class_imgs).detach()
            mus, logvars = [], []
            batch_size = 512
            for start_idx in range(0, len(class_imgs_tensor), batch_size):
                end_idx = min(start_idx + batch_size, len(class_imgs_tensor))
                batch_imgs = class_imgs_tensor[start_idx:end_idx].to(self.device)
                with torch.no_grad():
                    mu, logvar = self.v.encode(batch_imgs)
                mus.append(mu.cpu())
                logvars.append(logvar.cpu())
            mu = torch.cat(mus, dim=0)
            logvar = torch.cat(logvars, dim=0)
            latent = self.v.reparameterize(mu.to(self.device), logvar.to(self.device))
            class_indices = diverse_sampling(latent.detach(), results_per_class//diversity_oversampling).int().tolist()
            g = g + [class_imgs[x] for x in class_indices]
            gl = gl + [class_labels[x] for x in class_indices]
        else:
            g = g + class_imgs
            gl = gl +class_labels
        
        c = c + [x["sample"][:self.hp.input_size] for x in c_incorrect[i][:results_per_class]]
        cl = cl + [x["class"] for x in c_incorrect[i][:results_per_class]]
        d = d + [x["sample"][:self.hp.input_size] for x in c_incorrect[i][-1*results_per_class:]]
        dl = dl + [x["class"] for x in c_incorrect[i][-1*results_per_class:]]
        
        e = e + [x["sample"][:self.hp.input_size] for x in c_all[i][:results_per_class]]
        el = el + [x["class"] for x in c_all[i][:results_per_class]]
        f = f + [x["sample"][:self.hp.input_size] for x in c_all[i][-1*results_per_class:]]
        fl = fl + [x["class"] for x in c_all[i][-1*results_per_class:]]

        centre = int(len(c_all[i]) * mid_conf_centroid)
        start = centre - results_per_class // 2
        if start+results_per_class > len(c_all[i]): start = len(c_correct[i]) - results_per_class
        if start < 0: start = 0
        end = start + results_per_class
        h = h + [x["sample"][:self.hp.input_size] for x in c_all[i][start:end]]
        hl = hl + [x["class"] for x in c_all[i][start:end]]

    hcc = torch.stack(a).detach()

    if len(hcc)>num_results:
        mus, logvars = [], []
        batch_size = 512
        for start_idx in range(0, len(hcc), batch_size):
            end_idx = min(start_idx + batch_size, len(hcc))
            batch_hcc = hcc[start_idx:end_idx].to(self.device)
            with torch.no_grad():
                mu, logvar = self.v.encode(batch_hcc)
            mus.append(mu.cpu())
            logvars.append(logvar.cpu())
        mu = torch.cat(mus, dim=0)
        logvar = torch.cat(logvars, dim=0)
        latent = self.v.reparameterize(mu.to(self.device), logvar.to(self.device))
        hcci = diverse_sampling(latent.detach(), num_results).cpu()
    else:
        hcci = list(range(len(hcc))) #list(range(num_results))
    ds_highconf_correct = TensorDataset(hcc[hcci], torch.tensor(al)[hcci])

    mcc = torch.stack(g).detach()
    
    mcci = list(range(min(len(mcc),num_results)))
    ds_midconf_correct = TensorDataset(mcc[mcci], torch.tensor(gl)[mcci])

    ds_lowconf_correct = TensorDataset(torch.stack(b).detach(), torch.tensor(bl))

    if len(c_incorrect[0])>0: 
        ds_highconf_incorrect = TensorDataset(torch.stack(c).detach(), torch.tensor(cl))
        ds_lowconf_incorrect = TensorDataset(torch.stack(d).detach(), torch.tensor(dl))
        if len(ds_highconf_incorrect)<results_per_class: 
            print(f"WARNING: incorrect contains only {len(ds_highconf_incorrect)}/{results_per_class} results")
    else:
        print("WARNING: no incorrect values!")

    ds_highconf_all = TensorDataset(torch.stack(e).detach(), torch.tensor(el))
    ds_lowconf_all = TensorDataset(torch.stack(f).detach(), torch.tensor(fl))
    ds_midconf_all = TensorDataset(torch.stack(h).detach(), torch.tensor(hl))

    weak = {"low_conf_correct": DataLoader(ds_lowconf_correct, batch_size=self.hp.batch_size, shuffle=True),
            "high_conf_correct": DataLoader(ds_highconf_correct, batch_size=self.hp.batch_size, shuffle=True),
            "mid_conf_correct": DataLoader(ds_midconf_correct, batch_size=self.hp.batch_size, shuffle=True),
            "low_conf_all": DataLoader(ds_lowconf_all, batch_size=self.hp.batch_size, shuffle=True),
            "high_conf_all": DataLoader(ds_highconf_all, batch_size=self.hp.batch_size, shuffle=True),
            "mid_conf_all": DataLoader(ds_midconf_all, batch_size=self.hp.batch_size, shuffle=True),
            }

    if len(c_incorrect[0])>0: 
        weak["low_conf_incorrect"] = DataLoader(ds_lowconf_incorrect, batch_size=self.hp.batch_size, shuffle=True) # type: ignore
        weak["high_conf_incorrect"] = DataLoader(ds_highconf_incorrect, batch_size=self.hp.batch_size, shuffle=True) # type: ignore

    return weak


def create_weighted_minibatch_no_replacement(tensors, label_vectors, target_size, weights, device):
    """
    Create a minibatch with a specific class distribution, sampling without replacement.
    
    Args:
        tensors: Input data tensors
        label_vectors: One-hot encoded labels
        target_size: Desired minibatch size
        weights: List/array of weights for each class (normalized internally)
        device: Torch device to use for temporary calculations
    
    Returns:
        A tuple of (tensors, label_vectors) matching the target distribution.
    """
    # 1. Identify present classes
    labels = label_vectors.argmax(dim=1)
    unique_classes = torch.unique(labels)
    
    # 2. Align weights to unique classes present
    # 'weights' is a list/array where index corresponds to class ID.
    weights = np.array(weights, dtype=float)
    
    # Map class labels (integers) to their weights
    # We only care about weights for classes that are actually in the batch
    present_weights = []
    class_weights_map = {}
    
    weights_len = len(weights)
    for c in unique_classes:
        c_item = c.item()
        w = weights[c_item] if c_item < weights_len else 1.0
        present_weights.append(w)
        class_weights_map[c_item] = w
    
    present_weights = np.array(present_weights)
    w_sum = present_weights.sum()
    
    if w_sum > 1e-12:
        present_weights = present_weights / w_sum
    else:
        present_weights = np.ones_like(present_weights) / len(present_weights)
        
    # 3. Calculate target counts per unique class
    target_counts = np.floor(present_weights * target_size).astype(int)
    remainder = target_size - target_counts.sum()
    
    # Distribute remainder
    if remainder > 0:
        indices = np.argsort(present_weights)[::-1]
        for i in range(remainder):
            idx = indices[i % len(indices)]
            target_counts[idx] += 1
            
    # 4. Sample
    selected_global_indices = []
    
    for idx, c in enumerate(unique_classes):
        n_needed = target_counts[idx]
        if n_needed <= 0: continue
        
        c_item = c.item()
        
        # indices in 'labels' where label == c
        class_mask = (labels == c_item)
        available_indices = torch.where(class_mask)[0] # Tensor on device
        n_available = available_indices.size(0)
        
        if n_available == 0: continue

        n_take = int(min(n_needed, n_available))
        
        # Sampling on device to ensure indices match
        rand_perm = torch.randperm(n_available, device=device) 
        sampled_local_indices = rand_perm[:n_take]
        
        selected_global_indices.append(available_indices[sampled_local_indices])

    if not selected_global_indices:
        # Fallback: return empty (or could return random subset)
        return tensors[:0], label_vectors[:0]

    all_indices = torch.cat(selected_global_indices)
    
    # Shuffle final batch
    shuffler = torch.randperm(all_indices.size(0), device=device)
    all_indices = all_indices[shuffler]
    
    return tensors[all_indices], label_vectors[all_indices]


def train(self, sources, coordinator, testset, loss_mx=(1, 0, 0.01, 1, 0.01), show_replay_selection=False, use_replay_selection=True, 
          trained_classes=(0,1,2,3,4,5,6,7,8,9), patience=75, source_weights=None, quiet=False, fast=False, siamese_real_sample_threshold=0.01,
          generator_temperature=1, over_sampling=10, augment_max_rotate=30, augment_max_scale=1.1, augment_min_scale=0.7, 
          remove_from_ancillary_sources=[-1], sample_dir=None, task_num=0, use_log_normal=True, is_sleep=False):
    """
    Main training loop for an AEC model using generative replay.

    Args:
        sources: List of data loaders (real and synthetic)
        coordinator: Optional secondary model for coordinated training
        testset: DataLoader for validation
        loss_mx: Weights for different loss components
        show_replay_selection: Enable visualization of replay samples
        use_replay_selection: Enable selective/diverse generative replay
        trained_classes: Tuple of class indices currently being learned
        patience: Epochs to wait for improvement before early stopping
        source_weights: Relative weights for data sources
        quiet: Disable verbose logging
        fast: Enable early stopping optimizations
        siamese_real_sample_threshold: Threshold for siamese loss (if used)
        generator_temperature: Softmax temperature for generative sampling
        over_sampling: Multiplier for initial generative sampling pool
        augment_max_rotate, augment_max_scale, augment_min_scale: Augmentation params
        remove_from_ancillary_sources: Classes to exclude from specific sources
    """
    

    #print(trained_classes, patience, source_weights, generator_temperature, over_sampling, remove_from_ancillary_sources)
    #print(dict(sorted(vars(self).items())))

    self.trained_classes = trained_classes
    self.generator_temperature = generator_temperature
    self.over_sampling = over_sampling
    d_max, r_min, a_max, impatience, bin_count, epoch = 0, 1e10, [0, 0], 0, 0, -1
    if source_weights is None: source_weights=[1 for _ in range(len(sources))]
    class_counts = torch.zeros(self.hp.num_classes).to(self.device)
    source_counts = [0 for _ in range(len(sources))]
    class_weights = [1] * self.hp.num_classes
    for c in self.trained_classes: class_weights[c] = 1

    # Per-10-epoch class-distribution tracking
    window_class_counts = torch.zeros(self.hp.num_classes)
    window_samples = 0

    is_sleep_active = is_sleep and getattr(self.hp, 'freeze_classifier_sleep', False)
    if is_sleep_active and hasattr(self, 'freeze_classifier'):
        self.freeze_classifier()

    print(ts(), f"Starting training for {self.name}. Epochs: {self.hp.epochs}. Samples per epoch: {self.hp.faux_size}")
    for epoch in range(self.hp.epochs):
        samples_ingested, siamese_losses, gen_losses, disc_losses, vae_losses, c_losses, correct_preds = 0, 0, 0, 0, 0, 0, 0

        # init iterators
        iters, label_counts = {}, None
        for j, source in enumerate(sources[1:]): iters[j+1] = iter(source)
        for source in sources: 
            if isinstance(source, AEC): 
                source.generator_temperature = generator_temperature
        
        last_stm = None
        
        while samples_ingested<self.hp.faux_size:
            # print(ts(), f"Starting batch {samples_ingested}/{self.hp.faux_size}...")
            for i, (imgs, labels) in enumerate(sources[0]):
                # print(ts(), f"Got batch from main source...")

                # convert one hot into raw input classes
                if len(labels.shape) == 1: labels = F.one_hot(labels, num_classes=self.hp.num_classes).to(self.device).float()
                

                
                # Feature extraction for CIFAR-100 if model expects features
                if self.hp.input_size == 512 and imgs[0].numel() == 3072:
                    # print(ts(), "Extracting features for main source...")
                    if len(imgs.shape) == 2:
                        imgs = imgs.view(-1, 3, 32, 32)
                    imgs = get_resnet_features(imgs, self.device)
                elif self.hp.vae_struct == "resnet_featuregen" and imgs[0].numel() == 3072:
                    if len(imgs.shape) == 2:
                        imgs = imgs.view(-1, 3, 32, 32)
                    if task_num > 1 or (hasattr(self.v, 'encoder_conv1') and not next(self.v.encoder_conv1.parameters()).requires_grad):
                        # After Task 1, encoder stem is frozen; extract features now to match input_size
                        with torch.no_grad():
                            imgs = self.v.get_features(imgs.to(self.device))
                    # Task 1: stay as raw images
                elif self.hp.vae_struct in ["resnet50_featuregen", "class_informed_resnet"] and self.hp.vae_struct != "consistency" and imgs[0].numel() == 3072:
                    if len(imgs.shape) == 2:
                        imgs = imgs.view(-1, 3, 32, 32)
                    imgs = self.v.get_features(imgs.to(self.device))
                elif self.hp.vae_struct == "dinov2_featuregen" and imgs[0].numel() == 3072:
                    if len(imgs.shape) == 2:
                        imgs = imgs.view(-1, 3, 32, 32)
                    imgs = get_dinov2_features(imgs, self.device)
                elif self.hp.vae_struct == "simclr_featuregen" and imgs[0].numel() == 3072:
                    if len(imgs.shape) == 2:
                        imgs = imgs.view(-1, 3, 32, 32)
                    imgs = get_simclr_features(imgs, self.device)
                
                v_size = self.hp.input_size
                if self.hp.vae_struct == "resnet_featuregen" and imgs[0].numel() == 3072:
                     v_size = 3072
                all_imgs, all_labels, all_classlabels = [imgs.view(-1,v_size).to(self.device)], [labels.to(self.device)], [torch.argmax(labels, dim=1).to(self.device)]
                source_counts[0] += sum(x.size(0) for x in all_imgs)

                # get results from all sources and concat
                for j, source in enumerate(sources[1:]):

                    if source_weights[j+1]>0:
                        try:
                            # print(ts(), f"Fetching batch from source {j+1}...")
                            src_imgs, src_labels = next(iters[j+1])
                        except StopIteration:
                            iters[j+1] = iter(sources[j+1])
                            try:
                                src_imgs, src_labels = next(iters[j+1])
                            except StopIteration:
                                continue



                        if len(src_labels.shape) == 1: src_labels = F.one_hot(src_labels, num_classes=self.hp.num_classes).to(self.device).float()
                        
                        # Feature extraction for CIFAR-100 if model expects features AND it's not an AEC source
                        # AEC sources already produce features (512-dim or feature_dim)
                        if not isinstance(source, AEC) and self.hp.input_size == 512 and src_imgs[0].numel() == 3072:
                            # print(ts(), f"Extracting features for source {j+1}...")
                            if len(src_imgs.shape) == 2:
                                src_imgs = src_imgs.view(-1, 3, 32, 32)
                            src_imgs = get_resnet_features(src_imgs, self.device)
                        elif not isinstance(source, AEC) and self.hp.vae_struct == "resnet_featuregen" and src_imgs[0].numel() == 3072:
                            if len(src_imgs.shape) == 2:
                                src_imgs = src_imgs.view(-1, 3, 32, 32)
                            if task_num > 1 or (hasattr(self.v, 'encoder_conv1') and not next(self.v.encoder_conv1.parameters()).requires_grad):
                                with torch.no_grad():
                                    src_imgs = self.v.get_features(src_imgs.to(self.device))
                        elif not isinstance(source, AEC) and self.hp.vae_struct in ["resnet50_featuregen", "class_informed_resnet"] and src_imgs[0].numel() == 3072:
                            if len(src_imgs.shape) == 2:
                                src_imgs = src_imgs.view(-1, 3, 32, 32)
                            src_imgs = self.v.get_features(src_imgs.to(self.device))
                        elif not isinstance(source, AEC) and self.hp.vae_struct == "dinov2_featuregen" and src_imgs[0].numel() == 3072:
                            if len(src_imgs.shape) == 2:
                                src_imgs = src_imgs.view(-1, 3, 32, 32)
                            src_imgs = get_dinov2_features(src_imgs, self.device)
                        elif not isinstance(source, AEC) and self.hp.vae_struct == "simclr_featuregen" and src_imgs[0].numel() == 3072:
                            if len(src_imgs.shape) == 2:
                                src_imgs = src_imgs.view(-1, 3, 32, 32)
                            src_imgs = get_simclr_features(src_imgs, self.device)
                        
                        old_len = len(src_imgs)
                        if remove_from_ancillary_sources!=[-1]: src_imgs, src_labels = remove_2_classes(src_imgs, src_labels,  torch.argmax(src_labels, dim=1), remove_from_ancillary_sources)

                        src_imgs = src_imgs[:int(source_weights[j+1]*len(src_imgs))+1].to(self.device)
                        src_labels = src_labels[:int(source_weights[j+1]*len(src_labels))+1].to(self.device)

                        source_counts[j+1] += len(src_imgs)
                        
                        src_v_size = self.hp.input_size
                        if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and src_imgs[0].numel() == 3072:
                             src_v_size = 3072
                             
                        all_imgs.append(src_imgs.view(-1,src_v_size).to(self.device))
                        all_labels.append(src_labels.to(self.device))
                        all_classlabels.append(torch.argmax(src_labels, dim=1).to(self.device))

                all_imgs = torch.cat(all_imgs, dim=0)
                all_labels = torch.cat(all_labels, dim=0)

                if self.hp.bias == "new":
                    bias = np.linspace(self.hp.new_old_weight_start, self.hp.new_old_weight_end, len(self.trained_classes)).tolist()
                    while len(bias)<self.hp.num_classes: bias += [0]
                    class_weights = [a * b for a, b in zip(class_weights, bias)]
                elif self.hp.bias == "old":
                    bias = np.linspace(self.hp.new_old_weight_end, self.hp.new_old_weight_start, len(self.trained_classes)).tolist()
                    while len(bias)<self.hp.num_classes: bias += [0]
                    class_weights = [a * b for a, b in zip(class_weights, bias)]

                if len(sources)>1: imgs, labels = create_weighted_minibatch_no_replacement(all_imgs, all_labels, target_size=self.hp.batch_size, weights=class_weights, device=self.device)
                if imgs.shape[0] == 0: imgs, labels = all_imgs, all_labels
                if imgs.shape[0] < 2: continue  # BatchNorm requires >1 sample

                # random sort
                perm = torch.randperm(imgs.size(0))
                imgs = imgs[perm].to(self.device)
                labels = labels[perm].to(self.device)

                # cut back down to batch size
                imgs = imgs[:self.hp.batch_size].to(self.device)
                labels = labels[:self.hp.batch_size].to(self.device)

                # mask
                if self.hp.mask == "left":
                    input_imgs = imgs.view(-1, 28, 28).clone()
                    input_imgs[..., :14] = 0
                elif self.hp.mask == "right":
                    input_imgs = imgs.view(-1, 28, 28).clone()
                    input_imgs[..., 14:] = 0
                elif self.hp.mask == "left_only":
                    input_imgs = imgs.view(-1, 28, 28)
                    input_imgs[..., :14] = 0
                elif self.hp.mask == "right_only":
                    input_imgs = imgs.view(-1, 28, 28)
                    input_imgs[..., 14:] = 0
                else:
                    input_imgs = imgs

                if input_imgs.shape[-1] == 28:
                    # transform
                    transform = transforms_v2.Compose([
                        transforms_v2.RandomResizedCrop(size=28, scale=(augment_min_scale, augment_max_scale))
                    ])

                    # Apply to entire batch at once
                    input_imgs = transform(imgs.view(-1, 28, 28))  # No list comprehension needed!

                labels_one_hot = labels

                # Add feature noise if enabled (only when not raw pixel space)
                if hasattr(self.hp, 'feature_noise_std') and self.hp.feature_noise_std > 0.0:
                    if input_imgs.shape[-1] != 3072:
                        input_imgs = input_imgs + torch.randn_like(input_imgs) * self.hp.feature_noise_std

                # train classifier
                self.train_mode()

                if isinstance(self, UnifiedDiffusionAEC):
                    # --- Unified Diffusion training path ---
                    total_l, diff_l, cls_l = self.train_diffusion_step(input_imgs.view(-1, self.hp.input_size), labels_one_hot, epoch=epoch)
                    vae_losses += total_l
                    gen_losses += diff_l
                    disc_losses += cls_l
                    with torch.no_grad():
                        imgs_d = self._to_diffusion_space(input_imgs.view(-1, 3, 32, 32))
                        # UnifiedUNet returns (noise, logits)
                        t_zeros = torch.zeros((imgs_d.shape[0],), device=self.device, dtype=torch.long)
                        _, logits = self.v.unet(imgs_d, t_zeros, torch.argmax(labels_one_hot, dim=1))
                    
                    # For accuracy reporting: extract logits from unified bottleneck
                    stem_logits = logits
                    gen_imgs = input_imgs.view(-1, self.hp.input_size).detach()
                else:
                    # --- VAE / ResNet training path ---
                    # train vae
                    if hasattr(self, 'ov_resnet') and self.ov_resnet is not None:
                        self.ov_resnet.zero_grad()
                    self.ov.zero_grad()
                    if self.hp.vae_struct in ["resnet_featuregen", "dinov2_featuregen", "simclr_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
                        # By this point, input_imgs is always a feature vector (feature_dim-d):
                        #   - Real data was converted in the source ingestion block above
                        #   - Replay data from AEC.__next__() is already feature-space
                        # So we use input_imgs directly as the reconstruction target.
                        feat_target = input_imgs.to(self.device)   # (B, feature_dim)
                        
                        if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
                            # ResNetFeatureGenVAE needs images or features
                            if feat_target.numel() == feat_target.size(0) * 3072: # Raw images
                                feat_actual = self.v.get_features(feat_target.view(-1, 3, 32, 32))
                                if hasattr(self.hp, 'feature_noise_std') and self.hp.feature_noise_std > 0.0:
                                    feat_actual = feat_actual + torch.randn_like(feat_actual) * self.hp.feature_noise_std
                                mu, logvar = self.v.encode_from_features(feat_actual)
                                stem_logits = self.v.classify_features(feat_actual)
                            else: # Already features (replay)
                                feat_actual = feat_target
                                mu, logvar = self.v.encode_from_features(feat_actual)
                                stem_logits = self.v.classify_features(feat_actual)
                        else:
                            # SimpleVAE (DINOv2/SimCLR) uses the standard encode/decode
                            feat_actual = feat_target
                            mu, logvar = self.v.encode(feat_actual)
                            stem_logits = self.v.classify_features(feat_actual)
                            
                        z = self.v.reparameterize(mu, logvar)
                        recon_batch = self.v.decode(z)
                        
                        # Use feat_actual as the reconstruction target.
                        # Note: no L2 normalisation here — that would reduce MSE to ~0 and
                        # collapse the VAE. Balance is maintained via sum()*0.01 in vae_loss.
                        target = torch.cat([feat_actual.detach(), labels_one_hot], dim=1)

                        vae_loss = self.vae_loss_function(recon_batch, target, mu, logvar, epoch, labels_one_hot)
                        
                        # Unified classification path: logits are part of recon_batch
                        stem_logits = recon_batch[:, self.hp.input_size:]
                        
                        vae_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.v.parameters(), max_norm=1.0)
                        if hasattr(self, 'ov_resnet') and self.ov_resnet is not None:
                            self.ov_resnet.step()
                        self.ov.step()
                        vae_losses += vae_loss.item()
                        self.v.eval()
                        gen_imgs = recon_batch.detach()

                    elif self.hp.vae_struct == "consistency":
                        # --- Consistency training path ---
                        self.ov.zero_grad()
                        x0 = input_imgs.view(-1, 3, 32, 32).flatten(1).to(self.device)
                        # Sample sigma from schedule 
                        sigma = torch.exp(torch.rand(x0.shape[0], device=self.device) * (math.log(self.v.sigma_max) - math.log(self.v.sigma_min)) + math.log(self.v.sigma_min))
                        
                        loss = self.v.p_losses(x0, labels_one_hot, sigma, log_normal=use_log_normal)
                        loss.backward()
                        self.ov.step()
                        
                        vae_losses += loss.item()
                        gen_losses += loss.item() # For consistency, MSE is the generator loss
                        
                        with torch.no_grad():
                            # Use classification path (sigma_min) for training accuracy reporting
                            stem_logits = classify(self, input_imgs)
                            
                            # Only sample occasionally for STM/visualization to save time
                            if i % 20 == 0:
                                out = self.v.sample(labels_one_hot.argmax(dim=1))
                                gen_imgs = out[:, :3072].detach()
                            else:
                                # Use a placeholder for gen_imgs when not sampling
                                gen_imgs = input_imgs.view(input_imgs.size(0), -1).detach()
                    else:
                        recon_batch, mu, logvar = self.v(input_imgs)
                        vae_loss = self.vae_loss_function(recon_batch, torch.cat([imgs.view(-1, self.hp.input_size), labels_one_hot],  dim=1), mu, logvar, epoch, labels_one_hot)
                        vae_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.v.parameters(), max_norm=5.0)
                        self.ov.step()
                        vae_losses += vae_loss.item()
                        self.v.eval()
                        gen_imgs = recon_batch.detach()
                        stem_logits = recon_batch[:, self.hp.input_size:]
                    
                    # Calculate training accuracy from unified logits
                    pred_labels = torch.argmax(stem_logits, dim=1)
                    true_labels = torch.argmax(labels_one_hot, dim=1)
                    correct_preds += (pred_labels == true_labels).sum().item()


                self.eval_mode()

                # count number of samples (global and 10-epoch window)
                batch_class_ids = torch.argmax(labels, dim=1).cpu()
                class_counts += torch.bincount(batch_class_ids, minlength=self.hp.num_classes).to(self.device)
                window_class_counts += torch.bincount(batch_class_ids, minlength=self.hp.num_classes)
                window_samples += imgs.size(0)

                samples_ingested += imgs.size(0)
                if samples_ingested>=self.hp.faux_size: break

                # observe balance of generated samples
                # DiffusionAEC: buffer already built in __iter__ at epoch start;
                # call next(self) directly to avoid re-triggering expensive buffer rebuild.
                # Regular AEC: next(iter(self)) regenerates a fresh VAE sample as before.
                if isinstance(self, DiffusionAEC):
                    try:
                        generated_imgs, generated_labels = next(self)
                    except StopIteration:
                        # Buffer exhausted mid-epoch — just skip balance reporting this step
                        continue
                elif self.hp.vae_struct != "consistency":
                    # For VAEs, we check the generator balance every batch.
                    # For consistency/diffusion models, we skip this to save time.
                    generated_imgs, generated_labels = next(iter(self))
                    bin_count = torch.bincount(generated_labels.argmax(dim=1), minlength=self.hp.num_classes).cpu()
                    class_weights = (1.0 / (bin_count+1e-8)).tolist()
                    for i in range(len(class_weights)):
                        if i not in self.trained_classes:
                            class_weights[i] = 0
        
        if not quiet: print(ts(), "generated samples balance:", bin_count, class_weights)

        if not quiet or epoch % 10 == 0:
            print(ts(), f'epoch:{epoch+1}/{self.hp.epochs}, acc:{correct_preds / samples_ingested:.4f}, g:{gen_losses / samples_ingested:.4f}, d:{disc_losses / samples_ingested:.4f}, si={samples_ingested}')

        if (epoch + 1) % 10 == 0 and window_samples > 0:
            # Print class-distribution summary for the last 10 epochs,
            # but only when at least one class is below half the expected even share.
            active_classes = sorted(self.trained_classes)
            n_active = max(len(active_classes), 1)
            expected_pct = 100.0 / n_active          # even share per class
            threshold_pct = expected_pct / 2.0       # half the even share
            pcts = [(window_class_counts[c].item() / window_samples * 100) for c in active_classes]
            if any(p < threshold_pct for p in pcts):
                pct_str = "  ".join(f"c{c}:{p:.1f}%" for c, p in zip(active_classes, pcts))
                print(ts(), f"[class-dist 10ep] {self.name} epoch {epoch+1} | total={window_samples} | {pct_str}")
            # Reset window
            window_class_counts.zero_()
            window_samples = 0

        if epoch > 0 and (epoch + 1) % 50 == 0 and isinstance(testset, tuple) and len(testset) == 2:
            curr_test, prev_tests = testset
            if curr_test is not None:
                curr_acc = calc_accuracy(self, curr_test)
                if prev_tests and len(prev_tests) > 0:
                    prev_acc = sum(calc_accuracy(self, t) for t in prev_tests) / len(prev_tests)
                    print(ts(), f"[Eval 50-Epoch] Task {task_num} => Current Task Test Acc: {curr_acc:.4f} | Previous Tasks Test Acc: {prev_acc:.4f}")
                else:
                    print(ts(), f"[Eval 50-Epoch] Task {task_num} => Current Task Test Acc: {curr_acc:.4f} | Previous Tasks Test Acc: N/A")


        # Qualitative sample grid every 10 epochs for DiffusionAEC, and 20 epochs for others
        do_sample = False
        if sample_dir is not None:
            if isinstance(self, DiffusionAEC) and (epoch % 10 == 0):
                do_sample = False
            elif self.hp.vae_struct in ["auto", "custom_cnn", "resnet18", "resnet34", "resnet50",
                                        "latent_diffusion", "resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and (epoch % 20 == 0):
                do_sample = False

        if do_sample:
            safe_name = self.name.replace('[', '').replace(']', '').replace(' ', '_')
            base = os.path.join(sample_dir, safe_name, f'task{task_num:02d}_epoch_{epoch:04d}')
            plot_path = f'{base}.png'
            # Don't overwrite: append _1, _2, ... if file already exists
            if os.path.exists(plot_path):
                suffix = 1
                while os.path.exists(f'{base}_{suffix}.png'):
                    suffix += 1
                plot_path = f'{base}_{suffix}.png'
            try:
                self.save_sample_grid(plot_path)
            except Exception as e:
                print(ts(), f'[sample grid] warning: {e}')


        # early stopping
        if vae_losses / samples_ingested<r_min:
            r_min = vae_losses / samples_ingested
            impatience = 0
        else:
            impatience += 1
        
        if impatience>=patience:
            print(f"patience exceeded after {epoch} epochs")
            break

        if (epoch + 1) % 50 == 0:
            try:
                with torch.no_grad():
                    # Generate a large sample to evaluate generator health
                    z_eval = torch.randn(1000, self.hp.latent_dim).to(self.device)
                    gen_eval = self.generate(z_eval)
                    
                    # 1. Mode Coverage & Confidence
                    logits_eval = gen_eval[:, self.hp.input_size:]
                    probs = F.softmax(logits_eval, dim=-1)
                    max_probs, preds = probs.max(dim=-1)
                    confidence = max_probs.mean().item()
                    mode_coverage = len(preds.unique())
                    
                    # 2. Diagonal Frechet Distance (Full FD covariance is memory prohibitive for 57k dims)
                    gen_feats = gen_eval[:, :self.hp.input_size]
                    
                    # Collect a dedicated pool of real features for a stable comparison
                    real_pool = []
                    pool_count = 0
                    for r_imgs, _ in sources[0]:
                        if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and r_imgs[0].numel() == 3072:
                            r_feats = self.v.get_features(r_imgs.to(self.device))
                        elif self.hp.vae_struct == "dinov2_featuregen" and r_imgs[0].numel() == 3072:
                            r_feats = get_dinov2_features(r_imgs.to(self.device), self.device)
                        elif self.hp.vae_struct == "simclr_featuregen" and r_imgs[0].numel() == 3072:
                            r_feats = get_simclr_features(r_imgs.to(self.device), self.device)
                        else:
                            r_feats = r_imgs.view(r_imgs.size(0), -1).to(self.device)
                        real_pool.append(r_feats)
                        pool_count += r_feats.size(0)
                        if pool_count >= 1000: break
                    real_feats = torch.cat(real_pool, dim=0)[:1000]
                        
                    mu_r, mu_g = real_feats.mean(dim=0), gen_feats.mean(dim=0)
                    var_r, var_g = real_feats.var(dim=0, unbiased=False), gen_feats.var(dim=0, unbiased=False)
                    
                    # FD_diag = ||mu_r - mu_g||^2 + sum((std_r - std_g)^2)
                    mean_sq_diff = torch.sum((mu_r - mu_g)**2).item()
                    std_sq_diff = torch.sum((torch.sqrt(var_r.clamp(min=1e-8)) - torch.sqrt(var_g.clamp(min=1e-8)))**2).item()
                    diag_fd = mean_sq_diff + std_sq_diff

                print(ts(), self.name, f"{epoch+1} epochs complete!")
                print(ts(), self.name, f"  └─ Generator Metrics | Diag-FD: {diag_fd:.2f} | Confidence: {confidence:.2%} ({mode_coverage}/{len(self.trained_classes)} modes) | Var (Gen/Real): {torch.var(gen_feats, unbiased=False).item():.2f}/{torch.var(real_feats, unbiased=False).item():.2f}")
            except Exception as _gen_metrics_err:
                print(ts(), self.name, f"{epoch+1} epochs complete! (generator metrics unavailable: {_gen_metrics_err})")
    
    #print(ts(), self.name, "SOURCE COUNTS:", source_counts, "class weights:", class_weights)
    
    class_balancing = False
    for source in sources:
        if isinstance(source, AEC):
            class_balancing = True

    if is_sleep_active and hasattr(self, 'unfreeze_classifier'):
        self.unfreeze_classifier()


def calc_accuracy(self, dataset, mode=""):
    """
    Calculate accuracy for a single AEC model or ensemble.

    Args:
        self: The AEC model instance
        dataset: DataLoader or Tensor of images
        mode: Combination mode ('conf', 'sum', 'mul') if self is an ensemble list

    Returns:
        Accuracy float or results tuple.
    """
    return get_predictions(self, dataset, return_accuracy_only=True, labelset=None, mode=mode)


def comparative_confidence(prediction_vector1, prediction_vector2, dim=1):
    """
    Calculate the difference in confidence between two prediction vectors.

    Higher values mean the first prediction is more confident.

    Args:
        prediction_vector1: Logits from first model
        prediction_vector2: Logits from second model
        dim: Dimension over which to calculate cross-entropy/confidence

    Returns:
        Tensor of confidence differences.
    """
    predictions1 = torch.argmax(prediction_vector1, dim=dim)
    predictions2 = torch.argmax(prediction_vector2, dim=dim)
    confidence1 = -1 * nn.CrossEntropyLoss(reduction="none")(prediction_vector1, predictions1)
    confidence2 = -1 * nn.CrossEntropyLoss(reduction="none")(prediction_vector2, predictions2)
    return confidence1-confidence2


def split_dataset_by_confidence(original_dataset, confidence_scores):
    """
    Split dataset into high and low confidence subsets.
    
    Args:
        original_dataset: Your PyTorch dataset
        confidence_scores: List or tensor of confidence values for each sample
    
    Returns:
        high_confidence_dataset, low_confidence_dataset
    """
    # Convert to numpy if it's a tensor
    if isinstance(confidence_scores, torch.Tensor):
        confidence_scores = confidence_scores.detach().cpu().numpy()
    
    # Get indices sorted by confidence (highest to lowest)
    sorted_indices = np.argsort(confidence_scores)[::-1]
    
    # Split indices in half
    mid_point = len(sorted_indices) // 2
    high_confidence_indices = sorted_indices[:mid_point]
    low_confidence_indices = sorted_indices[mid_point:]

    # Create subset datasets
    high_confidence_dataset = Subset(original_dataset.dataset, high_confidence_indices) # type: ignore
    low_confidence_dataset = Subset(original_dataset.dataset, low_confidence_indices) # type: ignore
    return high_confidence_dataset, low_confidence_dataset


def sort_by_confidence(self1, self2, dataset):
    """
    Split a dataset into subsets based on which of two models is more confident.

    Args:
        self1: First AEC model
        self2: Second AEC model
        dataset: Combined dataset to split

    Returns:
        Two DataLoaders (high_conf_dataloader, low_conf_dataloader).
    """
    self1.eval_mode()
    self2.eval_mode()
    all_confidence_scores = []

    for i, (imgs,labels) in enumerate(dataset):
        imgs, labels = imgs.to(self1.device), labels.to(self1.device)
        recon_batch1, _, _ = self1.v(imgs, None, None)
        recon_batch2, _, _ = self2.v(imgs, None, None)

        with torch.no_grad():
            confidence = comparative_confidence(recon_batch1[:, self1.hp.input_size:], recon_batch2[:, self1.hp.input_size:])
        all_confidence_scores.append(confidence.cpu())

    all_confidence_scores = torch.cat(all_confidence_scores, dim=0)
    high_conf_dataset, low_conf_dataset = split_dataset_by_confidence(dataset, all_confidence_scores)

    high_conf_dataloader = DataLoader(high_conf_dataset, batch_size=self1.hp.batch_size, shuffle=True)
    low_conf_dataloader = DataLoader(low_conf_dataset, batch_size=self1.hp.batch_size, shuffle=True)
    
    return high_conf_dataloader, low_conf_dataloader


def calc_reconstruction_loss(self, dataset):
    """
    Calculate MSE reconstruction loss for a dataset.

    Args:
        self: The AEC model
        dataset: DataLoader containing images and labels

    Returns:
        Average reconstruction loss float.
    """
    self.eval_mode()
    vae_loss, num_samples = 0, 0
    for i, (imgs, labels) in enumerate(dataset):
        imgs = imgs.to(self.device)
        
        # Feature extraction for CIFAR-100 if model expects features
        target_input_size = self.hp.input_size
        target_device = self.device
        
        if target_input_size == 512 and imgs[0].numel() == 3072:
            if len(imgs.shape) == 2:
                imgs = imgs.view(-1, 3, 32, 32)
            imgs = get_resnet_features(imgs, target_device)
        elif self.hp.vae_struct == "dinov2_featuregen" and imgs[0].numel() == 3072:
            if len(imgs.shape) == 2:
                imgs = imgs.view(-1, 3, 32, 32)
            imgs = get_dinov2_features(imgs, target_device)
        elif self.hp.vae_struct == "simclr_featuregen" and imgs[0].numel() == 3072:
            if len(imgs.shape) == 2:
                imgs = imgs.view(-1, 3, 32, 32)
            imgs = get_simclr_features(imgs, target_device)
        elif self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and imgs[0].numel() == 3072:
            # Convert raw images → feature vectors, encode via feature path, compute loss
            raw_imgs_2d = imgs.view(-1, 3, 32, 32)
            with torch.no_grad():
                feat_vecs = self.v.get_features(raw_imgs_2d)    # (B, feature_dim)
                mu, logvar = self.v.encode_from_features(feat_vecs)
                z = self.v.reparameterize(mu, logvar)
                recon_batch = self.v.decode(z)
            if isinstance(labels, torch.Tensor):
                labels = labels.to(self.device)
            if len(labels.shape) == 1: labels = F.one_hot(labels, num_classes=self.hp.num_classes).float()
            target = torch.cat([feat_vecs, labels.to(self.device)], dim=1)
            loss = self.mse_loss(recon_batch, target)
            vae_loss += loss.item()
            num_samples += len(imgs)
            continue  # Skip the generic path below


        if isinstance(labels, torch.Tensor):
            labels = labels.to(self.device)
        
        with torch.no_grad():
            if hasattr(self.v, 'encode') and hasattr(self.v, 'decode'):
                # Use the clean encode/decode interface that works for all VAE types
                mu, logvar = self.v.encode(imgs)
                z = self.v.reparameterize(mu, logvar)
                recon_batch = self.v.decode(z)
            else:
                recon_batch, _, _ = self.v(imgs)
        if len(labels.shape) == 1: labels = F.one_hot(labels, num_classes=self.hp.num_classes).float()
        loss = self.mse_loss(recon_batch, torch.cat([imgs.view(-1, self.hp.input_size), labels.to(self.device)],  dim=1))
        vae_loss += loss.item()
        num_samples += len(imgs)
    return vae_loss/num_samples



def run_trial(tasks, train_loaders, test_loaders, device, debug=True, be_quiet=False, source_weights_left=[0.6, 0.4, .01, .3], 
        source_weights_right=[0.6, 0.4, .01, .3], mid_conf_centroid_right=0.7, mid_conf_centroid_left=0.2, augment_max_rotate=0, 
        augment_min_scale=1, augment_max_scale=1, patience=60, epoch_length=10000, epochs=3, over_sampling=30, class_prototype=50, 

        lr_awake = 0.001, gen_temp_left=2, gen_temp_right=3, stop_if_below=0, new_old_weight_start=0.1, new_old_weight_end=1.0, 
        bias_r="new", bias_l="old", dominant_hemi="auto", vae_dim=1024, sector_loss_lambda=8, diversity_oversampling=5, conf_formula="ce", 
        stm_sources_left=[1,1,1,1], stm_sources_right=[1,1,1,1], vae_layers=1, split_mode="none", mask_left="none", 
        mask_right="none", sws_epochs=2, rem_epochs=1, sleep_cycles=0, latent_dim=16, lr_sleep=0.001, dataset_name="unknown", num_classes=10, vae_struct="mlp", static_epochs=False, resume=False, max_epochs=0, results_path="./results", checkpoint_path="./checkpoints", resnet_path=None, joint_training="none", pretrained=False, modelsize=1, feature_layer=2, pretrain_tasks=1, cfg_scale=1.5, sample_steps=1, use_log_normal=True,
        freeze_classifier_sleep=False, feature_noise_std=0.0, no_checkpoints=False,
        classifier_hidden=1024, classifier_blocks=4, classifier_hidden_left=None, classifier_hidden_right=None,
        classifier_blocks_left=None, classifier_blocks_right=None, epochs_left=None, epochs_right=None,
        max_epochs_left=None, max_epochs_right=None, pretrain_dataset="none", decorrelation_lambda=0.0, free_bits=2.0, max_beta=20.0, beta_gamma=0.95):
    """
    Execute a full Class-IL trial with two hemispheres.
    
    This function orchestrates:
    1. Sequential learning of tasks (awake phase)
    2. Consolidation through SWS (Short Term Memory replay)
    3. Inter-hemispheric transfer through REM (generative transfer)
    4. Comprehensive logging of accuracy vs hyperparameters to CSV

    Args:
        tasks: List of (label, class_indices) tuples
        train_loaders: Dictionary of training DataLoaders
        test_loaders: Dictionary of test DataLoaders
        device: Torch device (cpu or cuda)
        debug: Enabled verbose task accuracy printouts
        be_quiet: Minimal console logging
        dataset_name: Dataset label for CSV export
        cfg_scale: Guidance scale for consistency models
        sample_steps: Iterative steps for consistency sampling
        use_log_normal: Toggle log-normal noise schedule
        ... (various training and consolidation hyperparameters)
    """
    
    accuracy_path = os.path.join(results_path, "accuracy.csv")
    use_diffusion = (vae_struct == "diffusion")
    use_latent_diffusion = (vae_struct == "latent_diffusion")
    use_integrated_diffusion = (vae_struct == "integrated_diffusion")
    use_unified_diffusion = (vae_struct == "unified_diffusion")
    use_resnet_featuregen = (vae_struct == "resnet_featuregen")
    use_resnet50_featuregen = (vae_struct == "resnet50_featuregen")
    use_class_informed_resnet = (vae_struct == "class_informed_resnet")
    use_dinov2_featuregen = (vae_struct == "dinov2_featuregen")
    use_simclr_featuregen = (vae_struct == "simclr_featuregen")
    # For featuregen models, the feature dimension dwarfs the 100-dim logit head,
    # so we need a stronger CE weight to keep classification competitive.
    # Boost sector_loss_lambda if the user hasn't explicitly set it very high already.
    if (use_resnet_featuregen or use_resnet50_featuregen or use_class_informed_resnet or use_dinov2_featuregen or use_simclr_featuregen):
        if sector_loss_lambda < 200:
            sector_loss_lambda = 300
            print(ts(), f"[FeatureGen] Auto-boosting sector_loss_lambda to {sector_loss_lambda}.")
    # feature_layer config for resnet_featuregen/resnet50_featuregen
    featuregen_layer = feature_layer
    if dataset_name == "cifar100":
        if use_dinov2_featuregen:
            input_size = 384
            vae_layers = 2
            latent_dim = 128 # Increased for CIFAR-100 feature-space
        elif use_simclr_featuregen:
            input_size = 2048
            vae_dim = 2048 # Match higher-dimensional input
            vae_layers = 2
            latent_dim = 128 # Increased for CIFAR-100 feature-space
        else:
            input_size = 512 # Frozen ResNet-18 features
        if vae_struct in ["auto", "custom_cnn", "resnet18", "resnet34", "resnet50", "diffusion", "latent_diffusion", "integrated_diffusion", "unified_diffusion"]:
            vae_struct = "mlp"
            use_diffusion = False  # diffusion not supported for feature-space cifar100
            use_latent_diffusion = False
            use_integrated_diffusion = False
            use_unified_diffusion = False
    elif dataset_name == "cifar100_raw":
        input_size = 3*32*32 # Raw images
        if use_dinov2_featuregen:
            input_size = 384
            vae_layers = 2
            latent_dim = 128
        elif use_simclr_featuregen:
            input_size = 2048
            vae_dim = 2048
            vae_layers = 2
            latent_dim = 128
        elif use_resnet_featuregen:
            _base_ch = 64 + (modelsize - 1) * 16
            if featuregen_layer == 2:
                input_size = (_base_ch * 2) * 16 * 16
            else:
                input_size = (_base_ch * 4) * 8 * 8
        elif use_resnet50_featuregen or use_class_informed_resnet:
            if featuregen_layer == 1:
                input_size = 256 * 32 * 32
            elif featuregen_layer == 2:
                input_size = 512 * 16 * 16
            else:
                input_size = 1024 * 8 * 8

        elif vae_struct == "auto" or vae_struct == "mlp":
            vae_struct = "resnet18"
    elif dataset_name == "split_cifar100":
        input_size = 3*32*32
        if use_dinov2_featuregen:
            input_size = 384
            vae_layers = 2
            latent_dim = 128
        elif use_simclr_featuregen:
            input_size = 2048
            vae_dim = 2048
            vae_layers = 2
            latent_dim = 128
        elif use_resnet_featuregen:
            # Compute feature_dim to match ResNetFeatureGenVAE's channel scaling:
            #   base_ch = 64 + (modelsize-1)*16,  ch2 = base_ch*2,
            #   feature_dim = ch2 * 16*16  (layer2 tap, spatial=16)
            #   or  ch3 * 8*8             (layer3 tap, spatial=8)
            _base_ch = 64 + (modelsize - 1) * 16
            if featuregen_layer == 2:
                input_size = (_base_ch * 2) * 16 * 16   # e.g. 128*256=32768 for ms=1
            else:
                input_size = (_base_ch * 4) * 8 * 8     # e.g. 256*64=16384 for ms=1
        elif use_resnet50_featuregen or use_class_informed_resnet:
            if featuregen_layer == 1:
                input_size = 256 * 32 * 32
            elif featuregen_layer == 2:
                input_size = 512 * 16 * 16
            else:
                input_size = 1024 * 8 * 8

        elif vae_struct == "auto" or vae_struct == "mlp":
            vae_struct = "resnet18"
    else:
        input_size = 28*28
        if use_resnet_featuregen or use_resnet50_featuregen or use_class_informed_resnet:
            print(ts(), f"WARNING: {vae_struct} only supports split_cifar100 and cifar100_raw. Falling back to mlp.")
            vae_struct = "mlp"
            use_resnet_featuregen = False
        if use_diffusion or use_latent_diffusion or use_integrated_diffusion or use_unified_diffusion:
            print(ts(), "WARNING: diffusion model_type only supports split_cifar100 and cifar100_raw. Falling back to mlp.")
            vae_struct = "mlp"
            use_diffusion = False
            use_latent_diffusion = False
            use_integrated_diffusion = False
            use_unified_diffusion = False

    # Define fixed set of scalar hyperparameters for CSV logging
    # (excludes complex objects: tasks, train_loaders, test_loaders, device)
    hp_columns = [
        "epochs", "latent_dim", "lr_sleep", "lr_awake", "vae_dim", "vae_layers",
        "conf_formula", "mask_left", "mask_right",
        "new_old_weight_start", "new_old_weight_end",
        "bias_r", "bias_l", "dominant_hemi",
        "sector_loss_lambda", "diversity_oversampling",
        "split_mode", "sws_epochs", "rem_epochs", "sleep_cycles",
        "over_sampling", "class_prototype", "gen_temp_left", "gen_temp_right",
        "patience", "epoch_length", "stop_if_below",
        "augment_max_rotate", "augment_min_scale", "augment_max_scale",
        "num_classes", "vae_struct", "static_epochs", "max_epochs",
        "input_size", "loss_type", "use_sigmoid",
        "dataset_name", "joint_training", "resnet_path", "feature_layer", "pretrain_tasks",
        "cfg_scale", "sample_steps", "use_log_normal", "freeze_classifier_sleep", "feature_noise_std",
        "free_bits", "max_beta", "beta_gamma"
    ]
    
    # Capture hyperparameter values (using locals)
    # We build this dict after input_size is set but loss_type/use_sigmoid come later,
    # so we'll build the row lazily inside log_accuracy
    hp_values_snapshot = {
        "epochs": epochs, "latent_dim": latent_dim, "lr_sleep": lr_sleep, "lr_awake": lr_awake,
        "vae_dim": vae_dim, "vae_layers": vae_layers, "conf_formula": conf_formula,
        "mask_left": mask_left, "mask_right": mask_right,
        "new_old_weight_start": new_old_weight_start, "new_old_weight_end": new_old_weight_end,
        "bias_r": bias_r, "bias_l": bias_l, "dominant_hemi": dominant_hemi,
        "sector_loss_lambda": sector_loss_lambda, "diversity_oversampling": diversity_oversampling,
        "split_mode": split_mode, "sws_epochs": sws_epochs, "rem_epochs": rem_epochs,
        "sleep_cycles": sleep_cycles, "over_sampling": over_sampling, "class_prototype": class_prototype,
        "gen_temp_left": gen_temp_left, "gen_temp_right": gen_temp_right,
        "patience": patience, "epoch_length": epoch_length, "stop_if_below": stop_if_below,
        "augment_max_rotate": augment_max_rotate, "augment_min_scale": augment_min_scale,
        "augment_max_scale": augment_max_scale, "num_classes": num_classes, "vae_struct": vae_struct,
        "static_epochs": static_epochs, "max_epochs": max_epochs, "input_size": input_size,
        "dataset_name": dataset_name, "joint_training": joint_training, "resnet_path": resnet_path,
        "feature_layer": featuregen_layer, "pretrain_tasks": pretrain_tasks,
        "cfg_scale": cfg_scale, "sample_steps": sample_steps, "use_log_normal": use_log_normal,
        "freeze_classifier_sleep": freeze_classifier_sleep, "feature_noise_std": feature_noise_std,
        "free_bits": free_bits, "max_beta": max_beta, "beta_gamma": beta_gamma
    }

    def log_accuracy(task_label, results):
        import csv
        import os
        os.makedirs(os.path.dirname(accuracy_path), exist_ok=True)
        file_exists = os.path.isfile(accuracy_path)
        
        # Calculate model sizes (parameter counts)
        # Note: for DiffusionAEC, count both UNet and ClassifierHead.
        def _count_hemi_params(h):
            n = sum(p.numel() for p in h.v.parameters())
            if hasattr(h, 'classifier'):
                n += sum(p.numel() for p in h.classifier.parameters())
            return n
        l_model_size = _count_hemi_params(left_hemi)
        r_model_size = _count_hemi_params(right_hemi)
        
        # Calculate STM sizes
        def get_stm_size(hemi):
            if not hasattr(hemi, 'stm') or hemi.stm is None: return 0
            return sum(len(dl.dataset) for dl in hemi.stm.values() if hasattr(dl, 'dataset'))
        
        l_stm_size = get_stm_size(left_hemi)
        r_stm_size = get_stm_size(right_hemi)

        with open(accuracy_path, 'a', newline='') as f:
            writer = csv.writer(f)
            
            flattened_results = []
            for r in results:
                if isinstance(r, tuple):
                    flattened_results.append(r[0])
                    flattened_results.extend(r[1])
                else:
                    flattened_results.append(r)

            if not file_exists:
                acc_labels = [
                    "joint_accuracy", "joint_l_use", "joint_r_use",
                    "joint_accuracy_sum", "joint_accuracy_mul", "right_accuracy", "left_accuracy",
                    "joint_acc01", "l_use01", "r_use01",
                    "joint_acc23", "l_use23", "r_use23",
                    "joint_acc45", "l_use45", "r_use45",
                    "joint_acc67", "l_use67", "r_use67",
                    "joint_acc89", "l_use89", "r_use89"
                ]
                header = ["l_model_size", "r_model_size", "l_stm_size", "r_stm_size", "dataset", "task_label"] + acc_labels + hp_columns
                writer.writerow(header)
            
            # Update loss_type and use_sigmoid (set after snapshot)
            hp_values_snapshot["loss_type"] = loss_type
            hp_values_snapshot["use_sigmoid"] = use_sigmoid
            
            hp_row = [str(hp_values_snapshot.get(col, "")) for col in hp_columns]
            row = [l_model_size, r_model_size, l_stm_size, r_stm_size, dataset_name, task_label] + flattened_results + hp_row
            writer.writerow(row)

    # Determine loss type
    loss_type = "mse" if dataset_name in ["cifar100_raw", "cifar100", "split_cifar100"] else "bce"
    use_sigmoid = False if dataset_name in ["cifar100_raw", "cifar100", "split_cifar100"] else True
    
    # create memories
    hp_rmem = HyperParams(latent_dim=latent_dim, input_size=input_size, output_size=input_size+num_classes, num_classes=num_classes, embed_dim=0, 
                          epochs=epochs_right if epochs_right is not None else epochs, faux_size=epoch_length, 
                          vae_dim=vae_dim, lr=lr_awake, sector_loss_lambda=sector_loss_lambda, vae_layers=vae_layers, mask=mask_right, 
                          conf_formula=conf_formula, bias=bias_r, new_old_weight_start=new_old_weight_start, new_old_weight_end=new_old_weight_end,
                          vae_struct=vae_struct if 'vae_struct' in locals() else "mlp", loss_type=loss_type, modelsize=modelsize, feature_layer=featuregen_layer,
                          freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std,
                          classifier_hidden=classifier_hidden_right if classifier_hidden_right is not None else classifier_hidden, 
                          classifier_blocks=classifier_blocks_right if classifier_blocks_right is not None else classifier_blocks,
                          decorrelation_lambda=decorrelation_lambda, free_bits=free_bits, max_beta=max_beta, beta_gamma=beta_gamma)
    hp_lmem = HyperParams(latent_dim=latent_dim, input_size=input_size, output_size=input_size+num_classes, num_classes=num_classes, embed_dim=0, 
                          epochs=epochs_left if epochs_left is not None else epochs, faux_size=epoch_length, 
                          vae_dim=vae_dim, lr=lr_awake, sector_loss_lambda=sector_loss_lambda, vae_layers=vae_layers, mask=mask_left, 
                          conf_formula=conf_formula, bias=bias_l, new_old_weight_start=new_old_weight_start, new_old_weight_end=new_old_weight_end,
                          vae_struct=vae_struct if 'vae_struct' in locals() else "mlp", loss_type=loss_type, modelsize=modelsize, feature_layer=featuregen_layer,
                          freeze_classifier_sleep=freeze_classifier_sleep, feature_noise_std=feature_noise_std,
                          classifier_hidden=classifier_hidden_left if classifier_hidden_left is not None else classifier_hidden, 
                          classifier_blocks=classifier_blocks_left if classifier_blocks_left is not None else classifier_blocks,
                          decorrelation_lambda=decorrelation_lambda, free_bits=free_bits, max_beta=max_beta, beta_gamma=beta_gamma)

    hp_rmem.pretrain_tasks = pretrain_tasks
    hp_rmem.cfg_scale = cfg_scale
    hp_rmem.sample_steps = sample_steps
    hp_rmem.use_log_normal = use_log_normal

    hp_lmem.pretrain_tasks = pretrain_tasks
    hp_lmem.cfg_scale = cfg_scale
    hp_lmem.sample_steps = sample_steps
    hp_lmem.use_log_normal = use_log_normal

    # Create the two hemispheres

    if use_unified_diffusion:
        left_hemi = UnifiedDiffusionAEC(device, hp_lmem, name="LeftUnifiedDiffusionAEC", DEBUG=debug)
        right_hemi = UnifiedDiffusionAEC(device, hp_rmem, name="RightUnifiedDiffusionAEC", DEBUG=debug)
    elif use_integrated_diffusion:
        right_hemi = IntegratedDiffusionAEC(device=device, hyperparams=hp_rmem, name="[right_hemi]")
        left_hemi = IntegratedDiffusionAEC(device=device, hyperparams=hp_lmem, name="[left_hemi]")
    elif use_diffusion:
        right_hemi = DiffusionAEC(device=device, hyperparams=hp_rmem, name="[right_hemi]")
        left_hemi = DiffusionAEC(device=device, hyperparams=hp_lmem, name="[left_hemi]")
    elif use_latent_diffusion:
        if hp_rmem.vae_struct == "latent_diffusion":
            hp_rmem.vae_struct = "resnet18"
            hp_lmem.vae_struct = "resnet18"
        right_hemi = LatentDiffusionAEC(device=device, hyperparams=hp_rmem, name="[right_hemi]")
        left_hemi = LatentDiffusionAEC(device=device, hyperparams=hp_lmem, name="[left_hemi]")
    else:
        right_hemi = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi]", use_sigmoid=use_sigmoid, pretrained=pretrained)
        left_hemi = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi]", use_sigmoid=use_sigmoid, pretrained=pretrained)
    right_hemi.gen_temp, left_hemi.gen_temp = gen_temp_right, gen_temp_left
    right_hemi.conf_centroid, left_hemi.conf_centroid = mid_conf_centroid_right, mid_conf_centroid_left
    right_hemi.source_weights, left_hemi.source_weights = source_weights_right, source_weights_left
    # Count parameters (for DiffusionAEC, include both UNet and ClassifierHead)
    def _count_params(hemi):
        n = sum(p.numel() for p in hemi.v.parameters())
        if hasattr(hemi, 'classifier'):
            n += sum(p.numel() for p in hemi.classifier.parameters())
        return n
    print(ts(), f"created right and left hemispheres containing {_count_params(right_hemi)} and {_count_params(left_hemi)} parameters respectively")

    # Initialize shared resources
    if dataset_name == 'cifar100' and input_size == 512:
        print(ts(), "Calling load_resnet_model to initialize 512D feature extractor...")
        load_resnet_model(device, checkpoint_dir=checkpoint_path, resnet_path=resnet_path)
        print(ts(), "load_resnet_model returned.")

    # Checkpoint logic
    checkpoint_dir = checkpoint_path
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path_template = os.path.join(checkpoint_dir, f"checkpoint_{dataset_name}_{vae_struct}_task{{}}.pth")

    def serialize_stm(stm_dict):
        if stm_dict is None: return None
        serialized = {}
        for key, loader in stm_dict.items():
            if hasattr(loader, 'dataset') and isinstance(loader.dataset, TensorDataset):
                # Save just the tensors
                serialized[key] = {
                    'tensors': [t for t in loader.dataset.tensors], # List of tensors
                    'batch_size': loader.batch_size
                    # Random state not strictly saved here, but re-shuffling happens on load
                }
        return serialized

    # Helper to deserialize STM
    def deserialize_stm(serialized_dict):
        if serialized_dict is None: return None
        stm_dict = {}
        for key, data in serialized_dict.items():
            dataset = TensorDataset(*data['tensors'])
            loader = DataLoader(dataset, batch_size=data['batch_size'], shuffle=True)
            stm_dict[key] = loader
        return stm_dict

    if resume:
        # Find latest checkpoint for THIS dataset AND model structure
        import glob
        checkpoints = glob.glob(os.path.join(checkpoint_dir, f"checkpoint_{dataset_name}_{vae_struct}_task*.pth"))
        
        # Backward compatibility check: if no new-style checkpoint, look for old one
        if not checkpoints:
            checkpoints = glob.glob(os.path.join(checkpoint_dir, f"checkpoint_{dataset_name}_task*.pth"))
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=os.path.getctime)
            print(ts(), f"Resuming from checkpoint: {latest_checkpoint}")
            print(ts(), "Loading checkpoint from disk...")
            checkpoint = torch.load(latest_checkpoint, map_location=device)
            print(ts(), "Checkpoint loaded. Restoring model state (strict=False for flexibility)...")
            left_hemi.v.load_state_dict(checkpoint['left_hemi_state_dict'], strict=False)
            right_hemi.v.load_state_dict(checkpoint['right_hemi_state_dict'], strict=False)
            left_hemi.trained_classes = checkpoint['left_trained_classes']
            right_hemi.trained_classes = checkpoint['right_trained_classes']
            
            completed_tasks = checkpoint['completed_tasks']
            # New fields for granularity
            phase = checkpoint.get('phase', None)
            sleep_cycle = checkpoint.get('sleep_cycle', None)
            
            # Load STM
            print(ts(), "Deserializing STM...")
            if 'left_stm' in checkpoint:
                print(ts(), "Restoring left STM...")
                left_hemi.stm = deserialize_stm(checkpoint['left_stm'])
            if 'right_stm' in checkpoint:
                print(ts(), "Restoring right STM...")
                right_hemi.stm = deserialize_stm(checkpoint['right_stm'])
            print(ts(), "STM deserialization complete.")
            
            if phase:
                print(ts(), f"Resumed state: task {completed_tasks} at phase '{phase}' (cycle {sleep_cycle if sleep_cycle is not None else 'N/A'}).")
            else:
                print(ts(), f"Resumed state: completed {completed_tasks} tasks.")

            # Ensure layers are frozen for ResNet models on resume if past pre-training
            if completed_tasks >= pretrain_tasks:
                if use_resnet_featuregen or use_resnet50_featuregen or use_class_informed_resnet:
                    print(ts(), "Ensuring early layers are frozen for ResNet-based model on resume...")
                    left_hemi.v.freeze_early_layers() if hasattr(left_hemi.v, 'freeze_early_layers') else None
                    right_hemi.v.freeze_early_layers() if hasattr(right_hemi.v, 'freeze_early_layers') else None
                    # Rebuild optimizers to respect frozen status
                    left_hemi.ov = optim.Adam(filter(lambda p: p.requires_grad, left_hemi.v.parameters()), lr=lr_awake, betas=(hp_lmem.b1, hp_lmem.b2))
                    right_hemi.ov = optim.Adam(filter(lambda p: p.requires_grad, right_hemi.v.parameters()), lr=lr_awake, betas=(hp_rmem.b1, hp_rmem.b2))
        else:
            print(ts(), "No checkpoint found. Starting from scratch.")
            completed_tasks = 0
            phase = None
            sleep_cycle = None
    else:
        completed_tasks = 0
        phase = None
        sleep_cycle = None

    def save_checkpoint(task_idx, phase=None, sleep_cycle=None):
        if no_checkpoints:
            return
        suffix = f"_{phase}" if phase else ""
        if sleep_cycle is not None:
            suffix += f"_cycle{sleep_cycle}"
            
        path = checkpoint_path_template.format(f"{task_idx}{suffix}")
        print(ts(), f"Saving checkpoint to {path}")
        
        state = {
            'completed_tasks': task_idx,
            'phase': phase,
            'sleep_cycle': sleep_cycle,
            'left_hemi_state_dict': left_hemi.v.state_dict(),
            'right_hemi_state_dict': right_hemi.v.state_dict(),
            'left_trained_classes': left_hemi.trained_classes,
            'right_trained_classes': right_hemi.trained_classes,
            'left_stm': serialize_stm(left_hemi.stm),
            'right_stm': serialize_stm(right_hemi.stm)
        }
        
        torch.save(state, path)


    left_ref_mu = None
    right_ref_mu = None
    ref_imgs = None

    # Track current task count for progress reporting and scheduling
    task_num = completed_tasks
    taskid = ""
    class_set = []
    ref_imgs = None

    # task 1 (or tasks 1..N): pre-train
    if completed_tasks < pretrain_tasks or phase in ["pretrain_resnet", "pretrain_awake_right", "pretrain_awake_left", "pretrain_sws", "pretrain_rem"]:
        # Determine total classes for pre-training
        pretrain_class_set = []
        pretrain_task_label = ""
        pretrain_loaders_list = []
        pretrain_test_loaders_list = []
        
        for i in range(pretrain_tasks):
            pretrain_task_label += tasks[i][0]
            pretrain_class_set.extend(tasks[i][1])
            pretrain_loaders_list.append(train_loaders[tasks[i][0]])
            pretrain_test_loaders_list.append(test_loaders[tasks[i][0]])
            
        print(ts(), f"Pre-training on {pretrain_tasks} tasks ({len(pretrain_class_set)} classes: {pretrain_task_label})...")

        if use_resnet_featuregen or use_resnet50_featuregen or use_class_informed_resnet:
            if phase is None:
                print(ts(), f"[{vae_struct}] Pre-training ResNet stem on {pretrain_tasks} tasks...")
                
                # 1. Create a specialized ResNet for CIFAR-100 pre-training
                class StemPretrainer(nn.Module):
                    def __init__(self, encoder, fc_in, num_classes):
                        super().__init__()
                        self.encoder_conv1 = encoder.encoder_conv1
                        self.encoder_bn1   = encoder.encoder_bn1
                        self.encoder_relu  = encoder.encoder_relu
                        self.encoder_layer1 = encoder.encoder_layer1
                        self.encoder_layer2 = encoder.encoder_layer2
                        self.encoder_layer3 = encoder.encoder_layer3
                        self.encoder_layer4 = encoder.encoder_layer4
                        self.pool = nn.AdaptiveAvgPool2d((1, 1))
                        self.fc = nn.Linear(fc_in, num_classes)
                    def forward(self, x):
                        x = x.view(-1, 3, 32, 32)
                        x = self.encoder_relu(self.encoder_bn1(self.encoder_conv1(x)))
                        x = self.encoder_layer1(x)
                        x = self.encoder_layer2(x)
                        x = self.encoder_layer3(x)
                        x = self.encoder_layer4(x)
                        x = self.pool(x).flatten(1)
                        return self.fc(x)

                if pretrain_dataset == "cifar10":
                    import torchvision
                    import torchvision.transforms as transforms
                    print(ts(), "Loading CIFAR-10 for stem pre-training...")
                    transform_train = transforms.Compose([
                        transforms.RandomCrop(32, padding=4),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                    ])
                    trainset_c10 = torchvision.datasets.CIFAR10(
                        root='./data', train=True, download=True, transform=transform_train)
                    combined_loader = DataLoader(
                        trainset_c10, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
                    pretrain_class_set = list(range(10))
                else:
                    combined_train_ds = ConcatDataset([dl.dataset for dl in pretrain_loaders_list])
                    combined_loader = DataLoader(combined_train_ds, batch_size=pretrain_loaders_list[0].batch_size, shuffle=True, num_workers=4, pin_memory=True)

                fc_in = 2048 if (use_resnet50_featuregen or use_class_informed_resnet) else left_hemi.v._ch4
                pretrain_net = StemPretrainer(left_hemi.v, fc_in, len(pretrain_class_set))
                pretrain_net.to(device)
                
                optimizer_pre = optim.Adam(pretrain_net.parameters(), lr=lr_awake)
                criterion_pre = nn.CrossEntropyLoss()
                class_to_idx = {c: i for i, c in enumerate(pretrain_class_set)}
                
                pre_epochs = epochs * len(pretrain_class_set) if not static_epochs else epochs
                if max_epochs > 0 and pre_epochs > max_epochs: pre_epochs = max_epochs

                for epoch in range(pre_epochs):
                    pretrain_net.train()
                    total_loss, correct, total = 0, 0, 0
                    for inputs, targets in combined_loader:
                        inputs = inputs.to(device)
                        local_targets = torch.tensor([class_to_idx[c.item()] for c in targets], device=device)
                        optimizer_pre.zero_grad()
                        outputs = pretrain_net(inputs)
                        loss = criterion_pre(outputs, local_targets)
                        loss.backward()
                        optimizer_pre.step()
                        total_loss += loss.item()
                        _, predicted = outputs.max(1)
                        total += targets.size(0)
                        correct += predicted.eq(local_targets).sum().item()
                    if (epoch + 1) % 5 == 0 or epoch == 0:
                        print(ts(), f"  Pretrain Epoch {epoch+1}/{pre_epochs} | Loss: {total_loss/len(combined_loader):.4f} | Acc: {100.*correct/total:.2f}%")

                # Copy state dict except for classifier keys if they are asymmetric
                left_state = left_hemi.v.state_dict()
                filtered_state = {k: v for k, v in left_state.items() if not k.startswith("classifier")}
                right_hemi.v.load_state_dict(filtered_state, strict=False)
                left_hemi.v.freeze_early_layers() if hasattr(left_hemi.v, 'freeze_early_layers') else None
                right_hemi.v.freeze_early_layers() if hasattr(right_hemi.v, 'freeze_early_layers') else None
                left_hemi.ov = optim.Adam(filter(lambda p: p.requires_grad, left_hemi.v.parameters()), lr=lr_awake, betas=(hp_lmem.b1, hp_lmem.b2))
                right_hemi.ov = optim.Adam(filter(lambda p: p.requires_grad, right_hemi.v.parameters()), lr=lr_awake, betas=(hp_rmem.b1, hp_rmem.b2))
                del pretrain_net
                torch.cuda.empty_cache()
                print(ts(), f"[{vae_struct}] Pre-training complete and layers frozen.")
                save_checkpoint(0, phase="pretrain_resnet")

        if pretrain_dataset == "none":
            taskid = pretrain_task_label
            class_set = pretrain_class_set
            task_num = pretrain_tasks
            
            combined_train_ds = ConcatDataset([dl.dataset for dl in pretrain_loaders_list])
            combined_loader = DataLoader(combined_train_ds, batch_size=pretrain_loaders_list[0].batch_size, shuffle=True, num_workers=4, pin_memory=True)
            left_hemi.trainer, right_hemi.trainer = [combined_loader], [combined_loader]
            combined_test_ds = ConcatDataset([dl.dataset for dl in pretrain_test_loaders_list])
            combined_test_loader = DataLoader(combined_test_ds, batch_size=pretrain_test_loaders_list[0].batch_size, shuffle=False, num_workers=4, pin_memory=True)
            testset_tuple = (combined_test_loader, [])

            if phase in [None, "pretrain_resnet"]:
                train(right_hemi, right_hemi.trainer, None, testset_tuple, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=right_hemi.gen_temp, 
                      over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale,
                      sample_dir=os.path.join(results_path, f'diffusion_samples/{vae_struct}_{right_hemi.hp.input_size}_{latent_dim}z_{class_prototype}stm'), task_num=task_num)
                right_hemi.stm = find_weak_balanced(right_hemi, [right_hemi.trainer[0]], num_results=class_prototype, quiet=be_quiet, mid_conf_centroid=right_hemi.conf_centroid, 
                                                    diversity_oversampling=diversity_oversampling)    
                save_checkpoint(0, phase="pretrain_awake_right")

            if phase in [None, "pretrain_resnet", "pretrain_awake_right"]:
                torch.cuda.empty_cache()
                gc.collect()
                left_newtask = combined_loader
                train(left_hemi, left_hemi.trainer, None, testset_tuple, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, 
                      over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale,
                      sample_dir=os.path.join(results_path, f'diffusion_samples/{vae_struct}_{left_hemi.hp.input_size}_{latent_dim}z_{class_prototype}stm'), task_num=task_num)
                left_hemi.stm = find_weak_balanced(left_hemi, [left_newtask], num_results=class_prototype, quiet=be_quiet, mid_conf_centroid=left_hemi.conf_centroid, 
                                                   diversity_oversampling=diversity_oversampling)    
                save_checkpoint(0, phase="pretrain_awake_left")

            # report results
            joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
            joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
            joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
            joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
            joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
            joint_accuracy = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="conf")
            joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="sum")
            joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="mul")
            right_accuracy = calc_accuracy(right_hemi, combined_test_loader)
            left_accuracy = calc_accuracy(left_hemi, combined_test_loader)
            print(ts(), "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
            log_accuracy(taskid + "_presleep", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])

            # sleep mode
            if sleep_cycles>0:
                dominant, submissive = right_hemi, left_hemi
                for param_group in right_hemi.ov.param_groups: param_group['lr'] = lr_sleep
                for param_group in left_hemi.ov.param_groups: param_group['lr'] = lr_sleep
                
                for cycle in range(sleep_cycles):
                    if sws_epochs>0:
                        if phase in [None, "pretrain_resnet", "pretrain_awake_right", "pretrain_awake_left"] or (phase=="pretrain_rem" and sleep_cycle < cycle) or (phase=="pretrain_sws" and sleep_cycle < cycle):
                            # ... SWS logic ...
                            if isinstance(dominant, DiffusionAEC): dominant_copy = type(dominant)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
                            else: dominant_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
                            dominant_copy.trained_classes = dominant.trained_classes
                            dominant_copy.v.load_state_dict(dominant.v.state_dict())
                            dominant.hp.epochs=sws_epochs
                            dominant.hp.faux_size = len(dominant.stm["mid_conf_correct"])
                            train(dominant, [dominant.stm["mid_conf_correct"], dominant_copy], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, 
                                  generator_temperature=gen_temp_left, over_sampling=over_sampling, source_weights=[.156, 1], augment_max_rotate=augment_max_rotate, 
                                  augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)

                            if isinstance(submissive, DiffusionAEC): submissive_copy = type(submissive)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
                            else: submissive_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
                            submissive_copy.trained_classes = submissive.trained_classes
                            submissive_copy.v.load_state_dict(submissive.v.state_dict())
                            submissive.hp.epochs=sws_epochs
                            submissive.hp.faux_size = len(submissive.stm["mid_conf_correct"])
                            train(submissive, [submissive.stm["mid_conf_correct"], submissive_copy], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, 
                                  fast=True, generator_temperature=gen_temp_left, over_sampling=over_sampling, source_weights=[.156, 1], augment_max_rotate=augment_max_rotate, 
                                  augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)
                            del submissive_copy
                            del dominant_copy

                            joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
                            joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
                            joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
                            joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
                            joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
                            joint_accuracy = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="conf")
                            joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="sum")
                            joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="mul")
                            right_accuracy = calc_accuracy(right_hemi, combined_test_loader)
                            left_accuracy = calc_accuracy(left_hemi, combined_test_loader)
                            print(ts(), "(post SWS)", cycle, "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
                            log_accuracy(taskid + "_sws", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])
                            
                            save_checkpoint(0, phase="pretrain_sws", sleep_cycle=cycle)

                    if rem_epochs>0:
                        if phase in [None, "pretrain_resnet", "pretrain_awake_right", "pretrain_awake_left", "pretrain_sws"] or (phase=="pretrain_sws" and sleep_cycle == cycle) or (phase=="pretrain_rem" and sleep_cycle < cycle):
                            # ... REM logic ...
                            if isinstance(dominant, DiffusionAEC): dominant_copy = type(dominant)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
                            else: dominant_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
                            dominant_copy.trained_classes = dominant.trained_classes
                            dominant_copy.v.load_state_dict(dominant.v.state_dict())
                            dominant.hp.epochs = rem_epochs
                            if isinstance(submissive, DiffusionAEC): submissive_copy = type(submissive)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
                            else: submissive_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
                            submissive_copy.trained_classes = submissive.trained_classes
                            submissive_copy.v.load_state_dict(submissive.v.state_dict())
                            submissive.hp.epochs = rem_epochs

                            if dominant.source_weights[2] > 0 or dominant.source_weights[3] > 0:
                                train(dominant, [dominant_copy, submissive_copy, submissive.stm["mid_conf_correct"]], None, None, source_weights=[1, 1, 0.156], 
                                      trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, 
                                      augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)
                            else:
                                train(dominant, [dominant_copy, submissive_copy], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, 
                                      quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, 
                                      augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)

                            if submissive.source_weights[2] > 0 or submissive.source_weights[3] > 0:
                                train(submissive, [submissive_copy, dominant_copy, dominant.stm["mid_conf_correct"]], None, None, source_weights=[1, 1, 0.156], 
                                      trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, 
                                      augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)
                            else:
                                train(submissive, [submissive_copy, dominant_copy], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, 
                                      quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, 
                                      augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, use_log_normal=use_log_normal, is_sleep=True)
                            del submissive_copy
                            del dominant_copy

                            joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
                            joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
                            joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
                            joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
                            joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
                            joint_accuracy = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="conf")
                            joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="sum")
                            joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], combined_test_loader, mode="mul")
                            right_accuracy = calc_accuracy(right_hemi, combined_test_loader)
                            left_accuracy = calc_accuracy(left_hemi, combined_test_loader)
                            print(ts(), "(post REM)", cycle, "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
                            log_accuracy(taskid + "_postsleep", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])

                            save_checkpoint(0, phase="pretrain_rem", sleep_cycle=cycle)

                for param_group in right_hemi.ov.param_groups: param_group['lr'] = lr_awake
                for param_group in left_hemi.ov.param_groups: param_group['lr'] = lr_awake

            completed_tasks = pretrain_tasks
            phase = None # Reset phase after completing pre-training
            save_checkpoint(completed_tasks)

        # Capture reference latents for Feature Drift
        try:
            left_hemi.v.eval()
            right_hemi.v.eval()
            drift_iter = iter(test_loaders[tasks[0][0]])
            b_imgs, _ = next(drift_iter)
            ref_imgs = b_imgs.to(device)
            if input_size == 512 and ref_imgs[0].numel() == 3072:
                ref_imgs = get_resnet_features(ref_imgs.view(-1, 3, 32, 32), device)
            elif use_dinov2_featuregen and ref_imgs[0].numel() == 3072:
                ref_imgs = get_dinov2_features(ref_imgs.view(-1, 3, 32, 32), device)
            elif use_simclr_featuregen and ref_imgs[0].numel() == 3072:
                ref_imgs = get_simclr_features(ref_imgs.view(-1, 3, 32, 32), device)
            with torch.no_grad():
                l_mu, _ = left_hemi.encode(ref_imgs)
                r_mu, _ = right_hemi.encode(ref_imgs)
            left_ref_mu = l_mu.detach()
            right_ref_mu = r_mu.detach()
        except Exception as e:
            print("Drift tracking setup failed:", e)
        finally:
            left_hemi.v.train()
            right_hemi.v.train()

        # ── ResNet FeatureGen: freeze early layers after task 1 ────────────
        # We do this AFTER task 1 training so the feature extractor is fully
        # trained, then lock it to prevent representational drift on task 2+.
        if use_resnet_featuregen:
            for hemi in [left_hemi, right_hemi]:
                if hasattr(hemi.v, 'freeze_early_layers'):
                    hemi.v.freeze_early_layers()
                    # Rebuild optimizer to skip frozen parameters
                    trainable = [p for p in hemi.v.parameters() if p.requires_grad]
                    hemi.ov = torch.optim.Adam(trainable, lr=hemi.hp.lr, betas=(hemi.hp.b1, hemi.hp.b2))
            print(ts(), "[ResNetFeatureGen] Early encoder layers frozen before task 2+.")
    
    # Ensure state is correct for resuming or continuing
    if completed_tasks > 0:
        # Reconstruct accumulated state up to completed_tasks
        taskid = ""
        class_set = []
        for i in range(completed_tasks):
            taskid += tasks[i][0]
            class_set += tasks[i][1]
        task_num = completed_tasks
        
        # Restore trainer state to point to last completed task loader
        # This is required for the loop to access dominant.trainer[0] as "last_dom_train"
        last_task_label = tasks[completed_tasks-1][0]
        if last_task_label in train_loaders:
            left_hemi.trainer = [train_loaders[last_task_label]]
            right_hemi.trainer = [train_loaders[last_task_label]]
            
        # Note: left_hemi and right_hemi trained_classes are already loaded from checkpoint
        # ── ResNet FeatureGen: re-freeze if resuming from checkpoint ─────────
        if use_resnet_featuregen and completed_tasks >= 1:
            for hemi in [left_hemi, right_hemi]:
                if hasattr(hemi.v, 'freeze_early_layers'):
                    hemi.v.freeze_early_layers()
                    trainable = [p for p in hemi.v.parameters() if p.requires_grad]
                    hemi.ov = torch.optim.Adam(trainable, lr=hemi.hp.lr, betas=(hemi.hp.b1, hemi.hp.b2))
            print(ts(), "[ResNetFeatureGen] Early encoder layers re-frozen after checkpoint resume.")
    else:
        # For completed_tasks == 0, initialize stm dictionaries to prevent KeyErrors on task index 0
        v_size = left_hemi.hp.input_size
        empty_dataset = TensorDataset(torch.empty(0, v_size), torch.empty(0, dtype=torch.long))
        empty_loader = DataLoader(empty_dataset, batch_size=left_hemi.hp.batch_size, shuffle=False)
        left_hemi.stm = {"mid_conf_correct": empty_loader}
        right_hemi.stm = {"mid_conf_correct": empty_loader}

    # task 2+
    for task_idx, task in enumerate(tasks[completed_tasks:], start=completed_tasks):
        print(ts(), f"Processing task {task[0]} (index {task_idx})")


        torch.cuda.empty_cache() 
        gc.collect()

        task_num += 1
        lasttaskid = taskid
        newtask = task[0]
        taskid = taskid + task[0]
        class_set = class_set + task[1]
        
        # Forward Transfer: test on the new task BEFORE training
        if phase is None:
            try:
                joint_accuracy_zeroshot = calc_accuracy([left_hemi, right_hemi], test_loaders[newtask], mode="conf")
                log_accuracy(f"{newtask}_zeroshot", [joint_accuracy_zeroshot, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                print(ts(), "[TASK]", newtask, "ZERO-SHOT ACCURACY BEFORE TRAINING:", joint_accuracy_zeroshot)
            except Exception as e:
                print("Zeroshot eval failed:", e)
            save_checkpoint(task_idx, phase="zeroshot")
        
        # split into two datasets
        if split_mode=="test":
            if isinstance(right_hemi, DiffusionAEC):
                right_copy = type(right_hemi)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
            else:
                right_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
            right_copy.hp.epochs = 1
            right_copy.trained_classes = right_hemi.trained_classes
            right_copy.v.load_state_dict(right_hemi.v.state_dict())
            if isinstance(left_hemi, DiffusionAEC):
                left_copy = type(left_hemi)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
            else:
                left_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
            left_copy.trained_classes = left_hemi.trained_classes
            left_copy.v.load_state_dict(left_hemi.v.state_dict())
            left_copy.hp.epochs = 1

            train(left_copy, [train_loaders[newtask], left_hemi], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, 
                  generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, 
                  augment_max_scale=augment_max_scale)
            train(right_copy, [train_loaders[newtask], right_hemi], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, 
                  generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, 
                  augment_max_scale=augment_max_scale)
            
            right_newtask, left_newtask = sort_by_confidence(right_copy, right_copy, train_loaders[newtask])

            del left_copy
            del right_copy

        right_newtask, left_newtask = train_loaders[newtask], train_loaders[newtask]

        right_hemi.hp.epochs = (epochs_right if epochs_right is not None else epochs) * len(class_set)
        left_hemi.hp.epochs = (epochs_left if epochs_left is not None else epochs) * len(class_set)
        
        max_epochs_r = max_epochs_right if max_epochs_right is not None else max_epochs
        max_epochs_l = max_epochs_left if max_epochs_left is not None else max_epochs

        if max_epochs_r is not None and max_epochs_r > 0:
            if right_hemi.hp.epochs > max_epochs_r: right_hemi.hp.epochs = max_epochs_r
        if max_epochs_l is not None and max_epochs_l > 0:
            if left_hemi.hp.epochs > max_epochs_l: left_hemi.hp.epochs = max_epochs_l
        
        testset_tuple = (test_loaders[taskid], [test_loaders[tasks[i][0]] for i in range(task_idx)])

        if dominant_hemi == "auto":
            # calc accuracy of new task for each hemisphere, to determine dominance
            right_loss, left_loss = calc_reconstruction_loss(right_hemi, train_loaders[newtask]), calc_reconstruction_loss(left_hemi, train_loaders[newtask])
            print(ts(), "pretrain loss for", newtask, right_hemi.name, "=", f"{right_loss:.5f}", ";", left_hemi.name, "=", f"{left_loss:.5f}")
            dominant, submissive = (right_hemi,left_hemi) if left_loss>right_loss else (left_hemi,right_hemi)
        elif dominant_hemi == "left":
            dominant, submissive = (left_hemi,right_hemi)
        elif dominant_hemi == "right":
            dominant, submissive = (right_hemi, left_hemi)
        else: # "alternate"
            dominant, submissive = (right_hemi, left_hemi) if task_num % 2 == 0 else (left_hemi,right_hemi)

        # train dominant hemisphere first
        last_dom_train = dominant.trainer[0] if (getattr(dominant, 'trainer', None) and len(dominant.trainer) > 0) else None
        if phase in [None, "zeroshot"]:
            if isinstance(dominant, DiffusionAEC):
                dominant_copy = type(dominant)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
            else:
                dominant_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
            dominant_copy.trained_classes = dominant.trained_classes
            dominant_copy.v.load_state_dict(dominant.v.state_dict())
            dominant.trainer = [right_newtask, submissive, submissive.stm["mid_conf_correct"], dominant.stm["mid_conf_correct"], dominant_copy] 
            #print(ts(), "dominant STM sample count:", len(dominant.stm["mid_conf_correct"].dataset), "; variance:", torch.var(next(iter(dominant.stm["mid_conf_correct"]))[0]).item())

            train(dominant, dominant.trainer, None, testset_tuple, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=dominant.gen_temp, over_sampling=over_sampling, source_weights=dominant.source_weights, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, remove_from_ancillary_sources=task[1], sample_dir=os.path.join(results_path, f'diffusion_samples/{vae_struct}_{dominant.hp.input_size}_{latent_dim}z_{class_prototype}stm'), task_num=task_num)
            
            stm_sources = []
            if stm_sources_right[0] == 1: stm_sources.append(train_loaders[newtask])
            if last_dom_train is not None and stm_sources_right[1] == 1: stm_sources.append(last_dom_train)
            if stm_sources_right[2] == 1: stm_sources.append(dominant.stm["mid_conf_correct"])
            if stm_sources_right[3] == 1: stm_sources.append(submissive.stm["mid_conf_correct"])
            if stm_sources_right[4] == 1: stm_sources.append(submissive)
            dominant.stm = find_weak_balanced(dominant, stm_sources, num_results=class_prototype, quiet=be_quiet, mid_conf_centroid=dominant.conf_centroid, diversity_oversampling=diversity_oversampling)
            del dominant_copy
            save_checkpoint(task_idx, phase="awake_dominant")

        # train submissive hemisphere next
        last_sub_train = submissive.trainer[0] if (getattr(submissive, 'trainer', None) and len(submissive.trainer) > 0) else None
        if phase in [None, "zeroshot", "awake_dominant"]:
            if isinstance(submissive, DiffusionAEC):
                submissive_copy = type(submissive)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
            else:
                submissive_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
            submissive_copy.trained_classes = submissive.trained_classes
            submissive_copy.v.load_state_dict(submissive.v.state_dict())
            submissive.trainer = [left_newtask, dominant, dominant.stm["mid_conf_correct"], submissive.stm["mid_conf_correct"], submissive_copy] 
            #print(ts(), "submissive STM sample count:", len(submissive.stm["mid_conf_correct"].dataset), "; variance:", torch.var(next(iter(submissive.stm["mid_conf_correct"]))[0]).item())

            train(submissive, submissive.trainer, None, testset_tuple, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=gen_temp_left, over_sampling=over_sampling, source_weights=submissive.source_weights, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, remove_from_ancillary_sources=task[1], sample_dir=os.path.join(results_path, f'diffusion_samples/{vae_struct}_{submissive.hp.input_size}_{latent_dim}z_{class_prototype}stm'), task_num=task_num)
            
            stm_sources = []
            if stm_sources_left[0] == 1: stm_sources.append(train_loaders[newtask])
            if last_sub_train is not None and stm_sources_left[1] == 1: stm_sources.append(last_sub_train)
            if stm_sources_left[2] == 1: stm_sources.append(submissive.stm["mid_conf_correct"])
            if stm_sources_left[3] == 1: stm_sources.append(dominant.stm["mid_conf_correct"])
            if stm_sources_left[4] == 1: stm_sources.append(dominant)
            submissive.stm = find_weak_balanced(submissive, stm_sources, num_results=class_prototype, quiet=be_quiet, mid_conf_centroid=submissive.conf_centroid, diversity_oversampling=diversity_oversampling)
            del submissive_copy
            save_checkpoint(task_idx, phase="awake_submissive")

        # Log presleep accuracy
        joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
        joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
        joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
        joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
        joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
        joint_accuracy = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="conf")
        joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="sum")
        joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="mul")
        right_accuracy = calc_accuracy(right_hemi, test_loaders[taskid])
        left_accuracy = calc_accuracy(left_hemi, test_loaders[taskid])
        print(ts(), "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
        log_accuracy(taskid + "_presleep", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])

        if sleep_cycles>0:

            dom_centroid = dominant.conf_centroid
            sub_centroid = submissive.conf_centroid
            for param_group in right_hemi.ov.param_groups:
                param_group['lr'] = lr_sleep
            for param_group in left_hemi.ov.param_groups:
                param_group['lr'] = lr_sleep
            
            for cycle in range(sleep_cycles):

                if sws_epochs>0:
                    if phase in [None, "zeroshot", "awake_dominant", "awake_submissive"] or (phase=="rem" and sleep_cycle < cycle) or (phase=="sws" and sleep_cycle < cycle):
                        # sws: each ltm retrains on its stm
                        if isinstance(dominant, DiffusionAEC):
                            dominant_copy = type(dominant)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
                        else:
                            dominant_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
                        dominant_copy.trained_classes = dominant.trained_classes
                        dominant_copy.v.load_state_dict(dominant.v.state_dict())
                        dominant.hp.epochs=sws_epochs
                        dominant.hp.faux_size = len(dominant.stm["mid_conf_correct"])
                        train(dominant, [dominant.stm["mid_conf_correct"], dominant_copy], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=gen_temp_left, over_sampling=over_sampling, source_weights=[.156, 1], augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)

                        if isinstance(submissive, DiffusionAEC):
                            submissive_copy = type(submissive)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
                        else:
                            submissive_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
                        submissive_copy.trained_classes = submissive.trained_classes
                        submissive_copy.v.load_state_dict(submissive.v.state_dict())
                        submissive.hp.epochs=sws_epochs
                        submissive.hp.faux_size = len(submissive.stm["mid_conf_correct"])
                        train(submissive, [submissive.stm["mid_conf_correct"], submissive_copy], None, None, trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=gen_temp_left, over_sampling=over_sampling, source_weights=[.156, 1], augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)

                        del submissive_copy
                        del dominant_copy

                        joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
                        joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
                        joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
                        joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
                        joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
                        joint_accuracy = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="conf")
                        joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="sum")
                        joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="mul")
                        right_accuracy = calc_accuracy(right_hemi, test_loaders[taskid])
                        left_accuracy = calc_accuracy(left_hemi, test_loaders[taskid])
                        print(ts(), "(post SWS)", cycle, "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
                        log_accuracy(taskid + "_sws", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])

                        save_checkpoint(task_idx, phase="sws", sleep_cycle=cycle)

                if rem_epochs>0:
                    if phase in [None, "zeroshot", "awake_dominant", "awake_submissive", "sws"] or (phase=="sws" and sleep_cycle == cycle) or (phase=="rem" and sleep_cycle < cycle):
                        # rems: train on contralateral ltm, update stm
                        if isinstance(dominant, DiffusionAEC):
                            dominant_copy = type(dominant)(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]")
                        else:
                            dominant_copy = AEC(device=device, hyperparams=hp_rmem, name="[right_hemi_copy]", pretrained=pretrained)
                        dominant_copy.trained_classes = dominant.trained_classes
                        dominant_copy.v.load_state_dict(dominant.v.state_dict())
                        dominant.hp.epochs=rem_epochs
                        if isinstance(submissive, DiffusionAEC):
                            submissive_copy = type(submissive)(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]")
                        else:
                            submissive_copy = AEC(device=device, hyperparams=hp_lmem, name="[left_hemi_copy]", pretrained=pretrained)
                        submissive_copy.trained_classes = submissive.trained_classes
                        submissive_copy.v.load_state_dict(submissive.v.state_dict())
                        submissive.hp.epochs=rem_epochs
                        
                        if dominant.source_weights[2] > 0 or dominant.source_weights[3] > 0:
                            train(dominant, [dominant_copy, submissive_copy, submissive.stm["mid_conf_correct"]], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)
                        else:
                            train(dominant, [dominant_copy, submissive_copy], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)

                        if submissive.source_weights[2] > 0 or submissive.source_weights[3] > 0:
                            train(submissive, [submissive_copy, dominant_copy, dominant.stm["mid_conf_correct"]], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)
                        else:
                            train(submissive, [submissive_copy, dominant_copy], None, None, source_weights=[1, 1, 0.156], trained_classes=class_set, patience=patience, quiet=be_quiet, fast=True, generator_temperature=left_hemi.gen_temp, over_sampling=over_sampling, augment_max_rotate=augment_max_rotate, augment_min_scale=augment_min_scale, augment_max_scale=augment_max_scale, is_sleep=True)

                        del submissive_copy
                        del dominant_copy

                        joint_accuracy01 = calc_accuracy([left_hemi, right_hemi], test_loaders["01"], mode="conf") if "01" in test_loaders else -1
                        joint_accuracy23 = calc_accuracy([left_hemi, right_hemi], test_loaders["23"], mode="conf") if "23" in test_loaders else -1
                        joint_accuracy45 = calc_accuracy([left_hemi, right_hemi], test_loaders["45"], mode="conf") if "45" in test_loaders else -1
                        joint_accuracy67 = calc_accuracy([left_hemi, right_hemi], test_loaders["67"], mode="conf") if "67" in test_loaders else -1
                        joint_accuracy89 = calc_accuracy([left_hemi, right_hemi], test_loaders["89"], mode="conf") if "89" in test_loaders else -1
                        joint_accuracy = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="conf")
                        joint_accuracy_sum = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="sum")
                        joint_accuracy_mul = calc_accuracy([left_hemi, right_hemi], test_loaders[taskid], mode="mul")
                        right_accuracy = calc_accuracy(right_hemi, test_loaders[taskid])
                        left_accuracy = calc_accuracy(left_hemi, test_loaders[taskid])
                        print(ts(), "(post REM)", cycle, "[TASK]", taskid, "TOTAL ACCURACY:", joint_accuracy, "---------------------------------", left_accuracy, right_accuracy, joint_accuracy_sum, joint_accuracy_mul)
                        log_accuracy(taskid + "_postsleep", [joint_accuracy, joint_accuracy_sum, joint_accuracy_mul, right_accuracy, left_accuracy, joint_accuracy01, joint_accuracy23, joint_accuracy45, joint_accuracy67, joint_accuracy89])

                        save_checkpoint(task_idx, phase="rem", sleep_cycle=cycle)
            
            for param_group in right_hemi.ov.param_groups:
                param_group['lr'] = lr_awake
            for param_group in left_hemi.ov.param_groups:
                param_group['lr'] = lr_awake

        if left_ref_mu is not None and right_ref_mu is not None:
            try:
                left_hemi.eval_mode()
                right_hemi.eval_mode()
                with torch.no_grad():
                    l_mu, _ = left_hemi.encode(ref_imgs)
                    r_mu, _ = right_hemi.encode(ref_imgs)
                left_drift = F.mse_loss(l_mu, left_ref_mu).item()
                right_drift = F.mse_loss(r_mu, right_ref_mu).item()
                log_accuracy(f"{taskid}_drift", [left_drift, right_drift, 0, 0, 0, 0, 0, 0, 0, 0])
            except Exception as e:
                print("Drift logging failed:", e)
            finally:
                left_hemi.v.train()
                right_hemi.v.train()
                
        completed_tasks = task_idx + 1
        phase = None # Reset phase after completing task
        save_checkpoint(completed_tasks)
        
    print(ts(), "concluded.")