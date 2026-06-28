"""
Datasets Module

Provides functions to load and prepare dataloaders (Split-MNIST, Split-Fashion-MNIST) for the Class-IL scenario.
"""

import numpy as np
import torch
import torchvision
import os
from torch.utils.data import DataLoader, Subset, Dataset
from collections import defaultdict
import torchvision.transforms as transforms
#from torchvision.transforms import v2 as transforms_v2
from helper import ts

CIFAR100_MEAN = [0.5071, 0.4867, 0.4408]
CIFAR100_STD = [0.2675, 0.2565, 0.2761]

def safe_load(filename):
    """Load previously generated datasets."""
    try:
        return torch.load(filename, weights_only=False)
    except FileNotFoundError:
        print(ts(), f"File {filename} not found")
        return None
    except Exception as e:
        print(ts(), f"Error loading {filename}: {e}")
        return None


def limit_samples_per_class(dataset, samples_per_class=1000):
    """
    Limit the number of samples for each class in a dataset.
    
    Args:
        dataset: The original PyTorch dataset
        samples_per_class: Maximum number of samples to keep per class
        
    Returns:
        A Subset of the original dataset with limited samples per class.
    """
    # Get all labels
    if hasattr(dataset, 'targets'):
        labels = dataset.targets
    elif hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'targets'):
        # Handle Subset - use indices to map back to original targets
        full_labels = dataset.dataset.targets
        labels = [full_labels[i] for i in dataset.indices]
    elif hasattr(dataset, 'labels'):
        labels = dataset.labels
    else:
        # If labels aren't directly accessible, iterate through dataset (SLOW)
        labels = [dataset[i][1] for i in range(len(dataset))]
    
    # Group indices by class
    class_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        key = label.item() if torch.is_tensor(label) else label
        class_indices[key].append(idx)
    
    # Sample indices for each class
    selected_indices = []
    for class_label, indices in class_indices.items():
        if len(indices) >= samples_per_class:
            # Randomly sample if more samples available
            sampled = np.random.choice(indices, samples_per_class, replace=False)
        else:
            # Use all available samples if fewer than requested
            sampled = indices
        selected_indices.extend(sampled)
    
    # Create subset
    return Subset(dataset, selected_indices)


class FixedLengthDataset(Dataset):
    """Wrapper dataset that ensures a fixed length by repeating samples."""
    
    def __init__(self, dataset, fixed_length):
        """
        Initialize the wrapper.

        Args:
            dataset: The original dataset to wrap
            fixed_length: The fixed length of the new dataset
        """
        self.dataset = dataset
        self.fixed_length = fixed_length
        self.orig_length = len(dataset)
    
    def __len__(self):
        return self.fixed_length
    
    def __getitem__(self, idx):
        # Wrap around the original dataset if idx is beyond its length
        return self.dataset[idx % self.orig_length]
    

def create_dataloader(classes, dataset, batch_size=64, max_samples_per_class=0, train=True, shuffle=True, num_workers=2, preloaded_dataset=None, data_path="./data"):
    """Generate a dataloader containing a subset of dataset classes."""
    transform = transforms.Compose([transforms.ToTensor()])

    if preloaded_dataset is not None:
        all_classes = preloaded_dataset
    elif dataset == "mnist":
        all_classes = torchvision.datasets.MNIST(root=data_path, train=train, download=True, transform=transform)
    elif dataset == "fmnist":
        all_classes = torchvision.datasets.FashionMNIST(root=data_path, train=train, download=True, transform=transform)
    else: # dataset == "cifar100" or "cifar100_raw":
        all_classes = torchvision.datasets.CIFAR100(root=data_path, train=train, download=True, transform=transform)

    if train and max_samples_per_class>0: all_classes = limit_samples_per_class(all_classes, samples_per_class=max_samples_per_class)

    if not isinstance(classes, list): classes = [classes]  # Convert to list if a single class is provided
    
    # Optimize index finding to avoid loading every image
    if hasattr(all_classes, 'targets'):
        indices = [i for i, label in enumerate(all_classes.targets) if label in classes]
    elif hasattr(all_classes, 'dataset') and hasattr(all_classes.dataset, 'targets'):
        # Handle Subset
        indices = [i for i in range(len(all_classes)) if all_classes.dataset.targets[all_classes.indices[i]] in classes]
    elif hasattr(all_classes, 'labels'): # Handle some other dataset types if needed
        indices = [i for i, label in enumerate(all_classes.labels) if label in classes]
    else:
        # Fallback to slow method if targets/labels not directly accessible
        indices = [i for i, (_, label) in enumerate(all_classes) if label in classes] # type: ignore
        
    subset = Subset(all_classes, indices)

    # Set a virtual length of 60k samples for all training datasets, to match the synthetic sample datasets.
    if train: subset = FixedLengthDataset(subset, fixed_length=60000)
    
    return DataLoader(
        subset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None
    )


def create_sets(name, batch_size, max_samples_per_class, data_path="./data"):
    """Create dataloaders for each Class-IL task iteration."""
    train_loaders, test_loaders = {}, {}
    transform = transforms.Compose([transforms.ToTensor()])
    
    if name in ["cifar100", "cifar100_raw"]:
        # Standard CIFAR-100 augmentation
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
        ])

        # Preload datasets to avoid repeated loading/integrity checks
        print(ts(), "Preloading CIFAR-100 training set...")
        full_train_set = torchvision.datasets.CIFAR100(root=data_path, train=True, download=True, transform=transform_train)
        print(ts(), "Preloading CIFAR-100 test set...")
        full_test_set = torchvision.datasets.CIFAR100(root=data_path, train=False, download=True, transform=transform_test)

        # Create 50 tasks, 2 classes each
        prev_subset = ""
        prev_class_set = []
        for i in range(50):
            subset = f"{i*2}{i*2+1}"
            class_set = [i*2, i*2+1]
            prev_subset += subset
            prev_class_set += class_set
            train_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=True, preloaded_dataset=full_train_set, data_path=data_path)
            test_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=False, preloaded_dataset=full_test_set, data_path=data_path)
            train_loaders[prev_subset] = create_dataloader(classes=prev_class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=True, preloaded_dataset=full_train_set, data_path=data_path)
            test_loaders[prev_subset] = create_dataloader(classes=prev_class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=False, preloaded_dataset=full_test_set, data_path=data_path)
    
    elif name == "split_cifar100":
        # Split CIFAR-100: 10 tasks of 10 classes each.
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD),
        ])

        print(ts(), "Preloading CIFAR-100 training set (raw split)...")
        full_train_set = torchvision.datasets.CIFAR100(root=data_path, train=True, download=True, transform=transform_train)
        print(ts(), "Preloading CIFAR-100 test set (raw split)...")
        full_test_set = torchvision.datasets.CIFAR100(root=data_path, train=False, download=True, transform=transform_test)

        # Create 10 tasks, 10 classes each
        prev_subset = ""
        prev_class_set = []
        for i in range(10):
            start_class = i * 10
            end_class = (i + 1) * 10
            subset = f"{start_class}-{end_class-1}"
            class_set = list(range(start_class, end_class))
            
            prev_subset += subset
            prev_class_set += class_set
            
            train_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=True, preloaded_dataset=full_train_set, data_path=data_path)
            test_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=False, preloaded_dataset=full_test_set, data_path=data_path)
            
            train_loaders[prev_subset] = create_dataloader(classes=prev_class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=True, preloaded_dataset=full_train_set, data_path=data_path)
            test_loaders[prev_subset] = create_dataloader(classes=prev_class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=False, preloaded_dataset=full_test_set, data_path=data_path)
    
    else:
        # MNIST / Fashion-MNIST tasks
        for subset in ["01", "23", "45", "67", "89", "0123", "012345", "01234567", "0123456789"]:
            class_set = [int(d) for d in subset]
            train_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=True, data_path=data_path)
            test_loaders[subset] = create_dataloader(classes=class_set, batch_size=batch_size, dataset=name, max_samples_per_class=max_samples_per_class, train=False, data_path=data_path)

    print(ts(), f"{len(train_loaders)} training loaders created; {len(test_loaders)} test loaders created.")
    return train_loaders, test_loaders


def load_dataset(name, batch_size=128, max_samples_per_class=None, data_path="./data"):
    """
    Load a dataset by name.
    
    Args:
        name (str):                     Name of the dataset to load: 'mnist', 'fmnist', or 'cifar100'.
        batch_size (int):               Batch size for returned dataloaders.
        max_samples_per_class (int):    Constrain samples for each class (or None for no constraint).
        data_path (str):                Path to store/load data.
    
    Returns:
        tuple: Two dataloaders: first for training, second for testing.
    
    Raises:
        ValueError: If dataset name is not recognised.
    """

    # Validate input parameters.
    datasets = ["mnist", "fmnist", "cifar100", "cifar100_raw", "split_cifar100"]
    if name not in datasets:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(datasets)}")
    if batch_size<1:
        raise ValueError(f"Batch-size must be a positive integer, received: {batch_size}")
    if max_samples_per_class is None: max_samples_per_class = 0
    if max_samples_per_class < 0:
        raise ValueError(f"Max-samples-per-class must be zero (for no max) or a positive integer, received: {max_samples_per_class}")
    
    # Dataset text definition.
    setlabel = f"ds={name}_bs={batch_size}_ms={max_samples_per_class}"

    # Use provided data path
    subfolder = data_path
    try:
        os.makedirs(subfolder, exist_ok=True)
    except Exception as e:
        print(ts(), f"Error creating data directory {subfolder}: {e}")
        # If we can't create the directory, we might fail later, but let's proceed and see if we can read at least? 
        # Actually usually better to fail fast or print error.
        raise e

    # Load previously generated datasets, if they exist.
    dataset_pt = os.path.join(subfolder, f"hfreplay_{setlabel}.pt")
    data = safe_load(dataset_pt)
    if data is not None:
        print(ts(), f"loading previously generated data for {setlabel} from {dataset_pt}")
        train_loaders, test_loaders = data["train_loaders"], data["test_loaders"]
    else:
        # Generate dataset loaders.
        print(ts(), f"generating new data for {setlabel} in {subfolder}")
        train_loaders, test_loaders = create_sets(name, batch_size, max_samples_per_class, data_path=subfolder)
        try:
            torch.save({"train_loaders": train_loaders, "test_loaders": test_loaders}, dataset_pt)
        except Exception as e:
            print(ts(), f"Warning: Custom dataset file could not be saved to {dataset_pt}: {e}")

    return train_loaders, test_loaders


def list_available_datasets():
    """Return list of available dataset names."""
    return ["mnist", "fmnist", "cifar100", "cifar100_raw", "split_cifar100"]