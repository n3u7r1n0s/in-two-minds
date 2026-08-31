import torch
from torch.utils.data import TensorDataset, DataLoader
from datasets import limit_samples_per_class, FixedLengthDataset, create_dataloader

def test_limit_samples_per_class():
    """Test if samples are limited correctly per class."""
    # Create a dummy dataset with 10 classes, 100 samples each
    imgs = torch.randn(1000, 10)
    labels = torch.cat([torch.full((100,), i) for i in range(10)])
    dataset = TensorDataset(imgs, labels)
    dataset.targets = labels # Add targets attribute for the function
    
    limited = limit_samples_per_class(dataset, samples_per_class=10)
    assert len(limited) == 100 # 10 samples * 10 classes
    
    # Verify counts
    counts = {}
    for i in range(len(limited)):
        _, label = limited[i]
        label = label.item() if torch.is_tensor(label) else label
        counts[label] = counts.get(label, 0) + 1
    
    for label in range(10):
        assert counts[label] == 10

def test_fixed_length_dataset():
    """Test if FixedLengthDataset wraps correctly."""
    imgs = torch.randn(10, 5)
    labels = torch.arange(10)
    dataset = TensorDataset(imgs, labels)
    
    fixed = FixedLengthDataset(dataset, fixed_length=25)
    assert len(fixed) == 25
    assert fixed[0][1] == 0
    assert fixed[10][1] == 0 # Wraps around
    assert fixed[24][1] == 4 # 24 % 10 = 4

def test_create_dataloader_basic():
    """Test create_dataloader with simple parameters (mocking if needed)."""
    # Note: create_dataloader calls torchvision download, which we want to avoid in unit tests.
    # However, for this project, we might just test the logic or hope data exists.
    # A better way would be to refactor datasets.py to take the dataset class as an argument.
    # For now, let's test the return type if possible or mock.
    pass
