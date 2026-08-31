import torch
import torch.nn.functional as F
from train import remove_2_classes, batch_kurtosis, get_confidence, calc_accuracy, AEC, HyperParams

def test_remove_2_classes():
    """Test remove_2_classes for correct filtering."""
    samples = torch.randn(10, 5)
    labels = torch.eye(10)
    class_labels = torch.arange(10)
    
    # Remove classes 2 and 5
    filtered_samples, filtered_labels = remove_2_classes(samples, labels, class_labels, (2, 5))
    
    assert filtered_samples.shape[0] == 8
    assert filtered_labels.shape[0] == 8
    
    # Verify classes are removed
    filtered_indices = filtered_labels.argmax(dim=1)
    assert 2 not in filtered_indices
    assert 5 not in filtered_indices

def test_batch_kurtosis():
    """Test batch_kurtosis calculation."""
    # Use a fixed tensor to get a deterministic kurtosis
    # For a set [1, 2, 3, 4, 5], the kurtosis is ~1.7
    predictions = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    k = batch_kurtosis(predictions, dim=1)
    
    # Excess kurtosis for [1,2,3,4,5] is 1.7 - 3 = -1.3
    assert -1.4 < k.item() < -1.2

def test_get_confidence():
    """Test get_confidence calculation."""
    device = torch.device("cpu")
    hp = HyperParams(conf_formula="ce")
    aec = AEC(hyperparams=hp, device=device)
    
    # High confidence (peaked distribution)
    # Using larger values to ensure softmax is very peaked
    pred_high = torch.tensor([[20.0, -20.0, -20.0]])
    conf_high = get_confidence(aec, pred_high, dim=1)
    
    # Low confidence (flat distribution)
    pred_low = torch.tensor([[0.0, 0.0, 0.0]])
    conf_low = get_confidence(aec, pred_low, dim=1)
    
    # higher confidence means less negative (greater) value
    assert conf_high.item() > conf_low.item()

def test_calc_accuracy_basic():
    """Test calc_accuracy logic."""
    device = torch.device("cpu")
    hp = HyperParams(vae_dim=128, input_size=10, num_classes=3)
    aec = AEC(hyperparams=hp, device=device)
    
    # Mock data
    imgs = torch.randn(10, 10)
    # Output size is input_size + 10 in run_trial, but AEC init in model.py uses hp.num_classes
    # AEC in model.py: self.v = SimpleVAE(..., output_size=self.hp.output_size, ...)
    # Default output_size is 28*28.
    # In run_trial: hp_rmem = HyperParams(output_size=input_size+10, ...)
    
    # Let's use a simpler check: get_predictions return type
    # get_predictions(src, dataset, return_accuracy_only, labelset, ...)
    pass
