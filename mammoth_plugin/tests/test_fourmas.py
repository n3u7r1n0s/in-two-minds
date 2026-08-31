import sys
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

# Ensure mammoth_plugin and models can be imported
current_dir = os.path.dirname(os.path.abspath(__file__))
plugin_dir = os.path.dirname(current_dir)
if plugin_dir not in sys.path:
    sys.path.insert(0, plugin_dir)

import types

# Mock MAMMOTH dependencies when running standalone tests outside the MAMMOTH repository
if 'backbone' not in sys.modules:
    backbone_mod = types.ModuleType('backbone')
    resnet_mod = types.ModuleType('backbone.ResNetBlock')
    resnet_mod.resnet18 = lambda nclasses=10, nf=64: nn.Sequential(nn.Flatten(), nn.Linear(784, nclasses))
    backbone_mod.ResNetBlock = resnet_mod
    sys.modules['backbone'] = backbone_mod
    sys.modules['backbone.ResNetBlock'] = resnet_mod

if 'models.utils.continual_model' not in sys.modules:
    models_utils = sys.modules.get('models.utils', types.ModuleType('models.utils'))
    cm_mod = types.ModuleType('models.utils.continual_model')
    
    class ContinualModel(nn.Module):
        def __init__(self, backbone, loss, args, transform, dataset=None):
            super().__init__()
            self.net = backbone
            self.loss = loss
            self.args = args
            self.transform = transform
            self.dataset = dataset
            self.current_task = 0
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.num_classes = getattr(self.dataset, 'N_CLASSES', getattr(self.dataset, 'num_classes', 10))
            self.N_CLASSES = self.num_classes
            self.n_tasks = getattr(self.dataset, 'N_TASKS', getattr(self.dataset, 'n_tasks', 5))
            self.N_TASKS = self.n_tasks
            
        def get_optimizer(self, params=None, lr=None):
            return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
            
    cm_mod.ContinualModel = ContinualModel
    models_utils.continual_model = cm_mod
    sys.modules['models.utils'] = models_utils
    sys.modules['models.utils.continual_model'] = cm_mod

if 'utils.args' not in sys.modules:
    utils_mod = sys.modules.get('utils', types.ModuleType('utils'))
    args_mod = types.ModuleType('utils.args')
    def add_rehearsal_args(parser):
        parser.add_argument('--buffer_size', type=int, required=True, help='Buffer size')
        parser.add_argument('--minibatch_size', type=int, default=None, help='Minibatch size')
    args_mod.add_rehearsal_args = add_rehearsal_args
    utils_mod.args = args_mod
    sys.modules['utils'] = utils_mod
    sys.modules['utils.args'] = args_mod

if 'utils.buffer' not in sys.modules:
    utils_mod = sys.modules.get('utils', types.ModuleType('utils'))
    buf_mod = types.ModuleType('utils.buffer')
    class Buffer:
        def __init__(self, buffer_size, device, **kwargs):
            self.buffer_size = buffer_size
            self.device = device
            self.num_seen_examples = 0
            self.examples = None
            self.labels = None
        def is_empty(self): return True
        def __len__(self): return 0
        def add_data(self, examples, labels=None, **kwargs): pass
        def get_data(self, size, **kwargs):
            return (torch.empty(0), torch.empty(0, dtype=torch.long))
    buf_mod.Buffer = Buffer
    utils_mod.buffer = buf_mod
    sys.modules['utils.buffer'] = buf_mod

# Mock dataset and backbone for testing FourMAS without requiring full MAMMOTH setup
class MockDataset:
    NAME = 'seq-mnist'
    SIZE = (1, 28, 28)
    N_CLASSES = 10
    N_TASKS = 5
    SETTING = 'class-il'
    
    def __init__(self, num_classes=10):
        self.num_classes = num_classes
        self.N_CLASSES = num_classes
        self.N_TASKS = 5
        self.train_loader = []

    def get_offsets(self, task):
        return (task * 2, (task + 1) * 2)

class MockBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))

from models.fourmas import FourMAS, SimpleVAE, ResNetFeatureGenVAE, EnsembleWrapper

def create_mock_args():
    parser = argparse.ArgumentParser()
    parser = FourMAS.get_parser(parser)
    args = parser.parse_args(['--buffer_size', '100'])
    args.buffer_size = 100
    args.minibatch_size = 16
    args.batch_size = 16
    args.n_epochs = 1
    args.sws_epochs = 1
    args.rem_epochs = 1
    args.sleep_cycles = 1
    args.latent_dim = 16
    args.vae_dim = 128
    args.optimizer = 'adam'
    args.lr = 0.001
    return args


def test_fourmas_parser():
    """Test that get_parser registers all standard and added CLI options."""
    parser = argparse.ArgumentParser()
    parser = FourMAS.get_parser(parser)
    args = parser.parse_args(['--buffer_size', '100'])

    # Check registered options
    assert hasattr(args, 'free_bits')
    assert hasattr(args, 'max_beta')
    assert hasattr(args, 'beta_gamma')
    assert hasattr(args, 'lr_sleep_factor')
    assert hasattr(args, 'lr_right')
    assert hasattr(args, 'soft_replay_weight')
    assert hasattr(args, 'sample_selection_strategy')
    assert hasattr(args, 'supcon_weight')
    assert hasattr(args, 'lh_freeze')
    assert hasattr(args, 'bss_mode')
    assert hasattr(args, 'gen_temp_left')
    assert hasattr(args, 'gen_temp_right')
    assert hasattr(args, 'bias_left')
    assert hasattr(args, 'bias_right')


def test_simple_vae_forward_and_loss():
    """Test SimpleVAE encoding, decoding, forward pass, and VAE loss."""
    vae = SimpleVAE(input_size=784, num_classes=10, latent_dim=16, vae_dim=128)
    x = torch.randn(8, 784)
    recon, mu, logvar = vae(x)
    
    assert recon.shape == (8, 784 + 10)
    assert mu.shape == (8, 16)
    assert logvar.shape == (8, 16)

    logits = vae.classifier(x)
    assert logits.shape == (8, 10)


def test_fourmas_vae_loss_and_decorrelation():
    """Test FourMAS _vae_loss computation including free bits and decorrelation penalty."""
    args = create_mock_args()
    args.decorrelation_lambda = 0.5
    args.free_bits = 2.0
    args.max_beta = 10.0
    args.beta_gamma = 0.9

    dataset = MockDataset()
    backbone = MockBackbone()
    model = FourMAS(backbone, nn.CrossEntropyLoss(), args, None, dataset)

    recon = torch.randn(8, 784 + 10)
    target = torch.randn(8, 784 + 10)
    mu = torch.randn(8, 16)
    logvar = torch.randn(8, 16)

    loss = model._vae_loss(recon, target, mu, logvar, epoch=1)
    assert loss.shape == torch.Size([])
    assert not torch.isnan(loss)


def test_fourmas_generate_replay_and_centroids():
    """Test FourMAS _generate_replay with class balancing and mid-confidence centroids."""
    args = create_mock_args()
    args.class_balanced_replay = True
    args.mid_conf_centroid_left = 0.5
    args.oversample_factor = 2

    dataset = MockDataset()
    backbone = MockBackbone()
    model = FourMAS(backbone, nn.CrossEntropyLoss(), args, None, dataset)
    model._trained_classes = [0, 1, 2]

    imgs, probs = model._generate_replay(model.net_left, temperature=1.0, num_samples=12)
    assert imgs.shape[0] == 12
    assert probs.shape[0] == 12
    assert probs.shape[1] == 10


def test_fourmas_create_weighted_minibatch():
    """Test FourMAS _create_weighted_minibatch with replacement and class-age bias."""
    args = create_mock_args()
    dataset = MockDataset()
    backbone = MockBackbone()
    model = FourMAS(backbone, nn.CrossEntropyLoss(), args, None, dataset)
    model._trained_classes = [0, 1]

    comb_x = torch.randn(6, 784)
    comb_y = torch.zeros(6, 10)
    comb_y[:3, 0] = 1.0
    comb_y[3:, 1] = 1.0

    batch_x, batch_y = model._create_weighted_minibatch(comb_x, comb_y, bias_mode='old', target_size=10)
    assert batch_x.shape[0] == 10
    assert batch_y.shape[0] == 10


def test_fourmas_observe_awake():
    """Test FourMAS observe step (awake phase iteration)."""
    args = create_mock_args()
    dataset = MockDataset()
    backbone = MockBackbone()
    model = FourMAS(backbone, nn.CrossEntropyLoss(), args, None, dataset)

    inputs = torch.randn(16, 1, 28, 28)
    labels = torch.randint(0, 2, (16,))
    not_aug_inputs = inputs.clone()

    loss = model.observe(inputs, labels, not_aug_inputs)
    assert not np.isnan(loss)
    assert loss >= 0.0


def test_fourmas_sws_and_rem_sleep():
    """Test FourMAS SWS and REM sleep consolidation phases with noise and classifier freezing."""
    args = create_mock_args()
    args.sws_epochs = 1
    args.rem_epochs = 1
    args.feature_noise_std = 0.05
    args.freeze_classifier_sleep = True

    dataset = MockDataset()
    backbone = MockBackbone()
    model = FourMAS(backbone, nn.CrossEntropyLoss(), args, None, dataset)
    model._trained_classes = [0, 1]

    # Populate buffer with dummy data
    model.buffer_left.add_data(examples=torch.randn(10, 1, 28, 28), labels=torch.randint(0, 2, (10,)))
    model.buffer_right.add_data(examples=torch.randn(10, 1, 28, 28), labels=torch.randint(0, 2, (10,)))

    left_copy = model.net_left
    right_copy = model.net_right

    # Run SWS sleep
    model._sws_sleep(model.net_left, model.opt_left, left_copy, model.buffer_left, bias_mode='none')
    # Run REM sleep
    model._rem_sleep(model.net_left, model.opt_left, left_copy, right_copy, model.buffer_right, bias_mode='old')
