"""
4MAS (4 Module Awake/Sleep) — Mammoth Integration

Reference:
    Benjamin Smith, Gideon Kowadlo, Levin Kuhlmann.
    "In Two Minds About Continual Learning: Exploring Hemispheric
    Redundancy and Specialisation in Neural Models."

Architecture:
    Two mildly asymmetric VAE hemispheres (LTMs), each with a replay
    buffer (STM).  Awake phase interleaves new-task data with STM and
    generative replay.  Between tasks a sleep phase (SWS + REM)
    consolidates memories via intra- and cross-hemispheric replay.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import os
import logging
from backbone.ResNetBlock import resnet18
from argparse import ArgumentParser

from models.utils.continual_model import ContinualModel
import torchvision.models as models
from torchvision.models.resnet import BasicBlock
from utils.args import add_rehearsal_args
from utils.buffer import Buffer


# ---------------------------------------------------------------------------
#  SimpleVAE — autoassociative generative classifier
# ---------------------------------------------------------------------------

class SimpleVAE(nn.Module):
    """
    Variational Auto-Encoder whose reconstruction target is the
    concatenation of the input and a one-hot class vector.

    Output shape: (batch, input_size + num_classes)
    """

    def __init__(self, input_size: int, num_classes: int,
                 latent_dim: int = 16, vae_dim: int = 400,
                 use_sigmoid: bool = True):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.use_sigmoid = use_sigmoid
        output_size = input_size + num_classes

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, vae_dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(vae_dim, vae_dim // 2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(vae_dim // 2, vae_dim // 4), nn.ReLU(), nn.Dropout(0.1),
        )
        self.fc_mu = nn.Linear(vae_dim // 4, latent_dim)
        self.fc_logvar = nn.Linear(vae_dim // 4, latent_dim)

        # Decoder
        dec_layers = [
            nn.Linear(latent_dim, vae_dim // 4), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(vae_dim // 4, vae_dim // 2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(vae_dim // 2, vae_dim), nn.ReLU(), nn.Dropout(0.1),
        ]
        if use_sigmoid:
            dec_layers += [nn.Linear(vae_dim, output_size), nn.Sigmoid()]
        else:
            dec_layers += [nn.Linear(vae_dim, output_size)]
        self.decoder = nn.Sequential(*dec_layers)

    def classifier(self, x):
        """Standard classification path (from pixels)."""
        mu, _ = self.encode(x)
        recon = self.decode(mu)
        return recon[:, self.input_size:]

    def encode(self, x):
        h = self.encoder(x.view(x.size(0), -1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def get_logits(self, x):
        """Extract class logits from the reconstruction output."""
        recon, _, _ = self.forward(x)
        return recon[:, self.input_size:]

    @torch.no_grad()
    def generate(self, num_samples: int, temperature: float = 1.0,
                 device=None):
        """Sample from the prior and decode."""
        dev = device or next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, device=dev) * temperature
        return self.decode(z)


# ---------------------------------------------------------------------------
#  EnsembleWrapper — confidence-based dual-hemisphere evaluator
# ---------------------------------------------------------------------------

class EnsembleWrapper(nn.Module):
    """
    Wraps two SimpleVAE hemispheres behind a single forward() that
    returns standard (batch, num_classes) logits via confidence-based
    per-sample selection.

    Satisfies the Mammoth evaluation contract:
        model.net.eval()  /  model.net.training  /  model.net(x)
    """

    def __init__(self, net_left: SimpleVAE, net_right: SimpleVAE,
                 num_classes: int):
        super().__init__()
        self.net_left = net_left
        self.net_right = net_right
        self.num_classes = num_classes

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)

        recon_l, _, _ = self.net_left(x_flat)
        recon_r, _, _ = self.net_right(x_flat)

        logits_l = recon_l[:, self.net_left.input_size:]
        logits_r = recon_r[:, self.net_right.input_size:]

        # Confidence = negative cross-entropy of the argmax prediction
        conf_l = self._confidence(logits_l)
        conf_r = self._confidence(logits_r)

        use_right = (conf_r > conf_l).unsqueeze(1)
        return torch.where(use_right, logits_r, logits_l)

    @staticmethod
    def _confidence(logits):
        """Calculate kurtosis-based confidence (robust to temperature diffuseness)."""
        dim = 1
        mean = torch.mean(logits, dim=dim, keepdim=True)
        var = torch.var(logits, dim=dim, keepdim=True, unbiased=False)
        std = torch.sqrt(var + 1e-8)
        standardized = (logits - mean) / std
        fourth_moment = torch.mean(standardized**4, dim=dim)
        return fourth_moment - 3.0


class ResizeConv2d(nn.Module):
    """Upsampling block using nearest-neighbor resize followed by convolution."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class _ResMLPBlock(nn.Module):
    """Residual MLP block with LayerNorm and GELU."""
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class VectorQuantizer(nn.Module):
    """
    Vector Quantizer module for VQ-VAE using L2-Normalization (cosine similarity)
    to prevent codebook collapse and loss scale explosion.
    """
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        # Initialize randomly on the unit sphere
        self.embedding.weight.data.normal_()
        self.embedding.weight.data = F.normalize(self.embedding.weight.data, p=2, dim=1)
        
    def forward(self, inputs):
        # inputs: (B, D)
        # 1. L2 normalize inputs
        inputs_norm = F.normalize(inputs, p=2, dim=1)
        
        # 2. L2 normalize embedding weights (do not modify in-place to preserve gradient graph)
        embedding_norm = F.normalize(self.embedding.weight, p=2, dim=1)
        
        # 3. Calculate L2 distances on the unit sphere: ||x - e||^2 = 2 - 2 * cos_sim
        distances = (torch.sum(inputs_norm**2, dim=1, keepdim=True) 
                     + torch.sum(embedding_norm**2, dim=1)
                     - 2 * torch.matmul(inputs_norm, embedding_norm.t()))
                     
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize the inputs using normalized weights
        quantized = torch.matmul(encodings, embedding_norm)
        
        # Losses in normalized space
        e_latent_loss = F.mse_loss(quantized.detach(), inputs_norm)
        q_latent_loss = F.mse_loss(quantized, inputs_norm.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # Straight-through estimator
        quantized = inputs_norm + (quantized - inputs_norm).detach()
        
        return quantized, loss, encoding_indices


class ResNetFeatureGenVAE(nn.Module):
    """
    ResNet-18-like VAE/VQ-VAE whose reconstruction target is an *intermediate feature
    vector* (output of encoder_layer2 or encoder_layer3) rather than raw pixels.
    """

    def __init__(self, latent_dim, num_classes=100, feature_layer=2,
                 use_sigmoid=False, pretrained=False, classifier_type='conv',
                 cifar_geometry=True, gen_model_type='vae', num_embeddings=512,
                 commitment_cost=0.25):
        super().__init__()
        assert feature_layer in (2, 3), "feature_layer must be 2 or 3"
        self.latent_dim    = latent_dim
        self.num_classes   = num_classes
        self.feature_layer = feature_layer
        self.use_sigmoid   = use_sigmoid
        self.classifier_type = classifier_type
        self.cifar_geometry = cifar_geometry
        self.gen_model_type = gen_model_type

        # ResNet-18 structure
        ch1, ch2, ch3, ch4 = 64, 128, 256, 512

        if cifar_geometry:
            if feature_layer == 2:
                self.feature_channels = ch2
                self.feature_spatial  = 16
            else:
                self.feature_channels = ch3
                self.feature_spatial  = 8
        else:
            if feature_layer == 2:
                self.feature_channels = ch2
                self.feature_spatial  = 4
            else:
                self.feature_channels = ch3
                self.feature_spatial  = 2

        self.feature_dim = self.feature_channels * self.feature_spatial * self.feature_spatial
        self.input_size = self.feature_dim # for compatibility with EnsembleWrapper

        # Use native ImageNet geometry or CIFAR geometry
        if cifar_geometry:
            self.encoder_conv1  = nn.Conv2d(3, ch1, kernel_size=3, stride=1, padding=1, bias=False)
            self.encoder_bn1    = nn.BatchNorm2d(ch1)
            self.encoder_relu   = nn.ReLU(inplace=True)
            self.encoder_maxpool = nn.Identity()
        else:
            self.encoder_conv1  = nn.Conv2d(3, ch1, kernel_size=7, stride=2, padding=3, bias=False)
            self.encoder_bn1    = nn.BatchNorm2d(ch1)
            self.encoder_relu   = nn.ReLU(inplace=True)
            self.encoder_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.encoder_layer1 = self._make_layer(ch1, ch1, 2, stride=1)
        self.encoder_layer2 = self._make_layer(ch1, ch2, 2, stride=2)
        self.encoder_layer3 = self._make_layer(ch2, ch3, 2, stride=2)
        self.encoder_layer4 = self._make_layer(ch3, ch4, 2, stride=2)
        self.encoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))

        if gen_model_type == 'vqvae':
            self.fc_latent = nn.Linear(ch4, latent_dim)
            self.vector_quantizer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost)
        else:
            self.fc_mu    = nn.Linear(ch4, latent_dim)
            self.fc_logvar = nn.Linear(ch4, latent_dim)

        # -- Decoder: z -> feature_dim --
        fc = self.feature_channels
        self.decoder_input = nn.Linear(latent_dim, fc * self.feature_spatial * self.feature_spatial)

        # No spatial upsampling is needed since we project directly to the target spatial size!
        # Just use standard convolutions to refine the features.
        decoder_layers = [
            nn.Conv2d(fc, fc, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(fc),
            nn.ReLU(inplace=True),
            nn.Conv2d(fc, fc, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(fc),
            nn.ReLU(inplace=True),
        ]
        self.decoder_conv = nn.Sequential(*decoder_layers)
        self.decoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier head
        if classifier_type == 'conv':
            ch3, ch4 = 256, 512
            if self.feature_layer == 2:
                self.classifier_layer3 = self._make_layer(self.feature_channels, ch3, 2, stride=2)
                self.classifier_layer4 = self._make_layer(ch3, ch4, 2, stride=2)
            else:
                self.classifier_layer3 = nn.Identity()
                self.classifier_layer4 = self._make_layer(self.feature_channels, ch4, 2, stride=2)
                
            self.classifier_avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier_head = nn.Linear(ch4, num_classes)
        else:
            self.classifier_head = nn.Linear(self.feature_dim, num_classes)
        
        if pretrained:
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            # Load the pristine ImageNet weights directly into our restored native geometry!
            if not cifar_geometry:
                self.encoder_conv1.load_state_dict(backbone.conv1.state_dict())
            self.encoder_bn1.load_state_dict(backbone.bn1.state_dict())
            self.encoder_layer1.load_state_dict(backbone.layer1.state_dict())
            self.encoder_layer2.load_state_dict(backbone.layer2.state_dict())
            self.encoder_layer3.load_state_dict(backbone.layer3.state_dict())
            self.encoder_layer4.load_state_dict(backbone.layer4.state_dict())
            
            # Pretrain the newly added Convolutional Classifier pathway too!
            if classifier_type == 'conv':
                if self.feature_layer == 2:
                    self.classifier_layer3.load_state_dict(backbone.layer3.state_dict())
                    self.classifier_layer4.load_state_dict(backbone.layer4.state_dict())
                elif self.feature_layer == 3:
                    self.classifier_layer4.load_state_dict(backbone.layer4.state_dict())

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [BasicBlock(in_ch, out_ch, stride=stride, downsample=downsample)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def get_features(self, x):
        h = self.encoder_conv1(x.view(-1, 3, 32, 32))
        h = self.encoder_bn1(h)
        h = self.encoder_relu(h)
        h = self.encoder_maxpool(h)
        h = self.encoder_layer1(h)
        h = self.encoder_layer2(h)
        if self.feature_layer == 3:
            h = self.encoder_layer3(h)
        return h.view(h.size(0), -1)


    def classifier(self, x):
        """Standard classification path (from features)."""
        if self.classifier_type == 'linear':
            return self.classifier_head(x.view(x.size(0), -1))
        h = x.view(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
        h = self.classifier_layer3(h)
        h = self.classifier_layer4(h)
        h = self.classifier_avgpool(h).view(h.size(0), -1)
        return self.classifier_head(h)

    def encode(self, x):
        # Handle raw images vs precomputed features
        if x.dim() == 4 or x.size(1) == 3072:
            h = self.encoder_conv1(x.view(-1, 3, 32, 32))
            h = self.encoder_bn1(h)
            h = self.encoder_relu(h)
            h = self.encoder_maxpool(h)
            h = self.encoder_layer1(h)
            h = self.encoder_layer2(h)
            h = self.encoder_layer3(h)
        else:
            h = x.view(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
            if self.feature_layer == 2:
                h = self.encoder_layer3(h)

        h = self.encoder_layer4(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        if self.gen_model_type == 'vqvae':
            z_e = self.fc_latent(h)
            return z_e, torch.zeros_like(z_e)
        else:
            return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)


    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def generate(self, num_samples, temperature=1.0, device='cpu'):
        """Sample from the latent space/codebook and decode."""
        self.eval()
        with torch.no_grad():
            if self.gen_model_type == 'vqvae':
                indices = torch.randint(0, self.vector_quantizer.num_embeddings, (num_samples,), device=device)
                # Apply normalization to match normalized training representation scale
                z = F.normalize(self.vector_quantizer.embedding(indices), p=2, dim=1)
            else:
                z = torch.randn(num_samples, self.latent_dim).to(device) * temperature
            return self.decode(z)


    def decode(self, z):
        h = self.decoder_input(z).view(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
        h = self.decoder_conv(h)
        feat = h.view(h.size(0), -1)
        
        # Classification
        if self.classifier_type == 'linear':
            logits = self.classifier_head(feat)
        else:
            h_spatial = h.view(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
            h_c = self.classifier_layer3(h_spatial)
            h_c = self.classifier_layer4(h_c)
            h_c = self.classifier_avgpool(h_c).view(h_c.size(0), -1)
            logits = self.classifier_head(h_c)
        
        # REMOVED the sigmoid activation! The CrossEntropy loss expects raw logits during awake phase, 
        # and BCEWithLogitsLoss / BCE can be handled externally or we just use BCE on Sigmoid in loss function.
        # Wait, the VAE uses BCE for reconstruction loss. We will just leave it raw and the VAE loss will clamp it
        # or we can apply Sigmoid in the loss function itself. Actually, BCE expects probabilities.
        # But wait! If we don't sigmoid, BCE will crash if logits are outside 0-1. 
        # Let's keep the Sigmoid ONLY for the feature reconstruction if needed, but wait! We are reconstructing FEATURES,
        # and features are ReLU outputs (0 to infinity). We shouldn't use Sigmoid at all! 
        # We should just use MSE for features.
        
        return torch.cat([feat, logits], dim=1)

    def forward(self, x):
        if self.gen_model_type == 'vqvae':
            z_e, _ = self.encode(x)
            z_q, vq_loss, _ = self.vector_quantizer(z_e)
            recon = self.decode(z_q)
            return recon, z_e, vq_loss
        else:
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar)
            recon = self.decode(z)
            return recon, mu, logvar

    def freeze_early_layers(self):
        layers_to_freeze = [self.encoder_conv1, self.encoder_bn1, self.encoder_layer1, self.encoder_layer2]
        if self.feature_layer == 3:
            layers_to_freeze.append(self.encoder_layer3)
            
        # Freeze the CNN classifier pathway to preserve ImageNet features.
        # This reduces the awake-phase learning to robust Linear Probing!
        if hasattr(self, 'classifier_layer3'):
            layers_to_freeze.append(self.classifier_layer3)
        if hasattr(self, 'classifier_layer4'):
            layers_to_freeze.append(self.classifier_layer4)
            
        for module in layers_to_freeze:
            for param in module.parameters():
                param.requires_grad = False


# ---------------------------------------------------------------------------
#  FourMAS — ContinualModel
# ---------------------------------------------------------------------------

class FourMAS(ContinualModel):
    """4 Module Awake/Sleep continual learning model."""

    NAME = 'fourmas'
    COMPATIBILITY = ['class-il', 'task-il']

    @staticmethod
    def get_parser(parser: ArgumentParser) -> ArgumentParser:
        # Rehearsal arguments (added directly to avoid nested group ValueError)
        parser.add_argument('--buffer_size', type=int, required=True,
                            help='The size of the memory buffer.')
        parser.add_argument('--minibatch_size', type=int,
                            help='The batch size of the memory buffer.')

        # VAE architecture
        parser.add_argument('--vae_dim', type=int, default=400,
                            help='Width of VAE hidden layers.')
        parser.add_argument('--latent_dim', type=int, default=16,
                            help='VAE latent space dimensionality.')
        parser.add_argument('--gen_model_type', type=str, default='vae', choices=['vae', 'vqvae'],
                            help='Generative model type (vae vs vqvae).')
        parser.add_argument('--num_embeddings', type=int, default=512,
                            help='VQ-VAE codebook size.')
        parser.add_argument('--commitment_cost', type=float, default=0.25,
                            help='VQ-VAE commitment cost.')

        # Hemispheric asymmetry
        parser.add_argument('--gen_temp_left', type=float, default=1.0,
                            help='Generator temperature for left hemisphere.')
        parser.add_argument('--gen_temp_right', type=float, default=2.0,
                            help='Generator temperature for right hemisphere.')
        parser.add_argument('--feature_layer', type=int, default=2, choices=[2, 3],
                            help='ResNet layer to tap for feature-space reconstruction.')
        parser.add_argument('--pretrained', action='store_true',
                            help='Initialize ResNet encoder with ImageNet weights.')
        parser.add_argument('--pretrained_weights', type=str, default='',
                            help='Path to custom pretrained ResNet-18 encoder weights (self-supervised).')
        parser.add_argument('--bias_left', type=str, default='old',
                            choices=['none', 'new', 'old'],
                            help='Class age weighting bias for left hemisphere.')
        parser.add_argument('--bias_right', type=str, default='none',
                            choices=['none', 'new', 'old'],
                            help='Class age weighting bias for right hemisphere.')

        # Sleep phase
        parser.add_argument('--sleep_cycles', type=int, default=1,
                            help='Number of SWS+REM cycles between tasks.')
        parser.add_argument('--rem_epochs', type=int, default=150,
                            help='Epochs of REM (cross-hemi) sleep per cycle.')
        parser.add_argument('--sws_epochs', type=int, default=150,
                            help='Epochs of SWS (self-STM) sleep per cycle.')
        parser.add_argument('--debug_metrics', action='store_true',
                            help='Enable extensive diagnostic logging (gradient norms, logit stats).')
        parser.add_argument('--lr_sleep_factor', type=float, default=0.01,
                            help='Sleep LR = awake LR * this factor.')

        # Loss weighting
        parser.add_argument('--new_old_weight_end', type=float, default=10.0,
                            help='Max class-age weight for hemispheric bias.')
        parser.add_argument('--label_boost', type=float, default=100.0,
                            help='Label boost weight in VAE reconstruction loss.')
        parser.add_argument('--label_loss_fn', type=str, default='bce', choices=['bce', 'ce'],
                            help='Loss function for label reconstruction (BCE vs CrossEntropy).')
        parser.add_argument('--classifier_type', type=str, default='conv', choices=['conv', 'linear'],
                            help='Type of classifier head (convolutional vs simple linear).')

        # Replay sizing
        # Stability & Convergence
        parser.add_argument('--warmup_epochs', type=int, default=5,
                            help='Number of warmup epochs for the first task.')
        parser.add_argument('--soft_replay_weight', type=float, default=1.0,
                            help='Weight for soft-label distillation during sleep.')

        # Feature Preservation
        parser.add_argument('--freeze_after_task', type=int, default=0,
                            help='Freeze ResNet early layers after this task index.')
        parser.add_argument('--distill_weight', type=float, default=0.1,
                            help='Weight for cross-hemi feature distillation.')
        parser.add_argument('--pretrain_epochs', type=int, default=0,
                            help='Number of supervised pre-training epochs on Task 0.')
        parser.add_argument('--pretrain_tasks', type=int, default=1,
                            help='Number of tasks to pretrain on before freezing early layers.')
        parser.add_argument('--cifar_geometry', type=int, default=1, choices=[0, 1],
                            help='Use CIFAR-friendly geometry (no maxpool, 3x3 conv1 stride 1).')
        
        # PoC options
        parser.add_argument('--supcon_weight', type=float, default=0.0,
                            help='Weight for online Supervised Contrastive loss in awake phase.')
        parser.add_argument('--lh_freeze', action='store_true',
                            help='Freeze Left Hemisphere early layers from the start (asymmetric anchoring).')
        parser.add_argument('--bss_mode', action='store_true',
                            help='Enable Bilateral Supervised Sleep (BSS) mode.')
        parser.add_argument('--fine_tune_backbone', action='store_true',
                            help='Fine-tune the ResNet backbone layers even when using pre-trained weights instead of freezing.')
        parser.add_argument('--sample_selection_strategy', default='reservoir', type=str,
                            choices=['reservoir', 'lars', 'labrs', 'abs', 'balancoir'],
                            help='Sample selection strategy for the STM buffer.')
        parser.add_argument('--lr_right', type=float, default=None,
                            help='Learning rate for the right hemisphere (defaults to --lr if None).')
        parser.add_argument('--oversample_factor', type=int, default=4,
                            help='Oversampling factor for generative replay generation.')
        parser.add_argument('--class_balanced_replay', action='store_true',
                            help='Ensure synthetic sample class balancing is conducted during confidence selection.')

        # VAE stability / mode collapse prevention
        parser.add_argument('--free_bits', type=float, default=2.0,
                            help='Free bits threshold for KL divergence per dimension.')
        parser.add_argument('--max_beta', type=float, default=20.0,
                            help='Maximum beta value for VAE KL loss weight.')
        parser.add_argument('--beta_gamma', type=float, default=0.95,
                            help='Beta schedule growth rate parameter (gamma).')

        parser.set_defaults(optimizer='sgd', optim_mom=0.9, optim_wd=0.0005, lr=0.01, n_epochs=5)

        return parser

    def __init__(self, backbone, loss, args, transform, dataset):
        super().__init__(backbone, loss, args, transform, dataset)

        input_size = np.prod(self.dataset.SIZE)
        use_sigmoid = True  # BCE-compatible for MNIST-type datasets

        # Build the two hemispheres
        if 'cifar' in self.dataset.NAME:
            self.net_left = ResNetFeatureGenVAE(
                num_classes=self.num_classes, latent_dim=args.latent_dim,
                feature_layer=args.feature_layer, pretrained=args.pretrained,
                use_sigmoid=False, classifier_type=args.classifier_type,
                cifar_geometry=bool(getattr(args, 'cifar_geometry', 1)),
                gen_model_type=getattr(args, 'gen_model_type', 'vae'),
                num_embeddings=getattr(args, 'num_embeddings', 512),
                commitment_cost=getattr(args, 'commitment_cost', 0.25)
            ).to(self.device)
            self.net_right = ResNetFeatureGenVAE(
                num_classes=self.num_classes, latent_dim=args.latent_dim,
                feature_layer=args.feature_layer, pretrained=args.pretrained,
                use_sigmoid=False, classifier_type=args.classifier_type,
                cifar_geometry=bool(getattr(args, 'cifar_geometry', 1)),
                gen_model_type=getattr(args, 'gen_model_type', 'vae'),
                num_embeddings=getattr(args, 'num_embeddings', 512),
                commitment_cost=getattr(args, 'commitment_cost', 0.25)
            ).to(self.device)
            
            if args.pretrained and not getattr(args, 'fine_tune_backbone', False):
                self.net_left.freeze_early_layers()
                if not getattr(args, 'lh_freeze', False):
                    self.net_right.freeze_early_layers()

            if getattr(args, 'pretrained_weights', '') and os.path.isfile(args.pretrained_weights):
                logging.info(f'Loading custom pretrained weights from {args.pretrained_weights}')
                custom_sd = torch.load(args.pretrained_weights, map_location=self.device, weights_only=True)
                # Map encoder_layer3 and encoder_layer4 weights to classifier_layer3 and classifier_layer4
                mapped_sd = {}
                for k, v in custom_sd.items():
                    mapped_sd[k] = v
                    if k.startswith('encoder_layer3.'):
                        new_k = k.replace('encoder_layer3.', 'classifier_layer3.', 1)
                        mapped_sd[new_k] = v
                    elif k.startswith('encoder_layer4.'):
                        new_k = k.replace('encoder_layer4.', 'classifier_layer4.', 1)
                        mapped_sd[new_k] = v
                for net in [self.net_left, self.net_right]:
                    missing, unexpected = net.load_state_dict(mapped_sd, strict=False)
                    logging.info(f'  Loaded: {len(mapped_sd)} keys, missing={len(missing)}, unexpected={len(unexpected)}')
                if not getattr(args, 'fine_tune_backbone', False):
                    self.net_left.freeze_early_layers()
                    if not getattr(args, 'lh_freeze', False):
                        self.net_right.freeze_early_layers()
                
            self._input_size = self.net_left.feature_dim
        else:
            self.net_left = SimpleVAE(
                input_size=input_size, num_classes=self.num_classes,
                latent_dim=args.latent_dim, vae_dim=args.vae_dim,
                use_sigmoid=use_sigmoid
            ).to(self.device)
            self.net_right = SimpleVAE(
                input_size=input_size, num_classes=self.num_classes,
                latent_dim=args.latent_dim, vae_dim=args.vae_dim,
                use_sigmoid=use_sigmoid
            ).to(self.device)
            self._input_size = input_size


        # Replace backbone-based self.net with ensemble wrapper
        self.net = EnsembleWrapper(
            self.net_left, self.net_right, self.num_classes
        ).to(self.device)

        if getattr(args, 'lh_freeze', False) and getattr(args, 'pretrain_epochs', 0) == 0 and not getattr(args, 'fine_tune_backbone', False):
            logging.info('LH Freeze active: Freezing early layers of LH from the start.')
            if hasattr(self.net_left, 'freeze_early_layers'):
                self.net_left.freeze_early_layers()

        # Separate optimizers for each hemisphere (Respecting global optimizer choice)
        lr_left = args.lr
        lr_right = args.lr_right if args.lr_right is not None else args.lr
        if args.optimizer == 'sgd':
            self.opt_left = torch.optim.SGD(filter(lambda p: p.requires_grad, self.net_left.parameters()), 
                                            lr=lr_left, momentum=args.optim_mom, weight_decay=args.optim_wd)
            self.opt_right = torch.optim.SGD(filter(lambda p: p.requires_grad, self.net_right.parameters()), 
                                             lr=lr_right, momentum=args.optim_mom, weight_decay=args.optim_wd)
        else:
            self.opt_left = torch.optim.Adam(filter(lambda p: p.requires_grad, self.net_left.parameters()), lr=lr_left, weight_decay=args.optim_wd)
            self.opt_right = torch.optim.Adam(filter(lambda p: p.requires_grad, self.net_right.parameters()), lr=lr_right, weight_decay=args.optim_wd)

        self.opt = self.opt_left  # Mammoth needs a self.opt

        # Two STM buffers
        stm_strategy = getattr(args, 'sample_selection_strategy', 'reservoir')
        kwargs_left = {}
        kwargs_right = {}
        if stm_strategy == 'abs':
            kwargs_left['dataset'] = dataset
            kwargs_right['dataset'] = dataset
        self.buffer_left = Buffer(args.buffer_size, self.device, sample_selection_strategy=stm_strategy, **kwargs_left)
        self.buffer_right = Buffer(args.buffer_size, self.device, sample_selection_strategy=stm_strategy, **kwargs_right)

        # Internal tracking
        self._trained_classes = []
        self.replay_pool_left = None
        self.replay_pool_right = None

    def end_task(self, dataset):
        # Implement partial freezing to preserve features
        if self.current_task == self.args.freeze_after_task:
            print(f"INFO: Freezing early ResNet layers after Task {self.current_task}")
            for hemi in [self.net_left, self.net_right]:
                # Check for ResNet blocks
                if hasattr(hemi, 'encoder'):
                    if hasattr(hemi.encoder, 'layer1'):
                        for param in hemi.encoder.layer1.parameters():
                            param.requires_grad = False
                    if hasattr(hemi.encoder, 'layer2'):
                        for param in hemi.encoder.layer2.parameters():
                            param.requires_grad = False
        
        # Consolidation update
        pass

    # -- override get_optimizer so meta_begin_task doesn't blow away ours --
    def get_optimizer(self, params=None, lr=None):
        """Return existing opt_left; real optimizers are managed internally."""
        if hasattr(self, 'opt_left'):
            return self.opt_left
        return super().get_optimizer(params, lr)

    # -- override get_parameters to cover both hemispheres --
    def get_parameters(self):
        return self.net.parameters()

    # ======================================================================
    #  Loss helpers
    # ======================================================================

    def _free_bits_kl(self, mu, logvar):
        free_bits = getattr(self.args, 'free_bits', 2.0)
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = kl_per_dim.mean(dim=0)
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
        return kl_per_dim.sum()

    def _beta_schedule(self, epoch):
        max_beta = getattr(self.args, 'max_beta', 20.0)
        gamma = getattr(self.args, 'beta_gamma', 0.95)
        return max_beta * (1 - gamma ** epoch)

    def _vae_loss(self, recon, target, mu, logvar, epoch):
        """Combined reconstruction + KLD loss. Uses BCE for pixels, MSE for features."""
        target = target.view(target.size(0), -1)
        recon = recon.view(recon.size(0), -1)
        
        # Split recon and target
        input_size = self._input_size
        recon_img = recon[:, :input_size]
        recon_lbl = recon[:, input_size:]
        target_img = target[:, :input_size]
        target_lbl = target[:, input_size:]

        if 'cifar' in self.dataset.NAME:
            # Normalized reconstruction for features and labels
            recon_err_img = F.mse_loss(recon_img, target_img, reduction='mean')
            
            # Reconstruction error for labels
            if self.args.label_loss_fn == 'ce':
                recon_err_lbl = F.cross_entropy(recon_lbl, target_lbl, reduction='mean')
            else:
                recon_err_lbl = F.binary_cross_entropy_with_logits(recon_lbl, target_lbl, reduction='mean')
            
            # High intensity label boost
            recon_loss = recon_err_img + (recon_err_lbl * self.args.label_boost)
        else:
            # Pixel-space reconstruction with epsilon safety
            r_img_clamped = torch.clamp(recon_img, 1e-7, 1.0 - 1e-7)
            t_img_clamped = torch.clamp(target_img, 1e-7, 1.0 - 1e-7)
            r_lbl_clamped = torch.clamp(recon_lbl, 1e-7, 1.0 - 1e-7)
            t_lbl_clamped = torch.clamp(target_lbl, 1e-7, 1.0 - 1e-7)

            bce_img = F.binary_cross_entropy(r_img_clamped, t_img_clamped, reduction='sum') / target.size(0)
            bce_lbl = F.binary_cross_entropy(r_lbl_clamped, t_lbl_clamped, reduction='sum') / target.size(0)
            # High boost for MNIST/Fashion to reach peak SOTA
            recon_loss = bce_img + (bce_lbl * 500.0)

        if getattr(self.net_left, 'gen_model_type', 'vae') == 'vqvae':
            vq_loss = logvar
            if self.args.debug_metrics and torch.rand(1).item() < 0.02:
                if 'cifar' in self.dataset.NAME:
                    print(f"[DEBUG Metrics] Sleep VQ-VAE Loss | Recon Img: {recon_err_img.item():.4f}, Recon Lbl: {recon_err_lbl.item():.4f}, VQ Loss: {vq_loss.item():.4f}")
                else:
                    print(f"[DEBUG Metrics] Sleep VQ-VAE Loss | Recon Loss: {recon_loss.item():.4f}, VQ Loss: {vq_loss.item():.4f}")
            return recon_loss + vq_loss

        kld = self._free_bits_kl(mu, logvar)
        
        if self.args.debug_metrics and torch.rand(1).item() < 0.02: # Print ~2% of sleep batches
            if 'cifar' in self.dataset.NAME:
                print(f"[DEBUG Metrics] Sleep VAE Loss | Recon Img: {recon_err_img.item():.4f}, Recon Lbl: {recon_err_lbl.item():.4f}, KLD: {kld.item():.4f}")
            else:
                print(f"[DEBUG Metrics] Sleep VAE Loss | Recon Img: {bce_img.item():.4f}, Recon Lbl: {bce_lbl.item():.4f}, KLD: {kld.item():.4f}")

        return recon_loss + kld * self._beta_schedule(epoch)


    # ======================================================================
    #  Generative replay
    # ======================================================================

    @torch.no_grad()
    def _generate_replay(self, hemi_net, temperature, num_samples, oversample_factor=None, return_cpu=False):
        """Generate synthetic replay samples from a hemisphere in batches with streaming selection."""
        was_training = hemi_net.training
        hemi_net.eval()
        
        factor = oversample_factor if oversample_factor is not None else self.args.oversample_factor
        total_needed = num_samples * factor
        batch_size = 512
        
        # We will keep candidates on CPU to save GPU memory
        class_candidates = {}
        global_candidates = None
        
        trained_classes = sorted(list(self._trained_classes))
        num_classes_trained = len(trained_classes)
        class_balanced = getattr(self.args, 'class_balanced_replay', False) and num_classes_trained > 0
        
        if class_balanced:
            samples_per_class = max(1, num_samples // num_classes_trained)
            
        current_global_idx = 0
        
        for _ in range(0, total_needed, batch_size):
            n_gen = min(batch_size, total_needed)
            total_needed -= n_gen
            if n_gen <= 0:
                break
            
            # Generate z on GPU and decode ONLY the logits on GPU
            if getattr(hemi_net, 'gen_model_type', 'vae') == 'vqvae':
                indices = torch.randint(0, hemi_net.vector_quantizer.num_embeddings, (n_gen,), device=self.device)
                z = F.normalize(hemi_net.vector_quantizer.embedding(indices), p=2, dim=1)
            else:
                z = torch.randn(n_gen, hemi_net.latent_dim, device=self.device) * temperature
                
            gen = hemi_net.decode(z)
            logits_gpu = gen[:, self._input_size:]
            probs_gpu = F.softmax(logits_gpu, dim=1)
            conf_gpu, preds_gpu = probs_gpu.max(dim=1)
            
            # Copy to CPU immediately to free GPU memory
            z_cpu = z.cpu()
            probs = probs_gpu.cpu()
            conf = conf_gpu.cpu()
            preds = preds_gpu.cpu()
            
            # Generate local IDs
            ids = torch.arange(current_global_idx, current_global_idx + n_gen)
            current_global_idx += n_gen
            
            # Update global candidates
            if global_candidates is None:
                global_candidates = {'z': z_cpu, 'probs': probs, 'confs': conf, 'ids': ids}
            else:
                combined_z = torch.cat([global_candidates['z'], z_cpu], dim=0)
                combined_probs = torch.cat([global_candidates['probs'], probs], dim=0)
                combined_confs = torch.cat([global_candidates['confs'], conf], dim=0)
                combined_ids = torch.cat([global_candidates['ids'], ids], dim=0)
                
                if combined_confs.size(0) > num_samples:
                    _, top_k_idx = combined_confs.topk(num_samples)
                    global_candidates = {
                        'z': combined_z[top_k_idx],
                        'probs': combined_probs[top_k_idx],
                        'confs': combined_confs[top_k_idx],
                        'ids': combined_ids[top_k_idx]
                    }
                else:
                    global_candidates = {
                        'z': combined_z,
                        'probs': combined_probs,
                        'confs': combined_confs,
                        'ids': combined_ids
                    }
                    
            # Update class balanced candidates if needed
            if class_balanced:
                for c in trained_classes:
                    class_mask = (preds == c)
                    if class_mask.any():
                        c_z = z_cpu[class_mask]
                        c_probs = probs[class_mask]
                        c_confs = probs[class_mask, c]
                        c_ids = ids[class_mask]
                        
                        if c not in class_candidates:
                            class_candidates[c] = {
                                'z': c_z,
                                'probs': c_probs,
                                'confs': c_confs,
                                'ids': c_ids
                            }
                        else:
                            existing = class_candidates[c]
                            combined_z = torch.cat([existing['z'], c_z], dim=0)
                            combined_probs = torch.cat([existing['probs'], c_probs], dim=0)
                            combined_confs = torch.cat([existing['confs'], c_confs], dim=0)
                            combined_ids = torch.cat([existing['ids'], c_ids], dim=0)
                            
                            if combined_confs.size(0) > samples_per_class:
                                _, top_class_idx = combined_confs.topk(samples_per_class)
                                class_candidates[c] = {
                                    'z': combined_z[top_class_idx],
                                    'probs': combined_probs[top_class_idx],
                                    'confs': combined_confs[top_class_idx],
                                    'ids': combined_ids[top_class_idx]
                                }
                            else:
                                class_candidates[c] = {
                                    'z': combined_z,
                                    'probs': combined_probs,
                                    'confs': combined_confs,
                                    'ids': combined_ids
                                }

        # Done with generation loop. Select final samples.
        final_z = []
        final_probs = []
        selected_ids_set = set()
        
        if class_balanced:
            for c in trained_classes:
                if c in class_candidates:
                    c_cand = class_candidates[c]
                    final_z.append(c_cand['z'])
                    final_probs.append(c_cand['probs'])
                    selected_ids_set.update(c_cand['ids'].tolist())
            
            if len(final_z) > 0:
                sel_z = torch.cat(final_z, dim=0)
                sel_probs = torch.cat(final_probs, dim=0)
            else:
                sel_z = torch.empty(0, hemi_net.latent_dim)
                sel_probs = torch.empty(0, self.num_classes)
                
            # Fill remaining budget globally
            if sel_z.size(0) < num_samples and global_candidates is not None:
                remaining_budget = num_samples - sel_z.size(0)
                fill_z = []
                fill_probs = []
                
                # Iterate through global candidates (which are sorted by confidence)
                g_z = global_candidates['z']
                g_probs = global_candidates['probs']
                g_ids = global_candidates['ids']
                
                added = 0
                for idx in range(g_ids.size(0)):
                    g_id = g_ids[idx].item()
                    if g_id not in selected_ids_set:
                        fill_z.append(g_z[idx].unsqueeze(0))
                        fill_probs.append(g_probs[idx].unsqueeze(0))
                        selected_ids_set.add(g_id)
                        added += 1
                        if added >= remaining_budget:
                            break
                            
                if len(fill_z) > 0:
                    sel_z = torch.cat([sel_z, torch.cat(fill_z, dim=0)], dim=0)
                    sel_probs = torch.cat([sel_probs, torch.cat(fill_probs, dim=0)], dim=0)
        else:
            if global_candidates is not None:
                sel_z = global_candidates['z']
                sel_probs = global_candidates['probs']
            else:
                sel_z = torch.empty(0, hemi_net.latent_dim)
                sel_probs = torch.empty(0, self.num_classes)
                
        # Trim to exactly num_samples if we somehow exceeded it
        if sel_z.size(0) > num_samples:
            sel_z = sel_z[:num_samples]
            sel_probs = sel_probs[:num_samples]
            
        # Decode the selected final_z to get final_imgs in batches
        final_imgs_list = []
        decode_batch_size = 512
        for i in range(0, sel_z.size(0), decode_batch_size):
            batch_z = sel_z[i:i+decode_batch_size].to(self.device)
            batch_gen = hemi_net.decode(batch_z)
            batch_imgs = batch_gen[:, :self._input_size]
            if return_cpu:
                final_imgs_list.append(batch_imgs.cpu())
            else:
                final_imgs_list.append(batch_imgs)
                
        if len(final_imgs_list) > 0:
            final_imgs = torch.cat(final_imgs_list, dim=0)
        else:
            final_imgs = torch.empty(0, self._input_size, device=torch.device('cpu') if return_cpu else self.device)
            
        if return_cpu:
            final_probs = sel_probs
        else:
            final_probs = sel_probs.to(self.device)
        
        if self.args.debug_metrics and torch.rand(1).item() < 0.05 and global_candidates is not None:
            # Move confs to device briefly to compute statistics if needed
            print(f"[DEBUG Metrics] Replay Generation | Mean Conf: {global_candidates['confs'].mean().item():.4f}, Top Conf Mean: {global_candidates['confs'][:num_samples].mean().item():.4f}")
            
        hemi_net.train(was_training)
        return final_imgs, final_probs

    def _get_replay_from_pool(self, hemi, n_gen):
        """Retrieve n_gen samples from the pre-generated task-level pool."""
        pool = self.replay_pool_left if hemi == self.net_left else self.replay_pool_right
        if pool is None:
            return torch.empty(0, self._input_size, device=self.device), torch.empty(0, self.num_classes, device=self.device)
            
        pool_x, pool_y = pool
        pool_size = pool_x.size(0)
        
        if pool_size == 0:
            return torch.empty(0, self._input_size, device=self.device), torch.empty(0, self.num_classes, device=self.device)
            
        # Randomly sample n_gen indices
        if n_gen >= pool_size:
            perm = torch.randperm(pool_size)
            idx = perm
        else:
            perm = torch.randperm(pool_size)[:n_gen]
            idx = perm
            
        return pool_x[idx].to(self.device), pool_y[idx].to(self.device)

    # ======================================================================
    #  Class-age bias weighting (from manuscript)
    # ======================================================================

    def _get_class_weights(self, bias_mode, labels_onehot):
        """Apply hemispheric bias weights (new/old/none)."""
        if bias_mode == 'none' or len(self._trained_classes) <= 1:
            return None
        n = len(self._trained_classes)
        we = self.args.new_old_weight_end
        if bias_mode == 'old':
            raw = np.linspace(we, 0.1, n)
        else:  # 'new'
            raw = np.linspace(0.1, we, n)
        weights = torch.ones(self.num_classes, device=self.device)
        for i, c in enumerate(sorted(self._trained_classes)):
            weights[c] = raw[i]
        # Per-sample weight from label
        sample_labels = labels_onehot.argmax(dim=1)
        return weights[sample_labels]

    # ======================================================================
    #  Weighted Sampling (from manuscript)
    # ======================================================================

    def _create_weighted_minibatch(self, combined_x, combined_y, bias_mode, target_size):
        if bias_mode == 'none' or len(self._trained_classes) <= 1:
            return combined_x, combined_y

        n = max(1, len(self._trained_classes))
        we = self.args.new_old_weight_end
        if bias_mode == 'old':
            raw = np.linspace(we, 0.1, n)
        elif bias_mode == 'new':
            raw = np.linspace(0.1, we, n)
        else:  # 'none'
            raw = np.ones(n)

        weights = torch.ones(self.num_classes, device=self.device)
        for i, c in enumerate(sorted(self._trained_classes)):
            weights[c] = raw[i]

        labels = combined_y.argmax(dim=1)
        unique_classes = torch.unique(labels)

        present_weights = []
        for c in unique_classes:
            present_weights.append(weights[c].item())

        present_weights = np.array(present_weights)
        w_sum = present_weights.sum()
        if w_sum > 1e-12:
            present_weights = present_weights / w_sum
        else:
            present_weights = np.ones_like(present_weights) / len(present_weights)

        target_counts = np.floor(present_weights * target_size).astype(int)
        remainder = target_size - target_counts.sum()
        if remainder > 0:
            indices = np.argsort(present_weights)[::-1]
            for i in range(remainder):
                idx = indices[i % len(indices)]
                target_counts[idx] += 1

        selected_indices = []
        for idx, c in enumerate(unique_classes):
            n_needed = target_counts[idx]
            if n_needed <= 0: continue

            class_mask = (labels == c)
            available_indices = torch.where(class_mask)[0]
            n_available = available_indices.size(0)

            if n_available == 0: continue

            if n_available >= n_needed:
                rand_perm = torch.randperm(n_available, device=available_indices.device)
                sampled_local = rand_perm[:n_needed]
                selected_indices.append(available_indices[sampled_local])
            else:
                # Sample with replacement to guarantee exact minibatch target size
                sampled_local = torch.randint(0, n_available, (n_needed,), device=available_indices.device)
                selected_indices.append(available_indices[sampled_local])

        if not selected_indices:
            return combined_x[:0], combined_y[:0]

        all_indices = torch.cat(selected_indices)
        return combined_x[all_indices], combined_y[all_indices]

    def _prepare_data(self, hemi, x_raw, y_raw, use_grad=False):
        """Prepare x and y for VAE training (extract features if needed)."""
        x_raw = x_raw.to(self.device)
        y_raw = y_raw.to(self.device)
        if hasattr(hemi, 'get_features'):
            if use_grad:
                x = hemi.get_features(x_raw)
            else:
                with torch.no_grad():
                    x = hemi.get_features(x_raw)
        else:
            x = x_raw.view(x_raw.size(0), -1)
            
        if y_raw.dim() == 1:
            y = F.one_hot(y_raw, self.num_classes).float()
        else:
            y = y_raw
            
        return x, y
        
    def _prepare_data_batched(self, hemi, x_raw, y_raw, batch_size=128):
        """Process large inputs in batches to prevent OOM."""
        if not hasattr(hemi, 'get_features'):
            return self._prepare_data(hemi, x_raw, y_raw, use_grad=False)
            
        x_raw = x_raw.to(self.device)
        y_raw = y_raw.to(self.device)
        n_samples = x_raw.size(0)
        features_list = []
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_x = x_raw[i:min(i + batch_size, n_samples)]
                features_list.append(hemi.get_features(batch_x))
                
        features = torch.cat(features_list, dim=0)
        if y_raw.dim() == 1:
            y = F.one_hot(y_raw, self.num_classes).float()
        else:
            y = y_raw
            
        return features, y


    # ======================================================================
    #  Awake phase — observe()
    # ======================================================================

    def observe(self, inputs, labels, not_aug_inputs, epoch=None):
        x = inputs.view(inputs.size(0), -1).to(self.device)
        y = labels.to(self.device)
        y_onehot = F.one_hot(y, self.num_classes).float()
        ep = epoch if epoch is not None else 0

        total_loss = 0.0
        left_scores, right_scores = None, None
        mb = self.args.minibatch_size if hasattr(
            self.args, 'minibatch_size') and self.args.minibatch_size else x.size(0)

        hemi_configs = [
            (self.net_right, self.opt_right, self.buffer_right,
             self.net_right_copy if hasattr(self, 'net_right_copy') else None, self.buffer_left,
             self.args.gen_temp_right, self.args.bias_right),
            (self.net_left, self.opt_left, self.buffer_left,
             self.net_left_copy if hasattr(self, 'net_left_copy') else None, self.buffer_right,
             self.args.gen_temp_left, self.args.bias_left),
        ]

        for (hemi, opt, own_buf, own_copy, contra_buf,
             gen_temp, bias_mode) in hemi_configs:

            # Awake Phase: Supervised Step with STM Anchoring
            hemi.train()
            
            # --- LR Warmup Logic ---
            current_lr = opt.param_groups[0]['lr']
            warmup_eps = getattr(self.args, "warmup_epochs", 0)
            if self.current_task == 0 and warmup_eps > 0 and ep < warmup_eps:
                warmup_factor = (ep + 1) / warmup_eps
                base_lr = self.args.lr if hemi == self.net_left else (self.args.lr_right if self.args.lr_right is not None else self.args.lr)
                for param_group in opt.param_groups:
                    param_group['lr'] = base_lr * warmup_factor
            # -----------------------

            # Retrieve STM for anchoring (if available)
            awake_x, awake_y = [inputs.to(self.device)], [labels.to(self.device)]
            buf_indexes = None
            if not own_buf.is_empty():
                n_stm_awake = min(inputs.size(0), len(own_buf))
                if getattr(self.args, 'sample_selection_strategy', 'reservoir') != 'reservoir':
                    buf_data_awake = own_buf.get_data(n_stm_awake, return_index=True)
                    buf_indexes = buf_data_awake[0]
                    buf_x_awake = buf_data_awake[1]
                    buf_y_awake = buf_data_awake[2]
                else:
                    buf_data_awake = own_buf.get_data(n_stm_awake)
                    buf_x_awake = buf_data_awake[0]
                    buf_y_awake = buf_data_awake[1]
                awake_x.append(buf_x_awake.to(self.device))
                awake_y.append(buf_y_awake.to(self.device))
            
            # Combine current + buffer
            awake_inputs = torch.cat(awake_x, dim=0)
            awake_labels = torch.cat(awake_y, dim=0)
            
            # Forward and optimize with NaN protection
            cur_features, cur_y_onehot = self._prepare_data(hemi, awake_inputs, awake_labels, use_grad=True)
            cur_logits = hemi.classifier(cur_features)
            
            # Supervised Loss
            loss_clf_individual = F.cross_entropy(cur_logits, awake_labels, reduction='none')
            loss_clf = loss_clf_individual.mean()
            
            # Feature Distillation (if own copy available)
            loss_distill = torch.tensor(0.0).to(self.device)
            if own_copy is not None:
                with torch.no_grad():
                    # Use the standard prepare_data to get features from the copy
                    old_features, _ = self._prepare_data(own_copy, awake_inputs, awake_labels, use_grad=False)
                loss_distill = F.mse_loss(cur_features, old_features)

            # Online Supervised Contrastive Loss (PoC Option 1)
            loss_supcon = torch.tensor(0.0).to(self.device)
            if getattr(self.args, 'supcon_weight', 0.0) > 0.0:
                loss_supcon = self._supervised_contrastive_loss(cur_features, awake_labels)
            
            loss = loss_clf + (loss_distill * self.args.distill_weight) + (loss_supcon * self.args.supcon_weight)
            
            opt.zero_grad()
            loss.backward()
            
            # Check for NaN/Inf in gradients to prevent device-side assert
            valid_grad = True
            for p in hemi.parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    valid_grad = False
                    break
            
            if valid_grad:
                torch.nn.utils.clip_grad_norm_(hemi.parameters(), max_norm=1.0)
                opt.step()
                if self.args.debug_metrics and torch.rand(1).item() < 0.02:
                    grad_head = 0.0
                    if hasattr(hemi, 'classifier_head'):
                        grad_head = sum(p.grad.norm().item() for p in hemi.classifier_head.parameters() if p.grad is not None)
                    grad_layer4 = 0.0
                    if hasattr(hemi, 'classifier_layer4'):
                        grad_layer4 = sum(p.grad.norm().item() for p in hemi.classifier_layer4.parameters() if p.grad is not None)
                    print(f"[DEBUG Metrics] Awake Hemi | Logits: mean={cur_logits.mean().item():.3f}, std={cur_logits.std().item():.3f}, max={cur_logits.max().item():.3f}, min={cur_logits.min().item():.3f} | Grad Head: {grad_head:.4f}, Grad L4: {grad_layer4:.4f}")
            else:
                print(f"WARNING: [Awake] NaN/Inf gradient detected. Skipping update.")
                opt.zero_grad()
                
            total_loss += loss_clf.item()
            
            if getattr(self.args, 'sample_selection_strategy', 'reservoir') != 'reservoir':
                new_scores = -loss_clf_individual[:inputs.size(0)].detach()
                if buf_indexes is not None:
                    buf_scores = -loss_clf_individual[inputs.size(0):].detach()
                    own_buf.sample_selection_fn.update(buf_indexes, buf_scores)
                if hemi == self.net_left:
                    left_scores = new_scores
                else:
                    right_scores = new_scores
            
            # Memory hygiene
            if self.current_task % 2 == 0:
                torch.cuda.empty_cache()

            # Consolidation Phase: VAE Replay
            # Use detached features of CURRENT data only for VAE training to prevent drift
            # We re-prepare ONLY current data to be the 'new' target for consolidation
            cur_x_only, cur_y_only = self._prepare_data(hemi, inputs, labels, use_grad=False)
            all_x, all_y = [cur_x_only.detach()], [cur_y_only]

            # 1) Own generative replay
            if self.current_task > 0 and len(self._trained_classes) > 0 and own_copy is not None:
                n_gen = max(self.args.batch_size, int(len(self._trained_classes) * self.args.batch_size / 2))
                gen_x, gen_y_logits = self._get_replay_from_pool(hemi, n_gen)
                if gen_x.size(0) > 0:
                    all_x.append(gen_x)
                    all_y.append(gen_y_logits)

            # 2) Own STM replay
            if not own_buf.is_empty():
                n_stm = min(mb, len(own_buf))
                buf_data = own_buf.get_data(n_stm)
                buf_x, buf_y = self._prepare_data(hemi, buf_data[0], buf_data[1])
                all_x.append(buf_x)
                all_y.append(buf_y)

            # 3) Contralateral STM replay
            if not contra_buf.is_empty():
                n_contra = min(mb, len(contra_buf))
                buf_data_c = contra_buf.get_data(n_contra)
                buf_x_c, buf_y_c = self._prepare_data(hemi, buf_data_c[0], buf_data_c[1])
                all_x.append(buf_x_c)
                all_y.append(buf_y_c)

            combined_x = torch.cat(all_x, dim=0)
            combined_y = torch.cat(all_y, dim=0)

            # Apply class-wise downsampling bias
            combined_x, combined_y = self._create_weighted_minibatch(
                combined_x, combined_y, bias_mode, target_size=combined_x.size(0))

            if combined_x.size(0) < 2:
                continue

            # Shuffle
            perm = torch.randperm(combined_x.size(0), device=self.device)
            combined_x = combined_x[perm]
            combined_y = combined_y[perm]

            # Autoassociative target: cat(input, labels)
            target = torch.cat([combined_x, combined_y], dim=1)

            # VAE training step
            hemi.train()
            
            if bias_mode == 'none':
                # Unbiased hemisphere (Right) takes a single mean step to fast-learn new task
                # without collapsing its latent space through over-training.
                # To prevent CUDA OOM, we use gradient accumulation over mini-batches.
                opt.zero_grad()
                bs = self.args.batch_size
                total_samples = combined_x.size(0)
                cycle_loss = 0.0
                for i in range(0, total_samples, bs):
                    bx = combined_x[i:i + bs]
                    bt = target[i:i + bs]
                    if bx.size(0) < 2:
                        continue
                    recon, mu, logvar = hemi(bx)
                    loss = self._vae_loss(recon, bt, mu, logvar, ep)
                    scaled_loss = loss * (bx.size(0) / total_samples)
                    scaled_loss.backward()
                    cycle_loss += loss.item() * (bx.size(0) / total_samples)
                
                torch.nn.utils.clip_grad_norm_(hemi.parameters(), max_norm=5.0)
                opt.step()
                total_loss += cycle_loss
            else:
                # Biased hemisphere (Left) uses mini-batches to take more gradient steps,
                # providing the deep consolidation needed to strictly protect old tasks.
                bs = self.args.batch_size
                for i in range(0, combined_x.size(0), bs):
                    bx = combined_x[i:i + bs]
                    bt = target[i:i + bs]
                    if bx.size(0) < 2:
                        continue
                    opt.zero_grad()
                    recon, mu, logvar = hemi(bx)
                    loss = self._vae_loss(recon, bt, mu, logvar, ep)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(hemi.parameters(), max_norm=5.0)
                    opt.step()
                    total_loss += loss.item()

        # Update both STM buffers with new task data
        self.buffer_left.add_data(
            examples=not_aug_inputs.to(self.device), labels=y,
            sample_selection_scores=left_scores if getattr(self.args, 'sample_selection_strategy', 'reservoir') != 'reservoir' else None)
        self.buffer_right.add_data(
            examples=not_aug_inputs.to(self.device), labels=y,
            sample_selection_scores=right_scores if getattr(self.args, 'sample_selection_strategy', 'reservoir') != 'reservoir' else None)

        return total_loss / 2

    # ======================================================================
    #  Sleep phases — end_task()
    # ======================================================================

    def begin_task(self, dataset):
        """Track which classes have been trained."""
        pretrain_tasks = getattr(self.args, 'pretrain_tasks', 1)
        if self.current_task < pretrain_tasks and getattr(self.args, 'pretrain_epochs', 0) > 0:
            if hasattr(self, 'net_left') and isinstance(self.net_left, ResNetFeatureGenVAE):
                print(f"INFO: Running supervised pre-training on Task {self.current_task} for {self.args.pretrain_epochs} epochs...")
                
                # Retrieve classes trained so far (from Task 0 to current task)
                start_c = 0
                _, end_c = dataset.get_offsets(self.current_task)
                num_classes_pretrain = end_c - start_c
                
                # Create StemPretrainer wrapping self.net_left
                class StemPretrainer(nn.Module):
                    def __init__(self, encoder, fc_in, num_classes):
                        super().__init__()
                        self.encoder_conv1 = encoder.encoder_conv1
                        self.encoder_bn1   = encoder.encoder_bn1
                        self.encoder_relu  = encoder.encoder_relu
                        self.encoder_maxpool = encoder.encoder_maxpool
                        self.encoder_layer1 = encoder.encoder_layer1
                        self.encoder_layer2 = encoder.encoder_layer2
                        self.encoder_layer3 = encoder.encoder_layer3
                        self.encoder_layer4 = encoder.encoder_layer4
                        self.pool = nn.AdaptiveAvgPool2d((1, 1))
                        self.fc = nn.Linear(fc_in, num_classes)
                    def forward(self, x):
                        x = x.view(-1, 3, 32, 32)
                        x = self.encoder_relu(self.encoder_bn1(self.encoder_conv1(x)))
                        x = self.encoder_maxpool(x)
                        x = self.encoder_layer1(x)
                        x = self.encoder_layer2(x)
                        x = self.encoder_layer3(x)
                        x = self.encoder_layer4(x)
                        x = self.pool(x).flatten(1)
                        return self.fc(x)

                fc_in = 512  # ch4 is 512 in ResNetFeatureGenVAE
                pretrain_net = StemPretrainer(self.net_left, fc_in, num_classes_pretrain)
                pretrain_net.to(self.device)
                
                optimizer_pre = torch.optim.Adam(pretrain_net.parameters(), lr=self.args.lr)
                criterion_pre = nn.CrossEntropyLoss()
                
                class_to_idx = {c: c - start_c for c in range(start_c, end_c)}
                
                train_loader = dataset.train_loader
                
                pretrain_net.train()
                for epoch in range(self.args.pretrain_epochs):
                    total_loss, correct, total = 0.0, 0, 0
                    for inputs, targets, _ in train_loader:
                        inputs = inputs.to(self.device)
                        local_targets = targets.to(self.device)
                        
                        # Combine with buffer data if available (Task 0 data when on Task 1)
                        if not self.buffer_left.is_empty():
                            buf_size = min(inputs.size(0), len(self.buffer_left))
                            buf_data = self.buffer_left.get_data(buf_size)
                            buf_inputs = buf_data[0].to(self.device)
                            buf_targets = buf_data[1]
                            
                            inputs = torch.cat([inputs, buf_inputs], dim=0)
                            local_targets = torch.cat([local_targets, buf_targets.to(self.device)], dim=0)
                            
                        # Apply mapping to target labels
                        mapped_targets = torch.tensor([class_to_idx[c.item()] for c in local_targets], device=self.device)
                        
                        optimizer_pre.zero_grad()
                        outputs = pretrain_net(inputs)
                        loss = criterion_pre(outputs, mapped_targets)
                        loss.backward()
                        optimizer_pre.step()
                        total_loss += loss.item()
                        _, predicted = outputs.max(1)
                        total += mapped_targets.size(0)
                        correct += predicted.eq(mapped_targets).sum().item()
                    if (epoch + 1) % 10 == 0 or epoch == 0:
                        print(f"Pretrain Epoch {epoch+1}/{self.args.pretrain_epochs} | Loss: {total_loss/len(train_loader):.4f} | Acc: {100.*correct/total:.2f}%")
                
                # Copy weights to the right hemisphere
                self.net_right.load_state_dict(self.net_left.state_dict())
                
                # Only freeze and rebuild optimizers if we have reached the freeze_after_task task
                if self.current_task == self.args.freeze_after_task and not getattr(self.args, 'fine_tune_backbone', False):
                    print(f"INFO: Freezing early layers in begin_task at Task {self.current_task} (freeze_after_task={self.args.freeze_after_task})")
                    self.net_left.freeze_early_layers()
                    if not getattr(self.args, 'lh_freeze', False):
                        self.net_right.freeze_early_layers()
                    
                    # Rebuild optimizers to exclude frozen parameters while preserving momentum and weight decay
                    lr_left = self.args.lr
                    lr_right = self.args.lr_right if self.args.lr_right is not None else self.args.lr
                    if self.args.optimizer == 'sgd':
                        self.opt_left = torch.optim.SGD(
                            filter(lambda p: p.requires_grad, self.net_left.parameters()),
                            lr=lr_left, momentum=self.args.optim_mom, weight_decay=self.args.optim_wd)
                        self.opt_right = torch.optim.SGD(
                            filter(lambda p: p.requires_grad, self.net_right.parameters()),
                            lr=lr_right, momentum=self.args.optim_mom, weight_decay=self.args.optim_wd)
                    else:
                        self.opt_left = torch.optim.Adam(
                            filter(lambda p: p.requires_grad, self.net_left.parameters()),
                            lr=lr_left, weight_decay=self.args.optim_wd)
                        self.opt_right = torch.optim.Adam(
                            filter(lambda p: p.requires_grad, self.net_right.parameters()),
                            lr=lr_right, weight_decay=self.args.optim_wd)
                    self.opt = self.opt_left
                
                del pretrain_net
                torch.cuda.empty_cache()
                print("INFO: Supervised pre-training complete.")

        # Create a frozen snapshot of the hemispheres for awake-phase generative replay
        if self.current_task > 0:
            self.net_left_copy = copy.deepcopy(self.net_left).eval()
            self.net_right_copy = copy.deepcopy(self.net_right).eval()
            
            # Generate task-level VAE replay pools once to avoid generation overhead during epochs
            n_classes = len(self._trained_classes)
            pool_size = min(15000, max(4096, n_classes * 200))
            
            # Generate Left Pool
            gen_x_l, gen_y_l = self._generate_replay(
                self.net_left_copy, self.args.gen_temp_left, pool_size, return_cpu=True)
            self.replay_pool_left = (gen_x_l, gen_y_l)
            
            # Generate Right Pool
            gen_x_r, gen_y_r = self._generate_replay(
                self.net_right_copy, self.args.gen_temp_right, pool_size, return_cpu=True)
            self.replay_pool_right = (gen_x_r, gen_y_r)

        if isinstance(self.cpt, int):
            new_classes = list(range(
                self.cpt * self.current_task,
                self.cpt * (self.current_task + 1)))
        else:
            offset = sum(self.cpt[:self.current_task])
            new_classes = list(range(offset, offset + self.cpt[self.current_task]))
        for c in new_classes:
            if c not in self._trained_classes:
                self._trained_classes.append(c)

    def end_task(self, dataset):
        """Execute SWS + REM sleep cycles between tasks and freeze layers if needed."""
        if self.args.sleep_cycles > 0:
            lr_sleep = self.args.lr * self.args.lr_sleep_factor

            # Reduce learning rate for sleep
            for pg in self.opt_left.param_groups:
                pg['lr'] = lr_sleep
            for pg in self.opt_right.param_groups:
                pg['lr'] = lr_sleep

            for _cycle in range(self.args.sleep_cycles):
                # Create fresh snapshots for SWS and REM generative replay
                sws_left_copy = copy.deepcopy(self.net_left).eval()
                sws_right_copy = copy.deepcopy(self.net_right).eval()

                # SWS: each hemisphere retrains on its own STM + own generative replay
                if self.args.sws_epochs > 0:
                    self._sws_sleep(self.net_left, self.opt_left, sws_left_copy,
                                    self.buffer_left, self.args.bias_left)
                    self._sws_sleep(self.net_right, self.opt_right, sws_right_copy,
                                    self.buffer_right, self.args.bias_right)

                rem_left_copy = copy.deepcopy(self.net_left).eval()
                rem_right_copy = copy.deepcopy(self.net_right).eval()

                # REM: cross-hemispheric generative replay + own generative replay
                if self.args.rem_epochs > 0:
                    self._rem_sleep(self.net_left, self.opt_left, rem_left_copy,
                                    rem_right_copy, self.buffer_right, self.args.bias_left)
                    self._rem_sleep(self.net_right, self.opt_right, rem_right_copy,
                                    rem_left_copy, self.buffer_left, self.args.bias_right)

            # Restore learning rate
            lr_left = self.args.lr
            lr_right = self.args.lr_right if self.args.lr_right is not None else self.args.lr
            for pg in self.opt_left.param_groups:
                pg['lr'] = lr_left
            for pg in self.opt_right.param_groups:
                pg['lr'] = lr_right

        # CIFAR-specific early-layer freezing based on configurable freeze_after_task parameter
        if 'cifar' in self.dataset.NAME and self.current_task == self.args.freeze_after_task and self.args.freeze_after_task >= 0 and not getattr(self.args, 'fine_tune_backbone', False):
            if hasattr(self.net_left, 'freeze_early_layers'):
                print(f"INFO: Freezing early layers after Task {self.current_task}")
                self.net_left.freeze_early_layers()
                if not getattr(self.args, 'lh_freeze', False):
                    self.net_right.freeze_early_layers()
                # Rebuild optimizers to exclude frozen parameters while preserving choice, momentum, and weight decay
                lr_left = self.args.lr
                lr_right = self.args.lr_right if self.args.lr_right is not None else self.args.lr
                if self.args.optimizer == 'sgd':
                    self.opt_left = torch.optim.SGD(
                        filter(lambda p: p.requires_grad, self.net_left.parameters()),
                        lr=lr_left, momentum=self.args.optim_mom, weight_decay=self.args.optim_wd)
                    self.opt_right = torch.optim.SGD(
                        filter(lambda p: p.requires_grad, self.net_right.parameters()),
                        lr=lr_right, momentum=self.args.optim_mom, weight_decay=self.args.optim_wd)
                else:
                    self.opt_left = torch.optim.Adam(
                        filter(lambda p: p.requires_grad, self.net_left.parameters()),
                        lr=lr_left, weight_decay=self.args.optim_wd)
                    self.opt_right = torch.optim.Adam(
                        filter(lambda p: p.requires_grad, self.net_right.parameters()),
                        lr=lr_right, weight_decay=self.args.optim_wd)
                self.opt = self.opt_left

        # Clean up the task-level pre-generated VAE pools and net copies
        self.replay_pool_left = None
        self.replay_pool_right = None
        self.net_left_copy = None
        self.net_right_copy = None
        torch.cuda.empty_cache()


    def _sws_sleep(self, hemi, opt, own_copy, own_buffer, bias_mode):
        """SWS: retrain hemisphere on its own STM buffer and own generative replay."""
        hemi.train()
        sws_gen_temp = self.args.gen_temp_left
        
        for _ep in range(self.args.sws_epochs):
            all_x, all_y = [], []
            
            # Own generative replay (primary SWS source, weight 1.0)
            gen_x, gen_y_logits = self._generate_replay(
                own_copy, sws_gen_temp,
                self.args.batch_size * 4, oversample_factor=1)
            if gen_x.size(0) > 0:
                all_x.append(gen_x)
                all_y.append(gen_y_logits)
                
            # Own STM (secondary SWS source, sub-sampled to ~15.6%)
            if not own_buffer.is_empty():
                buf_data = own_buffer.get_all_data()
                buf_x, buf_y = self._prepare_data_batched(hemi, buf_data[0], buf_data[1])
                n_keep = max(1, int(buf_x.size(0) * 0.156))
                perm = torch.randperm(buf_x.size(0))[:n_keep]
                all_x.append(buf_x[perm])
                all_y.append(buf_y[perm])
                
            if not all_x: return
            
            combined_x = torch.cat(all_x)
            combined_y = torch.cat(all_y)
            
            combined_x, combined_y = self._create_weighted_minibatch(
                combined_x, combined_y, bias_mode, target_size=combined_x.size(0))
                
            if combined_x.size(0) < 2: continue
            
            target = torch.cat([combined_x, combined_y], dim=1)

            # Process with gradient accumulation to prevent CUDA OOM
            opt.zero_grad()
            bs = self.args.batch_size
            total_samples = combined_x.size(0)
            for i in range(0, total_samples, bs):
                bx = combined_x[i:i + bs]
                bt = target[i:i + bs]
                if bx.size(0) < 2:
                    continue
                recon, mu, logvar = hemi(bx)
                loss = self._vae_loss(recon, bt, mu, logvar, 0)
                scaled_loss = loss * (bx.size(0) / total_samples)
                scaled_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(hemi.parameters(), 5.0)
            opt.step()

    def _rem_sleep(self, hemi, opt, own_copy, contra_copy, contra_buffer, bias_mode):
        """REM: train hemisphere on own + contralateral generated replay + STM."""
        hemi.train()
        # Original logic explicitly used gen_temp_left for both during REM
        rem_gen_temp = self.args.gen_temp_left
        
        if getattr(self.args, 'bss_mode', False):
            # Bilateral Supervised Sleep (BSS) Mode
            is_lh = (hemi == self.net_left)
            for _ep in range(self.args.rem_epochs):
                all_x, all_y = [], []
                # 1. Own generative replay (represents old tasks for LH, or new/old tasks for RH)
                ogen_x, ogen_y_logits = self._generate_replay(
                    own_copy, rem_gen_temp,
                    self.args.batch_size * 4, oversample_factor=1)
                if ogen_x.size(0) > 0:
                    all_x.append(ogen_x)
                    all_y.append(ogen_y_logits)

                # 2. STM data
                if not contra_buffer.is_empty():
                    cbuf_data = contra_buffer.get_all_data()
                    cbuf_x, cbuf_y = self._prepare_data_batched(hemi, cbuf_data[0], cbuf_data[1])
                    all_x.append(cbuf_x)
                    # For alignment: get predictions from contralateral copy (supervised target) in batches
                    target_logits_list = []
                    bs = self.args.batch_size
                    with torch.no_grad():
                        for i in range(0, cbuf_x.size(0), bs):
                            target_logits_list.append(contra_copy.classifier(cbuf_x[i:i+bs]))
                    target_logits = torch.cat(target_logits_list, dim=0)
                    all_y.append(target_logits)
                
                if not all_x: continue
                combined_x = torch.cat(all_x)
                combined_y = torch.cat(all_y)
                
                # Process with gradient accumulation to prevent CUDA OOM
                opt.zero_grad()
                bs = self.args.batch_size
                total_samples = combined_x.size(0)
                for i in range(0, total_samples, bs):
                    bx = combined_x[i:i + bs]
                    by = combined_y[i:i + bs]
                    if bx.size(0) < 2:
                        continue
                    recon, mu, logvar = hemi(bx)
                    logits = hemi.classifier(bx)
                    loss_align = F.mse_loss(logits, by)
                    
                    target = torch.cat([bx, by], dim=1)
                    loss_vae = self._vae_loss(recon, target, mu, logvar, 0)
                    
                    loss = loss_vae + loss_align * getattr(self.args, 'soft_replay_weight', 1.0)
                    scaled_loss = loss * (bx.size(0) / total_samples)
                    scaled_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(hemi.parameters(), 5.0)
                opt.step()
            return

        for _ep in range(self.args.rem_epochs):
            all_x, all_y = [], []

            # Own generative replay (primary REM source)
            ogen_x, ogen_y_logits = self._generate_replay(
                own_copy, rem_gen_temp,
                self.args.batch_size * 4, oversample_factor=1)
            if ogen_x.size(0) > 0:
                all_x.append(ogen_x)
                all_y.append(ogen_y_logits)

            # Contralateral generative replay (primary REM source)
            cgen_x, cgen_y_logits = self._generate_replay(
                contra_copy, rem_gen_temp,
                self.args.batch_size * 4, oversample_factor=1)
            if cgen_x.size(0) > 0:
                all_x.append(cgen_x)
                all_y.append(cgen_y_logits)

            # Contralateral STM (secondary REM source, low weight)
            if not contra_buffer.is_empty():
                cbuf_data = contra_buffer.get_all_data()
                cbuf_x, cbuf_y = self._prepare_data_batched(hemi, cbuf_data[0], cbuf_data[1])
                # Sub-sample to ~15% weight (matching source_weights=[1,1,0.156])
                n_keep = max(1, int(cbuf_x.size(0) * 0.156))
                perm = torch.randperm(cbuf_x.size(0))[:n_keep]
                all_x.append(cbuf_x[perm])
                all_y.append(cbuf_y[perm])

            if not all_x:
                return

            combined_x = torch.cat(all_x)
            combined_y = torch.cat(all_y)
            
            combined_x, combined_y = self._create_weighted_minibatch(
                combined_x, combined_y, bias_mode, target_size=combined_x.size(0))
                
            if combined_x.size(0) < 2: continue
            
            target = torch.cat([combined_x, combined_y], dim=1)

            # Process with gradient accumulation to prevent CUDA OOM
            opt.zero_grad()
            bs = self.args.batch_size
            total_samples = combined_x.size(0)
            for i in range(0, total_samples, bs):
                bx = combined_x[i:i + bs]
                bt = target[i:i + bs]
                if bx.size(0) < 2:
                    continue
                recon, mu, logvar = hemi(bx)
                loss = self._vae_loss(recon, bt, mu, logvar, 0)
                scaled_loss = loss * (bx.size(0) / total_samples)
                scaled_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(hemi.parameters(), 5.0)
            opt.step()

    def _supervised_contrastive_loss(self, features, labels, temperature=0.07):
        # Normalize features
        features = F.normalize(features, p=2, dim=1)
        similarity_matrix = torch.matmul(features, features.T) / temperature
        
        # Mask for positive pairs (same label, but not self)
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(features.size(0)).view(-1, 1).to(self.device),
            0
        )
        mask = mask * logits_mask
        
        # Compute log likelihood
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # Mean log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        loss = -mean_log_prob_pos.mean()
        return loss
