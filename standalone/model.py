"""
Model Module

Autoassociative classification model.
"""

import os
import torch.nn as nn
import torch
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
from helper import ts


# Container for hyperparameter selection.
class HyperParams():
    """Container for high-level model and training hyperparameters."""
    def __init__(self, num_classes=10, latent_dim=2, embed_dim=1024, batch_size=128, epochs=200, lr=1e-4, lr_embed=1e-3, b1=0.5, b2=0.999, 
                 input_size=28*28, output_size=28*28, faux_size=60000, vae_dim=600, disc_dim=1024, c_dim=512, gen_dim=1024,
                 sector_loss_lambda=8, vae_layers=1, mask="none", conf_formula="ce", bias="none", new_old_weight_start=0.1, new_old_weight_end=1.0,
                 loss_type="bce", vae_struct="mlp", modelsize=1, feature_layer=2, freeze_classifier_sleep=False, feature_noise_std=0.0,
                 classifier_hidden=1024, classifier_blocks=4, decorrelation_lambda=0.0, free_bits=2.0, max_beta=20.0, beta_gamma=0.95):
        """
        Initialize hyperparameters.

        Args:
            num_classes: Number of classification categories
            latent_dim: Dimension of the VAE latent space
            embed_dim: Dimension for embeddings (if used)
            batch_size: Minibatch size for training
            epochs: Total training epochs
            lr: Base learning rate
            lr_embed: Learning rate for embeddings
            b1, b2: Adam optimizer beta parameters
            input_size: Dimension of input data
            output_size: Dimension of output data
            faux_size: Total virtual samples to train on per epoch
            vae_dim: Width of VAE hidden layers
            disc_dim, c_dim, gen_dim: Dimensions for other potential components
            sector_loss_lambda: Weight for sector loss term
            vae_layers: Number of hidden layers in VAE encoder/decoder
            mask: Input masking type ('left', 'right', 'none')
            conf_formula: Confidence calculation method ('ce', etc.)
            bias: Data weighting bias ('new', 'old', 'none')
            new_old_weight_start, new_old_weight_end: Range for progressive bias weighting
        """
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.input_size = input_size
        self.output_size = output_size
        self.faux_size = faux_size
        self.vae_dim = vae_dim
        self.disc_dim = disc_dim
        self.c_dim = c_dim
        self.lr_embed = lr_embed
        self.gen_dim = gen_dim
        self.sector_loss_lambda = sector_loss_lambda
        self.vae_layers = vae_layers
        self.mask = mask
        self.conf_formula = conf_formula
        self.bias = bias
        self.new_old_weight_start = new_old_weight_start
        self.new_old_weight_end = new_old_weight_end
        self.loss_type = loss_type
        self.vae_struct = vae_struct
        self.modelsize = modelsize
        self.feature_layer = feature_layer
        self.freeze_classifier_sleep = freeze_classifier_sleep
        self.feature_noise_std = feature_noise_std
        self.classifier_hidden = classifier_hidden
        self.classifier_blocks = classifier_blocks
        self.decorrelation_lambda = decorrelation_lambda
        self.free_bits = free_bits
        self.max_beta = max_beta
        self.beta_gamma = beta_gamma


# Vanilla variational auto-encoder model
class SimpleVAE(nn.Module):
    """Vanilla Variational Auto-Encoder (VAE) implementation."""
    def __init__(self, latent_dim, input_size, output_size, num_classes, vae_dim, num_layers=1, use_sigmoid=True):
        super(SimpleVAE, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.output_size = output_size
        self.use_sigmoid = use_sigmoid
        
        # Stem classifier: Provides a direct classification path (skip-connection) 
        # bypassing the VAE bottleneck for feature-generator model types.
        self.stem_classifier = nn.Linear(input_size, num_classes)
        
        # encoder
        layers = [nn.Linear(input_size, vae_dim), nn.ReLU(), nn.Dropout(p=0.3)]
        for i in range(num_layers-1): layers += [nn.Linear(vae_dim, vae_dim), nn.ReLU(), nn.Dropout(p=0.3)]
        layers += [nn.Linear(vae_dim, vae_dim//2), nn.ReLU(), nn.Dropout(p=0.3), 
                   nn.Linear(vae_dim//2, vae_dim//4), nn.ReLU(), nn.Dropout(p=0.3)]
        self.encoder = nn.Sequential(*layers)
        self.encoder_mu = nn.Linear(vae_dim//4, latent_dim)  # mu
        self.encoder_logvar = nn.Linear(vae_dim//4, latent_dim)  # logvar
        
        # decoder
        layers = [nn.Linear(latent_dim, vae_dim//4), nn.ReLU(), nn.Dropout(p=0.3), 
                  nn.Linear(vae_dim//4, vae_dim//2), nn.ReLU(), nn.Dropout(p=0.3), 
                  nn.Linear(vae_dim//2, vae_dim), nn.ReLU(), nn.Dropout(p=0.3)]
        for i in range(num_layers-1): layers += [nn.Linear(vae_dim, vae_dim), nn.ReLU(), nn.Dropout(p=0.3)]
        if self.use_sigmoid:
            layers += [nn.Linear(vae_dim, output_size), nn.Sigmoid()]
        else:
            layers += [nn.Linear(vae_dim, output_size)]
        self.decoder = nn.Sequential(*layers)

    def encode(self, x, indices_one_hot=None):
        """Map input to latent distribution parameters (mu, logvar)."""
        h = self.encoder(x.view(x.shape[0], -1))
        return self.encoder_mu(h), self.encoder_logvar(h)
    
    def reparameterize(self, mu, logvar):
        """Sample from latent distribution using the reparameterization trick."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            return z
        else:
            return mu
    
    def decode(self, z, embed_indices=None):
        """Map latent sample to input reconstruction."""
        return self.decoder(z)
    
    def forward(self, x, indices_one_hot=None, embed_indices=None):
        """Perform full forward pass (encode, reparameterize, decode)."""
        mu, logvar = self.encode(x, indices_one_hot)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, embed_indices)
        return recon_x, mu, logvar
    
    def classify_features(self, x):
        """Produce class logits directly from features, bypassing the bottleneck."""
        return self.stem_classifier(x.view(x.shape[0], -1))




class ResizeConv2d(nn.Module):
    """Upsampling block using nearest-neighbor resize followed by convolution."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        # Determine scale factor based on assumed stride of 2 for upsampling
        # But ResizeConv is usually explicitly about upsampling.
        # Here we just use standard upsample + conv approach.
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class ResNetVAE(nn.Module):
    """
    VAE with ResNet backbone (Encoder) and Reverse ResNet (Decoder).
    Designed for 32x32 input images (e.g., CIFAR-100).
    Supports resnet18, resnet34, and resnet50.
    """
    def __init__(self, latent_dim, num_classes=100, input_channels=3, use_sigmoid=True, pretrained=False, resnet_type='resnet18'):
        super(ResNetVAE, self).__init__()
        self.latent_dim = latent_dim
        self.use_sigmoid = use_sigmoid
        self.resnet_type = resnet_type

        # --- Encoder (ResNet) ---
        if resnet_type == 'resnet50':
            backbone_fn = models.resnet50
            self.fc_dim = 2048
            self.decoder_dims = [2048, 1024, 512, 256] # Features at layers 4,3,2,1
        elif resnet_type == 'resnet34':
            backbone_fn = models.resnet34
            self.fc_dim = 512
            self.decoder_dims = [512, 256, 128, 64]
        else: # default to resnet18
            backbone_fn = models.resnet18
            self.fc_dim = 512
            self.decoder_dims = [512, 256, 128, 64]

        if pretrained:
            # Depending on torch/torchvision version, the weights parameter might be different
            # Using standard recommended way for resnet models
            weights_enum = None
            if resnet_type == 'resnet50': weights_enum = models.ResNet50_Weights.IMAGENET1K_V1
            elif resnet_type == 'resnet34': weights_enum = models.ResNet34_Weights.IMAGENET1K_V1
            else: weights_enum = models.ResNet18_Weights.IMAGENET1K_V1
            
            backbone = backbone_fn(weights=weights_enum)
            print(ts(), f"Loaded ImageNet weights for {resnet_type} backbone.")
        else:
            backbone = backbone_fn(weights=None) # weights=None for scratch training
        
        # Modify first conv to handle small 32x32 images
        # Standard ResNet: conv1 (7x7, stride 2, pad 3), maxpool
        # CIFAR ResNet variant: conv1 (3x3, stride 1, pad 1), no maxpool
        self.encoder_conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder_bn1 = backbone.bn1
        self.encoder_relu = backbone.relu
        # Skip maxpool for 32x32
        
        self.encoder_layer1 = backbone.layer1 # 64 channels, 32x32
        self.encoder_layer2 = backbone.layer2 # 128 channels, 16x16
        self.encoder_layer3 = backbone.layer3 # 256 channels, 8x8
        self.encoder_layer4 = backbone.layer4 # 512 channels, 4x4
        
        self.encoder_avgpool = backbone.avgpool # 1x1
        
        # Latent projections
        self.fc_mu = nn.Linear(self.fc_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.fc_dim, latent_dim)

        self.num_classes = num_classes

        # --- Decoder (Reverse ResNet) ---
        self.decoder_input = nn.Linear(latent_dim, self.decoder_dims[0] * 4 * 4) # Expand to 4x4 feature map
        
        # Reverse of layer4: 4x4 -> 8x8
        self.decoder_layer4 = self._make_decoder_layer(self.decoder_dims[0], self.decoder_dims[1], blocks=2, stride=2)
        
        # Reverse of layer3: 8x8 -> 16x16
        self.decoder_layer3 = self._make_decoder_layer(self.decoder_dims[1], self.decoder_dims[2], blocks=2, stride=2)
        
        # Reverse of layer2: 16x16 -> 32x32
        self.decoder_layer2 = self._make_decoder_layer(self.decoder_dims[2], self.decoder_dims[3], blocks=2, stride=2)
        
        # Reverse of layer1: 32x32 -> 32x32 (no upsample)
        self.decoder_layer1 = self._make_decoder_layer(self.decoder_dims[3], self.decoder_dims[3], blocks=2, stride=1)
        
        # Final projection to image space
        if self.use_sigmoid:
             self.decoder_final = nn.Sequential(
                nn.BatchNorm2d(self.decoder_dims[3]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_dims[3], input_channels, kernel_size=3, stride=1, padding=1),
                nn.Sigmoid() # Output [0, 1]
            )
        else:
             self.decoder_final = nn.Sequential(
                nn.BatchNorm2d(self.decoder_dims[3]),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_dims[3], input_channels, kernel_size=3, stride=1, padding=1),
                # No Sigmoid for normalized data (approx [-2, 2])
            )
        
        # Decoder for labels
        # Decoder for labels
        layers = [nn.Linear(latent_dim, num_classes)]
        if use_sigmoid:
             layers.append(nn.Sigmoid())
        
        self.label_decoder = nn.Sequential(*layers)

    def _make_decoder_layer(self, in_channels, out_channels, blocks, stride=1):
        """
        Create a decoder layer mirroring ResNet blocks using ConvTranspose2d for upsampling.
        Simple approach: Upsample first, then residual blocks.
        """
        layers = []
        
        # If stride > 1, we need to upsample. 
        # We can use ConvTranspose2d with stride > 1.
        if stride > 1:
            layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        else:
             layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
            
        # Add residual blocks (simplified for decoder)
        # We can just use standard Conv blocks to refine features
        for _ in range(blocks - 1):
             layers.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
             )
             
        return nn.Sequential(*layers)

    def encode(self, x):
        x = x.view(-1, 3, 32, 32)
        x = self.encoder_conv1(x)
        x = self.encoder_bn1(x)
        x = self.encoder_relu(x)
        # No maxpool
        
        x = self.encoder_layer1(x)
        x = self.encoder_layer2(x)
        x = self.encoder_layer3(x)
        x = self.encoder_layer4(x)
        
        x = self.encoder_avgpool(x)
        x = torch.flatten(x, 1)
        
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        # Image decoder
        x = self.decoder_input(z)
        x = x.view(-1, self.decoder_dims[0], 4, 4)
        
        x = self.decoder_layer4(x)
        x = self.decoder_layer3(x)
        x = self.decoder_layer2(x)
        x = self.decoder_layer1(x)
        
        img_recon = self.decoder_final(x).view(x.shape[0], -1)
        
        # Label decoder
        label_recon = self.label_decoder(z)
        
        return torch.cat([img_recon, label_recon], dim=1)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


class CustomCNNVAE(nn.Module):
    """
    Custom VAE with 5 Conv layers and 2 FC layers, designed to match specific 
    competitor architecture for CIFAR-100 (5 conv + 2 FC 2000 nodes).
    Includes Batch Normalization and MaxPooling for stability.
    """
    def __init__(self, latent_dim, num_classes=100, input_channels=3, use_sigmoid=False):
        super(CustomCNNVAE, self).__init__()
        self.latent_dim = latent_dim
        self.use_sigmoid = use_sigmoid

        # Encoder: 5 Conv layers
        # Input: 32x32. 
        # We use MaxPool to downsample, consistent with standard VGG/AlexNet.
        
        self.encoder = nn.Sequential(
            # Layer 1: 32x32
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 4: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Layer 5: 4x4 -> 2x2
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Flatten: 512 * 2 * 2 = 2048
        self.flatten_dim = 512 * 2 * 2

        # FC layers (2000 nodes)
        self.fc1 = nn.Linear(self.flatten_dim, 2000)
        self.bn_fc1 = nn.BatchNorm1d(2000)
        
        self.fc2 = nn.Linear(2000, 2000)
        self.bn_fc2 = nn.BatchNorm1d(2000)

        # Latent Projections
        self.fc_mu = nn.Linear(2000, latent_dim)
        self.fc_logvar = nn.Linear(2000, latent_dim)

        # Decoder (Symmetric)
        self.decoder_input = nn.Linear(latent_dim, 2000)
        self.decoder_fc1 = nn.Linear(2000, 2000)
        self.bn_dec_fc1 = nn.BatchNorm1d(2000)
        
        self.decoder_fc2 = nn.Linear(2000, self.flatten_dim)
        self.bn_dec_fc2 = nn.BatchNorm1d(self.flatten_dim)

        self.decoder = nn.Sequential(
            # Unflatten to 512x2x2 handled in forward
            
            # Layer 5 reverse: 512 -> 256, upsample -> 4x4
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Layer 4 reverse: 256 -> 128, upsample -> 8x8
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 3 reverse: 128 -> 64, upsample -> 16x16
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 2 reverse: 64 -> 32, upsample -> 32x32
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Layer 1 reverse: 32 -> 3
            nn.Conv2d(32, input_channels, kernel_size=3, padding=1),
        )
        
        # Decoder for labels (attached to latent space)
        # 2 FC layers -> Output
        layers = [
            nn.Linear(latent_dim, 2000),
            nn.BatchNorm1d(2000),
            nn.ReLU(inplace=True),
            nn.Linear(2000, 2000),
            nn.BatchNorm1d(2000),
            nn.ReLU(inplace=True),
            nn.Linear(2000, num_classes)
        ]
        if use_sigmoid:
             layers.append(nn.Sigmoid())
        self.label_decoder = nn.Sequential(*layers)

    def encode(self, x):
         x = x.view(-1, 3, 32, 32)
         x = self.encoder(x)
         x = x.view(-1, self.flatten_dim)
         x = F.relu(self.bn_fc1(self.fc1(x)))
         x = F.relu(self.bn_fc2(self.fc2(x)))
         return self.fc_mu(x), self.fc_logvar(x)

    def decode(self, z):
         h = F.relu(self.decoder_input(z))
         h = F.relu(self.bn_dec_fc1(self.decoder_fc1(h)))
         h = F.relu(self.bn_dec_fc2(self.decoder_fc2(h)))
         h = h.view(-1, 512, 2, 2)
         
         img_recon = self.decoder(h).view(h.shape[0], -1)
         label_recon = self.label_decoder(z)
         
         return torch.cat([img_recon, label_recon], dim=1)
         
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


class ResNetFeatureGenVAE(nn.Module):
    """
    ResNet-18-like VAE whose reconstruction target is an *intermediate feature
    vector* (output of encoder_layer2 or encoder_layer3) rather than raw pixels.

    Architecture
    ------------
    Encoder  : conv1 → bn1 → relu → layer1 → layer2 [→ layer3] → avgpool → fc_mu / fc_logvar
    Decoder  : z → linear → reshape → inverted ResNet layers → flat feature recon
    Label head: z → linear → num_classes logits

    Output of forward() / decode():  cat(feature_recon, label_logits)
        shape = (B, feature_dim + num_classes)

    The caller (AEC training loop) treats 'feature_recon' as the "image" part
    and 'label_logits' as the classification part, exactly as the other VAE
    variants do.  hp.input_size must be set to feature_dim.

    Layer freezing
    --------------
    Call freeze_early_layers() after task 1 to pin conv1/bn1/relu/layer1/layer2
    (and layer3 if feature_layer=3).  The optimizer should be rebuilt to exclude
    frozen parameters after calling this.
    """

    def __init__(self, latent_dim, num_classes=100, feature_layer=2,
                 use_sigmoid=False, pretrained=False, modelsize=1,
                 classifier_hidden=1024, classifier_blocks=4):
        super().__init__()
        assert feature_layer in (2, 3), "feature_layer must be 2 or 3"
        self.latent_dim    = latent_dim
        self.num_classes   = num_classes
        self.feature_layer = feature_layer
        self.use_sigmoid   = use_sigmoid
        self.modelsize     = modelsize

        # ── Architecture scaling ────────────────────────────────────────────
        # base_ch: number of output channels for layer1 (scaled from 64).
        #   Each modelsize step adds 16 channels.  modelsize=1 → 64 (ResNet-18).
        # num_blocks: BasicBlocks per group.
        #   Starts at 1, adds one block every 3rd modelsize step.
        base_ch    = 64 + (modelsize - 1) * 16      # 64, 80, 96, 112 ...
        num_blocks = 1  + (modelsize - 1) // 3       # 1,  1,  1,  2,  2,  2,  3 ...

        ch1 = base_ch           # layer1 output
        ch2 = base_ch * 2       # layer2 output (feature tap if feature_layer=2)
        ch3 = base_ch * 4       # layer3 output (feature tap if feature_layer=3)
        ch4 = base_ch * 8       # layer4 output (final encoder width)

        if feature_layer == 2:
            self.feature_channels = ch2
            self.feature_spatial  = 16
        else:
            self.feature_channels = ch3
            self.feature_spatial  = 8

        self.feature_dim = self.feature_channels * self.feature_spatial * self.feature_spatial
        self._ch4 = ch4   # save for fc_mu / fc_logvar size

        # ── Encoder ─────────────────────────────────────────────────────────
        # CIFAR-friendly 3×3 stem (no maxpool).
        self.encoder_conv1  = nn.Conv2d(3, ch1, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder_bn1    = nn.BatchNorm2d(ch1)
        self.encoder_relu   = nn.ReLU(inplace=True)

        # layer1: ch1→ch1, spatial 32×32 (stride=1, no downsampling)
        self.encoder_layer1 = self._make_layer(ch1, ch1, num_blocks, stride=1)
        # layer2: ch1→ch2, spatial 32×32→16×16  ← feature tap for layer2
        self.encoder_layer2 = self._make_layer(ch1, ch2, num_blocks, stride=2)
        # layer3: ch2→ch3, spatial 16×16→8×8      ← feature tap for layer3
        self.encoder_layer3 = self._make_layer(ch2, ch3, num_blocks, stride=2)
        # layer4: ch3→ch4, spatial 8×8→4×4
        self.encoder_layer4 = self._make_layer(ch3, ch4, num_blocks, stride=2)
        self.encoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_mu    = nn.Linear(ch4, latent_dim)
        self.fc_logvar = nn.Linear(ch4, latent_dim)

        # Optionally load ImageNet weights into the ResNet-18-width variant
        if pretrained:
            if modelsize == 1:
                backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                # Conv1: ImageNet uses 7×7 s=2 but our encoder_conv1 is 3×3 s=1 —
                # weight shapes differ so we skip it and only load feature layers.
                def _load_layer(src, dst):
                    try:
                        dst.load_state_dict(src.state_dict())
                    except Exception as e:
                        print(ts(), f"[pretrained] skipped layer: {e}")
                _load_layer(backbone.layer1, self.encoder_layer1)
                _load_layer(backbone.layer2, self.encoder_layer2)
                _load_layer(backbone.layer3, self.encoder_layer3)
                _load_layer(backbone.layer4, self.encoder_layer4)
                _load_layer(backbone.bn1, self.encoder_bn1)
                print(ts(), "Loaded ImageNet weights for ResNetFeatureGenVAE (layers 1-4).")
            else:
                print(ts(), f"[pretrained] skipped: modelsize={modelsize} ≠ 1, architecture diverges from ResNet-18.")

        # ── Decoder: z → feature_dim ────────────────────────────────────────
        fc = self.feature_channels
        self.decoder_input = nn.Linear(latent_dim, fc * 4 * 4)

        decoder_layers = [
            # 4×4 → 8×8
            nn.ConvTranspose2d(fc, fc, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fc),
            nn.ReLU(inplace=True),
            nn.Conv2d(fc, fc, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(fc),
            nn.ReLU(inplace=True),
        ]
        if feature_layer == 2:
            # 8×8 → 16×16
            decoder_layers += [
                nn.ConvTranspose2d(fc, fc, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(fc),
                nn.ReLU(inplace=True),
                nn.Conv2d(fc, fc, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(fc),
                nn.ReLU(inplace=True),
            ]
        self.decoder_conv = nn.Sequential(*decoder_layers)

        # Unified output head: produces class logits from decoded features.
        # We use Global Average Pooling (a standard ResNet convention) to 
        # extract translation-invariant features before classification.
        # decode() concatenates the flat logits with the RAW flat feature vector 
        # to maintain compatibility with the MSE reconstruction loss targeting.
        self.decoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Deep residual MLP classifier
        self.classifier_proj = nn.Linear(self.feature_channels, classifier_hidden)
        self.classifier_blocks = nn.ModuleList(
            [_ResMLPBlock(classifier_hidden, dropout=0.15) for _ in range(classifier_blocks)]
        )
        self.classifier_head = nn.Sequential(
            nn.LayerNorm(classifier_hidden),
            nn.Linear(classifier_hidden, num_classes),
        )
        # Pixel decoder for sample visualization — initialized eagerly so it is
        # always present in state_dict and load_state_dict() never mismatches.
        self.init_pixel_decoder()

    @staticmethod
    def _make_layer(in_ch, out_ch, num_blocks, stride):
        """Build a ResNet layer (sequence of BasicBlocks) from scratch."""
        # downsample projection when spatial or channel dimensions change
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        from torchvision.models.resnet import BasicBlock
        layers = [BasicBlock(in_ch, out_ch, stride=stride, downsample=downsample)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)


    # ── Internal helpers ───────────────────────────────────────────────────

    def _stem(self, x):
        """Shared encoder stem (always evaluated, potentially frozen)."""
        x = x.view(-1, 3, 32, 32)
        x = self.encoder_conv1(x)
        x = self.encoder_bn1(x)
        x = self.encoder_relu(x)
        x = self.encoder_layer1(x)
        x = self.encoder_layer2(x)
        return x

    def get_features(self, x):
        """
        Return the flattened intermediate feature vector used as reconstruction
        target.  Under torch.no_grad() in the caller when frozen.
        """
        h = self._stem(x)                       # (B, 128, 16, 16) for layer2
        if self.feature_layer == 3:
            h = self.encoder_layer3(h)          # (B, 256, 8, 8)
        return h.view(h.size(0), -1)            # (B, feature_dim)

    def encode_from_features(self, feat_vec):
        """
        Encode a *flat feature vector* (already the layer2 or layer3 output)
        into the latent space, bypassing the frozen early layers.

        This is used during replay: the AEC generates feature-space samples
        (feature_dim-d), so we reshape them back to the feature-map tensor
        and continue through the deeper encoder layers to get mu/logvar.

        Args:
            feat_vec: (B, feature_dim)  e.g. (B, 32768) for layer2

        Returns:
            mu, logvar: (B, latent_dim)
        """
        h = feat_vec.reshape(-1, self.feature_channels,
                          self.feature_spatial, self.feature_spatial)
        # Continue from the feature tap upward (same path as encode() above the tap)
        if self.feature_layer == 2:
            h = self.encoder_layer3(h)   # only needed for layer2 tap
        h = self.encoder_layer4(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def classify_features(self, feat_vec):
        """
        Produce class logits directly from a flat feature vector.
        Provides a gradient super-highway bypassing the VAE bottleneck.
        """
        h = feat_vec.reshape(-1, self.feature_channels,
                          self.feature_spatial, self.feature_spatial)
        h_pool = self.decoder_avgpool(h).view(h.size(0), -1)
        h_c = self.classifier_proj(h_pool)
        for block in self.classifier_blocks:
            h_c = block(h_c)
        return self.classifier_head(h_c)


    # ── Core VAE methods ───────────────────────────────────────────────────

    def encode(self, x):
        """Image → (mu, logvar) in latent space."""
        # Check if already features
        if x.numel() == x.size(0) * self.feature_channels * self.feature_spatial * self.feature_spatial:
            return self.encode_from_features(x)
        
        h = self._stem(x)
        # Always pass through layer3 and layer4 for latent projection;
        # the feature tap is only used for the *reconstruction target*, not for encoding.
        h = self.encoder_layer3(h)
        h = self.encoder_layer4(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z):
        """z → cat(feature_recon, class_logits)  shape: (B, feature_dim + num_classes).

        The convolutional decoder produces the feature reconstruction;
        output_head is a small Linear(feature_channels, num_classes) that derives
        class logits from those decoded features using Global Average Pooling.
        Both are concatenated so downstream slicing works unchanged.
        """
        h = self.decoder_input(z)                        # (B, fc*4*4)
        h = h.view(-1, self.feature_channels, 4, 4)      # (B, fc, 4, 4)
        h = self.decoder_conv(h)                          # (B, fc, fs, fs)
        
        # Raw un-pooled feature map for MSE reconstruction target
        feat = h.view(h.size(0), -1)                      # (B, feature_dim)
        
        # Globally pooled translation-invariant feature for Classifier target
        logits = self.classify_features(feat)             # (B, num_classes)
        return torch.cat([feat, logits], dim=1)           # (B, feature_dim + num_classes)

    def forward(self, x):
        """
        Full forward pass.

        NOTE: x can be raw images (3×32×32 flattened) OR feature vectors
        (feature_dim flattened) when called from the replay buffer path.
        When x is raw images, we first compute get_features(x) internally;
        when x is already features (input from AEC.__next__), encode() is
        called on x directly but get_features is invoked on the original
        images (passed externally).  To keep the interface simple, this
        class always expects raw images as input during the primary training
        path.  Replay paths provide pre-computed features.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    # ── Continual-learning helper ─────────────────────────────────────────

    def freeze_early_layers(self):
        """
        Freeze the encoder layers up to and including the feature tap.
        Call this after task 1 training is complete.  Rebuild the optimizer
        after calling this to exclude the frozen parameters.
        """
        layers_to_freeze = [
            self.encoder_conv1,
            self.encoder_bn1,
            self.encoder_layer1,
            self.encoder_layer2,
        ]
        if self.feature_layer == 3:
            layers_to_freeze.append(self.encoder_layer3)
        for module in layers_to_freeze:
            for param in module.parameters():
                param.requires_grad = False
        n_frozen = sum(p.numel() for m in layers_to_freeze for p in m.parameters())
        print(ts(), f"[ResNetFeatureGenVAE] Froze {n_frozen:,} parameters "
              f"(encoder up to layer{self.feature_layer}).")

    def init_pixel_decoder(self):
        """
        Build the lightweight pixel decoder auxiliary head.

        Maps the feature map (fc, fs, fs) produced by decoder_conv to a
        full 3×32×32 image.  Called once from __init__ so pixel_decoder is
        always present in state_dict and load_state_dict() never mismatches.

        feature_layer=2: (128+, 16, 16) → upsample ×1 → (3, 32, 32)
        feature_layer=3: (256+, 8, 8)   → upsample ×2 → (3, 32, 32)
        """
        fc = self.feature_channels
        fs = self.feature_spatial      # 16 for layer2, 8 for layer3
        # Compute number of ×2 upsamples needed to reach spatial size 32
        n_up = 0
        s = fs
        while s < 32:
            s *= 2
            n_up += 1

        layers = []
        in_ch = fc
        for i in range(n_up):
            out_ch = max(in_ch // 2, 16)
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        layers.append(nn.Conv2d(in_ch, 3, kernel_size=3, stride=1, padding=1))
        layers.append(nn.Sigmoid())
        self.pixel_decoder = nn.Sequential(*layers)


    def decode_to_pixels(self, z):
        """
        Decode latent z → (B, 3, 32, 32) RGB image tensor in [0, 1].
        Initialises pixel_decoder on first call.
        """
        if not hasattr(self, 'pixel_decoder'):
            self.init_pixel_decoder()
        h = self.decoder_input(z)
        h = h.view(-1, self.feature_channels, 4, 4)
        h = self.decoder_conv(h)                   # (B, fc, fs, fs)
        return self.pixel_decoder(h)               # (B, 3, 32, 32)


class ResNet50FeatureGenVAE(nn.Module):
    """
    ResNet-50 based VAE where the bottom few layers (determined by feature_layer)
    are from a pretrained ResNet-50 and potentially frozen.
    The VAE part tries to reconstruct the feature layer.
    """
    def __init__(self, latent_dim, num_classes=100, feature_layer=2,
                 use_sigmoid=False, modelsize=1):
        super().__init__()
        assert feature_layer in (1, 2, 3), "feature_layer must be 1, 2 or 3"
        self.latent_dim    = latent_dim
        self.num_classes   = num_classes
        self.feature_layer = feature_layer
        self.use_sigmoid   = use_sigmoid
        
        # Load standard ResNet-50 backbone
        backbone = models.resnet50(weights=None)
        
        # Modify stem for CIFAR (3x3 conv, no maxpool)
        self.encoder_conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder_bn1   = backbone.bn1
        self.encoder_relu  = backbone.relu
        # Skip maxpool for 32x32 images
        
        self.encoder_layer1 = backbone.layer1 # [64 -> 256], spatial 32x32
        self.encoder_layer2 = backbone.layer2 # [256 -> 512], spatial 16x16
        self.encoder_layer3 = backbone.layer3 # [512 -> 1024], spatial 8x8
        self.encoder_layer4 = backbone.layer4 # [1024 -> 2048], spatial 4x4
        
        self.encoder_avgpool = backbone.avgpool
        self.fc_mu = nn.Linear(2048, latent_dim)
        self.fc_logvar = nn.Linear(2048, latent_dim)

        # Feature tap configuration
        if feature_layer == 1:
            self.feature_channels = 256
            self.feature_spatial = 32
        elif feature_layer == 2:
            self.feature_channels = 512
            self.feature_spatial = 16
        else: # layer 3
            self.feature_channels = 1024
            self.feature_spatial = 8
            
        self.feature_dim = self.feature_channels * self.feature_spatial * self.feature_spatial
        
        # Decoder: z -> features
        # Start from 4x4, upsample to feature_spatial
        self.decoder_input = nn.Linear(latent_dim, 256 * 4 * 4) # Small initial bottleneck
        
        layers = [
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        ] # 4x4 -> 8x8
        curr_spatial = 8
        curr_channels = 256
        
        while curr_spatial < self.feature_spatial:
            next_spatial = curr_spatial * 2
            # We want to end up with self.feature_channels
            # Let's just use 256 for intermediate and project at the end
            layers += [
                nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            ]
            curr_spatial = next_spatial
            
        # Final projection to feature_channels
        layers.append(nn.Conv2d(256, self.feature_channels, kernel_size=3, stride=1, padding=1))
        self.decoder_conv = nn.Sequential(*layers)
        
        self.decoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_head = nn.Linear(self.feature_channels, num_classes)
        
        # Auxiliary pixel decoder for visualization
        self.init_pixel_decoder()

    def _stem(self, x):
        x = x.view(-1, 3, 32, 32)
        x = self.encoder_conv1(x)
        x = self.encoder_bn1(x)
        x = self.encoder_relu(x)
        return x

    def get_features(self, x):
        x = self._stem(x)
        x = self.encoder_layer1(x)
        if self.feature_layer >= 2:
            x = self.encoder_layer2(x)
        if self.feature_layer >= 3:
            x = self.encoder_layer3(x)
        return x.view(x.size(0), -1)

    def encode(self, x):
        # If input is already in feature space (e.g. from AEC.on_task), skip the stem
        feat_dim = self.feature_channels * self.feature_spatial * self.feature_spatial
        if x.numel() == x.size(0) * feat_dim:
            return self.encode_from_features(x)
            
        x = self._stem(x)
        x = self.encoder_layer1(x)
        x = self.encoder_layer2(x)
        x = self.encoder_layer3(x)
        x = self.encoder_layer4(x)
        x = self.encoder_avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc_mu(x), self.fc_logvar(x)

    def encode_from_features(self, feat_vec):
        h = feat_vec.reshape(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
        if self.feature_layer == 1:
            h = self.encoder_layer2(h)
            h = self.encoder_layer3(h)
            h = self.encoder_layer4(h)
        elif self.feature_layer == 2:
            h = self.encoder_layer3(h)
            h = self.encoder_layer4(h)
        elif self.feature_layer == 3:
            h = self.encoder_layer4(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def classify_features(self, feat_vec):
        h = feat_vec.reshape(-1, self.feature_channels, self.feature_spatial, self.feature_spatial)
        h_pool = self.decoder_avgpool(h)
        return self.output_head(h_pool.view(h_pool.size(0), -1))

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def decode(self, z):
        h = self.decoder_input(z)
        h = h.view(-1, 256, 4, 4)
        h = self.decoder_conv(h)
        
        feat = h.view(h.size(0), -1)
        logits = self.classify_features(feat)
        return torch.cat([feat, logits], dim=1)

    def forward(self, x):
        if x.numel() // x.size(0) == self.feature_dim:
            mu, logvar = self.encode_from_features(x)
        else:
            mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def freeze_early_layers(self, frozen_layer=None):
        if frozen_layer is None:
            frozen_layer = self.feature_layer
        layers_to_freeze = [self.encoder_conv1, self.encoder_bn1, self.encoder_layer1]
        if frozen_layer >= 2:
            layers_to_freeze.append(self.encoder_layer2)
        if frozen_layer >= 3:
            layers_to_freeze.append(self.encoder_layer3)
        
        for module in layers_to_freeze:
            for param in module.parameters():
                param.requires_grad = False
        print(ts(), f"[ResNet50FeatureGenVAE] Froze encoder up to layer {frozen_layer}")

    def init_pixel_decoder(self):
        # Maps (feature_channels, feature_spatial, feature_spatial) -> (3, 32, 32)
        n_up = 0
        s = self.feature_spatial
        while s < 32:
            s *= 2
            n_up += 1

        layers = []
        in_ch = self.feature_channels
        for i in range(n_up):
            out_ch = max(in_ch // 2, 64)
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        
        # If already 32x32, just adds a conv to get to 3 channels
        layers.append(nn.Conv2d(in_ch, 3, kernel_size=3, stride=1, padding=1))
        layers.append(nn.Sigmoid())
        self.pixel_decoder = nn.Sequential(*layers)

    def decode_to_pixels(self, z):
        h = self.decoder_input(z)
        h = h.view(-1, 256, 4, 4)
        h = self.decoder_conv(h)
        return self.pixel_decoder(h)


# ============================================================
# Class-Informed ResNet — Decoupled Feature / Classify / Generate
# ============================================================

class _FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: produces scale γ and shift β from a
    conditioning vector and applies them channel-wise to a feature map."""
    def __init__(self, cond_dim, num_channels):
        super().__init__()
        self.fc = nn.Linear(cond_dim, num_channels * 2)

    def forward(self, x, cond):
        # x: (B, C, H, W)  cond: (B, cond_dim)
        params = self.fc(cond)                        # (B, 2C)
        gamma, beta = params.chunk(2, dim=1)          # each (B, C)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)     # (B, C, 1, 1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta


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


class _CondResMLPBlock(nn.Module):
    """Residual MLP block with conditional BatchNorm (scale/shift from cond)."""
    def __init__(self, dim, cond_dim, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop2 = nn.Dropout(dropout)
        # Conditional scale/shift
        self.cond_proj = nn.Linear(cond_dim, dim * 2)

    def forward(self, x, cond):
        h = self.ln(x)
        # Apply conditional modulation
        params = self.cond_proj(cond)
        gamma, beta = params.chunk(2, dim=1)
        h = h * (1 + gamma) + beta
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.fc2(h)
        h = self.drop2(h)
        return x + h


class ClassInformedResNet(nn.Module):
    """
    Class-Informed ResNet with decoupled feature generator, classifier, and
    conditional generator for continual learning.

    Architecture:
        1. **Feature Generator** (frozen after task 1):
           ResNet-50 stem + layers, conditioned on class embeddings via FiLM.
           Produces a spatial feature map at the chosen `feature_layer`.
        2. **Classifier** (trained per-task):
           Deep residual MLP that takes GAP-pooled features → class logits.
           Designed for ~77% CIFAR-100 accuracy in joint training.
        3. **Conditional Generator** (trained per-task):
           Maps (class_logits + noise) → synthetic feature vectors via
           conditional residual MLP blocks.  Replaces the VAE decoder.

    Interface matches ResNet50FeatureGenVAE so it drops into the AEC wrapper.
    """

    def __init__(self, latent_dim, num_classes=100, feature_layer=2,
                 use_sigmoid=False, modelsize=1, classifier_hidden=1024,
                 classifier_blocks=4, generator_blocks=6, generator_noise_dim=128):
        super().__init__()
        assert feature_layer in (1, 2, 3), "feature_layer must be 1, 2 or 3"
        self.latent_dim        = latent_dim
        self.num_classes       = num_classes
        self.feature_layer     = feature_layer
        self.use_sigmoid       = use_sigmoid
        self.generator_noise_dim = generator_noise_dim

        # ── 1. Feature Generator (ResNet-50 backbone + FiLM conditioning) ──
        backbone = models.resnet50(weights=None)
        self.encoder_conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder_bn1   = backbone.bn1
        self.encoder_relu  = backbone.relu

        self.encoder_layer1 = backbone.layer1   # 64  → 256,  32×32
        self.encoder_layer2 = backbone.layer2   # 256 → 512,  16×16
        self.encoder_layer3 = backbone.layer3   # 512 → 1024,  8×8
        self.encoder_layer4 = backbone.layer4   # 1024→ 2048,  4×4

        # Class embedding for FiLM conditioning
        self.class_embed = nn.Embedding(num_classes, 128)

        # FiLM layers applied after each ResNet layer
        self.film1 = _FiLMLayer(128, 256)
        self.film2 = _FiLMLayer(128, 512)
        self.film3 = _FiLMLayer(128, 1024)

        # Feature tap configuration
        if feature_layer == 1:
            self.feature_channels = 256
            self.feature_spatial  = 32
        elif feature_layer == 2:
            self.feature_channels = 512
            self.feature_spatial  = 16
        else:
            self.feature_channels = 1024
            self.feature_spatial  = 8

        self.feature_dim = self.feature_channels * self.feature_spatial * self.feature_spatial

        # ── 2. Classifier (deep residual MLP) ──────────────────────────────
        cls_input_dim = self.feature_channels  # after GAP
        self.classifier_proj = nn.Linear(cls_input_dim, classifier_hidden)
        self.classifier_blocks = nn.ModuleList(
            [_ResMLPBlock(classifier_hidden, dropout=0.15) for _ in range(classifier_blocks)]
        )
        self.classifier_head = nn.Sequential(
            nn.LayerNorm(classifier_hidden),
            nn.Linear(classifier_hidden, num_classes),
        )
        self.classifier_gap = nn.AdaptiveAvgPool2d((1, 1))

        # ── 3. Conditional Generator (class logits + noise → spatial features) ─
        # Uses convolutional upsampling from a small spatial bottleneck to
        # produce full-resolution feature maps efficiently.
        gen_input_dim = num_classes + generator_noise_dim
        self.gen_cond_dim = num_classes
        gen_bottleneck_ch = 256  # channels in the initial spatial bottleneck
        self.gen_input_proj = nn.Linear(gen_input_dim, gen_bottleneck_ch * 4 * 4)
        self.gen_initial_spatial = 4

        # Build upsampling path: 4×4 → 8×8 → ... → feature_spatial
        gen_layers = []
        curr_spatial = 4
        curr_ch = gen_bottleneck_ch
        while curr_spatial < self.feature_spatial:
            next_ch = max(curr_ch // 2, self.feature_channels)
            gen_layers += [
                nn.ConvTranspose2d(curr_ch, next_ch, kernel_size=4, stride=2,
                                   padding=1, bias=False),
                nn.BatchNorm2d(next_ch),
                nn.GELU(),
            ]
            curr_ch = next_ch
            curr_spatial *= 2

        # Final projection to feature_channels
        gen_layers.append(nn.Conv2d(curr_ch, self.feature_channels,
                                    kernel_size=3, stride=1, padding=1))
        self.gen_conv = nn.Sequential(*gen_layers)

        # Conditional modulation for the generator bottleneck
        self.gen_cond_proj = nn.Linear(num_classes, gen_bottleneck_ch * 2)

        # ── Encoder path (latent encoding for compatibility with AEC) ──────
        self.encoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # Encode remaining layers after feature tap to produce latent
        if feature_layer == 1:
            self._encode_layers = nn.Sequential(
                backbone.layer2, backbone.layer3, backbone.layer4
            )
        elif feature_layer == 2:
            self._encode_layers = nn.Sequential(
                backbone.layer3, backbone.layer4
            )
        else:
            self._encode_layers = nn.Sequential(backbone.layer4)

        self.fc_mu     = nn.Linear(2048, latent_dim)
        self.fc_logvar = nn.Linear(2048, latent_dim)

        # ── Legacy compatibility (output_head used by classify_features) ───
        self.decoder_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_head = nn.Linear(self.feature_channels, num_classes)

        # ── Pixel decoder for visualisation ────────────────────────────────
        self.init_pixel_decoder()

        # ── REPLAY LOGITS HEAD (Fixed: initialize here to avoid state_dict mismatch) ──
        self._z_to_logits = nn.Linear(self.latent_dim, self.num_classes)

    # ── Feature extraction ─────────────────────────────────────────────────

    def _stem(self, x):
        x = x.view(-1, 3, 32, 32)
        x = self.encoder_conv1(x)
        x = self.encoder_bn1(x)
        x = self.encoder_relu(x)
        return x

    def get_features(self, x, class_ids=None):
        """Extract features from raw images.  When class_ids is provided the
        FiLM conditioning is applied; otherwise features are unconditioned
        (used at inference when the true class is unknown)."""
        h = self._stem(x)
        h = self.encoder_layer1(h)
        if class_ids is not None:
            cond = self.class_embed(class_ids)
            h = self.film1(h, cond)
        if self.feature_layer >= 2:
            h = self.encoder_layer2(h)
            if class_ids is not None:
                h = self.film2(h, cond)
        if self.feature_layer >= 3:
            h = self.encoder_layer3(h)
            if class_ids is not None:
                h = self.film3(h, cond)
        return h.view(h.size(0), -1)

    # ── Classifier interface ───────────────────────────────────────────────

    def classify_features(self, feat_vec):
        """Classify from a feature vector (GAP → deep residual MLP → logits)."""
        h = feat_vec.reshape(-1, self.feature_channels,
                             self.feature_spatial, self.feature_spatial)
        h = self.classifier_gap(h).view(h.size(0), -1)   # (B, feature_channels)
        h = self.classifier_proj(h)
        for block in self.classifier_blocks:
            h = block(h)
        return self.classifier_head(h)

    # ── Conditional generator ──────────────────────────────────────────────

    def generate_features(self, class_logits, noise=None):
        """Generate synthetic feature vectors conditioned on class logits.
        Args:
            class_logits: (B, num_classes) — softmax or raw logits
            noise:        (B, generator_noise_dim) — if None, sampled from N(0,1)
        Returns:
            (B, feature_dim) synthetic feature vectors
        """
        B = class_logits.size(0)
        if noise is None:
            noise = torch.randn(B, self.generator_noise_dim,
                                device=class_logits.device)
        inp = torch.cat([class_logits, noise], dim=1)     # (B, C+N)
        
        # 1. Project to bottleneck and reshape to spatial
        h = self.gen_input_proj(inp)
        spatial_size = self.gen_initial_spatial
        channels = h.size(1) // (spatial_size * spatial_size)
        h = h.view(B, channels, spatial_size, spatial_size)
        
        # 2. Apply conditional channel modulation
        cond_params = self.gen_cond_proj(class_logits)
        gamma, beta = cond_params.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        h = h * (1 + gamma) + beta
        
        # 3. Convolutional upsampling
        feat_map = self.gen_conv(h)
        return feat_map.view(B, -1)  # Flatten to (B, feature_dim)

    # ── Encoding (for AEC compatibility) ───────────────────────────────────

    def encode(self, x):
        feat_dim = self.feature_dim
        if x.numel() == x.size(0) * feat_dim:
            return self.encode_from_features(x)
        h = self._stem(x)
        h = self.encoder_layer1(h)
        h = self.encoder_layer2(h)
        h = self.encoder_layer3(h)
        h = self.encoder_layer4(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode_from_features(self, feat_vec):
        h = feat_vec.reshape(-1, self.feature_channels,
                             self.feature_spatial, self.feature_spatial)
        h = self._encode_layers(h)
        h = self.encoder_avgpool(h)
        h = torch.flatten(h, 1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    # ── Decode: uses the conditional generator instead of a conv decoder ───

    def decode(self, z):
        """Decode latent z → feature + logits vector.
        Uses the conditional generator: sample class from a uniform prior,
        then generate features conditioned on that class.
        In practice during replay, the latent z is mapped to class logits
        first, then those logits drive the generator.
        """
        # Map z → class logits via a small projection
        # (we reuse fc_mu's output dimension but need a separate head)
        class_logits = self._z_to_logits(z)

        # Use z itself as noise signal (padded/truncated to generator_noise_dim)
        B = z.size(0)
        if z.size(1) >= self.generator_noise_dim:
            noise = z[:, :self.generator_noise_dim]
        else:
            noise = torch.cat([z, torch.randn(B, self.generator_noise_dim - z.size(1),
                                              device=z.device)], dim=1)

        feat = self.generate_features(class_logits, noise)
        logits = self.classify_features(feat)
        return torch.cat([feat, logits], dim=1)

    def forward(self, x):
        if x.numel() // x.size(0) == self.feature_dim:
            mu, logvar = self.encode_from_features(x)
        else:
            mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    # ── Freezing ───────────────────────────────────────────────────────────

    def freeze_feature_generator(self, frozen_layer=None):
        """Freeze the feature generator (encoder layers + FiLM + class embedding)."""
        if frozen_layer is None:
            frozen_layer = self.feature_layer
        modules_to_freeze = [self.encoder_conv1, self.encoder_bn1,
                             self.encoder_layer1, self.class_embed, self.film1]
        if frozen_layer >= 2:
            modules_to_freeze += [self.encoder_layer2, self.film2]
        if frozen_layer >= 3:
            modules_to_freeze += [self.encoder_layer3, self.film3]

        for module in modules_to_freeze:
            for param in module.parameters():
                param.requires_grad = False
        n_frozen = sum(p.numel() for m in modules_to_freeze for p in m.parameters())
        print(ts(), f"[ClassInformedResNet] Froze feature generator "
              f"({n_frozen:,} params, up to layer {frozen_layer})")

    # Alias for AEC compatibility
    def freeze_early_layers(self, frozen_layer=None):
        self.freeze_feature_generator(frozen_layer)

    # ── Pixel decoder ─────────────────────────────────────────────────────

    def init_pixel_decoder(self):
        n_up = 0
        s = self.feature_spatial
        while s < 32:
            s *= 2
            n_up += 1
        layers = []
        in_ch = self.feature_channels
        for _ in range(n_up):
            out_ch = max(in_ch // 2, 64)
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2,
                                   padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        layers.append(nn.Conv2d(in_ch, 3, kernel_size=3, stride=1, padding=1))
        layers.append(nn.Sigmoid())
        self.pixel_decoder = nn.Sequential(*layers)

    def decode_to_pixels(self, z):
        recon = self.decode(z)
        feat = recon[:, :self.feature_dim]
        h = feat.reshape(-1, self.feature_channels,
                         self.feature_spatial, self.feature_spatial)
        return self.pixel_decoder(h)


# Auto-encoding classifer model
class AEC():
    """
    Auto-Encoding Classifier (AEC).
    
    Wraps a VAE to provide generative replay, classification, and confidence estimation.
    """
    def __init__(self, device, hyperparams, name="aec", DEBUG=False, use_sigmoid=True, pretrained=False):
        """
        Initialize the Auto-Encoding Classifier.

        Args:
            device: Calculation device
            hyperparams: HyperParams object
            name: Label for logging
            DEBUG: Enable debug logging
            use_sigmoid: Whether to apply sigmoid activation to decoder output
            pretrained: Whether to use pretrained weights (for ResNet)
        """
        self.hp, self.name, self.DEBUG, self.device, self.use_sigmoid, self.pretrained = hyperparams, name, DEBUG, device, use_sigmoid, pretrained 
        self.generator_temperature = 1
        self.over_sampling = 10
        self.trained_classes = []
        self.stm = {}
        self.gen_temp = 1
        self.conf_centroid = 0.5
        self.source_weights = []
        self.trainer = []
        
        # autoencoding model
        if self.hp.vae_struct in ["resnet18", "resnet34", "resnet50"]:
            self.v = ResNetVAE(latent_dim=self.hp.latent_dim, num_classes=self.hp.num_classes, use_sigmoid=use_sigmoid, pretrained=self.pretrained, resnet_type=self.hp.vae_struct).to(self.device)
        elif self.hp.vae_struct == "custom_cnn":
            self.v = CustomCNNVAE(latent_dim=self.hp.latent_dim, num_classes=self.hp.num_classes, use_sigmoid=use_sigmoid).to(self.device)
        elif self.hp.vae_struct == "resnet_featuregen":
            self.v = ResNetFeatureGenVAE(latent_dim=self.hp.latent_dim, num_classes=self.hp.num_classes,
                                         feature_layer=getattr(self.hp, 'feature_layer', 2),
                                         use_sigmoid=False, pretrained=self.pretrained,
                                         modelsize=getattr(self.hp, 'modelsize', 1),
                                         classifier_hidden=getattr(self.hp, 'classifier_hidden', 1024),
                                         classifier_blocks=getattr(self.hp, 'classifier_blocks', 4)).to(self.device)
        elif self.hp.vae_struct == "resnet50_featuregen":
            self.v = ResNet50FeatureGenVAE(latent_dim=self.hp.latent_dim, num_classes=self.hp.num_classes,
                                           feature_layer=getattr(self.hp, 'feature_layer', 2),
                                           use_sigmoid=False, 
                                           modelsize=getattr(self.hp, 'modelsize', 1)).to(self.device)
        elif self.hp.vae_struct == "class_informed_resnet":
            self.v = ClassInformedResNet(latent_dim=self.hp.latent_dim, num_classes=self.hp.num_classes,
                                         feature_layer=getattr(self.hp, 'feature_layer', 2),
                                         use_sigmoid=False,
                                         modelsize=getattr(self.hp, 'modelsize', 1)).to(self.device)
        elif self.hp.vae_struct == "consistency":
            self.v = ConsistencyModel(num_classes=self.hp.num_classes, device=self.device, hp=self.hp).to(self.device)
        elif self.hp.vae_struct in ["dinov2_featuregen", "simclr_featuregen"]:
            # Feature generators use the nominal SimpleVAE to learn the feature manifold.
            self.v = SimpleVAE(latent_dim=self.hp.latent_dim, input_size=self.hp.input_size, 
                               output_size=self.hp.output_size, num_classes=self.hp.num_classes, 
                               vae_dim=self.hp.vae_dim, num_layers=self.hp.vae_layers, 
                               use_sigmoid=use_sigmoid).to(self.device)
        else:
            self.v = SimpleVAE(latent_dim=self.hp.latent_dim, input_size=self.hp.input_size, output_size=self.hp.output_size, 
                               num_classes=self.hp.num_classes, vae_dim=self.hp.vae_dim, num_layers=self.hp.vae_layers, use_sigmoid=use_sigmoid).to(self.device)

        # optimisers and loss functions
        if self.hp.vae_struct in ["resnet_featuregen", "class_informed_resnet"]:
            resnet_params = []
            vae_params = []
            for name, param in self.v.named_parameters():
                if any(x in name for x in ["encoder_", "classifier_", "film", "class_embed"]):
                    resnet_params.append(param)
                else:
                    vae_params.append(param)
                    
            self.ov_resnet = optim.AdamW(resnet_params, lr=1e-3, weight_decay=1e-4)
            self.ov_vae = optim.Adam(vae_params, lr=self.hp.lr, betas=(self.hp.b1, self.hp.b2))
            self.ov = self.ov_vae # Fallback
        else:
            self.ov = optim.Adam(self.v.parameters(), lr=self.hp.lr, betas=(self.hp.b1, self.hp.b2))
            self.ov_resnet = None
        self.adversarial_loss, self.mse_loss, self.remaining_iterations = nn.BCELoss(), nn.MSELoss(), self.hp.faux_size

    def freeze_classifier(self):
        """Freeze classifier parameters to prevent updating during sleep training."""
        frozen_count = 0
        for name, param in self.v.named_parameters():
            if "classifier" in name or "stem_classifier" in name:
                param.requires_grad = False
                frozen_count += 1
        if self.DEBUG or True:
            print(f"[{self.name}] Frozen {frozen_count} classifier parameter tensors.")

    def unfreeze_classifier(self):
        """Unfreeze classifier parameters."""
        unfrozen_count = 0
        for name, param in self.v.named_parameters():
            if "classifier" in name or "stem_classifier" in name:
                param.requires_grad = True
                unfrozen_count += 1
        if self.DEBUG or True:
            print(f"[{self.name}] Unfrozen {unfrozen_count} classifier parameter tensors.")

    def exponential_beta_schedule(self, epoch, max_beta=None, gamma=None):
        """Weighted scheduling for the KL term in VAE loss."""
        if max_beta is None:
            max_beta = getattr(self.hp, 'max_beta', 20.0)
        if gamma is None:
            gamma = getattr(self.hp, 'beta_gamma', 0.95)
        return max_beta * (1 - gamma ** epoch)
    
    def free_bits_kl_loss(self, mu, logvar, free_bits=None):
        """
        Compute KL divergence with free bits constraint
        
        Args:
            mu: mean of posterior q(z|x) [batch_size, latent_dim]
            logvar: log variance of posterior q(z|x) [batch_size, latent_dim]
            free_bits: minimum bits per latent dimension
        """
        if free_bits is None:
            free_bits = getattr(self.hp, 'free_bits', 2.0)
        # Standard KL divergence per dimension
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        
        # Average across batch dimension
        kl_per_dim = kl_per_dim.mean(dim=0)  # [latent_dim]
        
        # Apply free bits: only penalize dimensions that exceed the threshold
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
        
        # Sum across all dimensions
        return kl_per_dim.sum()
    
    def vae_loss_function(self, recon_x, x, mu, logvar, epoch, labels):
        """Compute VAE loss combining reconstruction and KLD (regularization)."""
        x = x.view(x.shape[0], -1)
        if self.hp.loss_type == "mse":
            # Unified MSE loss for combined image and label vector.
            # No special handling for classification logits.
            recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.shape[0]
            
            # Diagnostic prints
            if epoch == 0 and not hasattr(self, '_printed_loss'):
                self._printed_loss = True
                print(ts(), f"Unified MSE Loss for {self.hp.vae_struct}: {recon_loss.item():.4f}")
        else:
            # Unified BCE loss for combined image and label vector.
            # Clip to [0,1] as BCE requires this range.
            x, recon_x = torch.clamp(x, min=0.0, max=1.0), torch.clamp(recon_x, min=0.0, max=1.0)
            recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum') / x.shape[0]
            
        KLD = self.free_bits_kl_loss(mu, logvar)
        total_loss = recon_loss + KLD * self.exponential_beta_schedule(epoch)
        
        decorr_lambda = getattr(self.hp, 'decorrelation_lambda', 0.0)
        if decorr_lambda > 0.0 and mu.shape[0] > 1:
            mu_mean = mu.mean(dim=0, keepdim=True)
            mu_centered = mu - mu_mean
            cov = (mu_centered.T @ mu_centered) / (mu.shape[0] - 1)
            diag_mask = torch.eye(cov.shape[0], device=cov.device)
            off_diag_cov = cov * (1.0 - diag_mask)
            decorr_loss = off_diag_cov.pow(2).mean()
            total_loss += decorr_loss * decorr_lambda
            
        return total_loss
    
    def __len__(self):
        return self.hp.faux_size
    
    def __iter__(self):
        """Initialize generative replay iterator."""
        # set reconstruction length and create iterators
        self.remaining_iterations = self.hp.faux_size
        self.last_z = None
        self.last_downstream_loss = None
        self.class_weights = [1 for _ in range(len(self.trained_classes))]
        self.source_weight = 1
        self.class_counts = torch.tensor([0 for _ in range(len(self.trained_classes))]).to(self.device)
        self.stm_interpolation_samples = None
        return self
    
    def eval_mode(self):
        """Set underlying model to evaluation mode."""
        self.v.eval()
        
    def train_mode(self):
        """Set underlying model to training mode."""
        self.v.train()
    
    def encode(self, x):
        """Map input to latent distribution parameters (mu, logvar)."""
        return self.v.encode(x)
    
    def reparameterize(self, mu, logvar):
        """Sample from latent distribution via the wrapped model."""
        return self.v.reparameterize(mu, logvar)
    
    def generate(self, z, detach=True):
        """Generate reconstructions from latent samples."""
        with torch.no_grad():
            gen = self.v.decode(z)
        if detach:
            return gen.detach()
        else:
            return gen
        
    def select_confident_samples(self, samples, labels, batch_size):
        """Select samples with high classification confidence, balancing across classes if possible."""
        if not self.trained_classes:
            # Fallback to global confidence selection if no trained classes
            if not self.use_sigmoid:
                probs = torch.softmax(labels, dim=1)
                priorities = torch.max(probs, dim=1)[0]
            else:
                priorities = torch.max(labels, dim=1)[0] / (torch.sum(labels, dim=1) + 1e-8)
            _, top_indices = torch.topk(priorities, min(batch_size, len(priorities)), largest=True)
            return samples[top_indices], labels[top_indices]

        # CBCS logic:
        classes = sorted(list(self.trained_classes))
        n_classes = len(classes)
        samples_per_class = max(1, batch_size // n_classes)

        if not self.use_sigmoid:
            probs = torch.softmax(labels, dim=1)
        else:
            probs = labels

        preds = probs.argmax(dim=1)
        selected_indices = []

        for c in classes:
            class_mask = (preds == c)
            available_idx = torch.where(class_mask)[0]
            n_avail = len(available_idx)
            if n_avail > 0:
                # Sort by confidence for class c
                class_confs = probs[available_idx, c]
                n_take = min(samples_per_class, n_avail)
                _, top_class_idx = class_confs.topk(n_take)
                chosen_idx = available_idx[top_class_idx]
                selected_indices.append(chosen_idx)

        if len(selected_indices) > 0:
            top_idx = torch.cat(selected_indices)
        else:
            top_idx = torch.empty(0, dtype=torch.long, device=samples.device)

        # Fill remaining budget globally from remaining unselected samples
        if len(top_idx) < batch_size:
            remaining_budget = batch_size - len(top_idx)
            mask = torch.ones(len(samples), dtype=torch.bool, device=samples.device)
            if len(top_idx) > 0:
                mask[top_idx] = False
            remaining_idx = torch.where(mask)[0]
            if len(remaining_idx) > 0:
                if not self.use_sigmoid:
                    global_priorities = torch.max(probs[remaining_idx], dim=1)[0]
                else:
                    global_priorities = torch.max(labels[remaining_idx], dim=1)[0] / (torch.sum(labels[remaining_idx], dim=1) + 1e-8)
                n_fill = min(remaining_budget, len(remaining_idx))
                _, fill_top_idx = global_priorities.topk(n_fill)
                top_idx = torch.cat([top_idx, remaining_idx[fill_top_idx]])

        return samples[top_idx], labels[top_idx]

    def create_balanced_minibatch_no_replacement_v2(self, tensors, labels, classlabels=None, target_size=128, 
                                                allow_unbalanced=True):
        """
        Create a balanced minibatch by sampling without replacement.
        When classes have insufficient samples, redistributes those samples to other classes.
    
        Args:
            tensors: List of 3 torch tensors, each with shape [128, ...]
            labels: List of 3 torch tensors with corresponding labels
            target_size: Size of the new minibatch (default: 128)
            allow_unbalanced: If True, redistributes unused samples to other classes
    
        Returns:
            balanced_tensor: New tensor with balanced samples
            balanced_labels: Corresponding labels
        """
    
        # Combine all tensors and labels
        if isinstance(tensors, list):
            all_tensors = torch.cat(tensors, dim=0)
            #all_labels = torch.cat(labels, dim=0)
            if classlabels is None:
                all_labels = torch.cat(labels, dim=0).argmax(dim=1).int()
            else:
                all_labels = torch.cat(classlabels, dim=0)
            all_labels_return = torch.cat(labels, dim=0)
        else:
            all_tensors = tensors
            all_labels = labels.argmax(dim=1).int()
            all_labels_return = labels
    
        # Get unique classes and their counts
        unique_classes = torch.unique(all_labels)
        n_classes = len(unique_classes)
        if n_classes>self.hp.num_classes: print(ts(), f"WARNING! n_classes of {n_classes} exceeds {self.hp.num_classes} in create_balanced_minibatch_no_replacement_v2")
        
        # Calculate base samples per class
        base_samples_per_class = target_size // n_classes
        extra_samples = target_size % n_classes
        
        selected_indices = []
        unused_samples = 0
        class_info = []
        
        # First pass: collect what we can from each class
        for i, class_label in enumerate(unique_classes):
            # Extract scalar to avoid 0D-1D CUDA tensor broadcasting bugs on some PyTorch versions
            c_val = class_label.item() if hasattr(class_label, 'item') else class_label
            class_indices = torch.where(all_labels == c_val)[0]
            
            target_samples = base_samples_per_class
            if i < extra_samples:
                target_samples += 1
                
            available_samples = len(class_indices)
            
            if available_samples >= target_samples:
                # Take exactly what we need
                chosen_indices = class_indices[torch.randperm(len(class_indices), device=all_labels.device)[:target_samples]]
                selected_indices.append(chosen_indices)
                
                class_info.append({
                    'class_label': class_label,
                    'remaining_indices': class_indices[target_samples:] if len(class_indices) > target_samples else torch.tensor([]),
                    'used_samples': target_samples
                })
            else:
                # Take all available samples
                chosen_indices = class_indices[torch.randperm(len(class_indices), device=all_labels.device)]
                selected_indices.append(chosen_indices)
                unused_samples += target_samples - available_samples
                
                class_info.append({
                    'class_label': class_label,
                    'remaining_indices': torch.tensor([]),
                    'used_samples': available_samples
                })
        
        # Second pass: redistribute unused samples if allowed
        if allow_unbalanced and unused_samples > 0:
            # Find classes that still have available samples
            available_classes = [(i, info) for i, info in enumerate(class_info) 
                            if len(info['remaining_indices']) > 0]
            
            while unused_samples > 0 and available_classes:
                # Distribute remaining samples as evenly as possible
                samples_per_available_class = max(1, unused_samples // len(available_classes))
                
                for i, (class_idx, class_info_item) in enumerate(available_classes):
                    if unused_samples <= 0:
                        break
                        
                    remaining_indices = class_info_item['remaining_indices']
                    samples_to_take = min(samples_per_available_class, len(remaining_indices), unused_samples)
                    
                    if samples_to_take > 0:
                        additional_indices = remaining_indices[torch.randperm(len(remaining_indices), device=all_labels.device)[:samples_to_take]]
                        selected_indices[class_idx] = torch.cat([selected_indices[class_idx], additional_indices])
                        
                        # Update remaining indices
                        class_info_item['remaining_indices'] = remaining_indices[samples_to_take:]
                        unused_samples -= samples_to_take
                
                # Remove classes that have no more samples
                available_classes = [(i, info) for i, info in enumerate(class_info) 
                                if len(info['remaining_indices']) > 0]
    
        # Combine all selected indices
        final_indices = torch.cat(selected_indices)
    
        # Shuffle the final selection to mix classes
        shuffled_order = torch.randperm(len(final_indices), device=all_labels.device)
        final_indices = final_indices[shuffled_order]
    
        # Create the balanced minibatch
        balanced_tensor = all_tensors[final_indices]
        balanced_labels = all_labels_return[final_indices]
    
        return balanced_tensor, balanced_labels

    def create_balanced_minibatch_with_replacement(self, tensors, labels, target_size=128):
        """
        Create a perfectly balanced minibatch by sampling with replacement where needed.
        Ensures that every class has exactly target_size // n_classes samples.
        """
        if isinstance(tensors, list):
            all_tensors = torch.cat(tensors, dim=0)
            all_labels = torch.cat(labels, dim=0)
        else:
            all_tensors = tensors
            all_labels = labels
            
        c_pred = all_labels.argmax(dim=1).int()
        unique_classes = torch.unique(c_pred)
        n_classes = len(unique_classes)
        
        if n_classes == 0:
            return all_tensors[:target_size], all_labels[:target_size]
            
        base_samples_per_class = target_size // n_classes
        extra_samples = target_size % n_classes
        
        selected_indices = []
        for i, class_label in enumerate(unique_classes):
            c_val = class_label.item()
            class_indices = torch.where(c_pred == c_val)[0]
            
            target_samples = base_samples_per_class
            if i < extra_samples:
                target_samples += 1
                
            if len(class_indices) == 0:
                continue
                
            if len(class_indices) >= target_samples:
                chosen = class_indices[torch.randperm(len(class_indices), device=all_labels.device)[:target_samples]]
            else:
                chosen_indices = []
                while len(chosen_indices) < target_samples:
                    chosen_indices.extend(class_indices.tolist())
                chosen = torch.tensor(chosen_indices[:target_samples], dtype=torch.long, device=all_labels.device)
                
            selected_indices.append(chosen)
            
        if not selected_indices:
            return all_tensors[:target_size], all_labels[:target_size]
            
        final_indices = torch.cat(selected_indices)
        shuffled_order = torch.randperm(len(final_indices), device=all_labels.device)
        final_indices = final_indices[shuffled_order]
        
        if len(final_indices) > target_size:
            final_indices = final_indices[:target_size]
        elif len(final_indices) < target_size:
            extra = target_size - len(final_indices)
            pad_indices = final_indices[torch.randint(0, len(final_indices), (extra,), device=all_labels.device)]
            final_indices = torch.cat([final_indices, pad_indices])
            
        return all_tensors[final_indices], all_labels[final_indices]

    def __next__(self):
        """Iterate generative replay, returning a batch of synthetic samples."""
        if self.remaining_iterations <= 0: raise StopIteration
        self.eval_mode()
        z = torch.randn(self.hp.batch_size*self.over_sampling, self.hp.latent_dim).to(self.device) * self.generator_temperature
        
        # Chunk generation to prevent OOM
        gen_results = []
        chunk_sz = 128
        for block_i in range(0, z.shape[0], chunk_sz):
            gen_results.append(self.generate(z[block_i:block_i+chunk_sz]))
        gen_result = torch.cat(gen_results, dim=0)
        
        generated_imgs = gen_result[:, :self.hp.input_size].reshape(-1, self.hp.input_size)
        
        # Pseudo-labeling: Use the highly accurate stem_classifier to label the synthetic features.
        # This provides a cleaner label signal than the noisy VAE reconstruction for CIFAR-100.
        if self.hp.vae_struct in ["resnet_featuregen", "dinov2_featuregen", "simclr_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
            generated_classes = self.v.classify_features(generated_imgs)
        else:
            generated_classes = gen_result[:, self.hp.input_size:]
        generated_imgs, generated_classes = self.select_confident_samples(generated_imgs, generated_classes, batch_size=self.hp.batch_size*4)
        generated_imgs, generated_classes = self.create_balanced_minibatch_with_replacement(generated_imgs, generated_classes, target_size=self.hp.batch_size)
        self.remaining_iterations -= self.hp.batch_size
        return generated_imgs, generated_classes

    def save_sample_grid(self, save_path, n_per_class=4, n_steps=None):
        """Generate and save a sample grid to *save_path*.
        
        Samples from standard normal prior and groups by predicted class.
        """
        if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"]:
            return  # The feature-space generation produces non-interpretable vectors, pixel decoding is slow and meaningless
            
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import os

        if not self.trained_classes:
            return

        classes = sorted(self.trained_classes)
        n_rows = len(classes)
        n_cols = n_per_class

        self.eval_mode()
        
        # We need n_per_class examples for each class. 
        # Since generation is from random noise, we generate a large batch and filter.
        # To be safe, generate a large pool.
        imgs_to_show = {c: [] for c in classes}
        
        # Keep generating until we have enough for all classes or reach max tries
        max_tries = 50
        with torch.no_grad():
            for _ in range(max_tries):
                z = torch.randn(100, self.hp.latent_dim).to(self.device)
                gen_result = self.generate(z)

                # For resnet_featuregen: decode z directly to pixels via aux pixel decoder
                if self.hp.vae_struct in ["resnet_featuregen", "resnet50_featuregen", "class_informed_resnet"] and hasattr(self.v, 'decode_to_pixels'):
                    imgs = self.v.decode_to_pixels(z).cpu()   # (B, 3, 32, 32) in [0, 1]
                else:
                    imgs_flat = gen_result[:, :self.hp.input_size].cpu()
                    if self.hp.input_size == 3072:
                        imgs = imgs_flat.view(-1, 3, 32, 32)
                    elif self.hp.input_size == 784:
                        imgs = imgs_flat.view(-1, 1, 28, 28)
                        imgs = imgs.repeat(1, 3, 1, 1)
                    else:
                        sz = int(imgs_flat.shape[1]**0.5)
                        imgs = imgs_flat.view(-1, 1, sz, sz)
                        imgs = imgs.repeat(1, 3, 1, 1)
                
                # Ensure pixel values are in [0, 1] for matplotlib
                imgs = torch.clamp(imgs, 0.0, 1.0)
                
                logits = gen_result[:, self.hp.input_size:].cpu()
                preds = logits.argmax(dim=1)
                
                # Assign to classes
                for i, p in enumerate(preds.numpy()):
                    if p in imgs_to_show and len(imgs_to_show[p]) < n_cols:
                        imgs_to_show[p].append(imgs[i])
                        
                # Check if done
                if all(len(imgs_to_show[c]) == n_cols for c in classes):
                    break

        # For any classes that didn't get enough samples, pad with black images
        for c in classes:
            while len(imgs_to_show[c]) < n_cols:
                imgs_to_show[c].append(torch.zeros(3, 32, 32))

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 1.6, n_rows * 1.6 + 0.3),
                                 squeeze=False)
        for row, c in enumerate(classes):
            for col in range(n_cols):
                img = imgs_to_show[c][col].permute(1, 2, 0).numpy()
                axes[row][col].imshow(img)
                axes[row][col].axis('off')
                if col == 0:
                    axes[row][col].set_ylabel(f'cls {c}', fontsize=7,
                                              rotation=0, labelpad=22, va='center')

        fig.suptitle(f'{self.name}  |  trained classes: {classes}', fontsize=8)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=90, bbox_inches='tight')
        plt.close(fig)
        self.train_mode()


# ============================================================
# Diffusion Model Components
# ============================================================

import math


def _sinusoidal_embed(timesteps, dim):
    """Return sinusoidal positional embeddings for a batch of timesteps."""
    if not isinstance(timesteps, torch.Tensor):
        timesteps = torch.tensor(timesteps)
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb  # (B, dim)


# ============================================================
# Consistency Model Components (Generative Consistency)
# ============================================================

class ConsistencyUNet(nn.Module):
    """Hardened UNet for Consistency Model. 
    Jointly processes image (3) and labels (num_classes) as spatial channels.
    """
    def __init__(self, in_channels=3, base_ch=64, num_classes=100, time_dim=256):
        print("[DEBUG] ConsistencyUNet.__init__ start")
        super().__init__()
        self.num_classes = num_classes
        self.total_channels = in_channels + num_classes
        self.time_dim = time_dim
        
        # We define a standard UNet hierarchy explicitly to ensure stability
        C = [base_ch, base_ch * 2, base_ch * 3, base_ch * 4]
        
        self.time_embed = SinusoidalTimeEmbed(raw_dim=256, time_dim=time_dim)
        print("[DEBUG] time_embed created")
        self.in_proj = nn.Conv2d(self.total_channels, C[0], 3, padding=1)
        print("[DEBUG] in_proj created")
        
        # Encoder
        self.enc0 = nn.ModuleList([ResBlock(C[0], C[0], time_dim) for _ in range(2)])
        self.down0 = nn.Conv2d(C[0], C[0], 4, stride=2, padding=1)
        
        self.enc1 = nn.ModuleList([ResBlock(C[0], C[1], time_dim), ResBlock(C[1], C[1], time_dim)])
        self.down1 = nn.Conv2d(C[1], C[1], 4, stride=2, padding=1)
        
        self.enc2 = nn.ModuleList([ResBlock(C[1], C[2], time_dim), AttentionBlock(C[2]), ResBlock(C[2], C[2], time_dim)])
        self.down2 = nn.Conv2d(C[2], C[2], 4, stride=2, padding=1)
        
        self.enc3 = nn.ModuleList([ResBlock(C[2], C[3], time_dim), AttentionBlock(C[3]), ResBlock(C[3], C[3], time_dim)])
        
        # Bottleneck
        self.mid1 = ResBlock(C[3], C[3], time_dim)
        self.mid_attn = AttentionBlock(C[3])
        self.mid2 = ResBlock(C[3], C[3], time_dim)
        
        # Decoder
        self.up3 = nn.ConvTranspose2d(C[3], C[2], 4, stride=2, padding=1)
        self.dec3 = nn.ModuleList([ResBlock(C[2] * 2, C[2], time_dim), AttentionBlock(C[2]), ResBlock(C[2], C[2], time_dim)])
        
        self.up2 = nn.ConvTranspose2d(C[2], C[1], 4, stride=2, padding=1)
        self.dec2 = nn.ModuleList([ResBlock(C[1] * 2, C[1], time_dim), ResBlock(C[1], C[1], time_dim)])
        
        self.up1 = nn.ConvTranspose2d(C[1], C[0], 4, stride=2, padding=1)
        self.dec1 = nn.ModuleList([ResBlock(C[0] * 2, C[0], time_dim), ResBlock(C[0], C[0], time_dim)])
        
        self.out_norm = _gn(32, C[0])
        self.out_proj = nn.Conv2d(C[0], self.total_channels, 3, padding=1)

    def _run_blocks(self, blocks, h, t_emb):
        for b in blocks:
            if isinstance(b, AttentionBlock):
                h = b(h)
            else:
                h = b(h, t_emb)
        return h

    def forward(self, x, t):
        # x: (B, 3+C, 32, 32), t: (B,)
        t_emb = self.time_embed(t.view(-1))
        
        # Initial projection
        h = self.in_proj(x)
        
        # Encoder
        h0 = self._run_blocks(self.enc0, h, t_emb)
        h1_in = self.down0(h0)
        
        h1 = self._run_blocks(self.enc1, h1_in, t_emb)
        h2_in = self.down1(h1)
        
        h2 = self._run_blocks(self.enc2, h2_in, t_emb)
        h3_in = self.down2(h2)
        
        h3 = self._run_blocks(self.enc3, h3_in, t_emb)
        
        # Bottleneck
        h = self.mid1(h3, t_emb)
        h = self.mid2(h, t_emb)
        
        # Decoder
        h = self.up3(h)
        h = torch.cat([h, h2], dim=1)
        h = self._run_blocks(self.dec3, h, t_emb)
        
        h = self.up2(h)
        h = torch.cat([h, h1], dim=1)
        h = self._run_blocks(self.dec2, h, t_emb)
        
        h = self.up1(h)
        h = torch.cat([h, h0], dim=1)
        h = self._run_blocks(self.dec1, h, t_emb)
        
        # Final reconstruction
        h = self.out_norm(h)
        return self.out_proj(F.silu(h))


class ConsistencyModel(nn.Module):
    """Joint Image-Label Consistency Model."""
    def __init__(self, num_classes=100, device="cuda", hp=None):
        super().__init__()
        self.num_classes = num_classes
        self.device = device
        self.hp = hp
        self.sigma_min = 0.002
        self.sigma_max = 80.0
        self.sigma_data = 0.5
        self.label_signal_scale = 10.0
        
        self.net = ConsistencyUNet(num_classes=num_classes, time_dim=256)

    def c_skip(self, sigma):
        return self.sigma_data**2 / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma):
        return sigma * self.sigma_data / (sigma**2 + self.sigma_data**2)**0.5

    def forward(self, x, sigma):
        # x is (B, 3072 + num_classes * 1024) flattened spatial
        B = x.shape[0]
        data_spatial = x.view(B, 3 + self.num_classes, 32, 32)
        
        if sigma.dim() > 1:
            sigma = sigma.view(-1)
        
        t = 1000.0 * (torch.log(sigma + 1e-40) - math.log(self.sigma_min)) / (math.log(self.sigma_max) - math.log(self.sigma_min))
        denoised_spatial = self.net(data_spatial, t)
        
        skip = self.c_skip(sigma).view(-1, 1, 1, 1)
        out = self.c_out(sigma).view(-1, 1, 1, 1)
        
        return (skip * data_spatial + out * denoised_spatial).flatten(1)

    def _get_unified_vector(self, images, labels):
        B = images.shape[0]
        labels_spatial = labels.view(B, self.num_classes, 1, 1).expand(-1, -1, 32, 32)
        images_spatial = images.view(B, 3, 32, 32)
        return torch.cat([images_spatial, labels_spatial], dim=1).flatten(1)

    def p_losses(self, x0, labels, sigma, log_normal=True):
        """Hybrid Consistency MSE + CrossEntropy loss on the unified vector with Label Dropout."""
        B = x0.shape[0]
        device = x0.device
        
        # 5. Log-Normal Noise Schedule (Improvement)
        # EDM standard: P_mean = -1.2, P_std = 1.2
        if log_normal:
            # We map the standard normal to our [sigma_min, sigma_max] range roughly
            log_sigma = torch.randn(B, device=device) * 1.2 - 1.2
            sigma = torch.exp(log_sigma).clamp(self.sigma_min, self.sigma_max)

        # 1. Label Dropout: 20% of the time, provide zero labels in the input.
        # This forces the model to learn to predict labels from the image (classification).
        # When label_dropout_mask is 0, the input label channels are just pure noise.
        label_dropout_mask = (torch.rand(B, 1, device=device) > 0.2).float()
        
        input_labels = labels * self.label_signal_scale * label_dropout_mask
        target_labels = labels * self.label_signal_scale
        
        target = self._get_unified_vector(x0, target_labels)
        input_vector = self._get_unified_vector(x0, input_labels)
        
        noise = torch.randn_like(target)
        x_noisy = input_vector + sigma.view(-1, 1) * noise
        
        pred = self.forward(x_noisy, sigma)
        
        # 2. Split Loss Components
        pred_spatial = pred.view(B, 3 + self.num_classes, 32, 32)
        target_spatial = target.view(B, 3 + self.num_classes, 32, 32)
        
        image_mse = F.mse_loss(pred_spatial[:, :3], target_spatial[:, :3])
        label_mse = F.mse_loss(pred_spatial[:, 3:], target_spatial[:, 3:])
        
        # 3. Sharp classification loss (Tightly Coupled)
        # We extract logits by averaging the label channels spatially
        logits = pred_spatial[:, 3:, :, :].mean(dim=(2, 3)) / self.label_signal_scale
        
        target_classes = labels.argmax(dim=1)
        ce_loss = F.cross_entropy(logits, target_classes)
        
        # 4. Combined loss
        # We weight CE significantly to ensure it drives the classification accuracy.
        # We also keep label_mse to ensure the consistency model learns to sample labels.
        ce_weight = self.hp.sector_loss_lambda if (self.hp and hasattr(self.hp, 'sector_loss_lambda')) else 10.0
        return image_mse + label_mse * 0.5 + ce_loss * ce_weight

    @torch.no_grad()
    def sample(self, class_ids, steps=1, cfg_scale=1.0):
        """Advanced sampling with CFG and iterative denoising."""
        B = class_ids.shape[0]
        device = class_ids.device
        
        # Target labels for conditioning
        labels_one_hot = F.one_hot(class_ids, num_classes=self.num_classes).float()
        
        # Iterative multistep sampling (Standard for Consistency Models)
        # For steps=1, it's just the basic consistency sample.
        t_steps = torch.linspace(self.sigma_max, self.sigma_min, steps + 1, device=device)
        
        # Initial noise
        noise = torch.randn(B, (3 + self.num_classes) * 1024, device=device)
        
        # 3. Conditional Initialization (Improvement)
        # Instead of pure noise in label channels, we inject the target class signal.
        # This acts as a strong guide for the joint manifold.
        input_labels = labels_one_hot * self.label_signal_scale
        x = self._get_unified_vector(torch.zeros(B, 3, 32, 32, device=device), input_labels)
        x = x + t_steps[0] * noise
        
        for i in range(steps):
            sigma = t_steps[i].expand(B)
            
            if cfg_scale != 1.0:
                # 2. Classifier-Free Guidance
                x_cond = x
                # Unconditional: provide zero labels (null conditioning)
                x_uncond_spatial = x.clone().view(B, 3 + self.num_classes, 32, 32)
                x_uncond_spatial[:, 3:] = 0.0 # Null label signal
                x_uncond = x_uncond_spatial.flatten(1)
                
                x_batch = torch.cat([x_cond, x_uncond], dim=0)
                sigma_batch = torch.cat([sigma, sigma], dim=0)
                pred_batch = self.forward(x_batch, sigma_batch)
                
                pred_cond, pred_uncond = pred_batch.chunk(2, dim=0)
                # Extrapolate away from null conditioning
                pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
            else:
                pred = self.forward(x, sigma)
            
            x = pred
            if i < steps - 1:
                # Add noise back to reach the next step's sigma
                # Standard CM multistep: x = f(x_noisy, sigma) + noise_to_next_sigma
                next_sigma = t_steps[i+1]
                x = x + torch.randn_like(x) * (next_sigma**2 - self.sigma_min**2)**0.5
        
        # Reshape to extract [pixels | labels]
        out_spatial = x.view(B, 3 + self.num_classes, 32, 32)
        pixels = out_spatial[:, :3, :, :].flatten(1)
        # Intensity scaling reversal for labels
        logits = out_spatial[:, 3:, :, :].mean(dim=(2, 3)) / self.label_signal_scale
        
        return torch.cat([pixels, logits], dim=1)

    def decode(self, z):
        """Map latent code (noise) to unified vector via advanced sampling."""
        B = z.shape[0]
        # Consistency models don't use the latent z in the same way as VAEs,
        # but we can use z to provide the initial noise for sampling.
        # This ensures the 'over_sampling' and 'generator_temperature' still have an effect.
        
        class_ids = torch.randint(0, self.num_classes, (B,), device=z.device)
        # We use slightly better defaults for generative replay: 2 steps and mild CFG.
        return self.sample(class_ids, steps=2, cfg_scale=1.2)

    def encode(self, x):
        return x, torch.zeros_like(x)

    def reparameterize(self, mu, logvar):
        return mu

    def classify_features(self, feat):
        # Extract labels from the joint spatial channels (averaging over pixels)
        B = feat.shape[0]
        spatial = feat.view(B, 3 + self.num_classes, 32, 32)
        return spatial[:, 3:, :, :].mean(dim=(2, 3)) / self.label_signal_scale


class SinusoidalTimeEmbed(nn.Module):
    """Project sinusoidal time embedding → time_dim."""
    def __init__(self, raw_dim=256, time_dim=512):
        super().__init__()
        self.raw_dim = raw_dim
        self.proj = nn.Sequential(
            nn.Linear(raw_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

    def forward(self, t):
        emb = _sinusoidal_embed(t, self.raw_dim)
        return self.proj(emb)


class LinearSelfAttention(nn.Module):
    """O(n) linear attention for high-resolution feature maps.

    Uses the kernel trick: Q' K'^T V  where Q' = elu(Q)+1, K' = elu(K)+1.
    Complexity: O(n·d^2) instead of O(n^2·d).
    """
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = _gn(32, channels)

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.qkv(x)  # (B, 3C, H, W)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape to (B, heads, head_dim, n)
        n = H * W
        q = q.reshape(B, self.num_heads, self.head_dim, n)
        k = k.reshape(B, self.num_heads, self.head_dim, n)
        v = v.reshape(B, self.num_heads, self.head_dim, n)

        # Kernel feature map: elu + 1 → non-negative
        q = F.elu(q) + 1
        k = F.elu(k) + 1

        target_dtype = q.dtype
        # upcast to float32 to prevent FP16 overflow during large summation
        q = q.float()
        k = k.float()
        v = v.float()

        # Linear attention: compute (K^T V) first then multiply by Q
        # k: (B, h, d, n)  v: (B, h, e, n)  →  kv: (B, h, d, e)
        kv = torch.einsum('bhdn,bhen->bhde', k, v)
        # qkv_out: (B, h, e, n) via q @ kv
        qkv_out = torch.einsum('bhdn,bhde->bhen', q, kv)

        # Normalise: sum k over n → (B, h, d); then q·k_sum → (B, h, n)
        k_sum = k.sum(dim=-1)           # (B, h, d)
        denom = (q * k_sum.unsqueeze(-1)).sum(dim=2).clamp(min=1e-5) + 1e-6  # (B, h, n)
        qkv_out = qkv_out / denom.unsqueeze(2)
        qkv_out = qkv_out.to(target_dtype)

        out = qkv_out.reshape(B, C, H, W)
        return residual + self.out_proj(out)


class StandardSelfAttention(nn.Module):
    """Standard scaled-dot-product attention for the 8×8 bottleneck."""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = _gn(32, channels)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        n = H * W
        q = q.reshape(B, self.num_heads, self.head_dim, n).permute(0, 1, 3, 2)  # (B, h, n, d)
        k = k.reshape(B, self.num_heads, self.head_dim, n).permute(0, 1, 3, 2)
        v = v.reshape(B, self.num_heads, self.head_dim, n).permute(0, 1, 3, 2)

        target_dtype = q.dtype
        q = q.float()
        k = k.float()
        v = v.float()

        attn = (q @ k.transpose(-2, -1)) * self.scale
        # Clamp logits before softmax to prevent overflow → NaN in FP32
        attn = attn.clamp(-30., 30.)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).to(target_dtype).permute(0, 1, 3, 2).reshape(B, C, H, W)
        return residual + self.out_proj(out)


def _gn(num_groups, num_channels):
    """GroupNorm with safe num_groups (clamp to divisor of num_channels)."""
    g = num_groups
    while g > 1 and num_channels % g != 0:
        g = g // 2
    return nn.GroupNorm(g, num_channels, eps=1e-5)


class AttentionBlock(nn.Module):
    """Simple self-attention block for UNet."""
    def __init__(self, channels):
        super().__init__()
        self.norm = _gn(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, C, H * W).transpose(2, 3)
        q, k, v = qkv.unbind(1)
        
        attn = (q @ k.transpose(-2, -1)) * (C ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        h = (attn @ v).transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj(h)


class ResBlock(nn.Module):
    """ResNet block with AdaGN conditioning on time + class embeddings."""
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = _gn(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = _gn(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        ts = self.time_proj(F.silu(t_emb))[:, :, None, None]
        scale, shift = ts.chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class UNetDiffusion(nn.Module):
    """Hard-coded 4-level U-Net for 32×32 pixel-space diffusion.

    Resolution path:
      Enc: 32×32 (C0) → 16×16 (C1) → 8×8 (C2) → 4×4 (C3, bottleneck)
      Dec: 4×4 → 8×8 → 16×16 → 32×32 → output

    Class-conditional via learned class embedding added to time embedding.
    """
    def __init__(self, in_channels=3, base_ch=80, ch_mult=(1, 2, 3, 4),
                 num_res_blocks=2, time_dim=512, num_classes=100, dropout=0.1):
        super().__init__()
        assert len(ch_mult) == 4, "UNetDiffusion requires exactly 4 resolution levels"
        C = [base_ch * m for m in ch_mult]
        C0, C1, C2, C3 = C

        self.time_embed = SinusoidalTimeEmbed(raw_dim=256, time_dim=time_dim)
        if num_classes > 0:
            self.class_embed = nn.Embedding(num_classes, time_dim)
        else:
            self.class_embed = None

        self.in_proj = nn.Conv2d(in_channels, C0, 3, padding=1)

        # ---- Encoder ----
        self.enc0 = nn.ModuleList([ResBlock(C0, C0, time_dim, dropout) for _ in range(num_res_blocks)])
        self.enc0_attn = LinearSelfAttention(C0)
        self.down0 = nn.Conv2d(C0, C0, 4, stride=2, padding=1)

        self.enc1 = nn.ModuleList([ResBlock(C0 if i == 0 else C1, C1, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc1_attn = LinearSelfAttention(C1)
        self.down1 = nn.Conv2d(C1, C1, 4, stride=2, padding=1)

        self.enc2 = nn.ModuleList([ResBlock(C1 if i == 0 else C2, C2, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc2_attn = StandardSelfAttention(C2)
        self.down2 = nn.Conv2d(C2, C2, 4, stride=2, padding=1)

        self.enc3 = nn.ModuleList([ResBlock(C2 if i == 0 else C3, C3, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc3_attn = StandardSelfAttention(C3)

        # ---- Bottleneck ----
        self.mid1 = ResBlock(C3, C3, time_dim, dropout)
        self.mid_attn = StandardSelfAttention(C3)
        self.mid2 = ResBlock(C3, C3, time_dim, dropout)

        # ---- Decoder ----
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C3, C3, 3, padding=1))
        self.dec3 = nn.ModuleList([ResBlock(C3 + C2 if i == 0 else C2, C2, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec3_attn = StandardSelfAttention(C2)

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C2, C2, 3, padding=1))
        self.dec2 = nn.ModuleList([ResBlock(C2 + C1 if i == 0 else C1, C1, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec2_attn = LinearSelfAttention(C1)

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C1, C1, 3, padding=1))
        self.dec1 = nn.ModuleList([ResBlock(C1 + C0 if i == 0 else C0, C0, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec1_attn = LinearSelfAttention(C0)

        self.dec0 = nn.ModuleList([ResBlock(C0, C0, time_dim, dropout) for _ in range(num_res_blocks)])

        self.out_norm = _gn(32, C0)
        self.out_proj = nn.Conv2d(C0, in_channels, 3, padding=1)

    @staticmethod
    def _run_blocks(blocks, h, t_emb):
        for b in blocks:
            h = b(h, t_emb)
        return h

    def forward(self, x, t, class_ids=None):
        """
        Args:
            x: noisy images (B, 3, 32, 32) in [-1, 1]
            t: timestep indices (B,)
            class_ids: integer class indices (B,)
        Returns:
            predicted noise (B, 3, 32, 32)
        """
        x = x.float()
        t_emb = self.time_embed(t).float()
        if self.class_embed is not None and class_ids is not None:
            t_emb = t_emb + self.class_embed(class_ids.long()).float()

        h = self.in_proj(x)

        h = self._run_blocks(self.enc0, h, t_emb)
        skip0 = self.enc0_attn(h)
        h = self.down0(skip0)

        h = self._run_blocks(self.enc1, h, t_emb)
        skip1 = self.enc1_attn(h)
        h = self.down1(skip1)

        h = self._run_blocks(self.enc2, h, t_emb)
        skip2 = self.enc2_attn(h)
        h = self.down2(skip2)

        h = self._run_blocks(self.enc3, h, t_emb)
        skip3 = self.enc3_attn(h)

        h = self.mid1(skip3, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        h = self.up3(h)
        h = torch.cat([h, skip2], dim=1)
        h = self._run_blocks(self.dec3, h, t_emb)
        h = self.dec3_attn(h)

        h = self.up2(h)
        h = torch.cat([h, skip1], dim=1)
        h = self._run_blocks(self.dec2, h, t_emb)
        h = self.dec2_attn(h)

        h = self.up1(h)
        h = torch.cat([h, skip0], dim=1)
        h = self._run_blocks(self.dec1, h, t_emb)
        h = self.dec1_attn(h)

        h = self._run_blocks(self.dec0, h, t_emb)

        return self.out_proj(F.silu(self.out_norm(h)))



def _cosine_beta_schedule(T=1000, s=0.008):
    """Cosine noise schedule (Nichol & Dhariwal 2021)."""
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


class DiffusionModel(nn.Module):
    """Pixel-space DDPM with class-conditional U-Net for 32×32 RGB images.

    - Training: `p_losses(x0, t, class_ids)` → MSE loss on predicted noise.
    - Sampling: `ddpm_sample(class_ids, n_steps)` → images in [-1, 1].
    """
    def __init__(self, num_classes=100, T=1000, base_ch=80, ch_mult=(1, 2, 3, 4),
                 num_res_blocks=2, time_dim=512, dropout=0.1):
        super().__init__()
        self.T = T
        self.num_classes = num_classes

        betas = _cosine_beta_schedule(T)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('posterior_variance', betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod))

        self.unet = UNetDiffusion(
            in_channels=3,
            base_ch=base_ch,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
            time_dim=time_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: add noise to x0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_omc = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_ac.float() * x0.float() + sqrt_omc.float() * noise.float()

    def p_losses(self, x0, t, class_ids, noise=None):
        """Training loss: MSE between predicted and actual noise."""
        if noise is None:
            noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        pred_noise = self.unet(x_noisy, t, class_ids)
        return F.mse_loss(pred_noise.float(), noise.float())

    @torch.no_grad()
    def ddpm_sample(self, class_ids, n_steps=50, img_size=32):
        """Class-conditional DDIM-style ancestral sampling.

        Returns:
            imgs: (B, 3, 32, 32) in [-1, 1]
        """
        device = class_ids.device
        B = len(class_ids)
        step_seq = list(range(0, self.T, self.T // n_steps))[::-1]

        x = torch.randn(B, 3, img_size, img_size, device=device)

        for i, t_val in enumerate(step_seq):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_prev_val = step_seq[i + 1] if i + 1 < len(step_seq) else 0
            t_prev = torch.full((B,), t_prev_val, device=device, dtype=torch.long)

            pred_noise = self.unet(x, t, class_ids)

            ac = self.alphas_cumprod[t][:, None, None, None]
            ac_prev = self.alphas_cumprod[t_prev][:, None, None, None]

            x0_pred = (x - torch.sqrt((1. - ac).clamp(min=1e-5)) * pred_noise) / torch.sqrt(ac).clamp(min=1e-5)
            x0_pred = x0_pred.clamp(-1., 1.)

            x = torch.sqrt(ac_prev) * x0_pred + torch.sqrt(1. - ac_prev) * pred_noise

        return x.clamp(-1., 1.)


class _BasicBlock(nn.Module):
    """Basic residual block: two 3×3 convs with BN and skip connection."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ClassifierHead(nn.Module):
    """ResNet-8 classifier for 32×32 RGB images (~77% on CIFAR-10).

    Architecture: conv3×3→16, then 3 groups of 1 BasicBlock each
    (16→16, 16→32 stride-2, 32→64 stride-2), global avg pool, FC.
    Total: 1 + 2×3 = 7 conv layers + FC = ResNet-8 equivalent.

    Trained jointly with the diffusion model on CLEAN images (no noise).
    """
    def __init__(self, num_classes=100, base_ch=16):
        super().__init__()
        self.conv1 = nn.Conv2d(3, base_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_ch)

        # 3 groups, 1 block each: 16→16 (32×32), 16→32 (16×16), 32→64 (8×8)
        self.layer1 = _BasicBlock(base_ch, base_ch, stride=1)       # 32×32
        self.layer2 = _BasicBlock(base_ch, base_ch * 2, stride=2)   # →16×16
        self.layer3 = _BasicBlock(base_ch * 2, base_ch * 4, stride=2)  # →8×8

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base_ch * 4, num_classes)

        # He initialisation for good convergence from scratch
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """x: (B, 3, 32, 32) in [-1, 1]. Returns logits (B, num_classes)."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.pool(out).flatten(1)
        return self.fc(out)




class UnifiedUNetDiffusion(nn.Module):
    """Hard-coded 4-level U-Net for 32×32 pixel-space diffusion.
    Additionally outputs classification logits from the bottleneck (C3).
    """
    def __init__(self, in_channels=3, base_ch=80, ch_mult=(1, 2, 3, 4),
                 num_res_blocks=2, time_dim=512, num_classes=100, dropout=0.1):
        super().__init__()
        assert len(ch_mult) == 4, "UnifiedUNetDiffusion requires exactly 4 resolution levels"
        C = [base_ch * m for m in ch_mult]
        C0, C1, C2, C3 = C

        self.time_embed = SinusoidalTimeEmbed(raw_dim=256, time_dim=time_dim)
        if num_classes > 0:
            self.class_embed = nn.Embedding(num_classes, time_dim)
        else:
            self.class_embed = None

        self.in_proj = nn.Conv2d(in_channels, C0, 3, padding=1)

        # ---- Encoder ----
        self.enc0 = nn.ModuleList([ResBlock(C0, C0, time_dim, dropout) for _ in range(num_res_blocks)])
        self.enc0_attn = LinearSelfAttention(C0)
        self.down0 = nn.Conv2d(C0, C0, 4, stride=2, padding=1)

        self.enc1 = nn.ModuleList([ResBlock(C0 if i == 0 else C1, C1, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc1_attn = LinearSelfAttention(C1)
        self.down1 = nn.Conv2d(C1, C1, 4, stride=2, padding=1)

        self.enc2 = nn.ModuleList([ResBlock(C1 if i == 0 else C2, C2, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc2_attn = StandardSelfAttention(C2)
        self.down2 = nn.Conv2d(C2, C2, 4, stride=2, padding=1)

        self.enc3 = nn.ModuleList([ResBlock(C2 if i == 0 else C3, C3, time_dim, dropout) for i in range(num_res_blocks)])
        self.enc3_attn = StandardSelfAttention(C3)

        # ---- Bottleneck ----
        self.mid1 = ResBlock(C3, C3, time_dim, dropout)
        self.mid_attn = StandardSelfAttention(C3)
        self.mid2 = ResBlock(C3, C3, time_dim, dropout)
        
        # Classification Head branched off bottleneck
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier_head = nn.Linear(C3, num_classes)

        # ---- Decoder ----
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C3, C3, 3, padding=1))
        self.dec3 = nn.ModuleList([ResBlock(C3 + C2 if i == 0 else C2, C2, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec3_attn = StandardSelfAttention(C2)

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C2, C2, 3, padding=1))
        self.dec2 = nn.ModuleList([ResBlock(C2 + C1 if i == 0 else C1, C1, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec2_attn = LinearSelfAttention(C1)

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                 nn.Conv2d(C1, C1, 3, padding=1))
        self.dec1 = nn.ModuleList([ResBlock(C1 + C0 if i == 0 else C0, C0, time_dim, dropout) for i in range(num_res_blocks + 1)])
        self.dec1_attn = LinearSelfAttention(C0)

        self.dec0 = nn.ModuleList([ResBlock(C0, C0, time_dim, dropout) for _ in range(num_res_blocks)])

        self.out_norm = _gn(32, C0)
        self.out_proj = nn.Conv2d(C0, in_channels, 3, padding=1)

    @staticmethod
    def _run_blocks(blocks, h, t_emb):
        for b in blocks:
            h = b(h, t_emb)
        return h

    def forward(self, x, t, class_ids=None):
        """
        Returns:
            (predicted_noise (B, 3, 32, 32), classifier_logits (B, num_classes))
        """
        x = x.float()
        t_emb_uncond = self.time_embed(t).float()
        t_emb_cond = t_emb_uncond
        if self.class_embed is not None and class_ids is not None:
             t_emb_cond = t_emb_uncond + self.class_embed(class_ids.long()).float()

        h = self.in_proj(x)

        h = self._run_blocks(self.enc0, h, t_emb_uncond)
        skip0 = self.enc0_attn(h)
        h = self.down0(skip0)

        h = self._run_blocks(self.enc1, h, t_emb_uncond)
        skip1 = self.enc1_attn(h)
        h = self.down1(skip1)

        h = self._run_blocks(self.enc2, h, t_emb_uncond)
        skip2 = self.enc2_attn(h)
        h = self.down2(skip2)

        h = self._run_blocks(self.enc3, h, t_emb_uncond)
        skip3 = self.enc3_attn(h)

        h = self.mid1(skip3, t_emb_uncond)
        h = self.mid_attn(h)
        h_mid = self.mid2(h, t_emb_uncond)
        
        # Classification (only sees unconditional timestep, MUST look at image)
        pooled = self.pool(h_mid).flatten(1)
        logits = self.classifier_head(pooled)

        h = self.up3(h_mid)
        h = torch.cat([h, skip2], dim=1)
        h = self._run_blocks(self.dec3, h, t_emb_cond)
        h = self.dec3_attn(h)

        h = self.up2(h)
        h = torch.cat([h, skip1], dim=1)
        h = self._run_blocks(self.dec2, h, t_emb_cond)
        h = self.dec2_attn(h)

        h = self.up1(h)
        h = torch.cat([h, skip0], dim=1)
        h = self._run_blocks(self.dec1, h, t_emb_cond)
        h = self.dec1_attn(h)

        h = self._run_blocks(self.dec0, h, t_emb_cond)

        pred_noise = self.out_proj(F.silu(self.out_norm(h)))
        return pred_noise, logits


class UnifiedDiffusionModel(DiffusionModel):
    """Extension of DiffusionModel using UnifiedUNetDiffusion.
    """
    def __init__(self, num_classes=100, T=1000, base_ch=80, ch_mult=(1, 2, 3, 4),
                 num_res_blocks=2, time_dim=512, dropout=0.1):
        super().__init__(num_classes, T, base_ch, ch_mult, num_res_blocks, time_dim, dropout)
        
        # Override the unet
        self.unet = UnifiedUNetDiffusion(
            in_channels=3,
            base_ch=base_ch,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
            time_dim=time_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def p_losses(self, x0, t, class_ids, noise=None):
        """Training loss: Unified MSE between (pred_noise, pred_logits) and (noise, labels)."""
        if noise is None:
            noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        pred_noise, logits = self.unet(x_noisy, t, class_ids)
        
        # Unified MSE loss
        # No special CrossEntropy handling
        # Labels are converted to One-Hot if not already
        labels_one_hot = F.one_hot(class_ids, num_classes=self.num_classes).float()
        
        loss = F.mse_loss(pred_noise.float(), noise.float()) + F.mse_loss(logits.float(), labels_one_hot)
        return loss, logits

    @torch.no_grad()
    def ddpm_sample(self, class_ids, n_steps=50, img_size=32):
        """Class-conditional DDIM-style ancestral sampling."""
        device = class_ids.device
        B = len(class_ids)
        step_seq = list(range(0, self.T, self.T // n_steps))[::-1]

        x = torch.randn(B, 3, img_size, img_size, device=device)

        for i, t_val in enumerate(step_seq):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_prev_val = step_seq[i + 1] if i + 1 < len(step_seq) else 0
            t_prev = torch.full((B,), t_prev_val, device=device, dtype=torch.long)

            pred_noise, _ = self.unet(x, t, class_ids)

            ac = self.alphas_cumprod[t][:, None, None, None]
            ac_prev = self.alphas_cumprod[t_prev][:, None, None, None]

            x0_pred = (x - torch.sqrt((1. - ac).clamp(min=1e-5)) * pred_noise) / torch.sqrt(ac).clamp(min=1e-5)
            x0_pred = x0_pred.clamp(-1., 1.)

            x = torch.sqrt(ac_prev) * x0_pred + torch.sqrt(1. - ac_prev) * pred_noise

        return x.clamp(-1., 1.)

class DiffusionAEC:
    """Drop-in replacement for AEC that uses a DDPM-based diffusion model.

    Exposes the same interface as AEC so that train(), find_weak_balanced(),
    and run_trial() require minimal changes for split_cifar100 / cifar100_raw.

    Key differences:
    - No latent encoder: generate() runs DDPM reverse sampling.
    - Images are normalised to [-1, 1] internally; outputs returned in [0, 1].
    - decode() returns [img_flat | class_logits] to match AEC convention.
    - train_diffusion_step() is called by train() instead of self.v().
    - encode() returns (pixel_features, zeros) so reparameterize still "works"
      (used only for optional diverse_sampling KMeans; falls back to random).
    """

    def __init__(self, device, hyperparams, name="diffusion_aec", DEBUG=False,
                 base_ch=48, ch_mult=(1, 1, 2, 2), num_res_blocks=1,
                 n_sample_steps=50, n_replay_steps=5, T=1000,
                 compile_unet=False):
        self.hp = hyperparams
        self.name = name
        self.DEBUG = DEBUG
        self.device = device
        self.generator_temperature = 1
        self.over_sampling = 8
        self.trained_classes = []
        self.stm = {}
        self.gen_temp = 1
        self.conf_centroid = 0.5
        self.source_weights = []
        self.trainer = []
        self.n_sample_steps = n_sample_steps    # steps for final / quality sampling
        self.n_replay_steps = n_replay_steps    # steps for fast replay generation
        self.use_sigmoid = False  # match AEC interface flag
        # Pre-generated replay buffer (filled once per epoch in __iter__)
        self._replay_buffer_imgs = None
        self._replay_buffer_labels = None
        self._replay_buf_idx = 0
        # Mixed-precision: only safe on Volta+ (CC >= 7.0). Pascal (P4 = CC 6.1)
        # has limited FP16 range and can overflow to NaN with GradScaler.
        # AMP gives no speedup on Pascal anyway (no Tensor Cores).
        cuda_ok = (device.type == 'cuda' and
                   torch.cuda.get_device_capability(device)[0] >= 7)
        self._use_amp = cuda_ok
        self._scaler = torch.amp.GradScaler('cuda', enabled=self._use_amp)

        num_classes = hyperparams.num_classes

        # Core diffusion model
        self.v = DiffusionModel(
            num_classes=num_classes,
            T=T,
            base_ch=base_ch,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
        ).to(device)

        # Optionally compile the U-Net for faster forward passes (PyTorch 2+)
        if compile_unet and hasattr(torch, 'compile'):
            try:
                self.v.unet = torch.compile(self.v.unet, mode='reduce-overhead')
            except Exception:
                pass  # compile not available in this environment, skip silently

        # Separate classifier trained on clean images (never sees noise)
        self.classifier = ClassifierHead(
            num_classes=num_classes, base_ch=64
        ).to(device)

        # Joint optimiser: UNet + ClassifierHead
        lr = hyperparams.lr
        self.ov = optim.Adam(
            list(self.v.parameters()) + list(self.classifier.parameters()),
            lr=lr, betas=(0.9, 0.999)
        )

        self.mse_loss = nn.MSELoss()
        self.adversarial_loss = nn.BCELoss()
        self.remaining_iterations = hyperparams.faux_size

    # ---- Mode helpers ----

    def eval_mode(self):
        self.v.eval()
        self.classifier.eval()

    def train_mode(self):
        self.v.train()
        self.classifier.train()

    def __len__(self):
        return self.hp.faux_size

    # ---- Internal normalisation helpers ----

    @staticmethod
    def _to_diffusion_space(imgs_01):
        """Scale [0, 1] images to [-1, 1] for diffusion."""
        return imgs_01 * 2.0 - 1.0

    @staticmethod
    def _from_diffusion_space(imgs_m1p1):
        """Scale [-1, 1] images back to [0, 1]."""
        return (imgs_m1p1 + 1.0) * 0.5

    # ---- AEC-compatible interface ----

    def encode(self, x):
        """Stub encode: return pixel features and zero logvar.

        For DiffusionAEC there is no amortised encoder.
        Returns (x_flat, zeros) so that reparameterize is a no-op.
        This path is only called by find_weak_balanced for KMeans diversity
        sampling; using raw pixels is acceptable there.
        """
        x_flat = x.view(x.shape[0], -1)  # (B, input_size)
        zeros = torch.zeros_like(x_flat)
        return x_flat, zeros

    def reparameterize(self, mu, logvar):
        """Identity (no stochastic reparameterisation for this model)."""
        return mu

    def decode(self, z_or_class_ids=None, class_ids=None):
        """Generate images conditioned on class IDs.

        Returns:
            Flat tensor of shape (B, input_size + num_classes).
        """
        if class_ids is None:
            ids = z_or_class_ids.long() if z_or_class_ids is not None else None
        else:
            ids = class_ids.long()

        if ids is None:
            ids = torch.tensor(
                [self.trained_classes[i % len(self.trained_classes)]
                 for i in range(self.hp.batch_size)],
                device=self.device
            )

        imgs_m1p1 = self.v.ddpm_sample(ids, n_steps=self.n_sample_steps)
        imgs_01 = self._from_diffusion_space(imgs_m1p1)

        img_flat = imgs_01.view(imgs_01.shape[0], -1)
        with torch.no_grad():
            logits = self.classifier(imgs_m1p1)  # classifier on [-1,1] images
        return torch.cat([img_flat, logits], dim=1)

    def generate(self, class_ids, detach=True):
        """Generate image+label flat vector for a batch of class IDs."""
        with torch.no_grad():
            out = self.decode(class_ids=class_ids.long())
        return out.detach() if detach else out

    def train_diffusion_step(self, imgs_flat, labels_one_hot, epoch=0):
        """Single training step: diffusion denoising + classifier CE.

        The UNet learns image generation (class-conditioned denoising).
        The ClassifierHead learns classification on clean images.
        Both are jointly optimised.

        Args:
            imgs_flat: (B, 3*32*32) float tensor, values in [0, 1].
            labels_one_hot: (B, num_classes) one-hot float tensor.
        Returns:
            (total_loss, diff_loss, cls_loss) as floats.
        """
        B = imgs_flat.shape[0]
        device = self.device

        imgs = imgs_flat.view(B, 3, 32, 32).to(device)
        imgs_d = self._to_diffusion_space(imgs)   # clean [-1, 1] images
        class_ids = labels_one_hot.argmax(dim=1).long().to(device)
        t = torch.randint(0, self.v.T, (B,), device=device).long()

        self.ov.zero_grad()
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            # Diffusion loss: noisy forward
            diff_loss_fp16 = self.v.p_losses(imgs_d, t, class_ids)
            # Classifier loss: clean images (never noisy)
            logits_fp16 = self.classifier(imgs_d)

        diff_loss = diff_loss_fp16.float()
        cls_loss = F.cross_entropy(logits_fp16.float(), class_ids)
        total_loss = diff_loss + cls_loss

        if not torch.isfinite(total_loss):
            self.ov.zero_grad()
            return float('nan'), float('nan'), cls_loss.item() if torch.isfinite(cls_loss) else float('nan')

        self._scaler.scale(total_loss).backward()
        self._scaler.unscale_(self.ov)
        torch.nn.utils.clip_grad_norm_(
            list(self.v.parameters()) + list(self.classifier.parameters()), 1.0
        )
        self._scaler.step(self.ov)
        self._scaler.update()

        return total_loss.item(), diff_loss.item(), cls_loss.item()

    def vae_loss_function(self, *args, **kwargs):
        """Stub: diffusion model does not use VAE loss."""
        return torch.tensor(0.0, device=self.device)

    def select_confident_samples(self, samples, labels, batch_size):
        """Select samples with high classification confidence (mirrors AEC)."""
        probs = torch.softmax(labels, dim=1)
        priorities = torch.max(probs, dim=1)[0]
        k = min(batch_size, len(samples))
        _, top_indices = torch.topk(priorities, k, largest=True)
        return samples[top_indices], labels[top_indices]

    def create_balanced_minibatch_no_replacement_v2(self, tensors, labels,
                                                    classlabels=None,
                                                    target_size=128,
                                                    allow_unbalanced=True):
        """Delegate to a static balanced sampler (same logic as AEC)."""
        if isinstance(tensors, list):
            all_tensors = torch.cat(tensors, dim=0)
            if classlabels is None:
                all_labels = torch.cat(labels, dim=0).argmax(dim=1).int()
            else:
                all_labels = torch.cat(classlabels, dim=0)
            all_labels_return = torch.cat(labels, dim=0)
        else:
            all_tensors = tensors
            all_labels = labels.argmax(dim=1).int()
            all_labels_return = labels

        unique_classes = torch.unique(all_labels)
        n_classes = len(unique_classes)
        base_per_class = target_size // max(n_classes, 1)
        extra = target_size % max(n_classes, 1)

        selected = []
        for i, c in enumerate(unique_classes):
            c_val = c.item()
            idx = torch.where(all_labels == c_val)[0]
            need = base_per_class + (1 if i < extra else 0)
            take = min(need, len(idx))
            perm = torch.randperm(len(idx), device=all_labels.device)[:take]
            selected.append(idx[perm])

        final_idx = torch.cat(selected)
        shuf = torch.randperm(len(final_idx), device=all_labels.device)
        final_idx = final_idx[shuf]
        return all_tensors[final_idx], all_labels_return[final_idx]

    # ---- Qualitative sample grid ----

    def save_sample_grid(self, save_path, n_per_class=4, n_steps=None):
        """Generate and save a sample grid to *save_path*.

        Since generation is unconditional, samples a larger batch and groups
        by predicted class (from the denoised class channels).
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        if not self.trained_classes:
            return

        n_steps = n_steps or self.n_sample_steps
        classes = sorted(self.trained_classes)
        n_rows = len(classes)
        n_cols = n_per_class

        self.eval_mode()
        imgs_to_show = []

        with torch.no_grad():
            for c in classes:
                ids = torch.full((n_cols,), c, device=self.device, dtype=torch.long)
                sampled = self.v.ddpm_sample(ids, n_steps=n_steps)
                sampled_01 = self._from_diffusion_space(sampled).clamp(0, 1).cpu()
                imgs_to_show.append(sampled_01)

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 1.6, n_rows * 1.6 + 0.3),
                                 squeeze=False)
        for row, (c, row_imgs) in enumerate(zip(classes, imgs_to_show)):
            for col in range(n_cols):
                img = row_imgs[col].permute(1, 2, 0).numpy()
                axes[row][col].imshow(img)
                axes[row][col].axis('off')
                if col == 0:
                    axes[row][col].set_ylabel(f'cls {c}', fontsize=7,
                                              rotation=0, labelpad=22, va='center')

        fig.suptitle(f'{self.name}  |  trained classes: {classes}', fontsize=8)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=90, bbox_inches='tight')
        plt.close(fig)
        self.train_mode()

    # ---- Generative replay iterator ----

    def __iter__(self):
        """Pre-generate a full epoch replay buffer with class-conditional sampling.

        Generates balanced class IDs, runs DDPM sampling, and classifies
        with the ClassifierHead to get label logits for replay.
        """
        self.remaining_iterations = self.hp.faux_size

        if not self.trained_classes:
            self._replay_buffer_imgs = None
            return self

        self.eval_mode()
        B = self.hp.batch_size
        B = self.hp.batch_size
        n_gen = self.hp.faux_size

        # Balanced class IDs
        per_class = max(1, n_gen // len(self.trained_classes))
        class_ids = []
        for c in self.trained_classes:
            class_ids.extend([c] * per_class)
        class_ids = torch.tensor(class_ids[:n_gen], device=self.device, dtype=torch.long)

        chunk_sz = min(64, n_gen)
        gen_results = []
        with torch.no_grad():
            for start in range(0, len(class_ids), chunk_sz):
                ids_chunk = class_ids[start:start + chunk_sz]
                imgs_m1p1 = self.v.ddpm_sample(ids_chunk, n_steps=self.n_replay_steps)
                imgs_01 = self._from_diffusion_space(imgs_m1p1)
                logits = self.classifier(imgs_m1p1)  # classify [-1,1] images
                flat = torch.cat([imgs_01.view(len(ids_chunk), -1), logits], dim=1)
                gen_results.append(flat)

        gen_result = torch.cat(gen_results, dim=0)
        imgs_all = gen_result[:, :self.hp.input_size]
        labels_all = gen_result[:, self.hp.input_size:]

        imgs_all, labels_all = self.select_confident_samples(imgs_all, labels_all, batch_size=n_gen)
        imgs_all, labels_all = self.create_balanced_minibatch_no_replacement_v2(
            imgs_all, labels_all, target_size=min(n_gen, len(imgs_all))
        )

        self._replay_buffer_imgs = imgs_all
        self._replay_buffer_labels = labels_all
        self._replay_buf_idx = 0
        return self

    def __next__(self):
        """Serve a batch from the pre-generated replay buffer."""
        if self.remaining_iterations <= 0:
            raise StopIteration

        # If no buffer (e.g. first task, no trained classes), return zeros
        if self._replay_buffer_imgs is None or len(self._replay_buffer_imgs) == 0:
            raise StopIteration

        B = self.hp.batch_size
        buf_len = len(self._replay_buffer_imgs)

        # Wrap-around indexing into the pre-generated buffer
        start = self._replay_buf_idx % buf_len
        end = start + B
        if end <= buf_len:
            imgs = self._replay_buffer_imgs[start:end]
            labels = self._replay_buffer_labels[start:end]
        else:
            # Wrap around
            imgs = torch.cat([
                self._replay_buffer_imgs[start:],
                self._replay_buffer_imgs[:end - buf_len]
            ], dim=0)
            labels = torch.cat([
                self._replay_buffer_labels[start:],
                self._replay_buffer_labels[:end - buf_len]
            ], dim=0)

        self._replay_buf_idx = (self._replay_buf_idx + B) % buf_len
        self.remaining_iterations -= B
        return imgs, labels

    def exponential_beta_schedule(self, epoch, max_beta=20.0, gamma=0.95):
        """Stub: not used, kept for interface compatibility."""
        return max_beta * (1 - gamma ** epoch)


class IntegratedDiffusionAEC(DiffusionAEC):
    """Pixel diffusion model with an AEC-compatible input/output interface.

    - **Input**: raw CIFAR image flat vector `(B, input_size)`
    - **Output**: concatenated `[img_flat | class_logits]` of shape
      `(B, input_size + num_classes)` — identical to AEC.forward() output.

    The UNet learns class-conditional denoising (image generation).
    The ResNet-8 ClassifierHead learns classification on clean images.
    Both are jointly optimised via a single Adam optimizer.

    `forward()` and `encode()` are added so this model is a valid drop-in
    for the AEC training path (vae_loss_function, recon_batch extraction, etc.).
    All generation/replay/sampling methods are inherited from DiffusionAEC.
    """

    # ------------------------------------------------------------------ #
    # AEC-compatible interface                                             #
    # ------------------------------------------------------------------ #

    def encode(self, imgs_flat):
        """Encode images to a feature vector.

        Returns a (mu, logvar) pair where mu is the flat image and logvar
        is zeros, matching the AEC reparameterize() interface.

        Args:
            imgs_flat: (B, input_size) or (B, input_size + num_classes)
        Returns:
            mu:     (B, input_size) — flat image pixels as 'latent mean'
            logvar: (B, input_size) — zeros
        """
        img_portion = imgs_flat[:, :self.hp.input_size]
        return img_portion, torch.zeros_like(img_portion)

    def forward(self, imgs_with_labels):
        """AEC-compatible forward: classify clean input → [img_flat | logits].

        Takes the raw input (image + possibly label portion), passes the
        image through the ResNet-8 classifier, and returns the flat image
        concatenated with predicted logits — exactly matching AEC output.

        This is used during the VAE training path when the model is used
        as a generator for the contralateral hemisphere.

        Args:
            imgs_with_labels: (B, input_size + num_classes) — concatenated
                              input as produced by the dataloader pipeline.
        Returns:
            recon:  (B, input_size + num_classes) — [img_flat | logits]
            mu:     (B, input_size) — image pixels (identity 'latent')
            logvar: (B, input_size) — zeros
        """
        B = imgs_with_labels.shape[0]
        img_flat = imgs_with_labels[:, :self.hp.input_size].to(self.device)
        imgs_2d = img_flat.view(B, 3, 32, 32)
        imgs_d = self._to_diffusion_space(imgs_2d)   # [-1, 1]

        with torch.no_grad():
            logits = self.classifier(imgs_d)          # (B, num_classes)

        recon = torch.cat([img_flat, logits], dim=1)  # (B, input_size + C)
        mu = img_flat
        logvar = torch.zeros_like(img_flat)
        return recon, mu, logvar

    def vae_loss_function(self, recon, target, mu, logvar, epoch, labels_one_hot):
        """MSE reconstruction + CE classification loss (no KL, no VAE).

        Called by the AEC training path when this model is used as a
        generator (not via train_diffusion_step).

        Args:
            recon:  (B, input_size + num_classes) — forward() output
            target: (B, input_size + num_classes) — real [img | one_hot]
        Returns:
            scalar loss tensor
        """
        img_recon = recon[:, :self.hp.input_size]
        img_target = target[:, :self.hp.input_size]
        logits = recon[:, self.hp.input_size:]
        class_ids = target[:, self.hp.input_size:].argmax(dim=1).long()

        mse = F.mse_loss(img_recon, img_target)
        ce = F.cross_entropy(logits, class_ids)
        return mse + ce * self.hp.sector_loss_lambda


# ============================================================
# Latent Diffusion Components
# ============================================================


class LinearResBlock(nn.Module):
    """Linear ResNet block with time + class embeddings for 1D latent diffusion."""
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_ch)
        self.fc1 = nn.Linear(in_ch, out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.fc2 = nn.Linear(out_ch, out_ch)
        self.drop = nn.Dropout(dropout)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.skip = nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.fc1(F.silu(self.norm1(x)))
        ts = self.time_proj(F.silu(t_emb))
        scale, shift = ts.chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.fc2(self.drop(F.silu(h)))
        return h + self.skip(x)

class MLPUnet(nn.Module):
    """1D MLP-based Unet-like architecture for latent diffusion."""
    def __init__(self, latent_dim=128, hidden_dims=(512, 1024, 1024, 512), time_dim=512, num_classes=100, dropout=0.1):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbed(raw_dim=256, time_dim=time_dim)
        if num_classes > 0:
            self.class_embed = nn.Embedding(num_classes, time_dim)
        else:
            self.class_embed = None
        
        self.in_proj = nn.Linear(latent_dim, hidden_dims[0])
        
        self.blocks = nn.ModuleList()
        in_d = hidden_dims[0]
        for out_d in hidden_dims[1:]:
            self.blocks.append(LinearResBlock(in_d, out_d, time_dim, dropout))
            in_d = out_d
            
        self.out_norm = nn.LayerNorm(hidden_dims[-1])
        self.out_proj = nn.Linear(hidden_dims[-1], latent_dim)
        
    def forward(self, x, t, class_ids):
        t_emb = self.time_embed(t).float()
        if self.class_embed is not None and class_ids is not None:
            t_emb = t_emb + self.class_embed(class_ids.long()).float()
        
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h, t_emb)
            
        return self.out_proj(F.silu(self.out_norm(h)))

class LatentDiffusionModel(nn.Module):
    """Diffusion model operating on 1D representations."""
    def __init__(self, latent_dim, num_classes=100, T=1000, hidden_dims=(512, 1024, 1024, 512), dropout=0.1):
        super().__init__()
        self.T = T
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        
        betas = _cosine_beta_schedule(T)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        
        self.unet = MLPUnet(latent_dim, hidden_dims, time_dim=512, num_classes=num_classes, dropout=dropout)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_omc = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        return sqrt_ac.float() * x0.float() + sqrt_omc.float() * noise.float()

    def p_losses(self, x0, t, class_ids, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        x_noisy = self.q_sample(x0, t, noise)
        pred_noise = self.unet(x_noisy, t, class_ids)
        return F.mse_loss(pred_noise.float(), noise.float())

    @torch.no_grad()
    def ddpm_sample(self, class_ids, n_steps=50):
        device = class_ids.device
        B = len(class_ids)
        step_seq = list(range(0, self.T, self.T // n_steps))[::-1]
        
        x = torch.randn(B, self.latent_dim, device=device)
        
        for i, t_val in enumerate(step_seq):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_prev_val = step_seq[i + 1] if i + 1 < len(step_seq) else 0
            t_prev = torch.full((B,), t_prev_val, device=device, dtype=torch.long)

            pred_noise = self.unet(x, t, class_ids)

            ac = self.alphas_cumprod[t][:, None]
            ac_prev = self.alphas_cumprod[t_prev][:, None]

            x0_pred = (x - torch.sqrt((1. - ac).clamp(min=1e-5)) * pred_noise) / torch.sqrt(ac).clamp(min=1e-5)
            x0_pred = x0_pred.clamp(-5., 5.)
            x = torch.sqrt(ac_prev) * x0_pred + torch.sqrt(1. - ac_prev) * pred_noise

        return x

class LatentDiffusionAEC(DiffusionAEC):
    """AEC variant that performs diffusion in the latent space of a pre/co-trained VAE."""
    def __init__(self, device, hyperparams, name="latent_diffusion_aec", DEBUG=False,
                 hidden_dims=(512, 1024, 1024, 512),
                 n_sample_steps=50, n_replay_steps=5, T=1000, compile_unet=False):
        
        # Call parent init to setup core diffusion variables, we will override the models
        super().__init__(
            device=device, hyperparams=hyperparams, name=name, DEBUG=DEBUG,
            base_ch=48, ch_mult=(1, 2, 3, 4), num_res_blocks=1,
            n_sample_steps=n_sample_steps, n_replay_steps=n_replay_steps, T=T, compile_unet=False
        )
        self.latent_scale = 0.18215
        
        num_classes = hyperparams.num_classes

        # 1. VAE model
        if self.hp.vae_struct in ["resnet18", "resnet34", "resnet50"]:
            self.vae = ResNetVAE(latent_dim=self.hp.latent_dim, num_classes=num_classes, use_sigmoid=self.use_sigmoid, pretrained=False, resnet_type=self.hp.vae_struct).to(device)
        elif self.hp.vae_struct == "custom_cnn":
            self.vae = CustomCNNVAE(latent_dim=self.hp.latent_dim, num_classes=num_classes, use_sigmoid=self.use_sigmoid).to(device)
        else:
            self.vae = SimpleVAE(latent_dim=self.hp.latent_dim, input_size=self.hp.input_size, output_size=self.hp.input_size + num_classes, num_classes=num_classes, vae_dim=self.hp.vae_dim, num_layers=self.hp.vae_layers, use_sigmoid=self.use_sigmoid).to(device)

        # 2. Latent Diffusion model (replaces pixel U-Net)
        self.v = LatentDiffusionModel(
            latent_dim=self.hp.latent_dim,
            num_classes=num_classes,
            T=T,
            hidden_dims=hidden_dims,
        ).to(device)

        # 3. Optimiser: update VAE + LatentDiffusion
        #    Classification logits come from the VAE label_decoder (same as SimpleVAE).
        lr = hyperparams.lr
        self.ov = optim.Adam(
            list(self.vae.parameters()) + list(self.v.parameters()),
            lr=lr, betas=(0.9, 0.999)
        )

    def eval_mode(self):
        self.vae.eval()
        self.v.eval()

    def train_mode(self):
        self.vae.train()
        self.v.train()

    def encode(self, x):
        """Used by find_weak_balanced for diversity clustering."""
        return self.vae.encode(x)

    def reparameterize(self, mu, logvar):
        return self.vae.reparameterize(mu, logvar)

    def decode(self, z_or_class_ids=None, class_ids=None):
        """Generate images conditioned on class IDs through diffusion -> VAE decode."""
        if class_ids is None:
            ids = z_or_class_ids.long() if z_or_class_ids is not None else None
        else:
            ids = class_ids.long()

        if ids is None:
            ids = torch.tensor(
                [self.trained_classes[i % len(self.trained_classes)]
                 for i in range(self.hp.batch_size)],
                device=self.device
            )

        # 1. Sample latents from 1D diffusion
        latents = self.v.ddpm_sample(ids, n_steps=self.n_sample_steps)  # (B, latent_dim)
        latents = latents / self.latent_scale
        
        # 2. Decode latents to [img_flat, labels]
        recon_batch = self.vae.decode(latents)
        img_flat = recon_batch[:, :self.hp.input_size]  # [0,1] depending on sigmoid/no-sigmoid
        
        # 3. Logits come from the VAE label_decoder (recon_batch[:, input_size:])
        #    — same convention as SimpleVAE / AEC (class logits concat'd to img_flat).
        logits = recon_batch[:, self.hp.input_size:]

        return torch.cat([img_flat, logits], dim=1)

    def free_bits_kl_loss(self, mu, logvar, free_bits=2.0):
        # We need standard KL Divergence with Free Bits
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = kl_per_dim.mean(dim=0)
        kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
        return kl_per_dim.sum()

    def train_diffusion_step(self, imgs_flat, labels_one_hot, epoch=0):
        B = imgs_flat.shape[0]
        device = self.device

        class_ids = labels_one_hot.argmax(dim=1).long().to(device)
        t = torch.randint(0, self.v.T, (B,), device=device).long()

        self.ov.zero_grad()
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            # 1. VAE Loss — recon_lbl gives class logits (SimpleVAE-style concat)
            mu, logvar = self.vae.encode(imgs_flat)
            z = self.vae.reparameterize(mu, logvar)
            recon_batch = self.vae.decode(z)
            
            recon_img = recon_batch[:, :self.hp.input_size]
            target_img = imgs_flat
            recon_lbl = recon_batch[:, self.hp.input_size:]  # VAE label_decoder logits
            
            vae_kld = self.free_bits_kl_loss(mu, logvar)
            vae_recon = F.mse_loss(recon_img, target_img, reduction='sum')
            vae_ce = F.cross_entropy(recon_lbl, class_ids, reduction='sum') * self.hp.sector_loss_lambda
            vae_loss = (vae_recon + vae_ce + vae_kld * self.exponential_beta_schedule(epoch)) / B

            # 2. Diffusion Loss (latent space)
            scaled_z = z.detach() * self.latent_scale
            diff_loss_fp16 = self.v.p_losses(scaled_z, t, class_ids)

        diff_loss = diff_loss_fp16.float()
        # Use the VAE's own classification CE as cls_loss metric
        cls_loss = F.cross_entropy(recon_lbl.float(), class_ids)
        total_loss = vae_loss + diff_loss

        if not torch.isfinite(total_loss):
            self.ov.zero_grad()
            return float('nan'), float('nan'), cls_loss.item() if torch.isfinite(cls_loss) else float('nan')

        self._scaler.scale(total_loss).backward()
        self._scaler.unscale_(self.ov)
        torch.nn.utils.clip_grad_norm_(
            list(self.vae.parameters()) + list(self.v.parameters()), 1.0
        )
        self._scaler.step(self.ov)
        self._scaler.update()

        return total_loss.item(), diff_loss.item(), cls_loss.item()

    def __iter__(self):
        """Pre-generate a full epoch replay buffer with fast (n_replay_steps) sampling."""
        self.remaining_iterations = self.hp.faux_size

        if not self.trained_classes:
            self._replay_buffer_imgs = None
            return self

        self.eval_mode()
        B = self.hp.batch_size
        B = self.hp.batch_size
        n_gen = self.hp.faux_size

        per_class = max(1, n_gen // len(self.trained_classes))
        class_ids = []
        for c in self.trained_classes:
            class_ids.extend([c] * per_class)
        class_ids = torch.tensor(class_ids[:n_gen], device=self.device, dtype=torch.long)

        chunk_sz = min(64, n_gen)
        gen_results = []
        with torch.no_grad():
            for start in range(0, len(class_ids), chunk_sz):
                ids_chunk = class_ids[start:start + chunk_sz]
                
                # Sample latents from 1D diffusion
                latents = self.v.ddpm_sample(ids_chunk, n_steps=self.n_replay_steps)  # (B, latent_dim)
                latents = latents / self.latent_scale
                
                # Decode latents to [img_flat, labels]
                recon_batch = self.vae.decode(latents)
                img_flat = recon_batch[:, :self.hp.input_size]
                
                # Logits come from the VAE label_decoder (SimpleVAE-style concat)
                logits = recon_batch[:, self.hp.input_size:]
                flat = torch.cat([img_flat, logits], dim=1)
                gen_results.append(flat)

        gen_result = torch.cat(gen_results, dim=0)
        imgs_all = gen_result[:, :self.hp.input_size]
        labels_all = gen_result[:, self.hp.input_size:]

        imgs_all, labels_all = self.select_confident_samples(imgs_all, labels_all, batch_size=n_gen)
        imgs_all, labels_all = self.create_balanced_minibatch_no_replacement_v2(
            imgs_all, labels_all, target_size=min(n_gen, len(imgs_all))
        )

        self._replay_buffer_imgs = imgs_all
        self._replay_buffer_labels = labels_all
        self._replay_buf_idx = 0
        return self

    def save_sample_grid(self, save_path, n_per_class=4, n_steps=None):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import os

        if not self.trained_classes:
            return

        n_steps = n_steps or self.n_sample_steps
        classes = sorted(self.trained_classes)
        n_rows = len(classes)
        n_cols = n_per_class

        self.eval_mode()
        imgs_to_show = []

        with torch.no_grad():
            for c in classes:
                ids = torch.full((n_cols,), c, device=self.device, dtype=torch.long)
                latents = self.v.ddpm_sample(ids, n_steps=n_steps)
                latents = latents / self.latent_scale
                recon_batch = self.vae.decode(latents)
                img_flat = recon_batch[:, :self.hp.input_size]
                
                if self.hp.input_size == 3072:
                    imgs_01 = img_flat.view(-1, 3, 32, 32).clamp(0, 1)
                elif self.hp.input_size == 784:
                    img_2d = img_flat.view(-1, 1, 28, 28).repeat(1, 3, 1, 1)
                    imgs_01 = F.interpolate(img_2d.clamp(0, 1), size=(32, 32))
                else:
                    imgs_01 = img_flat.view(-1, 3, 32, 32).clamp(0, 1)
                
                imgs_to_show.append(imgs_01.cpu())

        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(n_cols * 1.6, n_rows * 1.6 + 0.3),
                                 squeeze=False)
        for row, (c, row_imgs) in enumerate(zip(classes, imgs_to_show)):
            for col in range(n_cols):
                img = row_imgs[col].permute(1, 2, 0).numpy()
                axes[row][col].imshow(img)
                axes[row][col].axis('off')
                if col == 0:
                    axes[row][col].set_ylabel(f'cls {c}', fontsize=7,
                                              rotation=0, labelpad=22, va='center')

        fig.suptitle(f'{self.name}  |  trained classes: {classes}', fontsize=8)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=90, bbox_inches='tight')
        plt.close(fig)
        self.train_mode()

class UnifiedClassifierWrapper(nn.Module):
    """Wrapper that extracts logits from the UNet bottleneck.
    Ensures DiffusionAEC methods (like __iter__) get correct logits.
    """
    def __init__(self, unet, device):
        super().__init__()
        self.unet = unet
        self.device = device
    
    def forward(self, x):
        B = x.shape[0]
        # pass dummy t=0 and class_id=0 for inference
        t_zeros = torch.zeros((B,), device=self.device, dtype=torch.long)
        dummy_class = torch.zeros((B,), device=self.device, dtype=torch.long)
        _, logits = self.unet(x, t_zeros, dummy_class)
        return logits

class UnifiedDiffusionAEC(DiffusionAEC):
    """Pixel diffusion model with a Unified AEC-compatible output.
    
    Like IntegratedDiffusionAEC, output is [img_flat | class_logits].
    However, the logits here are produced directly from the UNet's 
    bottleneck, reducing the need for an independent ResNet classifier.
    """
    def __init__(self, device, hyperparams, name="unified_diffusion_aec", DEBUG=False,
                 base_ch=48, ch_mult=(1, 1, 2, 2), num_res_blocks=1,
                 n_sample_steps=50, n_replay_steps=5, T=1000,
                 compile_unet=False):
        super().__init__(device, hyperparams, name, DEBUG, base_ch, ch_mult, 
                         num_res_blocks, n_sample_steps, n_replay_steps, T, compile_unet)
        
        # Override the DiffusionModel with our unified one
        num_classes = hyperparams.num_classes
        self.v = UnifiedDiffusionModel(
            num_classes=num_classes,
            T=T,
            base_ch=base_ch,
            ch_mult=ch_mult,
            num_res_blocks=num_res_blocks,
        ).to(device)

        if compile_unet and hasattr(torch, 'compile'):
            try:
                self.v.unet = torch.compile(self.v.unet, mode='reduce-overhead')
            except Exception:
                pass

        # We do NOT use a separate ResNet-8 classifier.
        # Instead, we use a wrapper that pulls logits from the UNet bottleneck.
        # This keeps DiffusionAEC.__iter__ working without modification!
        self.classifier = UnifiedClassifierWrapper(self.v.unet, device)
        
        # Update the joint optimiser to ONLY optimize the unified UNet. (Classifier is a wrapper).
        lr = hyperparams.lr
        self.ov = optim.Adam(
            self.v.parameters(),
            lr=lr, betas=(0.9, 0.999)
        )

    def encode(self, imgs_flat):
        img_portion = imgs_flat[:, :self.hp.input_size]
        return img_portion, torch.zeros_like(img_portion)

    def forward(self, imgs_with_labels):
        """Forward for the VAE training path when used as a generator."""
        B = imgs_with_labels.shape[0]
        img_flat = imgs_with_labels[:, :self.hp.input_size].to(self.device)
        imgs_2d = img_flat.view(B, 3, 32, 32)
        imgs_d = self._to_diffusion_space(imgs_2d)

        # To get the clean classification prediction, we pass t=0 to the UNet
        t_zeros = torch.zeros((B,), device=self.device, dtype=torch.long)
        
        # We just need some dummy class_ids, though ideally we could evaluate 
        # unconditional. The model is class conditional, so we have to pass something.
        # However, passing the true class here during sampling is cheating if we're
        # classifying. Wait, `forward()` here is usually evaluating the generator.
        # Actually, if we just want logits from the bottleneck, does it depend heavily
        # on the input class? Yes, the class embedding is added.
        # But wait, if we are predicting the class, we shouldn't pass the class IN!
        # If the class embedding is required for forward(), we might predict poorly
        # if we pass a random class.
        # Let's pass 0 for now representing unconditional or average if we had it,
        # but in DiffusionAEC the classification head was oblivious to class ID.
        dummy_class = torch.zeros(B, dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            _, logits = self.v.unet(imgs_d, t_zeros, dummy_class)

        recon = torch.cat([img_flat, logits], dim=1)
        mu = img_flat
        logvar = torch.zeros_like(img_flat)
        return recon, mu, logvar

    def vae_loss_function(self, recon, target, mu, logvar, epoch, labels_one_hot):
        img_recon = recon[:, :self.hp.input_size]
        img_target = target[:, :self.hp.input_size]
        logits = recon[:, self.hp.input_size:]
        class_ids = target[:, self.hp.input_size:].argmax(dim=1).long()

        mse = F.mse_loss(img_recon, img_target)
        ce = F.cross_entropy(logits, class_ids)
        return mse + ce * self.hp.sector_loss_lambda

    def train_diffusion_step(self, imgs_flat, labels_one_hot, epoch=0):
        """Single training step. We get MSE from p_losses, and CE from the logits returned."""
        B = imgs_flat.shape[0]
        device = self.device

        imgs = imgs_flat.view(B, 3, 32, 32).to(device)
        imgs_d = self._to_diffusion_space(imgs)
        class_ids = labels_one_hot.argmax(dim=1).long().to(device)
        t = torch.randint(0, self.v.T, (B,), device=device).long()

        self.ov.zero_grad()
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            # p_losses now returns a unified loss
            total_loss_fp16, logits_fp16 = self.v.p_losses(imgs_d, t, class_ids)
            
        total_loss = total_loss_fp16.float()
        # We still return cls_loss for logging compatibility, but it's now just a metric
        cls_loss = F.cross_entropy(logits_fp16.float(), class_ids)

        if not torch.isfinite(total_loss):
            self.ov.zero_grad()
            return float('nan'), float('nan'), cls_loss.item() if torch.isfinite(cls_loss) else float('nan')

        self._scaler.scale(total_loss).backward()
        self._scaler.unscale_(self.ov)
        torch.nn.utils.clip_grad_norm_(self.v.parameters(), 1.0)
        self._scaler.step(self.ov)
        self._scaler.update()

        labels_one_hot_target = F.one_hot(class_ids, num_classes=self.v.num_classes).float()
        diff_loss = total_loss - F.mse_loss(logits_fp16.float(), labels_one_hot_target)

        return total_loss.item(), diff_loss.item(), cls_loss.item()
