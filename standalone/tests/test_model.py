import torch
import pytest
from model import HyperParams, SimpleVAE, AEC, DiffusionModel, DiffusionAEC, ResNetFeatureGenVAE

def test_hyperparams_init():
    """Test HyperParams initialization with default and custom values."""
    hp = HyperParams()
    assert hp.input_size == 28*28
    assert hp.num_classes == 10
    
    hp_custom = HyperParams(input_size=100, num_classes=5)
    assert hp_custom.input_size == 100
    assert hp_custom.num_classes == 5

def test_simple_vae_forward():
    """Test SimpleVAE forward pass."""
    latent_dim = 16
    input_size = 784
    batch_size = 8
    vae = SimpleVAE(latent_dim=latent_dim, input_size=input_size, 
                    output_size=input_size, num_classes=10, vae_dim=128)
    
    x = torch.randn(batch_size, input_size)
    recon, mu, logvar = vae(x)
    
    assert recon.shape == (batch_size, input_size)
    assert mu.shape == (batch_size, latent_dim)
    assert logvar.shape == (batch_size, latent_dim)

def test_aec_init():
    """Test AEC initialization."""
    device = torch.device("cpu")
    hp = HyperParams(vae_dim=128, latent_dim=16)
    aec = AEC(hyperparams=hp, name="test_aec", device=device)
    
    assert aec.name == "test_aec"
    assert isinstance(aec.v, SimpleVAE)
    assert aec.generator_temperature == 1

def test_aec_generate():
    """Test AEC sample generation."""
    device = torch.device("cpu")
    hp = HyperParams(vae_dim=128, latent_dim=16)
    aec = AEC(hyperparams=hp, name="test_aec", device=device)
    
    z = torch.randn(5, hp.latent_dim)
    samples = aec.generate(z)
    
    assert samples.shape == (5, hp.input_size)


# -------------------------------------------------------------------
# DiffusionModel tests
# -------------------------------------------------------------------

def _make_diffusion_hp(batch_size=4, num_classes=100, faux_size=16):
    """Create HyperParams suitable for DiffusionAEC."""
    return HyperParams(
        input_size=3*32*32,
        output_size=3*32*32 + num_classes,
        num_classes=num_classes,
        latent_dim=128,
        vae_struct="diffusion",
        loss_type="mse",
        lr=1e-4,
        batch_size=batch_size,
        faux_size=faux_size,
    )


def test_diffusion_model_param_count():
    """DiffusionModel with large config should be 15M–30M parameters."""
    model = DiffusionModel(num_classes=100, T=10, base_ch=80, ch_mult=(1, 2, 3, 4), num_res_blocks=2)
    n = sum(p.numel() for p in model.parameters())
    assert 15_000_000 <= n <= 30_000_000, f"Parameter count {n} out of expected range [15M, 30M]"


def test_diffusion_model_small_config():
    """Default small DiffusionModel should be under 5M parameters."""
    model = DiffusionModel(num_classes=100, T=10, base_ch=48, ch_mult=(1, 1, 2, 2), num_res_blocks=1)
    n = sum(p.numel() for p in model.parameters())
    assert n < 5_000_000, f"Small model param count {n} should be < 5M"


def test_diffusion_model_forward():
    """DiffusionModel forward (p_losses) should return a scalar loss."""
    torch.manual_seed(0)
    model = DiffusionModel(num_classes=10, T=10, base_ch=32, ch_mult=(1, 2, 2, 4), num_res_blocks=1)
    B = 2
    x0 = torch.randn(B, 3, 32, 32)
    t = torch.randint(0, 10, (B,)).long()
    class_ids = torch.tensor([0, 1], dtype=torch.long)
    loss = model.p_losses(x0, t, class_ids)
    assert loss.shape == torch.Size([]), "Loss should be a scalar"
    assert not torch.isnan(loss), "Loss should not be NaN"


def test_diffusion_aec_generate():
    """DiffusionAEC.generate() should return (batch, input_size+num_classes)."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    # Small model for speed
    hp = _make_diffusion_hp(batch_size=4, num_classes=10)
    aec = DiffusionAEC(device=device, hyperparams=hp, name="test_diff",
                       base_ch=32, ch_mult=(1, 2, 2, 4), num_res_blocks=1,
                       n_sample_steps=2, T=10)
    aec.trained_classes = [0, 1, 2, 3]
    class_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    out = aec.generate(class_ids, detach=True)
    assert out.shape == (4, 3*32*32 + 10), f"Expected (4, {3*32*32+10}), got {out.shape}"


def test_diffusion_aec_iter():
    """DiffusionAEC.__next__() should return (imgs, labels) with correct shapes."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    hp = _make_diffusion_hp(batch_size=4, num_classes=10, faux_size=8)
    aec = DiffusionAEC(device=device, hyperparams=hp, name="test_diff_iter",
                       base_ch=32, ch_mult=(1, 2, 2, 4), num_res_blocks=1,
                       n_sample_steps=2, T=10)
    aec.trained_classes = [0, 1]
    aec.over_sampling = 2

    it = iter(aec)
    imgs, labels = next(it)
    assert imgs.shape[1] == 3*32*32, f"Expected img width {3*32*32}, got {imgs.shape[1]}"
    assert labels.shape[1] == 10, f"Expected label width 10, got {labels.shape[1]}"


def test_diffusion_aec_train_step():
    """train_diffusion_step should return finite losses."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    hp = _make_diffusion_hp(batch_size=2, num_classes=10)
    aec = DiffusionAEC(device=device, hyperparams=hp, name="test_diff_train",
                       base_ch=32, ch_mult=(1, 2, 2, 4), num_res_blocks=1,
                       n_sample_steps=2, T=10)
    imgs = torch.rand(2, 3*32*32)
    import torch.nn.functional as F
    labels = F.one_hot(torch.tensor([0, 1]), 10).float()
    total_l, diff_l, cls_l = aec.train_diffusion_step(imgs, labels)
    assert not torch.isnan(torch.tensor(total_l)), "Total loss should not be NaN"
    assert total_l > 0, "Total loss should be positive"


def test_integrated_diffusion_aec_forward():
    """IntegratedDiffusionAEC forward() should return correct shapes."""
    from model import IntegratedDiffusionAEC
    import torch.nn.functional as F
    torch.manual_seed(0)
    device = torch.device("cpu")
    hp = _make_diffusion_hp(batch_size=4, num_classes=10)
    model = IntegratedDiffusionAEC(
        device=device, hyperparams=hp, name="test_int_diff",
        base_ch=32, ch_mult=(1, 2, 2, 4), num_res_blocks=1,
        n_sample_steps=2, T=10
    )
    assert isinstance(model, DiffusionAEC), "IntegratedDiffusionAEC must subclass DiffusionAEC"

    imgs_flat = torch.rand(4, 3*32*32)
    labels_oh = F.one_hot(torch.tensor([0, 2, 5, 7]), 10).float()
    x_in = torch.cat([imgs_flat, labels_oh], dim=1)

    recon, mu, logvar = model.forward(x_in)
    assert recon.shape == (4, 3*32*32 + 10), f"recon shape wrong: {recon.shape}"
    assert mu.shape == (4, 3*32*32)
    assert (logvar == 0).all()

    mu2, lv2 = model.encode(x_in)
    assert mu2.shape == (4, 3*32*32)
    assert (lv2 == 0).all()

    loss = model.vae_loss_function(recon, x_in, mu, logvar, epoch=0, labels_one_hot=labels_oh)
    assert loss.shape == torch.Size([])
    assert torch.isfinite(loss)

def test_unified_diffusion_aec_forward():
    from model import UnifiedDiffusionAEC
    from model import HyperParams
    
    device = torch.device('cpu')
    hp = HyperParams(num_classes=10, latent_dim=16)
    hp.input_size = 3*32*32
    
    model = UnifiedDiffusionAEC(
        device=device,
        hyperparams=hp,
        name="test_unified",
        base_ch=16,
        ch_mult=(1, 1, 1, 1),
        num_res_blocks=1,
        n_sample_steps=2,
    )

    imgs = torch.rand(4, 3*32*32, device=device)
    labels = torch.zeros(4, 10, device=device)
    labels[:, 0] = 1.0  # One-hot
    
    imgs_with_labels = torch.cat([imgs, labels], dim=1)
    
    recon, mu, logvar = model.forward(imgs_with_labels)
    
    assert recon.shape == (4, 3*32*32 + 10)
    assert mu.shape == (4, 3*32*32)
    assert logvar.shape == (4, 3*32*32)

    # Test training step
    total_loss, diff_loss, cls_loss = model.train_diffusion_step(imgs, labels)
    
    assert isinstance(total_loss, float)
    assert isinstance(diff_loss, float)
    assert isinstance(cls_loss, float)


# -------------------------------------------------------------------
# ResNetFeatureGenVAE tests
# -------------------------------------------------------------------

FEATURE_DIM_L2 = 128 * 16 * 16   # 32768  (layer2 tap)
FEATURE_DIM_L3 = 256 * 8 * 8     # 16384  (layer3 tap)


def test_resnet_featuregen_init_layer2():
    """ResNetFeatureGenVAE (layer2) should init with correct feature_dim."""
    model = ResNetFeatureGenVAE(latent_dim=16, num_classes=10, feature_layer=2)
    assert model.feature_dim == FEATURE_DIM_L2
    assert model.feature_channels == 128
    assert model.feature_spatial == 16


def test_resnet_featuregen_init_layer3():
    """ResNetFeatureGenVAE (layer3) should init with correct feature_dim."""
    model = ResNetFeatureGenVAE(latent_dim=16, num_classes=10, feature_layer=3)
    assert model.feature_dim == FEATURE_DIM_L3
    assert model.feature_channels == 256
    assert model.feature_spatial == 8


def test_resnet_featuregen_get_features():
    """get_features() should return (B, feature_dim) from raw 32x32 images."""
    model = ResNetFeatureGenVAE(latent_dim=16, num_classes=10, feature_layer=2)
    model.eval()
    B = 4
    x = torch.randn(B, 3, 32, 32)
    with torch.no_grad():
        feats = model.get_features(x)
    assert feats.shape == (B, FEATURE_DIM_L2), f"Expected ({B}, {FEATURE_DIM_L2}), got {feats.shape}"


def test_resnet_featuregen_forward_shapes():
    """forward() should return (recon, mu, logvar) with correct shapes."""
    torch.manual_seed(42)
    model = ResNetFeatureGenVAE(latent_dim=16, num_classes=10, feature_layer=2)
    model.eval()
    B = 4
    x = torch.randn(B, 3, 32, 32)

    with torch.no_grad():
        recon, mu, logvar = model(x)

    expected_recon = FEATURE_DIM_L2 + 10
    assert recon.shape == (B, expected_recon), f"recon: expected ({B},{expected_recon}), got {recon.shape}"
    assert mu.shape == (B, 16), f"mu: {mu.shape}"
    assert logvar.shape == (B, 16), f"logvar: {logvar.shape}"


def test_resnet_featuregen_decode_shape():
    """decode() should return (B, feature_dim + num_classes)."""
    model = ResNetFeatureGenVAE(latent_dim=32, num_classes=100, feature_layer=2)
    model.eval()
    B = 8
    z = torch.randn(B, 32)
    with torch.no_grad():
        out = model.decode(z)
    assert out.shape == (B, FEATURE_DIM_L2 + 100), f"decode shape: {out.shape}"


def test_resnet_featuregen_freeze():
    """freeze_early_layers() should freeze only the early encoder parameters."""
    model = ResNetFeatureGenVAE(latent_dim=16, num_classes=10, feature_layer=2)

    # All params trainable initially
    n_before = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.freeze_early_layers()

    frozen = [p for p in model.parameters() if not p.requires_grad]
    trainable = [p for p in model.parameters() if p.requires_grad]

    assert len(frozen) > 0, "Should have frozen some parameters"
    assert len(trainable) > 0, "Should still have trainable parameters"

    # Verify the unified output head is still trainable
    head_trainable = [p for p in model.classifier_head.parameters() if p.requires_grad]
    assert len(head_trainable) > 0, "classifier_head should remain trainable"

    # Verify frozen includes conv1 parameters
    conv1_frozen = all(not p.requires_grad for p in model.encoder_conv1.parameters())
    assert conv1_frozen, "encoder_conv1 should be frozen"

    # Verify layer3/4 are still trainable
    layer4_trainable = [p for p in model.encoder_layer4.parameters() if p.requires_grad]
    assert len(layer4_trainable) > 0, "encoder_layer4 should remain trainable"


def test_aec_resnet_featuregen_dispatch():
    """AEC with vae_struct='resnet_featuregen' should create a ResNetFeatureGenVAE."""
    device = torch.device("cpu")
    feature_dim = FEATURE_DIM_L2
    hp = HyperParams(
        vae_struct="resnet_featuregen",
        latent_dim=16,
        num_classes=10,
        input_size=feature_dim,
        output_size=feature_dim + 10,
        loss_type="mse",
    )
    aec = AEC(device=device, hyperparams=hp, name="test_featuregen", use_sigmoid=False)
    assert isinstance(aec.v, ResNetFeatureGenVAE), f"Expected ResNetFeatureGenVAE, got {type(aec.v)}"
    assert aec.v.feature_dim == feature_dim


def test_aec_decorrelation_loss():
    """Test AEC loss with decorrelation penalty."""
    device = torch.device('cpu')
    hp = HyperParams(vae_dim=128, latent_dim=16, decorrelation_lambda=0.5, free_bits=2.0, max_beta=10.0, beta_gamma=0.9)
    aec = AEC(hyperparams=hp, name='test_decorr', device=device)
    
    x = torch.rand(8, hp.input_size)
    recon, mu, logvar = aec.v(x)
    loss = aec.vae_loss_function(recon, x, mu, logvar, 1, None)
    
    assert loss.shape == torch.Size([]), 'Loss should be scalar'
    assert not torch.isnan(loss), 'Loss should not be NaN'
    loss.backward()
    assert aec.v.encoder_mu.weight.grad is not None, 'Gradients should be computed'


def test_create_balanced_minibatch_with_replacement():
    """Test AEC create_balanced_minibatch_with_replacement method."""
    device = torch.device('cpu')
    hp = HyperParams(vae_dim=128, latent_dim=16, batch_size=8)
    aec = AEC(hyperparams=hp, name='test_balanced', device=device)
    
    tensors = torch.randn(10, hp.input_size)
    labels = torch.zeros(10, 5)
    labels[:2, 0] = 1.0
    labels[2:4, 1] = 1.0
    labels[4:6, 2] = 1.0
    labels[6:8, 3] = 1.0
    labels[8:, 4] = 1.0
    
    bal_x, bal_y = aec.create_balanced_minibatch_with_replacement(tensors, labels, target_size=20)
    assert bal_x.shape[0] == 20
    assert bal_y.shape[0] == 20


def test_free_bits_kl_loss_and_beta_schedule():
    """Test free bits KL loss and exponential beta schedule."""
    device = torch.device('cpu')
    hp = HyperParams(vae_dim=128, latent_dim=16, free_bits=1.5, max_beta=15.0, beta_gamma=0.8)
    aec = AEC(hyperparams=hp, name='test_kl', device=device)
    
    mu = torch.zeros(4, 16)
    logvar = torch.zeros(4, 16)
    kld = aec.free_bits_kl_loss(mu, logvar)
    assert kld.item() >= 1.5 * 16, 'KL loss should respect free bits floor'
    
    beta_ep0 = aec.exponential_beta_schedule(0)
    beta_ep1 = aec.exponential_beta_schedule(1)
    assert beta_ep0 == 0.0
    assert beta_ep1 > 0.0
