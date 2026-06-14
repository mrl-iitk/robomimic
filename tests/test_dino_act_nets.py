"""Focused unit tests for DINOv2 CVAE-ACT network components."""

from types import SimpleNamespace
from collections import OrderedDict

import torch
import torch.nn as nn

import robomimic.utils.obs_utils as ObsUtils
from robomimic.algo import algo_factory
from robomimic.config import config_factory
from robomimic.models.dino_act_nets import (
    ACTActionDecoder,
    ACTLatentEncoder,
    DINOACTPolicy,
    DINOv2PatchEncoder,
    SharedDINOv2Encoder,
    kl_divergence,
    masked_l1_loss,
)


class MockDINOv2(nn.Module):
    """Small deterministic backbone with a Hugging Face-compatible interface."""

    def __init__(self, feature_dim=16, num_patches=4):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_patches = num_patches
        self.config = SimpleNamespace(hidden_size=feature_dim)
        self.projection = nn.Linear(3, feature_dim)
        self.forward_calls = 0

    def forward(self, pixel_values):
        self.forward_calls += 1
        pooled = pixel_values.mean(dim=(-2, -1))
        cls = self.projection(pooled).unsqueeze(1)
        offsets = torch.arange(
            self.num_patches,
            device=pixel_values.device,
            dtype=pixel_values.dtype,
        ).view(1, self.num_patches, 1)
        patches = cls + offsets / 10.0
        return SimpleNamespace(last_hidden_state=torch.cat((cls, patches), dim=1))


def make_policy(dropout=0.0, freeze_backbone=True):
    feature_dim = 16
    proprio_dim = 7
    action_dim = 6
    chunk_length = 5
    latent_dim = 4
    patch_encoder = DINOv2PatchEncoder(
        backbone=MockDINOv2(feature_dim=feature_dim),
        feature_dim=feature_dim,
        image_size=28,
        freeze=freeze_backbone,
    )
    shared_encoder = SharedDINOv2Encoder(
        encoder=patch_encoder,
        camera_names=("overhead", "wrist"),
    )
    latent_encoder = ACTLatentEncoder(
        proprio_dim=proprio_dim,
        action_dim=action_dim,
        chunk_length=chunk_length,
        latent_dim=latent_dim,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        feedforward_dim=64,
        dropout=dropout,
    )
    action_decoder = ACTActionDecoder(
        vision_dim=feature_dim,
        proprio_dim=proprio_dim,
        action_dim=action_dim,
        chunk_length=chunk_length,
        latent_dim=latent_dim,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        feedforward_dim=64,
        dropout=dropout,
    )
    return DINOACTPolicy(
        vision_encoder=shared_encoder,
        latent_encoder=latent_encoder,
        action_decoder=action_decoder,
        latent_dim=latent_dim,
    )


def make_batch(batch_size=2):
    return {
        "images": {
            "overhead": torch.randint(0, 256, (batch_size, 3, 32, 32), dtype=torch.uint8),
            "wrist": torch.randint(0, 256, (batch_size, 3, 32, 32), dtype=torch.uint8),
        },
        "proprio": torch.randn(batch_size, 7),
        "actions": torch.randn(batch_size, 5, 6),
        "is_pad": torch.tensor(
            [[False, False, False, False, False], [False, False, False, True, True]]
        ),
    }


def test_shared_dino_encoder_returns_patch_tokens_and_uses_one_backbone():
    policy = make_policy()
    batch = make_batch()
    encoder = policy.vision_encoder
    tokens = encoder(batch["images"])

    assert tokens.shape == (2, 8, 16)
    assert encoder.encoder.backbone.forward_calls == 2
    assert not any(p.requires_grad for p in encoder.encoder.backbone.parameters())
    encoder.train()
    assert not encoder.encoder.backbone.training


def test_policy_training_forward_shapes_and_gradients():
    torch.manual_seed(7)
    policy = make_policy(freeze_backbone=False)
    batch = make_batch()
    output = policy(**batch)

    assert output["actions"].shape == batch["actions"].shape
    assert output["mu"].shape == (2, 4)
    assert output["logvar"].shape == (2, 4)

    loss = masked_l1_loss(output["actions"], batch["actions"], batch["is_pad"])
    loss = loss + 0.1 * kl_divergence(output["mu"], output["logvar"])
    loss.backward()
    assert policy.latent_encoder.latent_projection.weight.grad is not None
    assert torch.isfinite(policy.latent_encoder.latent_projection.weight.grad).all()
    assert policy.vision_encoder.encoder.backbone.projection.weight.grad is not None


def test_masked_l1_ignores_padded_targets():
    predictions = torch.zeros(1, 3, 2)
    targets = torch.tensor([[[1.0, -1.0], [2.0, -2.0], [1000.0, -1000.0]]])
    is_pad = torch.tensor([[False, False, True]])

    loss = masked_l1_loss(predictions, targets, is_pad)
    assert torch.allclose(loss, torch.tensor(1.5))


def test_zero_latent_inference_is_deterministic():
    torch.manual_seed(11)
    policy = make_policy(dropout=0.0)
    policy.eval()
    batch = make_batch()

    with torch.no_grad():
        first = policy(batch["images"], batch["proprio"])["actions"]
        second = policy(batch["images"], batch["proprio"])["actions"]

    assert torch.equal(first, second)


def test_kl_divergence_is_zero_for_unit_gaussian():
    mu = torch.zeros(3, 4)
    logvar = torch.zeros(3, 4)
    assert torch.equal(kl_divergence(mu, logvar), torch.tensor(0.0))


def test_robomimic_algorithm_integration(monkeypatch):
    from transformers import Dinov2Model

    monkeypatch.setattr(
        Dinov2Model,
        "from_pretrained",
        lambda *args, **kwargs: MockDINOv2(feature_dim=16),
    )
    config = config_factory("dino_act")
    with config.values_unlocked():
        config.train.seq_length = 5
        config.algo.act.chunk_length = 5
        config.algo.act.latent_dim = 4
        config.algo.act.model_dim = 32
        config.algo.act.num_heads = 4
        config.algo.act.latent_encoder_layers = 1
        config.algo.act.decoder_layers = 1
        config.algo.act.latent_feedforward_dim = 64
        config.algo.act.decoder_feedforward_dim = 64
        config.algo.act.dropout = 0.0
    ObsUtils.initialize_obs_utils_with_config(config)

    obs_shapes = OrderedDict(
        agentview_image=(3, 32, 32),
        robot0_eye_in_hand_image=(3, 32, 32),
        robot0_eef_pos=(3,),
        robot0_eef_quat=(4,),
        robot0_gripper_qpos=(2,),
    )
    model = algo_factory(
        algo_name="dino_act",
        config=config,
        obs_key_shapes=obs_shapes,
        ac_dim=6,
        device=torch.device("cpu"),
    )
    learning_rates = {
        group["name"]: group["lr"] for group in model.optimizers["policy"].param_groups
    }
    assert learning_rates == {"act": 1e-4, "dino": 1e-5}
    batch_size = 2
    sequence_length = 5
    raw_batch = {
        "obs": {
            "agentview_image": torch.randint(
                0, 256, (batch_size, sequence_length, 32, 32, 3), dtype=torch.uint8
            ),
            "robot0_eye_in_hand_image": torch.randint(
                0, 256, (batch_size, sequence_length, 32, 32, 3), dtype=torch.uint8
            ),
            "robot0_eef_pos": torch.randn(batch_size, sequence_length, 3),
            "robot0_eef_quat": torch.randn(batch_size, sequence_length, 4),
            "robot0_gripper_qpos": torch.randn(batch_size, sequence_length, 2),
        },
        "actions": torch.randn(batch_size, sequence_length, 6),
        "pad_mask": torch.tensor(
            [
                [[True], [True], [True], [True], [True]],
                [[True], [True], [True], [False], [False]],
            ]
        ),
    }
    processed = model.process_batch_for_training(raw_batch)
    assert torch.equal(
        processed["is_pad"],
        torch.tensor(
            [[False, False, False, False, False], [False, False, False, True, True]]
        ),
    )
    processed = model.postprocess_batch_for_training(
        processed, obs_normalization_stats=None
    )
    assert processed["obs"]["agentview_image"].shape == (2, 3, 32, 32)

    model.set_train()
    info = model.train_on_batch(processed, epoch=1, validate=False)
    assert torch.isfinite(info["losses"]["total_loss"])
    assert info["policy_grad_norms"] > 0

    model.set_eval()
    with torch.no_grad():
        action = model.get_action(processed["obs"])
    assert action.shape == (batch_size, 6)
