"""Network components for a DINOv2 visual encoder and CVAE-ACT policy."""

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_position_encoding(length, dim, device=None, dtype=None):
    """Return fixed sinusoidal position embeddings with shape ``[length, dim]``."""
    if dim % 2 != 0:
        raise ValueError("position embedding dimension must be even")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    encoding = torch.zeros(length, dim, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    if dtype is not None:
        encoding = encoding.to(dtype=dtype)
    return encoding


class DINOv2PatchEncoder(nn.Module):
    """Preprocess images and expose patch tokens from a DINOv2-style backbone.

    The backbone can be a Hugging Face ``Dinov2Model`` or any module returning
    either ``last_hidden_state`` or a dictionary containing normalized patch
    tokens. Injecting the backbone keeps construction deterministic and avoids
    hidden network downloads.
    """

    def __init__(
        self,
        backbone,
        feature_dim,
        image_size=224,
        freeze=True,
        drop_cls_token=True,
    ):
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.image_size = image_size
        self.freeze = freeze
        self.drop_cls_token = drop_cls_token
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def _preprocess(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [B, 3, H, W]")
        images = images.float()
        if images.numel() > 0 and images.detach().amax() > 1.5:
            images = images / 255.0
        images = F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return (images - self.image_mean) / self.image_std

    def _extract_tokens(self, output):
        if hasattr(output, "last_hidden_state"):
            tokens = output.last_hidden_state
        elif isinstance(output, dict):
            if "x_norm_patchtokens" in output:
                tokens = output["x_norm_patchtokens"]
                return tokens
            if "last_hidden_state" in output:
                tokens = output["last_hidden_state"]
            else:
                raise KeyError("DINO output does not contain patch tokens")
        elif torch.is_tensor(output):
            tokens = output
        else:
            raise TypeError("unsupported DINO backbone output type")
        if self.drop_cls_token:
            if tokens.shape[1] < 2:
                raise ValueError("cannot remove CLS token from token sequence")
            tokens = tokens[:, 1:]
        return tokens

    def forward(self, images):
        images = self._preprocess(images)
        if self.freeze:
            with torch.no_grad():
                output = self.backbone(pixel_values=images)
        else:
            output = self.backbone(pixel_values=images)
        tokens = self._extract_tokens(output)
        if tokens.ndim != 3 or tokens.shape[-1] != self.feature_dim:
            raise ValueError(
                "expected DINO tokens [B, N, {}], got {}".format(
                    self.feature_dim, tuple(tokens.shape)
                )
            )
        return tokens


class SharedDINOv2Encoder(nn.Module):
    """Encode multiple camera views with one shared DINOv2 encoder."""

    def __init__(self, encoder, camera_names):
        super().__init__()
        if len(camera_names) == 0:
            raise ValueError("at least one camera name is required")
        self.encoder = encoder
        self.camera_names = tuple(camera_names)
        self.camera_embeddings = nn.Parameter(
            torch.zeros(len(camera_names), 1, encoder.feature_dim)
        )
        nn.init.normal_(self.camera_embeddings, std=0.02)

    def forward(self, images):
        if set(images) != set(self.camera_names):
            raise ValueError(
                "expected camera keys {}, got {}".format(
                    self.camera_names, tuple(images.keys())
                )
            )
        encoded = OrderedDict()
        for camera_index, camera_name in enumerate(self.camera_names):
            tokens = self.encoder(images[camera_name])
            encoded[camera_name] = tokens + self.camera_embeddings[camera_index]
        return torch.cat(list(encoded.values()), dim=1)


class ACTLatentEncoder(nn.Module):
    """CVAE posterior encoder over proprioception and demonstrated actions."""

    def __init__(
        self,
        proprio_dim,
        action_dim,
        chunk_length,
        latent_dim=32,
        model_dim=256,
        num_layers=4,
        num_heads=8,
        feedforward_dim=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.chunk_length = chunk_length
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.proprio_projection = nn.Linear(proprio_dim, model_dim)
        self.action_projection = nn.Linear(action_dim, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(model_dim),
        )
        self.latent_projection = nn.Linear(model_dim, 2 * latent_dim)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, proprio, actions, is_pad):
        if actions.ndim != 3 or actions.shape[1] != self.chunk_length:
            raise ValueError(
                "actions must have shape [B, {}, A]".format(self.chunk_length)
            )
        if is_pad.shape != actions.shape[:2]:
            raise ValueError("is_pad must have shape [B, chunk_length]")
        batch_size = actions.shape[0]
        tokens = torch.cat(
            (
                self.cls_token.expand(batch_size, -1, -1),
                self.proprio_projection(proprio).unsqueeze(1),
                self.action_projection(actions),
            ),
            dim=1,
        )
        positions = _sinusoidal_position_encoding(
            tokens.shape[1], tokens.shape[2], device=tokens.device, dtype=tokens.dtype
        )
        tokens = tokens + positions.unsqueeze(0)
        prefix_mask = torch.zeros(batch_size, 2, dtype=torch.bool, device=is_pad.device)
        key_padding_mask = torch.cat((prefix_mask, is_pad.bool()), dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=key_padding_mask)
        mu, logvar = self.latent_projection(encoded[:, 0]).chunk(2, dim=-1)
        return mu, logvar


class ACTActionDecoder(nn.Module):
    """Decode learned action queries against visual, proprioceptive, and latent memory."""

    def __init__(
        self,
        vision_dim,
        proprio_dim,
        action_dim,
        chunk_length,
        latent_dim=32,
        model_dim=256,
        num_layers=6,
        num_heads=8,
        feedforward_dim=2048,
        dropout=0.1,
    ):
        super().__init__()
        self.chunk_length = chunk_length
        self.visual_projection = nn.Linear(vision_dim, model_dim)
        self.proprio_projection = nn.Linear(proprio_dim, model_dim)
        self.latent_projection = nn.Linear(latent_dim, model_dim)
        self.action_queries = nn.Parameter(torch.zeros(1, chunk_length, model_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(model_dim),
        )
        self.action_head = nn.Linear(model_dim, action_dim)
        nn.init.normal_(self.action_queries, std=0.02)

    def forward(self, visual_tokens, proprio, latent):
        batch_size = visual_tokens.shape[0]
        memory = torch.cat(
            (
                self.latent_projection(latent).unsqueeze(1),
                self.proprio_projection(proprio).unsqueeze(1),
                self.visual_projection(visual_tokens),
            ),
            dim=1,
        )
        memory_positions = _sinusoidal_position_encoding(
            memory.shape[1], memory.shape[2], device=memory.device, dtype=memory.dtype
        )
        memory = memory + memory_positions.unsqueeze(0)
        queries = self.action_queries.expand(batch_size, -1, -1)
        query_positions = _sinusoidal_position_encoding(
            self.chunk_length,
            queries.shape[-1],
            device=queries.device,
            dtype=queries.dtype,
        )
        decoded = self.decoder(queries + query_positions.unsqueeze(0), memory)
        return self.action_head(decoded)


class DINOACTPolicy(nn.Module):
    """Shared-DINO CVAE-ACT policy with deterministic zero-latent inference."""

    def __init__(self, vision_encoder, latent_encoder, action_decoder, latent_dim):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.latent_encoder = latent_encoder
        self.action_decoder = action_decoder
        self.latent_dim = latent_dim

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, images, proprio, actions=None, is_pad=None):
        visual_tokens = self.vision_encoder(images)
        if actions is None:
            latent = torch.zeros(
                proprio.shape[0], self.latent_dim, device=proprio.device, dtype=proprio.dtype
            )
            mu = logvar = None
        else:
            if is_pad is None:
                raise ValueError("is_pad is required when actions are provided")
            mu, logvar = self.latent_encoder(proprio, actions, is_pad)
            latent = self.reparameterize(mu, logvar)
        action_predictions = self.action_decoder(visual_tokens, proprio, latent)
        return {
            "actions": action_predictions,
            "mu": mu,
            "logvar": logvar,
        }


def masked_l1_loss(predictions, targets, is_pad):
    """Mean absolute error over real action elements only."""
    if predictions.shape != targets.shape:
        raise ValueError("prediction and target shapes must match")
    if is_pad.shape != predictions.shape[:2]:
        raise ValueError("is_pad must have shape [B, chunk_length]")
    valid = (~is_pad.bool()).unsqueeze(-1).expand_as(predictions)
    valid_count = valid.sum()
    if valid_count == 0:
        raise ValueError("masked_l1_loss received no valid action elements")
    return torch.abs(predictions - targets).masked_select(valid).mean()


def kl_divergence(mu, logvar):
    """Mean KL divergence from a diagonal Gaussian to the unit Gaussian."""
    if mu.shape != logvar.shape:
        raise ValueError("mu and logvar shapes must match")
    return (-0.5 * (1.0 + logvar - mu.square() - logvar.exp()).sum(dim=-1)).mean()
