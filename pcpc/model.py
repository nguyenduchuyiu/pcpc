from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class MaskBiasedCrossAttention(nn.Module):
    """Single-query cross-attention with a soft coral-mask additive prior.

    q:          [B, D]
    kv_tokens:  [B, N, D]
    mask_token: [B, N], values in [0, 1], where 1 = coral, 0 = non-coral

    Coral and boundary tokens receive a small positive additive attention bias.
    Background tokens are still visible to attention.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.raw_lambda = nn.Parameter(torch.tensor(-1.0986123))

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    @staticmethod
    def make_soft_prior(mask_tokens: torch.Tensor) -> torch.Tensor:
        """Return [B,N] prior with high values on coral tissue and mask boundaries."""
        B, N = mask_tokens.shape
        side = int(N ** 0.5)
        if side * side != N:
            raise RuntimeError("Expected square ViT patch grid.")

        coral = mask_tokens.float().clamp(0.0, 1.0).view(B, 1, side, side)
        local_max = F.max_pool2d(coral, kernel_size=3, stride=1, padding=1)
        local_min = -F.max_pool2d(-coral, kernel_size=3, stride=1, padding=1)
        boundary = local_max - local_min
        prior = torch.maximum(coral, boundary)
        return prior.flatten(1)

    def forward(self, q: torch.Tensor, kv_tokens: torch.Tensor, mask_tokens: torch.Tensor) -> torch.Tensor:
        B, N, D = kv_tokens.shape

        q = self.q_proj(q).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)       # [B,H,1,C]
        k = self.k_proj(kv_tokens).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,N,C]
        v = self.v_proj(kv_tokens).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,N,C]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B,H,1,N]

        # Soft spatial prior: boost coral/boundary tokens without suppressing background.
        lambda_mask = 2.0 * torch.sigmoid(self.raw_lambda)
        bias = self.make_soft_prior(mask_tokens)  # [B,N]
        attn = attn + lambda_mask * bias[:, None, None, :]

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        z = attn @ v  # [B,H,1,C]
        z = z.transpose(1, 2).reshape(B, 1, D).squeeze(1)  # [B,D]
        z = self.out_proj(z)
        z = self.proj_drop(z)
        return z


class PromptedCoralPointClassifier(nn.Module):
    """SAM-style prompted point classifier with mask-biased cross-attention.

    Inputs:
      local_rgb: [B, 3, H, W]
          Local crop centered at the queried point. Supplies fine visual evidence.

      ctx_rgb: [B, 3, H, W]
          Larger context crop. The model resizes RGB inputs for the encoder.

      prompt: [B, 1, H, W]
          coral/non-coral mask for the context crop.

    Decoder:
      query = local_cls + learned_point_token
      key/value = context ViT patch tokens
      attention bias = downsampled coral mask tokens

    Output:
      logits for point label: non-bleached vs bleached.
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224.augreg2_in21k_ft_in1k",
        pretrained: bool = True,
        rgb_ckpt: Optional[str] = None,
        num_classes: int = 2,
        dropout: float = 0.2,
        freeze_rgb_encoder: bool = False,
        num_heads: int = 8,
    ):
        super().__init__()
        self.rgb_encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
        )
        self.feat_dim = self.rgb_encoder.num_features
        self.encoder_input_size = tuple(self.rgb_encoder.default_cfg["input_size"][-2:])

        if rgb_ckpt:
            self._load_rgb_checkpoint(rgb_ckpt)

        if freeze_rgb_encoder:
            for p in self.rgb_encoder.parameters():
                p.requires_grad = False

        self.point_token = nn.Parameter(torch.zeros(1, self.feat_dim))
        nn.init.trunc_normal_(self.point_token, std=0.02)

        self.cross_attn = MaskBiasedCrossAttention(
            dim=self.feat_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        fused_dim = self.feat_dim * 2  # local point evidence + mask-biased context evidence
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def _load_rgb_checkpoint(self, path: str):
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            for key in ["model", "state_dict", "teacher", "student"]:
                if key in ckpt and isinstance(ckpt[key], dict):
                    ckpt = ckpt[key]
                    break
        new_state = {}
        for k, v in ckpt.items():
            kk = k
            for prefix in ["module.", "backbone.", "encoder.", "rgb_encoder."]:
                if kk.startswith(prefix):
                    kk = kk[len(prefix) :]
            new_state[kk] = v
        missing, unexpected = self.rgb_encoder.load_state_dict(new_state, strict=False)
        print(f"Loaded RGB checkpoint: {path}")
        print(f"  missing={len(missing)} unexpected={len(unexpected)}")

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return ViT tokens [B, 1+N, D]. Requires a timm ViT-like backbone."""
        tokens = self.rgb_encoder.forward_features(x)
        if tokens.ndim != 3:
            raise RuntimeError(
                "This prototype expects a ViT-like timm model whose forward_features returns [B,N,D]. "
                "Use a ViT/DINO backbone, not a CNN backbone."
            )
        return tokens

    def resize_for_encoder(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == self.encoder_input_size:
            return x
        return F.interpolate(
            x,
            size=self.encoder_input_size,
            mode="bilinear",
            align_corners=False,
        )

    @staticmethod
    def split_cls_patch_tokens(tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cls = tokens[:, 0]
        patch = tokens[:, 1:]
        return cls, patch

    @staticmethod
    def mask_to_patch_tokens(mask: torch.Tensor, num_patch_tokens: int) -> torch.Tensor:
        """Downsample context mask [B,1,H,W] to ViT patch-token mask [B,N]."""
        B = mask.shape[0]
        side = int(num_patch_tokens ** 0.5)
        if side * side != num_patch_tokens:
            raise RuntimeError("Expected square ViT patch grid.")
        mask_small = F.interpolate(mask.float(), size=(side, side), mode="area")
        return mask_small.flatten(1)  # [B,N]

    def forward(self, local_rgb: torch.Tensor, ctx_rgb: torch.Tensor, prompt: torch.Tensor):
        local_rgb = self.resize_for_encoder(local_rgb)
        ctx_rgb = self.resize_for_encoder(ctx_rgb)

        local_tokens = self.encode_tokens(local_rgb)
        ctx_tokens = self.encode_tokens(ctx_rgb)

        local_cls, _ = self.split_cls_patch_tokens(local_tokens)
        _, ctx_patch_tokens = self.split_cls_patch_tokens(ctx_tokens)

        coral_mask = prompt  # [B,1,224,224]
        mask_tokens = self.mask_to_patch_tokens(coral_mask, ctx_patch_tokens.shape[1])

        q = local_cls + self.point_token.expand(local_cls.shape[0], -1)
        z_ctx = self.cross_attn(q=q, kv_tokens=ctx_patch_tokens, mask_tokens=mask_tokens)

        z = torch.cat([local_cls, z_ctx], dim=1)
        return self.classifier(z)
