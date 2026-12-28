"""Cross-attention from CLIP to DINOv2 patch tokens.

A trainable alternative to simply joining the two vectors. It is not used by
the analysis: see ``docs/methodology.md`` for how it compares. An untrained
module returns random projections, so train it before use.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CrossAttentionFusion(nn.Module):
    """Uses CLIP's image vector to weigh DINOv2 patch tokens.

    Parameters
    ----------
    dino_dim, clip_dim:
        Lengths of the backbone vectors.
    num_heads:
        Attention heads. ``clip_dim`` must be divisible by it.
    dropout:
        Dropout on the attention weights during training.
    """

    def __init__(
        self, dino_dim: int = 768, clip_dim: int = 768, num_heads: int = 8, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            clip_dim, num_heads, dropout=dropout, kdim=dino_dim, vdim=dino_dim, batch_first=True
        )
        self.norm = nn.LayerNorm(clip_dim)
        self.project = nn.Linear(2 * clip_dim, clip_dim)

    def forward(self, dino_patches: Tensor, clip: Tensor) -> Tensor:
        """Fuse ``(B, N, dino_dim)`` patch tokens with ``(B, clip_dim)`` vectors."""
        if dino_patches.ndim != 3 or dino_patches.shape[1] < 2:
            raise ValueError(
                "dino_patches must have shape (batch, patches, dim) with at least two patches. "
                "With a single token attention has nothing to choose between; use "
                "DinoBackbone.patch_tokens()."
            )
        attended, _ = self.attention(clip.unsqueeze(1), dino_patches, dino_patches)
        fused: Tensor = self.project(torch.cat([self.norm(attended.squeeze(1)), clip], dim=-1))
        return fused
