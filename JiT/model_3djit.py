"""model_3djit.py

3D adaptation of the provided JiT (Just image Transformer).

Differences vs the original 2D JiT (model_jit.py):
  - Patch embedding uses Conv3d and produces tokens from (D,H,W) volumes.
  - Positional embedding uses fixed 3D sin-cos (no external util.* required).
  - Rotary embedding is intentionally *not* used here to keep dependencies
    minimal and robust for your current LDM project.
  - Optional conditioning volume (e.g., MRI) can be fused by adding its token
    embeddings to the noisy-latent tokens.

The forward signature matches what denoiser_3djit.py expects:
    x_pred = net(z, t, labels, cond=cond)

Where:
  - z: (B, in_channels, D, H, W)
  - cond: (B, cond_channels, D, H, W) or None
  - t: (B,) float in [0,1]
  - labels: (B,) long in [0, num_classes] where num_classes is the special
    "null" class for classifier-free guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_1d_pos_embed(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """Create 1D sin-cos embedding.

    Args:
        embed_dim: even preferred, but odd also supported.
        pos: (M,) positions.

    Returns:
        (M, embed_dim)
    """
    if embed_dim < 2:
        return pos[:, None]
    half = embed_dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=pos.device) / max(half, 1)
    )
    args = pos[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if embed_dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


def get_3d_sincos_pos_embed(embed_dim: int, grid_size: Tuple[int, int, int], device=None) -> torch.Tensor:
    """Fixed 3D sin-cos positional embedding.

    We build three 1D embeddings for (z, y, x) axes and concatenate them.
    If embed_dim is not divisible by 3, the remainder is padded.

    Returns:
        pos_embed: (1, N, embed_dim) where N = Dz * Hy * Wx
    """
    dz, hy, wx = grid_size
    z = torch.arange(dz, device=device)
    y = torch.arange(hy, device=device)
    x = torch.arange(wx, device=device)

    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    coords = torch.stack([zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)], dim=1)  # (N, 3)

    d_each = embed_dim // 3
    rem = embed_dim - 3 * d_each
    emb_z = _sincos_1d_pos_embed(d_each, coords[:, 0])
    emb_y = _sincos_1d_pos_embed(d_each, coords[:, 1])
    emb_x = _sincos_1d_pos_embed(d_each, coords[:, 2])
    emb = torch.cat([emb_z, emb_y, emb_x], dim=1)
    if rem > 0:
        emb = torch.cat([emb, torch.zeros(emb.size(0), rem, device=emb.device, dtype=emb.dtype)], dim=1)
    return emb.unsqueeze(0)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """Sinusoidal timestep embedding (OpenAI-style)."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / max(half, 1)
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """Class label embedding. Includes an extra index = num_classes for CFG null label."""

    def __init__(self, num_classes: int, hidden_size: int):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embedding_table(labels)


class PatchEmbed3D(nn.Module):
    """(B,C,D,H,W) -> (B,N,embed_dim)"""

    def __init__(
        self,
        input_size: Tuple[int, int, int],
        patch_size: Tuple[int, int, int],
        in_chans: int,
        embed_dim: int,
        bias: bool = True,
    ):
        super().__init__()
        self.input_size = tuple(input_size)
        self.patch_size = tuple(patch_size)
        dz, hy, wx = self.input_size
        pz, py, px = self.patch_size
        assert dz % pz == 0 and hy % py == 0 and wx % px == 0, (
            f"input_size {self.input_size} must be divisible by patch_size {self.patch_size}"
        )
        self.grid_size = (dz // pz, hy // py, wx // px)
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        assert (d, h, w) == self.input_size, f"Got {(d,h,w)} expected {self.input_size}"
        x = self.proj(x)  # (B, E, D', H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        return x


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=True)
        self.w3 = nn.Linear(hidden_dim, dim, bias=True)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: Tuple[int, int, int], out_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        pz, py, px = patch_size
        self.linear = nn.Linear(hidden_size, pz * py * px * out_channels, bias=True)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        x = modulate(self.norm(x), shift, scale)
        return self.linear(x)


class JiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio), drop=proj_drop)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


@dataclass
class JiT3DConfig:
    input_size: Tuple[int, int, int] = (28, 32, 28)
    patch_size: Tuple[int, int, int] = (4, 4, 4)
    in_channels: int = 2  # 2:latent(1)+cond(1)  # newaae:4+4
    out_channels: int = 1
    hidden_size: int = 512
    depth: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    num_classes: int = 2
    ### hjx: extra_cond
    extra_cond_dim: int = 0 # 0/3


class JiT3D(nn.Module):
    def __init__(self, cfg: JiT3DConfig):
        super().__init__()
        self.cfg = cfg
        self.input_size = tuple(cfg.input_size)
        self.patch_size = tuple(cfg.patch_size)
        self.in_channels = cfg.in_channels
        self.out_channels = cfg.out_channels
        self.hidden_size = cfg.hidden_size
        self.num_classes = cfg.num_classes
        self.extra_cond_dim = cfg.extra_cond_dim

        self.t_embedder = TimestepEmbedder(cfg.hidden_size)
        self.y_embedder = LabelEmbedder(cfg.num_classes, cfg.hidden_size)

        self.x_embedder = PatchEmbed3D(cfg.input_size, cfg.patch_size, cfg.in_channels, cfg.hidden_size, bias=True)
        self.grid_size = self.x_embedder.grid_size
        n = self.x_embedder.num_patches

        # Fixed sin-cos positional embedding
        self.pos_embed = nn.Parameter(get_3d_sincos_pos_embed(cfg.hidden_size, self.grid_size, device=None), requires_grad=False)

        self.blocks = nn.ModuleList(
            [
                JiTBlock(cfg.hidden_size, cfg.num_heads, cfg.mlp_ratio, cfg.attn_drop, cfg.proj_drop)
                for _ in range(cfg.depth)
            ]
        )
        self.final_layer = FinalLayer(cfg.hidden_size, cfg.patch_size, cfg.out_channels)

        ### hjx: extra_cond
        self.extra_cond_dim = cfg.extra_cond_dim
        if self.extra_cond_dim > 0:
            self.extra_embedder = nn.Sequential(
                nn.Linear(self.extra_cond_dim, cfg.hidden_size),
                nn.SiLU(),
                nn.Linear(cfg.hidden_size, cfg.hidden_size),
            )
        else:
            self.extra_embedder = None


        self._init_weights()

    def _init_weights(self):
        # Init like ViT
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, "bias", None) is not None and m.bias is not False:
                    nn.init.zeros_(m.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, pz*py*px*out_c) -> (B, out_c, D, H, W)"""
        b, n, pp = x.shape
        pz, py, px = self.patch_size
        dz, hy, wx = self.grid_size
        assert n == dz * hy * wx
        out_c = self.out_channels
        x = x.reshape(b, dz, hy, wx, out_c, pz, py, px)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        x = x.reshape(b, out_c, dz * pz, hy * py, wx * px)
        return x

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        extra_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict x (clean latent) from z.

        Args:
            z: noisy latent, (B, latent_c, D, H, W)
            t: (B,) float in [0,1]
            labels: (B,) long
            cond: conditioning volume (e.g. MRI), (B, cond_c, D, H, W)
        """
        if cond is None:
            x_in = z
        else:
            x_in = torch.cat([z, cond], dim=1)

        x = self.x_embedder(x_in)  # (B, N, C)
        pos = self.pos_embed.to(device=x.device, dtype=x.dtype)
        x = x + pos

        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(labels)
        c = t_emb + y_emb

        ### hjx: extra_cond
        if self.extra_embedder is not None and extra_cond is not None:
            # extra_cond: (B, 3) float
            # print("extra_cond")
            c = c + self.extra_embedder(extra_cond)

        for blk in self.blocks:
            x = blk(x, c)

        x = self.final_layer(x, c)  # (B, N, p^3*out_c)
        x = self.unpatchify(x)
        return x


# A small registry (similar to model_jit.JiT_models)
JiT3D_models: Dict[str, nn.Module] = {
    "jit3d_s": lambda **kwargs: JiT3D(JiT3DConfig(**kwargs)),
}
