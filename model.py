"""
From-scratch Conditional Flow Matching (Rectified Flow / OT-CFM) UNet in PyTorch.

Predicts the velocity field v_theta(x_t, t, c) transporting Gaussian noise x_0
to clean handwriting glyphs x_1 along straight optimal-transport paths:
    x_t = (1 - t) * x_0 + t * x_1,   target velocity u_t = x_1 - x_0.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import NULL_TOKEN, PAD_TOKEN, VOCAB_SIZE


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1] -> scale by 1000 for rich frequency coverage
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
        )
        args = (t[:, None] * 1000.0) * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class CharSequenceConditioner(nn.Module):
    """Encodes a 1- or 2-character token sequence into a conditioning vector."""

    def __init__(self, vocab_size: int, cond_dim: int, max_len: int = 2):
        super().__init__()
        self.max_len = max_len
        self.char_emb = nn.Embedding(vocab_size, cond_dim // 2)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, cond_dim // 2) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(max_len * (cond_dim // 2), cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, max_len)
        e = self.char_emb(tokens) + self.pos_emb  # (B, L, D/2)
        e = e.reshape(e.size(0), -1)              # (B, L * D/2)
        return self.proj(e)                       # (B, D)


class ResBlock(nn.Module):
    """Residual block with Adaptive Group Normalization (AdaGN)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch * 2),
        )

        self.norm2 = nn.GroupNorm(8, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Multi-head self-attention at the spatial bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, N)
        q = q.transpose(-2, -1)  # (B, heads, N, head_dim)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        attn = F.scaled_dot_product_attention(q, k, v)  # (B, heads, N, head_dim)
        attn = attn.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.out(attn)


class FlowMatchingUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4),
        cond_dim: int = 192,
        vocab_size: int = VOCAB_SIZE,
        max_label_len: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_label_len = max_label_len

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.text_cond = CharSequenceConditioner(vocab_size, cond_dim, max_len=max_label_len)

        chs = [base_channels * m for m in channel_mults]  # [64, 128, 256]
        self.in_conv = nn.Conv2d(in_channels, chs[0], kernel_size=3, padding=1)

        # Encoder
        self.down1 = nn.ModuleList([ResBlock(chs[0], chs[0], cond_dim, dropout), ResBlock(chs[0], chs[0], cond_dim, dropout)])
        self.ds1 = nn.Conv2d(chs[0], chs[1], kernel_size=3, stride=2, padding=1)  # 48 -> 24

        self.down2 = nn.ModuleList([ResBlock(chs[1], chs[1], cond_dim, dropout), ResBlock(chs[1], chs[1], cond_dim, dropout)])
        self.ds2 = nn.Conv2d(chs[1], chs[2], kernel_size=3, stride=2, padding=1)  # 24 -> 12

        # Bottleneck (12x12)
        self.mid1 = ResBlock(chs[2], chs[2], cond_dim, dropout)
        self.mid_attn = SelfAttention2d(chs[2], num_heads=4)
        self.mid2 = ResBlock(chs[2], chs[2], cond_dim, dropout)

        # Decoder
        self.us2 = nn.ConvTranspose2d(chs[2], chs[1], kernel_size=4, stride=2, padding=1)  # 12 -> 24
        self.up2 = nn.ModuleList([ResBlock(chs[1] * 2, chs[1], cond_dim, dropout), ResBlock(chs[1], chs[1], cond_dim, dropout)])

        self.us1 = nn.ConvTranspose2d(chs[1], chs[0], kernel_size=4, stride=2, padding=1)  # 24 -> 48
        self.up1 = nn.ModuleList([ResBlock(chs[0] * 2, chs[0], cond_dim, dropout), ResBlock(chs[0], chs[0], cond_dim, dropout)])

        self.out_norm = nn.GroupNorm(8, chs[0])
        self.out_conv = nn.Conv2d(chs[0], in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t) + self.text_cond(tokens)

        h0 = self.in_conv(x)
        for blk in self.down1:
            h0 = blk(h0, cond)

        h1 = self.ds1(h0)
        for blk in self.down2:
            h1 = blk(h1, cond)

        h2 = self.ds2(h1)
        h2 = self.mid1(h2, cond)
        h2 = self.mid_attn(h2)
        h2 = self.mid2(h2, cond)

        u1 = torch.cat([self.us2(h2), h1], dim=1)
        for blk in self.up2:
            u1 = blk(u1, cond)

        u0 = torch.cat([self.us1(u1), h0], dim=1)
        for blk in self.up1:
            u0 = blk(u0, cond)

        return self.out_conv(F.silu(self.out_norm(u0)))


@torch.no_grad()
def sample_flow_matching(
    model: FlowMatchingUNet,
    tokens: torch.Tensor,
    img_size: int = 48,
    steps: int = 25,
    cfg_scale: float = 3.0,
    seed: Optional[int] = None,
    return_trajectory: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
    """Integrate the learned ODE dx/dt = v_theta(x_t, t, c) using Heun's 2nd-order method."""
    device = tokens.device
    b = tokens.size(0)
    uncond_tokens = torch.full_like(tokens, PAD_TOKEN)
    uncond_tokens[:, 0] = NULL_TOKEN

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    x = torch.randn((b, 1, img_size, img_size), generator=gen).to(device)

    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    traj = [x.detach().cpu()] if return_trajectory else []

    def velocity(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
        t_batch = torch.full((b,), t_val, device=device, dtype=x_in.dtype)
        if cfg_scale == 1.0:
            return model(x_in, t_batch, tokens)
        x_cat = torch.cat([x_in, x_in], dim=0)
        t_cat = torch.cat([t_batch, t_batch], dim=0)
        tok_cat = torch.cat([tokens, uncond_tokens], dim=0)
        v_cond, v_uncond = model(x_cat, t_cat, tok_cat).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for i in range(steps):
        t0, t1 = float(ts[i].item()), float(ts[i + 1].item())
        dt = t1 - t0
        v0 = velocity(x, t0)
        x_euler = x + dt * v0
        if i < steps - 1:
            v1 = velocity(x_euler, t1)
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_euler
        if return_trajectory:
            traj.append(x.detach().cpu())

    x = x.clamp(-1.0, 1.0)
    if return_trajectory:
        return x, traj
    return x


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FlowMatchingUNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Parameters: {n_params / 1e6:.2f}M")

    x = torch.randn(8, 1, 48, 48, device=device)
    t = torch.rand(8, device=device)
    tok = torch.randint(2, VOCAB_SIZE, (8, 2), device=device)
    out = model(x, t, tok)
    print("Forward shape:", tuple(out.shape))
