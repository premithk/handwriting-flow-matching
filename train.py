"""
Train Conditional Flow Matching (Rectified Flow) on personal handwriting glyphs.

Features:
- Optimal Transport Conditional Flow Matching (OT-CFM) loss
- Logit-Normal timestep sampling (SD3 / Rectified Flow)
- Classifier-Free Guidance (CFG) conditioning dropout
- Inverse-sqrt class-balanced sampling so rare letters (A, U, W) learn sharply
- Exponential Moving Average (EMA) weights + Cosine LR schedule
- Periodic sample grids & loss curve saved to outputs/
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import Config
from dataset import (
    HandwritingGlyphDataset,
    NULL_TOKEN,
    PAD_TOKEN,
    encode_label,
)
from model import FlowMatchingUNet, sample_flow_matching


PREVIEW_LABELS = [
    "a", "b", "c", "d", "e", "g", "h", "k",
    "m", "n", "o", "p", "r", "s", "t", "y",
    "A", "H", "J", "M", "P", "S", "T", "W",
    "ck", "da", "he", "le", "of", "qu", "ti", "yo",
]


def save_sample_grid(
    model: FlowMatchingUNet,
    device: torch.device,
    out_path: Path,
    img_size: int = 48,
    steps: int = 25,
    cfg_scale: float = 3.0,
) -> None:
    model.eval()
    tokens = torch.stack([encode_label(lbl) for lbl in PREVIEW_LABELS]).to(device)
    samples = sample_flow_matching(
        model, tokens, img_size=img_size, steps=steps, cfg_scale=cfg_scale, seed=42
    )
    imgs = ((samples.cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)[:, 0]

    rows, cols = 4, 8
    pad = 4
    grid_h = rows * (img_size + pad) + pad
    grid_w = cols * (img_size + pad) + pad
    canvas = np.full((grid_h, grid_w), 220, dtype=np.uint8)

    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        y = pad + r * (img_size + pad)
        x = pad + c * (img_size + pad)
        canvas[y : y + img_size, x : x + img_size] = im

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="L").save(out_path)


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train(
    cfg: Config,
    resume_ckpt: Path | None = None,
    epochs_override: int | None = None,
    lr_override: float | None = None,
) -> None:
    if epochs_override is not None:
        cfg.epochs = epochs_override
    if lr_override is not None:
        cfg.lr = lr_override

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset = HandwritingGlyphDataset(
        cfg.data_dir,
        img_size=cfg.img_size,
        margin=cfg.pad_margin,
        max_label_len=cfg.max_label_len,
        augment=True,
    )
    dataset.save_typo_stats(cfg.ckpt_dir / "typo_stats.json")
    print(f"Dataset loaded: {len(dataset)} glyphs across {len(dataset.typo_stats)} classes")

    # Mild inverse-sqrt class balancing
    counts = Counter(dataset.labels)
    sample_weights = [1.0 / math.sqrt(counts[lbl]) for lbl in dataset.labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(dataset),
        replacement=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        drop_last=True,
    )

    model = FlowMatchingUNet(
        base_channels=cfg.base_channels,
        channel_mults=cfg.channel_mults,
        cond_dim=cfg.cond_dim,
        max_label_len=cfg.max_label_len,
        dropout=cfg.dropout,
    ).to(device)

    if resume_ckpt is not None:
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Resumed weights from {resume_ckpt} for fine-tuning ({cfg.epochs} epochs, lr={cfg.lr:.1e})")

    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"FlowMatchingUNet parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-5
    )

    losses = []
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for x1, tokens in loader:
            x1 = x1.to(device)
            tokens = tokens.to(device)
            b = x1.size(0)

            # Classifier-Free Guidance conditioning dropout
            drop_mask = torch.rand(b, device=device) < cfg.cfg_drop_prob
            if drop_mask.any():
                tokens = tokens.clone()
                tokens[drop_mask] = PAD_TOKEN
                tokens[drop_mask, 0] = NULL_TOKEN

            # Logit-Normal timestep sampling (concentrates on mid-trajectory structure)
            t = torch.sigmoid(torch.randn(b, device=device))
            t = t.clamp(1e-4, 1.0 - 1e-4)

            x0 = torch.randn_like(x1)
            t_view = t[:, None, None, None]
            xt = (1.0 - t_view) * x0 + t_view * x1
            target_v = x1 - x0

            pred_v = model(xt, t, tokens)
            loss = F.mse_loss(pred_v, target_v)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Warmup EMA decay in early epochs (skip warmup when fine-tuning)
            decay = cfg.ema_decay if resume_ckpt is not None else min(cfg.ema_decay, (1.0 + epoch) / (10.0 + epoch))
            update_ema(ema_model, model, decay)

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(avg_loss)

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            elapsed = time.time() - t_start
            eta = (elapsed / epoch) * (cfg.epochs - epoch)
            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | Loss: {avg_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                f"Elapsed: {elapsed/60:.1f}m | ETA: {eta/60:.1f}m",
                flush=True,
            )

        if epoch in (20, 60, 110, 160, cfg.epochs):
            tag = f"finetune_epoch_{epoch:03d}" if resume_ckpt is not None else f"samples_epoch_{epoch:03d}"
            save_sample_grid(
                ema_model,
                device,
                cfg.out_dir / f"{tag}.png",
                img_size=cfg.img_size,
                steps=cfg.sample_steps,
                cfg_scale=cfg.cfg_scale,
            )

    # Save final checkpoint
    ckpt_path = cfg.ckpt_dir / "flow_matching_ema.pt"
    torch.save(
        {
            "model_state": ema_model.state_dict(),
            "raw_model_state": model.state_dict(),
            "config": {
                "img_size": cfg.img_size,
                "base_channels": cfg.base_channels,
                "channel_mults": cfg.channel_mults,
                "cond_dim": cfg.cond_dim,
                "max_label_len": cfg.max_label_len,
            },
            "losses": losses,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")

    # Plot loss curve
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(losses) + 1), losses, linewidth=1.8, color="#1f77b4")
    plt.xlabel("Epoch")
    plt.ylabel("OT-CFM MSE Loss")
    plt.title("Conditional Flow Matching Training Loss (Personal Handwriting)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(cfg.out_dir / "loss_curve.png", dpi=160)
    plt.close()
    print(f"Saved loss curve to {cfg.out_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint for fine-tuning")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    args = parser.parse_args()
    train(Config(), resume_ckpt=args.resume, epochs_override=args.epochs, lr_override=args.lr)
