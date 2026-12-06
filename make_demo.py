"""
Generate LinkedIn-ready showcase assets from the trained Flow Matching model:
1. outputs/handwritten_note.png      - Full paragraph rendered on lined paper
2. outputs/variation_showcase.png    - Same word generated 5x to prove it's generative (not a font)
3. outputs/denoising_trajectory.gif  - Animated GIF of Gaussian noise -> your handwriting in 25 ODE steps
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw

from compose import HandwritingComposer
from config import Config
from dataset import encode_label
from model import sample_flow_matching


def make_denoising_gif(composer: HandwritingComposer, cfg: Config) -> None:
    labels = ["P", "y", "T", "o", "r", "c", "h", "a", "e", "g", "he", "qu", "ck", "da", "le", "yo"]
    tokens = torch.stack([encode_label(l, cfg.max_label_len) for l in labels]).to(composer.device)

    _, traj = sample_flow_matching(
        composer.model,
        tokens,
        img_size=cfg.img_size,
        steps=cfg.sample_steps,
        cfg_scale=3.5,
        seed=77,
        return_trajectory=True,
    )

    frames: list[Image.Image] = []
    rows, cols = 2, 8
    tile = cfg.img_size * 2  # Upscale 2x for crisp viewing on LinkedIn
    pad = 8
    header = 34
    grid_w = cols * (tile + pad) + pad
    grid_h = header + rows * (tile + pad) + pad

    for step_idx, tensor in enumerate(traj):
        imgs = ((tensor.numpy().clip(-1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)[:, 0]
        canvas = Image.new("RGB", (grid_w, grid_h), (245, 245, 247))
        draw = ImageDraw.Draw(canvas)
        t_val = step_idx / (len(traj) - 1)
        draw.text(
            (pad, 10),
            f"Conditional Flow Matching (Rectified Flow)  |  ODE Step {step_idx:02d}/{len(traj)-1}  (t = {t_val:.2f})",
            fill=(30, 35, 50),
        )
        for i, arr in enumerate(imgs):
            r, c = divmod(i, cols)
            im = Image.fromarray(arr).resize((tile, tile), Image.Resampling.NEAREST).convert("RGB")
            x = pad + c * (tile + pad)
            y = header + pad + r * (tile + pad)
            canvas.paste(im, (x, y))
        frames.append(canvas)

    # Hold final frame longer so viewers can admire the crisp result
    durations = [85] * (len(frames) - 1) + [1800]
    out_gif = cfg.out_dir / "denoising_trajectory.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    print(f"Saved denoising GIF to {out_gif}")


def make_variation_showcase(composer: HandwritingComposer, cfg: Config) -> None:
    """Render the exact same phrase 5 times with different seeds to show genuine generative diversity."""
    lines = ["machine learning from scratch"] * 5
    page = composer.render_page(
        "\n".join(lines),
        width=1160,
        x_height=26.0,
        line_spacing=74.0,
        seed=2026,
    )
    out = cfg.out_dir / "variation_showcase.png"
    page.save(out)
    print(f"Saved variation showcase to {out}")


def main() -> None:
    cfg = Config()
    composer = HandwritingComposer(
        cfg.ckpt_dir / "flow_matching_ema.pt",
        cfg.ckpt_dir / "typo_stats.json",
    )

    # 1. Full LinkedIn-style note (natural paragraph wrapping)
    note_text = (
        "I built a Conditional Flow Matching model from scratch in PyTorch "
        "and trained it on my own handwriting on Apple Silicon.\n\n"
        "Unlike a static font, every single character is sampled fresh from "
        "Gaussian noise in twenty five ODE steps, so no two letters ever look alike."
    )
    note = composer.render_page(note_text, width=1160, x_height=27.0, line_spacing=78.0, seed=42)
    note_path = cfg.out_dir / "handwritten_note.png"
    note.save(note_path)
    print(f"Saved handwritten note to {note_path}")

    # 2. Generative diversity showcase
    make_variation_showcase(composer, cfg)

    # 3. Denoising trajectory GIF
    make_denoising_gif(composer, cfg)


if __name__ == "__main__":
    main()
