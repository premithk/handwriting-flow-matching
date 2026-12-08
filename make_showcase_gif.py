"""
Generate a polished 2-in-1 LinkedIn showcase GIF:
- Top panel: 2x8 labeled grid of individual characters ("hello from PyTorch")
  denoising from Gaussian noise across 25 Heun ODE steps.
- Bottom panel: Those exact same glyphs simultaneously materializing on
  lined notebook paper with typographic baseline alignment.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from compose import DESCENDER_CHARS, HandwritingComposer
from config import Config
from dataset import encode_label
from model import sample_flow_matching


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                idx = 1 if (bold and path.endswith(".ttc")) else 0
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def build_showcase_gif(
    phrase: str = "hello from PyTorch",
    seed: int = 202,
    cfg_scale: float = 3.5,
    steps: int = 25,
) -> Path:
    cfg = Config()
    composer = HandwritingComposer(
        cfg.ckpt_dir / "flow_matching_ema.pt",
        cfg.ckpt_dir / "typo_stats.json",
    )

    chars = [c for c in phrase if c != " "]
    assert len(chars) == 16, f"Expected 16 non-space chars, got {len(chars)}"
    tokens = torch.stack([encode_label(c, cfg.max_label_len) for c in chars]).to(composer.device)

    final_tensor, traj = sample_flow_matching(
        composer.model,
        tokens,
        img_size=cfg.img_size,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        return_trajectory=True,
    )

    # Precompute tight crop boxes and typographic layout from the CLEAN final frame (t=1.0)
    # so glyphs materialize smoothly in-place without jumping around!
    final_imgs = ((final_tensor.cpu().numpy().clip(-1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)[:, 0]
    x_height = 36.0
    rng = random.Random(seed)

    crop_boxes: List[Tuple[int, int, int, int]] = []
    target_sizes: List[Tuple[int, int]] = []
    drops: List[float] = []
    advances: List[float] = []

    for i, ch in enumerate(chars):
        arr = final_imgs[i]
        norm = np.clip((230.0 - arr.astype(np.float32)) / 175.0, 0.0, 1.0)
        mask = norm > 0.16
        if mask.any():
            ys, xs = np.where(mask)
            y0, y1 = max(0, int(ys.min()) - 1), min(arr.shape[0], int(ys.max()) + 2)
            x0, x1 = max(0, int(xs.min()) - 1), min(arr.shape[1], int(xs.max()) + 2)
        else:
            y0, y1, x0, x1 = 4, 44, 4, 44
        crop_boxes.append((x0, y0, x1, y1))

        gw, gh = max(1, x1 - x0), max(1, y1 - y0)
        th = x_height * composer._target_height_ratio(ch) * rng.uniform(0.96, 1.04)
        scale = th / gh
        nw, nh = max(6, int(round(gw * scale))), max(6, int(round(gh * scale)))
        target_sizes.append((nw, nh))
        drop = nh * (0.35 if ch in DESCENDER_CHARS else 0.0) + rng.uniform(-1.5, 1.5)
        drops.append(drop)
        advances.append(nw + rng.uniform(3.0, 6.5))

    # Canvas geometry
    W = 920
    pad_x = 34
    header_h = 74
    tile_s = 90
    label_h = 22
    col_gap = 16
    row_gap = 14
    grid_w = 8 * tile_s + 7 * col_gap
    grid_x0 = (W - grid_w) // 2
    grid_y0 = header_h + 26
    grid_h = 2 * (tile_s + label_h) + row_gap

    paper_y0 = grid_y0 + grid_h + 32
    paper_h = 178
    H = paper_y0 + paper_h + 24

    # Pre-render static lined paper background
    paper_bg = np.full((paper_h, W - 2 * pad_x, 3), (250, 247, 240), dtype=np.float32)
    noise_rng = np.random.default_rng(42)
    paper_bg += noise_rng.normal(0.0, 1.6, size=paper_bg.shape)
    paper_bg = np.clip(paper_bg, 0, 255)
    base_y = int(paper_h * 0.67)
    # Horizontal blue ruled lines
    for ry in (base_y - 72, base_y, base_y + 72):
        if 0 <= ry < paper_h - 1:
            paper_bg[ry : ry + 2, :, 0] = paper_bg[ry : ry + 2, :, 0] * 0.70 + 165 * 0.30
            paper_bg[ry : ry + 2, :, 1] = paper_bg[ry : ry + 2, :, 1] * 0.70 + 198 * 0.30
            paper_bg[ry : ry + 2, :, 2] = paper_bg[ry : ry + 2, :, 2] * 0.70 + 235 * 0.30
    # Red margin line
    mx = 52
    paper_bg[:, mx : mx + 2, 0] = paper_bg[:, mx : mx + 2, 0] * 0.72 + 225 * 0.28
    paper_bg[:, mx : mx + 2, 1] = paper_bg[:, mx : mx + 2, 1] * 0.72 + 135 * 0.28
    paper_bg[:, mx : mx + 2, 2] = paper_bg[:, mx : mx + 2, 2] * 0.72 + 140 * 0.28

    # Compute horizontal positions on paper (centered nicely)
    space_w = x_height * 0.90
    total_text_w = 0.0
    char_idx = 0
    for ch in phrase:
        if ch == " ":
            total_text_w += space_w
        else:
            total_text_w += advances[char_idx]
            char_idx += 1

    pw = W - 2 * pad_x
    start_x = max(mx + 22.0, (pw - total_text_w) / 2.0)

    placements: List[Tuple[int, int, int, int]] = []  # (x, y, nw, nh) per char
    cur_x = start_x
    char_idx = 0
    for ch in phrase:
        if ch == " ":
            cur_x += space_w
        else:
            nw, nh = target_sizes[char_idx]
            wave = 1.8 * math.sin(cur_x / 120.0 + 0.5)
            px = int(round(cur_x))
            py = int(round(base_y - nh + drops[char_idx] + wave - 2.0))
            placements.append((px, py, nw, nh))
            cur_x += advances[char_idx]
            char_idx += 1

    # Fonts
    font_title = load_font(20, bold=True)
    font_sub = load_font(14, bold=False)
    font_section = load_font(13, bold=True)
    font_badge = load_font(14, bold=True)

    ink_rgb = np.array((24, 34, 66), dtype=np.float32)
    frames: List[Image.Image] = []
    n_steps = len(traj) - 1

    for step_idx, tensor in enumerate(traj):
        t_val = step_idx / n_steps
        step_imgs = ((tensor.numpy().clip(-1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)[:, 0]

        canvas = Image.new("RGB", (W, H), (246, 247, 250))
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.text((pad_x, 16), "Conditional Flow Matching — Personal Handwriting (PyTorch)", font=font_title, fill=(22, 28, 45))
        step_txt = f"ODE Step {step_idx:02d} / {n_steps}   (t = {t_val:.2f})"
        bbox = draw.textbbox((0, 0), step_txt, font=font_sub)
        draw.text((W - pad_x - (bbox[2] - bbox[0]), 21), step_txt, font=font_sub, fill=(80, 92, 115))

        # Progress bar
        bar_y = 50
        bar_w = W - 2 * pad_x
        draw.rounded_rectangle((pad_x, bar_y, pad_x + bar_w, bar_y + 8), radius=4, fill=(222, 226, 234))
        fill_w = max(8, int(round(bar_w * t_val)))
        draw.rounded_rectangle((pad_x, bar_y, pad_x + fill_w, bar_y + 8), radius=4, fill=(45, 95, 210))

        # Top section label
        draw.text((grid_x0, grid_y0 - 20), "1. PER-CHARACTER DENOISING (16 INDEPENDENT LATENT SAMPLES)", font=font_section, fill=(100, 110, 130))

        # Top 2x8 grid
        for i, ch in enumerate(chars):
            r, c = divmod(i, 8)
            tx = grid_x0 + c * (tile_s + col_gap)
            ty = grid_y0 + r * (tile_s + label_h + row_gap)

            # Subtle card border
            draw.rounded_rectangle((tx - 2, ty - 2, tx + tile_s + 2, ty + tile_s + 2), radius=6, fill=(255, 255, 255), outline=(215, 220, 230), width=1)

            # Smooth bicubic upscaled glyph tinted slightly toward blue-black ink
            im_g = Image.fromarray(step_imgs[i]).resize((tile_s, tile_s), Image.Resampling.BICUBIC)
            g_arr = np.asarray(im_g, dtype=np.float32) / 255.0
            rgb = (g_arr[:, :, None] * 255.0 + (1.0 - g_arr[:, :, None]) * ink_rgb[None, None, :]).clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(rgb), (tx, ty))

            # Condition prompt label underneath
            lbl = f'"{ch}"'
            lb = draw.textbbox((0, 0), lbl, font=font_badge)
            lw = lb[2] - lb[0]
            draw.text((tx + (tile_s - lw) // 2, ty + tile_s + 3), lbl, font=font_badge, fill=(55, 65, 85))

        # Bottom section label
        draw.text((pad_x, paper_y0 - 20), "2. ASSEMBLED ON LINED NOTEBOOK PAPER", font=font_section, fill=(100, 110, 130))

        # Composite current denoising tiles onto lined paper
        paper = paper_bg.copy()
        for i in range(len(chars)):
            x0, y0, x1, y1 = crop_boxes[i]
            px, py, nw, nh = placements[i]
            raw_crop = step_imgs[i][y0:y1, x0:x1]
            # Smoothly ramp contrast threshold so early noise looks misty & final ink is razor sharp
            alpha = np.clip((230.0 - raw_crop.astype(np.float32)) / 175.0, 0.0, 1.0)
            thresh = 0.05 + 0.11 * (t_val ** 2)
            alpha[alpha < thresh] = 0.0

            a_pil = Image.fromarray((alpha * 255.0).astype(np.uint8)).resize((nw, nh), Image.Resampling.BICUBIC)
            sprite = np.asarray(a_pil, dtype=np.float32) / 255.0
            # Soft opacity fade-in during first 2 steps so frame 0 looks like subtle ink mist
            opacity = 0.55 + 0.37 * min(1.0, t_val * 1.4)

            cx0, cy0 = max(0, px), max(0, py)
            cx1, cy1 = min(pw, px + nw), min(paper_h, py + nh)
            if cx1 > cx0 and cy1 > cy0:
                sx0, sy0 = cx0 - px, cy0 - py
                sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
                a = sprite[sy0:sy1, sx0:sx1, None] * opacity
                paper[cy0:cy1, cx0:cx1] = paper[cy0:cy1, cx0:cx1] * (1.0 - a) + ink_rgb * a

        draw.rounded_rectangle((pad_x - 2, paper_y0 - 2, W - pad_x + 2, paper_y0 + paper_h + 2), radius=8, outline=(210, 215, 225), width=2)
        canvas.paste(Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8)), (pad_x, paper_y0))

        frames.append(canvas)

    # Smooth pacing: faster early noise, slower through the magic morphing zone, long hold at end
    durations = []
    for i in range(len(frames)):
        if i == len(frames) - 1:
            durations.append(2400)
        elif i < 6:
            durations.append(75)
        elif i < 20:
            durations.append(105)
        else:
            durations.append(135)

    out_gif = cfg.out_dir / "denoising_trajectory.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    # Also save final frame as PNG for quick visual inspection
    frames[-1].save(cfg.out_dir / "denoising_final_frame.png")
    print(f"Saved showcase GIF to {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)")
    return out_gif


if __name__ == "__main__":
    build_showcase_gif()
