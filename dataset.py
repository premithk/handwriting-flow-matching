"""
PyTorch Dataset for personal handwriting glyphs (single characters + bigrams).

Key design choices:
1. Filters out printed numeric page numbers by keeping alphabetic labels (len 1-2).
2. Preserves aspect ratio inside a square canvas so narrow glyphs ('i', 'l')
   aren't stretched into wide blobs.
3. Represents every label as a fixed-length sequence of character token IDs
   ([char1, char2] with <PAD> for single chars) so characters share weights
   across standalone glyphs and bigrams.
4. Computes real typographic statistics (median width, height, aspect ratio)
   per label so the word composer renders natural proportions.
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

# Fixed vocabulary: <PAD>=0, <NULL>=1 (for CFG unconditional), a-z, A-Z
PAD_TOKEN = 0
NULL_TOKEN = 1
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_ID: Dict[str, int] = {ch: idx + 2 for idx, ch in enumerate(ALPHABET)}
ID_TO_CHAR: Dict[int, str] = {v: k for k, v in CHAR_TO_ID.items()}
VOCAB_SIZE = len(ALPHABET) + 2  # 54 tokens


def encode_label(label: str, max_len: int = 2) -> torch.Tensor:
    ids = [CHAR_TO_ID[c] for c in label[:max_len]]
    while len(ids) < max_len:
        ids.append(PAD_TOKEN)
    return torch.tensor(ids, dtype=torch.long)


def preprocess_glyph(img: Image.Image, img_size: int = 48, margin: int = 4) -> Image.Image:
    """Convert to clean grayscale, tighten ink crop, and center on white square canvas."""
    gray = img.convert("L")
    arr = np.array(gray)

    # Tighten bounding box around dark ink pixels (< 230)
    ink_mask = arr < 230
    if ink_mask.any():
        ys, xs = np.where(ink_mask)
        y0, y1 = max(0, ys.min() - 1), min(arr.shape[0], ys.max() + 2)
        x0, x1 = max(0, xs.min() - 1), min(arr.shape[1], xs.max() + 2)
        gray = gray.crop((x0, y0, x1, y1))

    # Preserve aspect ratio inside (img_size - 2*margin)
    inner = img_size - 2 * margin
    w, h = gray.size
    scale = inner / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = gray.resize((new_w, new_h), Image.Resampling.BICUBIC)

    canvas = Image.new("L", (img_size, img_size), 255)
    paste_x = (img_size - new_w) // 2
    paste_y = (img_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


class HandwritingGlyphDataset(Dataset):
    """In-memory cached dataset of personal handwriting glyphs (1-2 chars)."""

    def __init__(
        self,
        data_dir: Path,
        img_size: int = 48,
        margin: int = 4,
        max_label_len: int = 2,
        augment: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.margin = margin
        self.max_label_len = max_label_len
        self.augment = augment

        self.images: List[Image.Image] = []
        self.labels: List[str] = []
        self.tokens: List[torch.Tensor] = []
        self.typo_stats: Dict[str, Dict[str, float]] = {}

        self._load()

    def _load(self) -> None:
        raw_dims: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

        files = sorted(f for f in os.listdir(self.data_dir) if f.endswith(".png"))
        for fname in files:
            label = fname.rsplit("_", 1)[0]
            if not (1 <= len(label) <= self.max_label_len):
                continue
            if not all(c in CHAR_TO_ID for c in label):
                continue

            fpath = self.data_dir / fname
            with Image.open(fpath) as im:
                w, h = im.size
                raw_dims[label].append((w, h))
                processed = preprocess_glyph(im, self.img_size, self.margin)

            self.images.append(processed)
            self.labels.append(label)
            self.tokens.append(encode_label(label, self.max_label_len))

        # Compute typographic stats (median raw width, height, aspect ratio)
        for lbl, dims in raw_dims.items():
            ws = [d[0] for d in dims]
            hs = [d[1] for d in dims]
            self.typo_stats[lbl] = {
                "count": len(dims),
                "median_w": float(np.median(ws)),
                "median_h": float(np.median(hs)),
                "aspect": float(np.median([w / max(h, 1) for w, h in dims])),
            }

    def save_typo_stats(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.typo_stats, f, indent=2)

    def __len__(self) -> int:
        return len(self.images)

    def _augment_pil(self, img: Image.Image) -> Image.Image:
        # Subtle handwriting-realistic affine augmentation (small rotation, shift, scale)
        angle = random.uniform(-6.0, 6.0)
        scale = random.uniform(0.92, 1.06)
        tx = random.uniform(-2.0, 2.0)
        ty = random.uniform(-2.0, 2.0)

        w, h = img.size
        cx, cy = w / 2.0, h / 2.0
        rad = np.deg2rad(angle)
        cos_a = np.cos(rad) / scale
        sin_a = np.sin(rad) / scale

        # PIL affine matrix maps output (x, y) -> input (x', y')
        a = cos_a
        b = sin_a
        c = cx - a * cx - b * cy - tx
        d = -sin_a
        e = cos_a
        f = cy - d * cx - e * cy - ty

        return img.transform(
            (w, h),
            Image.Transform.AFFINE,
            (a, b, c, d, e, f),
            resample=Image.Resampling.BILINEAR,
            fillcolor=255,
        )

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            img = self._augment_pil(img)

        # Map pixel [0, 255] -> [-1.0, 1.0] (ink=-1, paper=+1)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
        return tensor, self.tokens[idx]


if __name__ == "__main__":
    from config import Config

    cfg = Config()
    ds = HandwritingGlyphDataset(
        cfg.data_dir, img_size=cfg.img_size, margin=cfg.pad_margin, max_label_len=cfg.max_label_len
    )
    print(f"Loaded {len(ds)} alphabetic glyphs (1-2 chars)")
    single_classes = [k for k in ds.typo_stats if len(k) == 1]
    bigram_classes = [k for k in ds.typo_stats if len(k) == 2]
    missing_upper = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ds.typo_stats]
    print(f"Single-char classes: {len(single_classes)} | Bigram classes: {len(bigram_classes)}")
    print(f"Missing uppercase: {missing_upper}")
    x, tok = ds[0]
    print(f"Sample tensor: shape={tuple(x.shape)}, min={x.min():.2f}, max={x.max():.2f}, tokens={tok.tolist()}")
