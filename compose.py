"""
Type-to-My-Handwriting Composer & Lined-Paper Renderer.

Takes arbitrary text, decomposes words into trained bigrams + single characters,
generates every glyph with fresh latent noise via Conditional Flow Matching,
applies real typographic scaling & baseline alignment, and renders onto
realistic lined notebook paper.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from config import Config
from dataset import CHAR_TO_ID, encode_label
from model import FlowMatchingUNet, sample_flow_matching

X_HEIGHT_CHARS = set("acemnorsuvwxz")
DESCENDER_CHARS = set("gjpqy")
ASCENDER_CHARS = set("bdfhklt")


class HandwritingComposer:
    def __init__(
        self,
        ckpt_path: Path,
        typo_stats_path: Path,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device(
            "mps" if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        mcfg = ckpt["config"]
        self.img_size = mcfg["img_size"]
        self.max_label_len = mcfg["max_label_len"]

        self.model = FlowMatchingUNet(
            base_channels=mcfg["base_channels"],
            channel_mults=tuple(mcfg["channel_mults"]),
            cond_dim=mcfg["cond_dim"],
            max_label_len=self.max_label_len,
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        with open(typo_stats_path) as f:
            self.typo_stats: Dict[str, Dict[str, float]] = json.load(f)

        # Only use bigrams with strong training support (>= 4 samples) for crisp ligatures
        self.good_bigrams = {
            k for k, v in self.typo_stats.items() if len(k) == 2 and v["count"] >= 4
        }

        # Reference x-height in raw dataset pixels
        x_heights = [
            self.typo_stats[c]["median_h"] for c in X_HEIGHT_CHARS if c in self.typo_stats
        ]
        self.ref_x_height = float(np.median(x_heights)) if x_heights else 70.0

    def tokenize_word(self, word: str) -> List[str]:
        """Greedily split an alphabetic word into high-confidence bigrams and single chars."""
        tokens: List[str] = []
        i = 0
        n = len(word)
        while i < n:
            if i + 2 <= n and word[i : i + 2] in self.good_bigrams:
                tokens.append(word[i : i + 2])
                i += 2
            else:
                ch = word[i]
                tokens.append(ch)
                i += 1
        return tokens

    def _map_for_model(self, token: str) -> Optional[str]:
        """Map a token to a valid model input string (handles missing uppercase 'I')."""
        if token == "I":
            return "l"  # Visually matches handwritten capital I when scaled to cap height
        if all(c in CHAR_TO_ID for c in token) and len(token) <= self.max_label_len:
            return token
        return None

    def _target_height_ratio(self, orig_token: str) -> float:
        """Return target glyph height relative to x-height based on real dataset stats."""
        if orig_token == "I":
            return 1.65
        if orig_token in self.typo_stats:
            ratio = self.typo_stats[orig_token]["median_h"] / self.ref_x_height
            return float(np.clip(ratio, 0.75, 2.35))
        if len(orig_token) == 1:
            if orig_token.isupper():
                return 1.65
            if orig_token in ASCENDER_CHARS or orig_token in DESCENDER_CHARS:
                return 1.55
            return 1.0
        return 1.25

    def _descender_fraction(self, orig_token: str) -> float:
        """Fraction of glyph height that sits below the writing baseline."""
        has_desc = any(c in DESCENDER_CHARS for c in orig_token)
        has_asc = any(c in ASCENDER_CHARS or c.isupper() for c in orig_token)
        if has_desc and has_asc:
            return 0.28
        if has_desc:
            return 0.36
        return 0.0

    @staticmethod
    def _extract_ink_alpha(glyph_gray: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Crop to tight ink box and convert grayscale [0..255] -> ink alpha [0..1]."""
        # Boost contrast slightly so paper is cleanly 0 and strokes are crisp
        norm = np.clip((230.0 - glyph_gray.astype(np.float32)) / 175.0, 0.0, 1.0)
        norm[norm < 0.16] = 0.0
        mask = norm > 0.16
        if not mask.any():
            return np.zeros((8, 8), dtype=np.float32), (8, 8)
        ys, xs = np.where(mask)
        y0, y1 = max(0, ys.min() - 1), min(norm.shape[0], ys.max() + 2)
        x0, x1 = max(0, xs.min() - 1), min(norm.shape[1], xs.max() + 2)
        crop = norm[y0:y1, x0:x1]
        return crop, (crop.shape[1], crop.shape[0])

    @staticmethod
    def _draw_punctuation(ch: str, x_height: float, rng: random.Random) -> Tuple[np.ndarray, float]:
        """Draw organic hand-drawn punctuation. Returns (alpha_map, baseline_drop_px)."""
        s = max(12, int(round(x_height)))
        im = Image.new("L", (s, int(s * 1.8)), 0)
        d = ImageDraw.Draw(im)
        stroke = max(2, int(round(x_height * 0.11)))
        cx = s // 2

        if ch == ".":
            r = max(2, stroke)
            d.ellipse((cx - r, int(s * 1.2), cx + r, int(s * 1.2) + 2 * r), fill=240)
            drop = 0.0
        elif ch == ",":
            r = max(2, stroke)
            d.ellipse((cx - r, int(s * 1.15), cx + r, int(s * 1.15) + 2 * r), fill=240)
            d.line((cx + 1, int(s * 1.25), cx - r, int(s * 1.55)), fill=235, width=stroke)
            drop = x_height * 0.25
        elif ch == "!":
            d.line((cx + rng.uniform(-1, 1), int(s * 0.1), cx, int(s * 1.05)), fill=240, width=stroke)
            r = max(2, stroke)
            d.ellipse((cx - r, int(s * 1.22), cx + r, int(s * 1.22) + 2 * r), fill=240)
            drop = 0.0
        elif ch == "-":
            d.line((int(s * 0.15), int(s * 0.9), int(s * 0.85), int(s * 0.88)), fill=235, width=stroke)
            drop = -x_height * 0.35
        elif ch == "'":
            d.line((cx + 1, int(s * 0.1), cx - 1, int(s * 0.4)), fill=235, width=stroke)
            drop = -x_height * 0.95
        elif ch == ":":
            r = max(2, stroke)
            d.ellipse((cx - r, int(s * 0.6), cx + r, int(s * 0.6) + 2 * r), fill=240)
            d.ellipse((cx - r, int(s * 1.2), cx + r, int(s * 1.2) + 2 * r), fill=240)
            drop = 0.0
        else:
            return np.zeros((4, 4), dtype=np.float32), 0.0

        im = im.filter(ImageFilter.GaussianBlur(radius=0.4))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        ys, xs = np.where(arr > 0.1)
        if len(ys) == 0:
            return np.zeros((4, 4), dtype=np.float32), 0.0
        crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return crop, drop

    def generate_glyphs_batch(
        self,
        model_tokens: List[str],
        steps: int = 25,
        cfg_scale: float = 3.0,
        seed: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Generate a batch of grayscale [0..255] glyphs in one MPS pass."""
        if not model_tokens:
            return []
        tok_tensor = torch.stack([encode_label(t, self.max_label_len) for t in model_tokens]).to(self.device)
        # Process in chunks of 64 to keep MPS memory low
        outputs: List[np.ndarray] = []
        for start in range(0, len(model_tokens), 64):
            chunk = tok_tensor[start : start + 64]
            chunk_seed = (seed + start) if seed is not None else None
            imgs = sample_flow_matching(
                self.model,
                chunk,
                img_size=self.img_size,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=chunk_seed,
            )
            arr = ((imgs.cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)[:, 0]
            outputs.extend([arr[i] for i in range(arr.shape[0])])
        return outputs

    def render_page(
        self,
        text: str,
        width: int = 1100,
        x_height: float = 28.0,
        line_spacing: float = 78.0,
        margin_x: int = 95,
        margin_top: int = 95,
        ink_color: Tuple[int, int, int] = (24, 32, 58),  # Deep blue-black gel pen
        lined_paper: bool = True,
        steps: int = 25,
        cfg_scale: float = 3.0,
        seed: int = 42,
    ) -> Image.Image:
        """Render multi-line text in your generated handwriting on notebook paper."""
        rng = random.Random(seed)

        # 1. Parse paragraphs -> words -> glyph tokens
        paragraphs = text.split("\n")
        plan: List[List[Tuple[str, Optional[str]]]] = []  # lines of (orig_token, model_token_or_None)
        all_model_tokens: List[str] = []

        for para in paragraphs:
            if not para.strip():
                plan.append([])
                continue
            raw_words = para.split(" ")
            para_tokens: List[Tuple[str, Optional[str]]] = []
            for w_idx, raw_word in enumerate(raw_words):
                # Split punctuation attached to word
                buf = ""
                for ch in raw_word:
                    if ch.isalpha():
                        buf += ch
                    else:
                        if buf:
                            for t in self.tokenize_word(buf):
                                mt = self._map_for_model(t)
                                para_tokens.append((t, mt))
                                if mt is not None:
                                    all_model_tokens.append(mt)
                            buf = ""
                        para_tokens.append((ch, None))
                if buf:
                    for t in self.tokenize_word(buf):
                        mt = self._map_for_model(t)
                        para_tokens.append((t, mt))
                        if mt is not None:
                            all_model_tokens.append(mt)
                if w_idx < len(raw_words) - 1:
                    para_tokens.append((" ", None))
            plan.append(para_tokens)

        # 2. Generate all neural glyphs in one batched MPS pass
        generated = self.generate_glyphs_batch(
            all_model_tokens, steps=steps, cfg_scale=cfg_scale, seed=seed
        )
        gen_iter = iter(generated)

        # 3. Convert each token into a scaled alpha sprite + placement metadata
        # Group into words for clean line wrapping
        wrapped_lines: List[List[Tuple[Optional[np.ndarray], float, float]]] = []
        max_line_w = width - 2 * margin_x

        for para_tokens in plan:
            if not para_tokens:
                wrapped_lines.append([])
                continue

            # Split into word chunks separated by spaces
            words_sprites: List[List[Tuple[np.ndarray, float, float]]] = []
            cur_word: List[Tuple[np.ndarray, float, float]] = []

            for orig_tok, model_tok in para_tokens:
                if orig_tok == " ":
                    if cur_word:
                        words_sprites.append(cur_word)
                        cur_word = []
                    continue

                if model_tok is not None:
                    raw_img = next(gen_iter)
                    alpha, (gw, gh) = self._extract_ink_alpha(raw_img)
                    if gw <= 1 or gh <= 1:
                        continue
                    target_h = x_height * self._target_height_ratio(orig_tok) * rng.uniform(0.94, 1.06)
                    scale = target_h / max(gh, 1)
                    new_w = max(4, int(round(gw * scale)))
                    new_h = max(4, int(round(gh * scale)))
                    # Resize alpha smoothly
                    alpha_pil = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
                    alpha_pil = alpha_pil.resize((new_w, new_h), Image.Resampling.BICUBIC)
                    sprite = np.asarray(alpha_pil, dtype=np.float32) / 255.0
                    drop = new_h * self._descender_fraction(orig_tok) + rng.uniform(-1.5, 1.5)
                    advance = new_w + rng.uniform(1.5, 4.5)
                    cur_word.append((sprite, drop, advance))
                else:
                    sprite, drop = self._draw_punctuation(orig_tok, x_height, rng)
                    if sprite.size > 0:
                        advance = sprite.shape[1] + rng.uniform(2.0, 5.0)
                        cur_word.append((sprite, drop, advance))

            if cur_word:
                words_sprites.append(cur_word)

            # Word-wrap into lines
            line: List[Tuple[Optional[np.ndarray], float, float]] = []
            cur_x = 0.0
            space_w = x_height * 0.85

            for w_sprites in words_sprites:
                w_width = sum(adv for _, _, adv in w_sprites)
                if cur_x > 0 and cur_x + space_w + w_width > max_line_w:
                    wrapped_lines.append(line)
                    line = []
                    cur_x = 0.0
                if cur_x > 0:
                    sp = space_w * rng.uniform(0.85, 1.18)
                    line.append((None, 0.0, sp))
                    cur_x += sp
                for sp_item in w_sprites:
                    line.append(sp_item)
                    cur_x += sp_item[2]
            if line:
                wrapped_lines.append(line)

        # 4. Create notebook paper canvas
        n_lines = max(len(wrapped_lines), 1)
        height = int(margin_top + n_lines * line_spacing + 80)

        paper = np.full((height, width, 3), (250, 247, 240), dtype=np.float32)
        # Subtle paper fiber grain
        noise_rng = np.random.default_rng(seed)
        paper += noise_rng.normal(0.0, 1.8, size=paper.shape)
        paper = np.clip(paper, 0, 255)

        if lined_paper:
            # Horizontal ruled lines
            for i in range(n_lines + 1):
                y = int(round(margin_top + i * line_spacing))
                if 0 <= y < height:
                    paper[y : y + 2, :, 0] = paper[y : y + 2, :, 0] * 0.72 + 165 * 0.28
                    paper[y : y + 2, :, 1] = paper[y : y + 2, :, 1] * 0.72 + 198 * 0.28
                    paper[y : y + 2, :, 2] = paper[y : y + 2, :, 2] * 0.72 + 235 * 0.28
            # Faint red vertical margin line
            mx = margin_x - 26
            if 0 <= mx < width:
                paper[:, mx : mx + 2, 0] = paper[:, mx : mx + 2, 0] * 0.72 + 225 * 0.28
                paper[:, mx : mx + 2, 1] = paper[:, mx : mx + 2, 1] * 0.72 + 135 * 0.28
                paper[:, mx : mx + 2, 2] = paper[:, mx : mx + 2, 2] * 0.72 + 140 * 0.28

        # 5. Stamp glyphs onto paper with organic baseline wave
        ink_rgb = np.array(ink_color, dtype=np.float32)

        for line_idx, line in enumerate(wrapped_lines):
            base_y = margin_top + line_idx * line_spacing - 3.0
            cur_x = float(margin_x + rng.uniform(-3.0, 4.0))
            phase = rng.uniform(0, 2 * math.pi)

            for sprite, drop, advance in line:
                if sprite is None:
                    cur_x += advance
                    continue
                sh, sw = sprite.shape
                # Gentle human baseline wave
                wave = 1.6 * math.sin(cur_x / 140.0 + phase)
                x0 = int(round(cur_x))
                y0 = int(round(base_y - sh + drop + wave))

                # Clip to canvas
                x1, y1 = x0 + sw, y0 + sh
                cx0, cy0 = max(0, x0), max(0, y0)
                cx1, cy1 = min(width, x1), min(height, y1)
                if cx1 > cx0 and cy1 > cy0:
                    sx0, sy0 = cx0 - x0, cy0 - y0
                    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
                    a = sprite[sy0:sy1, sx0:sx1, None] * 0.92
                    paper[cy0:cy1, cx0:cx1] = (
                        paper[cy0:cy1, cx0:cx1] * (1.0 - a) + ink_rgb * a
                    )
                cur_x += advance

        return Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8), mode="RGB")


if __name__ == "__main__":
    cfg = Config()
    composer = HandwritingComposer(
        cfg.ckpt_dir / "flow_matching_ema.pt",
        cfg.ckpt_dir / "typo_stats.json",
    )
    sample_text = (
        "I built a Conditional Flow Matching model from scratch in PyTorch\n"
        "and trained it on my own handwriting in under ten minutes on Apple Silicon.\n\n"
        "Every single letter is generated fresh from Gaussian noise, so no two letters\n"
        "are ever identical."
    )
    page = composer.render_page(sample_text, seed=7)
    out = cfg.out_dir / "handwritten_note.png"
    page.save(out)
    print(f"Saved handwritten page to {out}")
