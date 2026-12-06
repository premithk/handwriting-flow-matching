import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    # Data (override with HANDWRITING_DATA_DIR env var)
    data_dir: Path = Path(
        os.environ.get("HANDWRITING_DATA_DIR", str(ROOT_DIR / "data" / "labelled"))
    )
    max_label_len: int = 2  # Train on single characters (len 1) + bigrams (len 2)
    img_size: int = 48      # 48x48 grayscale canvas (aspect-ratio preserved)
    pad_margin: int = 4     # White border around glyph inside canvas

    # Model (Compact Conditional Flow Matching UNet ~3.4M params)
    base_channels: int = 48
    channel_mults: tuple[int, ...] = (1, 2, 4)  # 48 -> 24 -> 12
    cond_dim: int = 160
    dropout: float = 0.1
    cfg_drop_prob: float = 0.12  # Classifier-Free Guidance conditioning dropout

    # Training
    epochs: int = 220
    batch_size: int = 64
    lr: float = 4e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.992
    num_workers: int = 0  # Safe & fast on macOS MPS with cached RAM tensors

    # Sampling (Rectified Flow / OT-CFM ODE)
    sample_steps: int = 25
    cfg_scale: float = 3.0

    # Outputs
    out_dir: Path = ROOT_DIR / "outputs"
    ckpt_dir: Path = ROOT_DIR / "checkpoints"
