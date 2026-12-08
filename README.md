# Type-to-My-Handwriting — Conditional Flow Matching from Scratch in PyTorch

A lightweight (**3.43M-parameter**) **Conditional Flow Matching (Rectified Flow / OT-CFM)** generative model built 100% from scratch in PyTorch and trained on **1,524 crops of my own Kindle Scribe handwritten notes** on an Apple M1 Pro (MPS) in **45 minutes**.

> **Privacy note:** Personal handwriting data and trained model weights (`.pt` / `.onnx`) are intentionally excluded from this repository. The full training pipeline, ONNX exporter (`export_onnx.py`), and 100% client-side WebGPU/WASM web app (`docs/`) are included so you can train and run it on your own handwriting.

Unlike a static font, every single character and bigram is sampled fresh from Gaussian noise along a learned optimal-transport ODE trajectory—so **no two instances of the same letter ever look identical**.

![Generated handwritten note](outputs/handwritten_note.png)

---

## Generative Diversity (Not a Static Font)

The exact same phrase (`"machine learning from scratch"`) generated 5× from different random seeds:

![Variation showcase](outputs/variation_showcase.png)

## 25-Step ODE Denoising Trajectory (Noise → Handwriting)

![Denoising trajectory](outputs/denoising_trajectory.gif)

---

## End-to-End Pipeline

1. **Data Extraction & Labeling (`tools/`):**
   - Exported handwritten Kindle notes as PDF.
   - `tools/extract_pdf.py` uses OpenCV (`pdf2image`, binary thresholding, morphological dilation, and contour detection) to slice notebook pages into raw crops.
   - `tools/label_app.py` is a lightweight Python/Tkinter desktop app built to rapidly annotate ~2,000 glyph crops.
2. **Data Hygiene & Preprocessing (`dataset.py`):**
   - Filtered out printed page-number artifacts (`1,534` clean alphabetic glyphs across `51` single-char + `129` bigram classes).
   - Aspect-ratio-preserving `48×48` canvas + inverse-sqrt class-balanced sampling (`WeightedRandomSampler`) so rare letters (`A`, `U`, `T`) train just as crisply as frequent ones.
3. **Conditional Flow Matching UNet (`model.py`, `train.py`):**
   - **Optimal Transport path:** $x_t = (1 - t)x_0 + t x_1$ with velocity target $u_t = x_1 - x_0$.
   - **Logit-Normal timestep sampling** (as in SD3 / Rectified Flow) to concentrate capacity on mid-trajectory stroke formation.
   - **Shared character-sequence conditioning** so standalone letters (`c`, `k`) and ligature bigrams (`ck`, `qu`, `he`, `le`) share stroke representations.
   - **25-step Heun (2nd-order) ODE sampler** with **Classifier-Free Guidance (CFG)** + **EMA weights** + cosine LR decay (`Loss: 1.2743 → 0.0795` over 220 epochs on M1 Pro MPS).
4. **Typographic Word Composer (`compose.py`):**
   - Greedily decomposes arbitrary text into trained bigrams + single characters.
   - Scales each generated glyph using real median height/aspect ratios extracted from the dataset, aligns descenders (`g, j, p, q, y`) below the baseline, and renders onto lined notebook paper with organic baseline drift.

![Training loss curve](outputs/loss_curve.png)

---

## Project Structure

```text
.
├── config.py             # Hyperparameters and portable paths
├── dataset.py            # Alphabetic filtering, aspect-ratio preprocessing, typographic stats
├── model.py              # From-scratch 3.43M-param Flow Matching UNet + Heun ODE sampler
├── train.py              # OT-CFM training loop with EMA, CFG dropout, & class balancing
├── compose.py            # Bigram+char composer, typographic layout, & lined-paper renderer
├── make_demo.py          # Generates handwritten note, variation showcase, & denoising GIF
├── tools/
│   ├── extract_pdf.py    # OpenCV + pdf2image Kindle note crop extractor
│   └── label_app.py      # Tkinter desktop labeling tool
└── outputs/              # Sample grids, loss curve, handwritten demos, & denoising GIF
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Extract & label your own handwritten PDF notes (optional)
python3 tools/extract_pdf.py
python3 tools/label_app.py

# 2. Train the Conditional Flow Matching model (~45 mins on Apple M1 Pro MPS)
HANDWRITING_DATA_DIR=/path/to/labelled_crops python3 train.py

# 3. Generate handwritten note, variation showcase, & denoising GIF
python3 make_demo.py
```
