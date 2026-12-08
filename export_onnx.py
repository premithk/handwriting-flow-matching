"""
Export the trained Conditional Flow Matching UNet to a compact, browser-ready
ONNX model for ONNX Runtime Web (WebGPU + WASM).

Saves:
- docs/assets/flow_matching.onnx  (FP16 weights + FP32 I/O for universal WebGPU/WASM support)
- docs/assets/typo_stats.json     (real typographic stats for browser layout engine)
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from config import Config
from model import FlowMatchingUNet


def patch_attention_for_onnx(model: FlowMatchingUNet) -> None:
    """Replace F.scaled_dot_product_attention with explicit opset-17 matmul+softmax."""
    attn = model.mid_attn

    def explicit_forward(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_dim = c // attn.num_heads
        qkv = attn.qkv(attn.norm(x)).reshape(b, 3, attn.num_heads, head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.transpose(-2, -1)  # (B, heads, N, D)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        return x + attn.out(out)

    attn.forward = explicit_forward  # type: ignore[method-assign]


def compress_weights_to_fp16(onnx_path: Path, out_path: Path) -> None:
    """
    Store float32 weight initializers as float16 with Cast->float32 nodes.
    Halves model download size (~13.7 MB -> ~6.9 MB) while keeping 100% FP32
    operator compatibility across both WebGPU and WASM backends.
    """
    model = onnx.load(str(onnx_path))
    graph = model.graph

    new_initializers = []
    cast_nodes = []
    fp16_names = set()

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "_fp16"
            new_init = numpy_helper.from_array(arr, name=fp16_name)
            new_initializers.append(new_init)
            cast_nodes.append(
                helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT)
            )
            fp16_names.add(init.name)
        else:
            new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    # Prepend Cast nodes so all downstream FP32 ops receive FP32 tensors
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    print(f"Compressed {len(fp16_names)} weight tensors to FP16 -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    cfg = Config()
    assets_dir = Path(__file__).resolve().parent / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(cfg.ckpt_dir / "flow_matching_ema.pt", map_location="cpu", weights_only=False)
    mcfg = ckpt["config"]

    model = FlowMatchingUNet(
        base_channels=mcfg["base_channels"],
        channel_mults=tuple(mcfg["channel_mults"]),
        cond_dim=mcfg["cond_dim"],
        max_label_len=mcfg["max_label_len"],
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    patch_attention_for_onnx(model)

    # Dummy inputs (int32 tokens for cleanest JS/WebGPU compatibility)
    dummy_x = torch.randn(2, 1, mcfg["img_size"], mcfg["img_size"], dtype=torch.float32)
    dummy_t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    dummy_tok = torch.tensor([[2, 0], [4, 12]], dtype=torch.int64)

    raw_onnx = cfg.ckpt_dir / "flow_matching_fp32.onnx"
    final_onnx = assets_dir / "flow_matching.onnx"

    torch.onnx.export(
        model,
        (dummy_x, dummy_t, dummy_tok),
        str(raw_onnx),
        input_names=["x", "t", "tokens"],
        output_names=["velocity"],
        dynamic_axes={
            "x": {0: "batch"},
            "t": {0: "batch"},
            "tokens": {0: "batch"},
            "velocity": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported FP32 ONNX: {raw_onnx} ({raw_onnx.stat().st_size / 1e6:.2f} MB)")

    compress_weights_to_fp16(raw_onnx, final_onnx)

    # Verify numerical parity against PyTorch
    with torch.no_grad():
        pt_out = model(dummy_x, dummy_t, dummy_tok).numpy()

    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["velocity"],
        {
            "x": dummy_x.numpy(),
            "t": dummy_t.numpy(),
            "tokens": dummy_tok.numpy(),
        },
    )[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    print(f"Parity check (PyTorch vs FP16-weight ONNX): max_diff={max_diff:.5f}, mean_diff={mean_diff:.6f}")

    # Copy typo_stats.json to docs/assets/
    shutil.copy2(cfg.ckpt_dir / "typo_stats.json", assets_dir / "typo_stats.json")
    print(f"Copied typo_stats.json -> {assets_dir / 'typo_stats.json'}")


if __name__ == "__main__":
    main()
