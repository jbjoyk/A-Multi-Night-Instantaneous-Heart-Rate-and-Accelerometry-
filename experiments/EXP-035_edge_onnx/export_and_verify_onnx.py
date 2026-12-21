#!/usr/bin/env python3
"""
EXP-035 Edge Benchmark Phase 1: Export & Verify ONNX Models (FP32 + Dynamic INT8)
File: experiments/EXP-035_edge_onnx/export_and_verify_onnx.py

Loads one verified checkpoint (fold1_seed42) for all 6 primary neural models:
  1. compact_p1_100k     (p1_100k,            98,940 params)
  2. baseline_w100       (W100,              163,940 params)
  3. pyramid_only        (pyramid_only,      182,468 params)
  4. pyramid_full_v5     (full_v5,           190,788 params)
  5. param_matched_p190  (P190,              190,940 params)
  6. slamss_ifs          (Official SLAMSS, 5,465,768 params, teacher_forcing_ratio=0.0)

Exports each model at fixed full-night length (L=1200, batch=1) to:
  - FP32 ONNX (opset_version=17, dynamo=False)
  - Dynamic INT8 ONNX (onnxruntime.quantization.quantize_dynamic)
under experiments/EXP-035_edge_onnx/bundle/ (12 .onnx files total).

Also saves a deterministic, synthetic (non-PHI) sample_input_L1200.npz, verifies
numerical parity against PyTorch on CPU, and saves export_parity_summary.json.

Does NOT modify any locked checkpoints, manifests, or results from EXP-018 through EXP-034.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

EXP_DIR = os.path.abspath(os.path.dirname(__file__))
BUNDLE_DIR = os.path.join(EXP_DIR, "bundle")
REPO_ROOT = os.path.abspath(os.path.join(EXP_DIR, "..", ".."))

for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper  # noqa: E402

SEQ_LEN = 1200
EPOCH_SAMPLES = 30
OPSET_VERSION = 17
SEED = 42

MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "key": "compact_p1_100k",
        "display_name": "p1_100k (Compact BiGRU)",
        "expected_params": 98_940,
        "ckpt_rel": "experiments/EXP-030/checkpoints/p1_100k/p1_100k_L1200_fold1_seed42.pt",
        "input_kind": "split",
    },
    {
        "key": "baseline_w100",
        "display_name": "W100 (Baseline-BiGRU)",
        "expected_params": 163_940,
        "ckpt_rel": "experiments/EXP-031/runs/W100/checkpoints/W100_L1200_fold1_seed42.pt",
        "input_kind": "split",
    },
    {
        "key": "pyramid_only",
        "display_name": "Pyramid-Only-BiGRU",
        "expected_params": 182_468,
        "ckpt_rel": "experiments/EXP-029/checkpoints/pyramid_only/pyramid_only_L1200_fold1_seed42.pt",
        "input_kind": "pyramid",
    },
    {
        "key": "pyramid_full_v5",
        "display_name": "full_v5 (Pyramid-BiGRU)",
        "expected_params": 190_788,
        "ckpt_rel": "experiments/EXP-029/checkpoints/full_v5/full_v5_L1200_fold1_seed42.pt",
        "input_kind": "pyramid",
    },
    {
        "key": "param_matched_p190",
        "display_name": "P190 (Param-Matched BiGRU)",
        "expected_params": 190_940,
        "ckpt_rel": "experiments/EXP-031/checkpoints/P190/P190_L1200_fold1_seed42.pt",
        "input_kind": "split",
    },
    {
        "key": "slamss_ifs",
        "display_name": "Official SLAMSS-IFS",
        "expected_params": 5_465_768,
        "ckpt_rel": "experiments/EXP-021/checkpoints/slamss_ifs_official_L1200_fold1_seed42.pt",
        "input_kind": "slamss",
    },
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_cpu(key: str) -> nn.Module:
    if key == "compact_p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").cpu().eval()
    if key == "baseline_w100":
        return build_exp031_model("A", loss_type="rccloss").cpu().eval()
    if key == "pyramid_only":
        return build_exp029_model("pyramid_only", loss_type="rccloss").cpu().eval()
    if key == "pyramid_full_v5":
        return build_exp029_model("full_v5", loss_type="rccloss").cpu().eval()
    if key == "param_matched_p190":
        return build_exp031_model("P190", loss_type="rccloss").cpu().eval()
    if key == "slamss_ifs":
        return OfficialSLAMSSIFSWrapper(device=torch.device("cpu")).eval()
    raise ValueError(f"Unknown model key: {key}")


def load_weights(model: nn.Module, ckpt_path: str) -> None:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()


class BiGRUExportWrapper(nn.Module):
    """Thin wrapper returning raw logits (B, L, 4) for ConventionalCNNBiGRU variants."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        x_ihr: torch.Tensor,
        x_accel: torch.Tensor,
        x_meta: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(x_ihr, x_accel, x_meta)
        return out["logits"]


class PyramidExportWrapper(nn.Module):
    """
    ONNX-clean wrapper for UltradianPyramidalCoupler at fixed unpadded L=1200.
    Replaces pack_padded_sequence/pad_packed_sequence (no-op when all seq_lens==L)
    and replaces MaskWeightedPool1d with exact 4x reshape-mean (since 1200 % 4 == 0).
    Verified numerically against the original forward() before export.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        x_ihr: torch.Tensor,
        x_accel: torch.Tensor,
        x_meta: torch.Tensor,
    ) -> torch.Tensor:
        m = self.model
        B, T, _ = x_ihr.shape

        h_hr_seq = m.hr_encoder.forward_prepool(x_ihr)
        h_acc_seq = m.acc_encoder.forward_prepool(x_accel)
        if m.use_film:
            h_hr_seq = m.intra_film(h_hr_seq, h_acc_seq)

        h_hr = m.hr_encoder.pool_and_project(h_hr_seq, B, T)
        h_acc = m.acc_encoder.pool_and_project(h_acc_seq, B, T)
        h_meta = m.meta_proj(x_meta)
        cat_features = torch.cat([h_hr, h_acc, h_meta], dim=-1)

        h_fine, _ = m.fine_gru(cat_features)
        h_pool = h_fine.reshape(B, T // 4, 4, h_fine.shape[-1]).mean(dim=2)
        h_coarse, _ = m.coarse_gru(h_pool)
        h_coarse_up = h_coarse.repeat_interleave(4, dim=1)
        temp_out = m.fusion_proj(torch.cat([h_fine, h_coarse_up], dim=-1))
        temp_features = m.temp_norm(temp_out)
        return m.classifier_head(temp_features)


class SLAMSSExportWrapper(nn.Module):
    """
    ONNX-clean wrapper for OfficialSLAMSSIFSWrapper (teacher_forcing_ratio=0.0).
    Computes Encode_micro in a single batched pass over (B*L, 30, 2), which is
    mathematically identical to running Encode_micro independently for each epoch.
    Uses an out-of-place Python loop over L=1200 steps (no in-place slice writes)
    so legacy TorchScript tracing (dynamo=False) exports cleanly.
    """

    def __init__(self, model: OfficialSLAMSSIFSWrapper):
        super().__init__()
        self.cnn = model.cnn
        self.encoder = model.s2s.encoder
        self.decoder = model.s2s.decoder
        self.micro_rnn = model.s2s.rnn
        self.n_classes = model.n_classes

    def forward(
        self,
        x_signal: torch.Tensor,
        x_meta: torch.Tensor,
    ) -> torch.Tensor:
        B = x_signal.shape[0]
        L = x_meta.shape[1]
        cnn_feat = self.cnn(x_signal, x_meta)  # (B, L, 517)
        encoder_outputs, hidden = self.encoder(cnn_feat)

        # Batched intra-epoch micro-GRU across all epochs
        micro_in = x_signal.reshape(B * L, EPOCH_SAMPLES, 2)
        _, micro_hid = self.micro_rnn(micro_in)  # (B*L, 128)
        micro_hids = micro_hid.reshape(B, L, -1)

        inp = torch.zeros((B, self.n_classes), device=x_signal.device, dtype=x_signal.dtype)
        hid = hidden
        outputs: List[torch.Tensor] = []
        for t in range(L):
            out_t, hid = self.decoder(inp, hid, encoder_outputs, cnn_feat[:, t, :], micro_hids[:, t, :])
            outputs.append(out_t)
            inp = out_t.squeeze(0)
        return torch.cat(outputs, dim=0).transpose(0, 1)


def make_sample_inputs(out_path: str) -> Dict[str, np.ndarray]:
    """Creates and saves a deterministic synthetic L=1200 input bundle (non-PHI)."""
    rng = np.random.default_rng(SEED)
    x_ihr = rng.normal(loc=0.0, scale=1.0, size=(1, SEQ_LEN, EPOCH_SAMPLES)).astype(np.float32)
    x_accel = rng.normal(loc=0.0, scale=0.8, size=(1, SEQ_LEN, EPOCH_SAMPLES)).astype(np.float32)

    freq = rng.uniform(low=0.1, high=0.3, size=(1, SEQ_LEN, 1)).astype(np.float32)
    clock = np.zeros((1, SEQ_LEN, 1), dtype=np.float32)
    time_feat = np.zeros((1, SEQ_LEN, 1), dtype=np.float32)  # neutralize_circadian=True
    hr_mean = x_ihr.mean(axis=2, keepdims=True).astype(np.float32)
    hr_std = x_ihr.std(axis=2, keepdims=True).astype(np.float32)
    x_meta = np.concatenate([freq, clock, time_feat, hr_mean, hr_std], axis=-1).astype(np.float32)

    x_signal = np.empty((1, SEQ_LEN * EPOCH_SAMPLES, 2), dtype=np.float32)
    x_signal[:, :, 0] = x_ihr.reshape(1, SEQ_LEN * EPOCH_SAMPLES)
    x_signal[:, :, 1] = x_accel.reshape(1, SEQ_LEN * EPOCH_SAMPLES)

    data = {
        "x_ihr": x_ihr,
        "x_accel": x_accel,
        "x_meta": x_meta,
        "x_signal": x_signal,
    }
    np.savez_compressed(out_path, **data)
    return data


def compute_parity(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    diff = np.abs(ref - test)
    ref_arg = np.argmax(ref, axis=-1)
    test_arg = np.argmax(test, axis=-1)
    return {
        "max_abs_logit_diff": float(np.max(diff)),
        "mean_abs_logit_diff": float(np.mean(diff)),
        "argmax_match_pct": float(100.0 * np.mean(ref_arg == test_arg)),
    }


def run_ort_once(onnx_path: str, feed: Dict[str, np.ndarray], threads: int = 1) -> np.ndarray:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    outputs = sess.run(None, feed)
    return outputs[0]


def export_and_verify_one(
    spec: Dict[str, Any],
    sample: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    key = spec["key"]
    ckpt_path = os.path.join(REPO_ROOT, spec["ckpt_rel"])
    print(f"\n=== [{key}] {spec['display_name']} ===")
    t0 = time.time()

    model = build_model_cpu(key)
    load_weights(model, ckpt_path)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == spec["expected_params"], (
        f"{key}: expected {spec['expected_params']:,} params, got {n_params:,}"
    )

    x_ihr_t = torch.from_numpy(sample["x_ihr"])
    x_acc_t = torch.from_numpy(sample["x_accel"])
    x_meta_t = torch.from_numpy(sample["x_meta"])
    x_sig_t = torch.from_numpy(sample["x_signal"])

    # Compute reference PyTorch logits from the UNMODIFIED original model
    with torch.no_grad():
        if spec["input_kind"] == "slamss":
            ref_logits_t = model(x_sig_t, x_meta_t)
            wrapper: nn.Module = SLAMSSExportWrapper(model).eval()
            wrap_args: Tuple[torch.Tensor, ...] = (x_sig_t, x_meta_t)
            wrap_logits_t = wrapper(*wrap_args)
            input_names = ["x_signal", "x_meta"]
            ort_feed = {"x_signal": sample["x_signal"], "x_meta": sample["x_meta"]}
        elif spec["input_kind"] == "pyramid":
            ref_logits_t = model(x_ihr_t, x_acc_t, x_meta_t)["logits"]
            wrapper = PyramidExportWrapper(model).eval()
            wrap_args = (x_ihr_t, x_acc_t, x_meta_t)
            wrap_logits_t = wrapper(*wrap_args)
            input_names = ["x_ihr", "x_accel", "x_meta"]
            ort_feed = {
                "x_ihr": sample["x_ihr"],
                "x_accel": sample["x_accel"],
                "x_meta": sample["x_meta"],
            }
        else:
            ref_logits_t = model(x_ihr_t, x_acc_t, x_meta_t)["logits"]
            wrapper = BiGRUExportWrapper(model).eval()
            wrap_args = (x_ihr_t, x_acc_t, x_meta_t)
            wrap_logits_t = wrapper(*wrap_args)
            input_names = ["x_ihr", "x_accel", "x_meta"]
            ort_feed = {
                "x_ihr": sample["x_ihr"],
                "x_accel": sample["x_accel"],
                "x_meta": sample["x_meta"],
            }

    ref_np = ref_logits_t.cpu().numpy()
    wrap_np = wrap_logits_t.cpu().numpy()
    wrapper_parity = compute_parity(ref_np, wrap_np)
    print(
        f"  params={n_params:,} | wrapper max|diff|={wrapper_parity['max_abs_logit_diff']:.3e} "
        f"argmax={wrapper_parity['argmax_match_pct']:.2f}%"
    )
    assert ref_np.shape == (1, SEQ_LEN, 4), f"Unexpected output shape: {ref_np.shape}"
    assert wrapper_parity["max_abs_logit_diff"] < 1e-4, (
        f"{key}: wrapper parity too high: {wrapper_parity['max_abs_logit_diff']}"
    )

    fp32_path = os.path.join(BUNDLE_DIR, f"{key}_fp32.onnx")
    int8_path = os.path.join(BUNDLE_DIR, f"{key}_int8.onnx")

    # Export FP32 ONNX (opset 17, dynamo=False)
    torch.onnx.export(
        wrapper,
        wrap_args,
        fp32_path,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=input_names,
        output_names=["logits"],
        dynamo=False,
    )

    # Validate FP32 ONNX structure
    onnx_model = onnx.load(fp32_path)
    onnx.checker.check_model(onnx_model)

    fp32_ort = run_ort_once(fp32_path, ort_feed, threads=1)
    fp32_parity = compute_parity(ref_np, fp32_ort)
    fp32_bytes = os.path.getsize(fp32_path)
    print(
        f"  FP32 ONNX: {fp32_bytes / 1024.0:.2f} KiB | "
        f"max|diff|={fp32_parity['max_abs_logit_diff']:.3e} | "
        f"argmax={fp32_parity['argmax_match_pct']:.2f}%"
    )

    # Dynamic INT8 quantization (default quantize_dynamic covers Conv, MatMul, Gemm)
    quant_mode = "default(Conv,MatMul,Gemm);weight_type=QInt8"
    try:
        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            weight_type=QuantType.QInt8,
        )
        onnx.checker.check_model(onnx.load(int8_path))
        int8_ort = run_ort_once(int8_path, ort_feed, threads=1)
    except Exception as exc:
        print(f"  WARNING: default QInt8 quant/run failed ({exc}); retrying with MatMul,Gemm QInt8...")
        quant_mode = "op_types=MatMul,Gemm;weight_type=QInt8"
        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        onnx.checker.check_model(onnx.load(int8_path))
        int8_ort = run_ort_once(int8_path, ort_feed, threads=1)

    int8_parity = compute_parity(ref_np, int8_ort)
    int8_vs_fp32_parity = compute_parity(fp32_ort, int8_ort)
    int8_bytes = os.path.getsize(int8_path)
    elapsed_s = time.time() - t0
    print(
        f"  INT8 ONNX: {int8_bytes / 1024.0:.2f} KiB ({int8_bytes / fp32_bytes:.2f}x FP32) | "
        f"max|diff|={int8_parity['max_abs_logit_diff']:.3e} | "
        f"argmax={int8_parity['argmax_match_pct']:.2f}% | "
        f"elapsed={elapsed_s:.1f}s"
    )

    return {
        "key": key,
        "display_name": spec["display_name"],
        "input_kind": spec["input_kind"],
        "n_params": int(n_params),
        "checkpoint": spec["ckpt_rel"],
        "checkpoint_sha256": sha256_file(ckpt_path),
        "output_shape": list(ref_np.shape),
        "input_names": input_names,
        "wrapper_vs_pytorch": wrapper_parity,
        "fp32": {
            "file": os.path.basename(fp32_path),
            "sha256": sha256_file(fp32_path),
            "size_bytes": int(fp32_bytes),
            "size_kib": round(fp32_bytes / 1024.0, 2),
            "onnx_checker_passed": True,
            "parity_vs_pytorch": fp32_parity,
        },
        "int8": {
            "file": os.path.basename(int8_path),
            "sha256": sha256_file(int8_path),
            "size_bytes": int(int8_bytes),
            "size_kib": round(int8_bytes / 1024.0, 2),
            "size_ratio_vs_fp32": round(int8_bytes / fp32_bytes, 4),
            "quant_mode": quant_mode,
            "onnx_checker_passed": True,
            "parity_vs_pytorch": int8_parity,
            "parity_vs_fp32_onnx": int8_vs_fp32_parity,
        },
        "export_elapsed_sec": round(elapsed_s, 2),
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    os.makedirs(BUNDLE_DIR, exist_ok=True)

    sample_path = os.path.join(BUNDLE_DIR, "sample_input_L1200.npz")
    print(f"Generating deterministic synthetic sample input: {sample_path}")
    sample = make_sample_inputs(sample_path)
    sample_sha = sha256_file(sample_path)

    results: List[Dict[str, Any]] = []
    for spec in MODEL_SPECS:
        results.append(export_and_verify_one(spec, sample))

    # Summary checks
    n_onnx = sum(1 for r in results for p in ("fp32", "int8") if r[p]["onnx_checker_passed"])
    assert n_onnx == 12, f"Expected 12 verified ONNX models, got {n_onnx}"

    summary = {
        "experiment": "EXP-035_edge_onnx",
        "phase": "Phase 1 — ONNX Export, Parity Check & Android Bundle",
        "seq_len": SEQ_LEN,
        "batch_size": 1,
        "opset_version": OPSET_VERSION,
        "dynamo": False,
        "sample_input_file": "bundle/sample_input_L1200.npz",
        "sample_input_sha256": sample_sha,
        "sample_input_seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
        "total_onnx_files": n_onnx,
        "models": results,
    }

    summary_path = os.path.join(EXP_DIR, "export_parity_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 92)
    print(
        f"{'Model':<22} {'Params':>10} {'FP32 KiB':>10} {'INT8 KiB':>10} "
        f"{'FP32 max|d|':>12} {'INT8 max|d|':>12} {'INT8 arg%':>10}"
    )
    print("-" * 92)
    for r in results:
        print(
            f"{r['key']:<22} {r['n_params']:>10,} "
            f"{r['fp32']['size_kib']:>10.2f} {r['int8']['size_kib']:>10.2f} "
            f"{r['fp32']['parity_vs_pytorch']['max_abs_logit_diff']:>12.3e} "
            f"{r['int8']['parity_vs_pytorch']['max_abs_logit_diff']:>12.3e} "
            f"{r['int8']['parity_vs_pytorch']['argmax_match_pct']:>9.2f}%"
        )
    print("=" * 92)
    print(f"\nSaved parity summary: {summary_path}")
    print(f"Verified {n_onnx} ONNX files in {BUNDLE_DIR}")


if __name__ == "__main__":
    main()
