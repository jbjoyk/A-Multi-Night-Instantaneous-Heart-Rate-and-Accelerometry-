#!/usr/bin/env python3
"""
EXP-037 Part 2 — Re-Export SLAMSS-IFS with Compact ONNX Loop Subgraph & Prepare Android Re-Benchmark
File: experiments/EXP-037_engineering_fixes/run_part2_export_loop_onnx.py

Does NOT modify any locked EXP-018..EXP-036 or FINAL_AUDIT_V4 files.

1. Audits experiments/EXP-035_edge_onnx/bundle/slamss_ifs_fp32.onnx to confirm how the
   1,200-step autoregressive decoder unrolled into 1,206 static GRU nodes (62,530 total nodes).
2. Re-exports Official SLAMSS-IFS (5,465,768 params, fold1_seed42) using a true ONNX Loop
   subgraph constructed directly via onnx.helper:
     - Prefix graph: CNN + Encoder + batched Encode_micro (6 GRU nodes)
     - Loop body subgraph: 1-step Decoder + Bahdanau Attention (1 GRU node, M=1200)
     -> Total GRU nodes = 7 instead of 1,206!
3. Verifies onnx.checker, node counts, file size, and FP32 numerical parity against
   unmodified PyTorch OfficialSLAMSSIFSWrapper (max |Δ| < 1e-4, 100% argmax match).
   Also attempts Dynamic INT8 quantization and verifies parity.
4. Exports BiGRU-10k (W_10k), BiGRU-25k (W_25k), and BiGRU-50k (W_50k) from EXP-034
   (fold1_seed42) to FP32 and Dynamic INT8 ONNX into android_rebench_bundle/, copies
   sample_input_L1200.npz, and writes bench_android_rebench.py for Infinix X6831 Termux.

Outputs:
  - experiments/EXP-037_engineering_fixes/android_rebench_bundle/*.onnx
  - experiments/EXP-037_engineering_fixes/android_rebench_bundle/bench_android_rebench.py
  - experiments/EXP-037_engineering_fixes/onnx_loop_export_summary.json
"""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
BUNDLE_DIR = EXP_DIR / "android_rebench_bundle"
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-030",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp030_models import ScaledConventionalCNNBiGRU  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper  # noqa: E402

SEQ_LEN = 1200
EPOCH_SAMPLES = 30
OPSET_VERSION = 17


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_onnx_nodes_recursive(graph: onnx.GraphProto) -> Tuple[int, Counter]:
    total = 0
    counts: Counter = Counter()
    for node in graph.node:
        total += 1
        counts[node.op_type] += 1
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                sub_t, sub_c = count_onnx_nodes_recursive(attr.g)
                total += sub_t
                counts.update(sub_c)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for g in attr.graphs:
                    sub_t, sub_c = count_onnx_nodes_recursive(g)
                    total += sub_t
                    counts.update(sub_c)
    return total, counts


def compute_parity(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    diff = np.abs(ref - test)
    ref_arg = np.argmax(ref, axis=-1)
    test_arg = np.argmax(test, axis=-1)
    return {
        "max_abs_logit_diff": float(np.max(diff)),
        "mean_abs_logit_diff": float(np.mean(diff)),
        "argmax_match_pct": float(100.0 * np.mean(ref_arg == test_arg)),
    }


def run_ort_once(onnx_path: Path, feed: Dict[str, np.ndarray], threads: int = 1) -> Tuple[np.ndarray, float]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    # Warmup 1 + timed 1
    _ = sess.run(None, feed)
    t0 = time.perf_counter()
    out = sess.run(None, feed)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


class SLAMSSPrefix(nn.Module):
    """Runs CNN, Encoder, and batched Encode_micro once (6 GRU nodes total)."""

    def __init__(self, model: OfficialSLAMSSIFSWrapper):
        super().__init__()
        self.cnn = model.cnn
        self.encoder = model.s2s.encoder
        self.micro_rnn = model.s2s.rnn

    def forward(
        self,
        x_signal: torch.Tensor,
        x_meta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_signal.shape[0]
        L = x_meta.shape[1]
        cnn_feat = self.cnn(x_signal, x_meta)  # (B, L, 517)
        encoder_outputs, init_hidden = self.encoder(cnn_feat)  # (B, L, 96), (B, 96)
        micro_in = x_signal.reshape(B * L, EPOCH_SAMPLES, 2)
        _, micro_hid = self.micro_rnn(micro_in)  # (B*L, 128)
        micro_hids = micro_hid.reshape(B, L, -1)  # (B, L, 128)
        return encoder_outputs, init_hidden, cnn_feat, micro_hids


class SLAMSSDecoderStep(nn.Module):
    """Single autoregressive step of SLAMSS-IFS Decoder + Bahdanau Attention (1 GRU node)."""

    def __init__(self, model: OfficialSLAMSSIFSWrapper):
        super().__init__()
        self.decoder = model.s2s.decoder

    def forward(
        self,
        inp: torch.Tensor,
        hid: torch.Tensor,
        encoder_outputs: torch.Tensor,
        cnnf_t: torch.Tensor,
        micro_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_t, hid_out = self.decoder(inp, hid, encoder_outputs, cnnf_t, micro_t)
        return out_t.squeeze(0), hid_out


def export_module_to_onnx_proto(
    module: nn.Module,
    args: Tuple[torch.Tensor, ...],
    input_names: List[str],
    output_names: List[str],
) -> onnx.ModelProto:
    buf = io.BytesIO()
    torch.onnx.export(
        module,
        args,
        buf,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamo=False,
    )
    buf.seek(0)
    return onnx.load_model_from_string(buf.read())


def build_slamss_loop_onnx(
    model: OfficialSLAMSSIFSWrapper,
    sample: Dict[str, np.ndarray],
    out_fp32_path: Path,
) -> onnx.ModelProto:
    x_sig_t = torch.from_numpy(sample["x_signal"])
    x_meta_t = torch.from_numpy(sample["x_meta"])

    prefix_mod = SLAMSSPrefix(model).eval()
    dec_step_mod = SLAMSSDecoderStep(model).eval()

    with torch.no_grad():
        enc_out_t, init_hid_t, cnn_feat_t, micro_hids_t = prefix_mod(x_sig_t, x_meta_t)
        inp0_t = torch.zeros((1, 4), dtype=torch.float32)

    prefix_proto = export_module_to_onnx_proto(
        prefix_mod,
        (x_sig_t, x_meta_t),
        input_names=["x_signal", "x_meta"],
        output_names=["encoder_outputs", "init_hidden", "cnn_feat", "micro_hids"],
    )
    dec_proto = export_module_to_onnx_proto(
        dec_step_mod,
        (inp0_t, init_hid_t, enc_out_t, cnn_feat_t[:, 0, :], micro_hids_t[:, 0, :]),
        input_names=["inp", "hid", "encoder_outputs", "cnnf_t", "micro_t"],
        output_names=["out_t", "hid_out"],
    )

    # Remap every name in dec_proto with 'dec__' prefix except outer-scope 'encoder_outputs'
    def remap(name: str) -> str:
        if not name:
            return ""
        if name == "encoder_outputs":
            return "encoder_outputs"
        return f"dec__{name}"

    body_nodes: List[onnx.NodeProto] = []
    # Slice cnn_feat[:, loop_iter, :] -> dec__cnnf_t and micro_hids[:, loop_iter, :] -> dec__micro_t
    body_nodes.append(
        helper.make_node(
            "Gather",
            inputs=["cnn_feat", "loop_iter"],
            outputs=["dec__cnnf_t"],
            name="dec__gather_cnn_feat",
            axis=1,
        )
    )
    body_nodes.append(
        helper.make_node(
            "Gather",
            inputs=["micro_hids", "loop_iter"],
            outputs=["dec__micro_t"],
            name="dec__gather_micro_hids",
            axis=1,
        )
    )

    for node in dec_proto.graph.node:
        new_node = onnx.NodeProto()
        new_node.CopyFrom(node)
        new_node.name = f"dec__{node.name}" if node.name else ""
        new_node.ClearField("input")
        new_node.input.extend([remap(x) for x in node.input])
        new_node.ClearField("output")
        new_node.output.extend([remap(x) for x in node.output])
        body_nodes.append(new_node)

    # Loop condition passthrough and distinct scan output name
    body_nodes.append(
        helper.make_node(
            "Identity",
            inputs=["loop_cond_in"],
            outputs=["loop_cond_out"],
            name="dec__cond_identity",
        )
    )
    body_nodes.append(
        helper.make_node(
            "Identity",
            inputs=["dec__out_t"],
            outputs=["dec__scan_out"],
            name="dec__scan_identity",
        )
    )

    body_initializers: List[onnx.TensorProto] = []
    for init in dec_proto.graph.initializer:
        new_init = onnx.TensorProto()
        new_init.CopyFrom(init)
        new_init.name = remap(init.name)
        body_initializers.append(new_init)

    body_graph = helper.make_graph(
        nodes=body_nodes,
        name="slamss_decoder_loop_body",
        inputs=[
            helper.make_tensor_value_info("loop_iter", TensorProto.INT64, []),
            helper.make_tensor_value_info("loop_cond_in", TensorProto.BOOL, []),
            helper.make_tensor_value_info("dec__inp", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("dec__hid", TensorProto.FLOAT, [1, 96]),
        ],
        outputs=[
            helper.make_tensor_value_info("loop_cond_out", TensorProto.BOOL, []),
            helper.make_tensor_value_info("dec__out_t", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("dec__hid_out", TensorProto.FLOAT, [1, 96]),
            helper.make_tensor_value_info("dec__scan_out", TensorProto.FLOAT, [1, 4]),
        ],
        initializer=body_initializers,
    )

    # Assemble outer graph: prefix nodes + Loop + Transpose
    outer_nodes = list(prefix_proto.graph.node)
    outer_initializers = list(prefix_proto.graph.initializer)
    outer_initializers.extend([
        numpy_helper.from_array(np.array(SEQ_LEN, dtype=np.int64), name="loop_trip_count"),
        numpy_helper.from_array(np.array(True, dtype=np.bool_), name="loop_cond_init"),
        numpy_helper.from_array(np.zeros((1, 4), dtype=np.float32), name="loop_inp_init"),
    ])

    loop_node = helper.make_node(
        "Loop",
        inputs=["loop_trip_count", "loop_cond_init", "loop_inp_init", "init_hidden"],
        outputs=["loop_final_inp", "loop_final_hid", "loop_scan_logits"],
        name="slamss_decoder_loop",
        body=body_graph,
    )
    transpose_node = helper.make_node(
        "Transpose",
        inputs=["loop_scan_logits"],
        outputs=["logits"],
        name="logits_transpose_to_BLC",
        perm=[1, 0, 2],
    )
    outer_nodes.extend([loop_node, transpose_node])

    combined_graph = helper.make_graph(
        nodes=outer_nodes,
        name="slamss_ifs_loop_graph",
        inputs=list(prefix_proto.graph.input),
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, SEQ_LEN, 4])],
        initializer=outer_initializers,
    )

    combined_model = helper.make_model(
        combined_graph,
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        ir_version=prefix_proto.ir_version,
    )
    onnx.checker.check_model(combined_model)
    onnx.save(combined_model, str(out_fp32_path))
    return combined_model


class BiGRUExportWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x_ihr: torch.Tensor, x_accel: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        return self.model(x_ihr, x_accel, x_meta)["logits"]


def export_small_bigru(
    key: str,
    cfg: Dict[str, Any],
    sample: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    ckpt_path = REPO_ROOT / cfg["ckpt_rel"]
    m = ScaledConventionalCNNBiGRU(
        d_enc=cfg["d_enc"],
        d_temp=cfg["d_temp"],
        head_hidden=cfg["head_hidden"],
        n_classes=4,
        n_meta=5,
        dropout=0.2,
        use_rcc_loss=True,
    ).cpu().eval()
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    m.load_state_dict(st)
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == cfg["expected_params"], f"{key}: expected {cfg['expected_params']}, got {n_params}"

    x_ihr_t = torch.from_numpy(sample["x_ihr"])
    x_acc_t = torch.from_numpy(sample["x_accel"])
    x_meta_t = torch.from_numpy(sample["x_meta"])
    with torch.no_grad():
        ref_np = m(x_ihr_t, x_acc_t, x_meta_t)["logits"].numpy()

    wrapper = BiGRUExportWrapper(m).eval()
    fp32_path = BUNDLE_DIR / f"{key}_fp32.onnx"
    int8_path = BUNDLE_DIR / f"{key}_int8.onnx"

    torch.onnx.export(
        wrapper,
        (x_ihr_t, x_acc_t, x_meta_t),
        str(fp32_path),
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=["x_ihr", "x_accel", "x_meta"],
        output_names=["logits"],
        dynamo=False,
    )
    fp32_proto = onnx.load(str(fp32_path))
    onnx.checker.check_model(fp32_proto)
    n_nodes, op_counts = count_onnx_nodes_recursive(fp32_proto.graph)

    feed = {"x_ihr": sample["x_ihr"], "x_accel": sample["x_accel"], "x_meta": sample["x_meta"]}
    fp32_ort, fp32_ms = run_ort_once(fp32_path, feed, threads=1)
    fp32_par = compute_parity(ref_np, fp32_ort)
    assert fp32_par["max_abs_logit_diff"] < 1e-4 and fp32_par["argmax_match_pct"] == 100.0

    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QInt8)
    onnx.checker.check_model(onnx.load(str(int8_path)))
    int8_ort, int8_ms = run_ort_once(int8_path, feed, threads=1)
    int8_par = compute_parity(ref_np, int8_ort)

    print(
        f"  [{key:14s}] params={n_params:6,d} | nodes={n_nodes:3d} (GRU={op_counts['GRU']}) | "
        f"FP32={fp32_path.stat().st_size/1024:.1f} KiB (max|d|={fp32_par['max_abs_logit_diff']:.2e}, {fp32_par['argmax_match_pct']:.1f}%, {fp32_ms:.1f}ms 1T) | "
        f"INT8={int8_path.stat().st_size/1024:.1f} KiB (argmax={int8_par['argmax_match_pct']:.1f}%, {int8_ms:.1f}ms 1T)",
        flush=True,
    )
    return {
        "key": key,
        "n_params": n_params,
        "checkpoint": cfg["ckpt_rel"],
        "fp32": {
            "file": fp32_path.name,
            "sha256": sha256_file(fp32_path),
            "size_bytes": fp32_path.stat().st_size,
            "size_kib": round(fp32_path.stat().st_size / 1024.0, 2),
            "total_nodes": n_nodes,
            "gru_nodes": op_counts["GRU"],
            "parity_vs_pytorch": fp32_par,
            "host_1t_ms": round(fp32_ms, 2),
        },
        "int8": {
            "file": int8_path.name,
            "sha256": sha256_file(int8_path),
            "size_bytes": int8_path.stat().st_size,
            "size_kib": round(int8_path.stat().st_size / 1024.0, 2),
            "parity_vs_pytorch": int8_par,
            "host_1t_ms": round(int8_ms, 2),
        },
    }


def write_android_bench_script(out_path: Path, has_slamss_int8: bool) -> None:
    script = f'''#!/usr/bin/env python3
"""
EXP-037 Android / Termux ONNX Runtime Re-Benchmark Script (Infinix X6831)
Benchmarks fixed Loop-based SLAMSS-IFS + BiGRU-10k/25k/50k at L=1200, B=1,
isolated subprocess peak RSS, threads={{1, 4}}, precision={{fp32, int8}}.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

BUNDLE_DIR = os.path.abspath(os.path.dirname(__file__))

MODELS: List[Dict[str, Any]] = [
    {{"key": "bigru_10k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]}},
    {{"key": "bigru_25k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]}},
    {{"key": "bigru_50k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]}},
    {{"key": "slamss_ifs_loop", "input_kind": "slamss", "runs": 50, "precisions": {json.dumps(["fp32", "int8"] if has_slamss_int8 else ["fp32"])}}},
]
THREAD_COUNTS = [1, 4]
WARMUP = 30


def _build_feed(sample: np.lib.npyio.NpzFile, input_kind: str) -> Dict[str, np.ndarray]:
    if input_kind == "slamss":
        return {{
            "x_signal": np.ascontiguousarray(sample["x_signal"], dtype=np.float32),
            "x_meta": np.ascontiguousarray(sample["x_meta"], dtype=np.float32),
        }}
    return {{
        "x_ihr": np.ascontiguousarray(sample["x_ihr"], dtype=np.float32),
        "x_accel": np.ascontiguousarray(sample["x_accel"], dtype=np.float32),
        "x_meta": np.ascontiguousarray(sample["x_meta"], dtype=np.float32),
    }}


def run_worker(model_key: str, precision: str, threads: int, warmup: int, runs: int, input_kind: str, sample_path: str) -> Dict[str, Any]:
    import onnxruntime as ort
    onnx_path = os.path.join(BUNDLE_DIR, f"{{model_key}}_{{precision}}.onnx")
    sample = np.load(sample_path)
    feed = _build_feed(sample, input_kind)

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    out = None
    for _ in range(warmup):
        out = sess.run(None, feed)[0]

    lat_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter_ns()
        out = sess.run(None, feed)[0]
        t1 = time.perf_counter_ns()
        lat_ms[i] = (t1 - t0) / 1e6

    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kb_div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    mean_ms = float(np.mean(lat_ms))
    sd_ms = float(np.std(lat_ms, ddof=1)) if runs > 1 else 0.0
    return {{
        "model": model_key, "precision": precision, "threads": int(threads),
        "warmup": int(warmup), "runs": int(runs), "onnx_file": os.path.basename(onnx_path),
        "onnx_size_kib": round(os.path.getsize(onnx_path) / 1024.0, 2),
        "output_shape": list(out.shape) if out is not None else [],
        "mean_ms": round(mean_ms, 3), "sd_ms": round(sd_ms, 3),
        "cv_pct": round(100.0 * sd_ms / mean_ms, 2) if mean_ms > 0 else 0.0,
        "median_ms": round(float(np.median(lat_ms)), 3),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "peak_rss_mib": round(rss_peak / kb_div, 2),
        "rss_delta_mib": round((rss_peak - rss_before) / kb_div, 2),
    }}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--runs", type=int, default=150)
    p.add_argument("--input-kind", type=str, default="split")
    p.add_argument("--sample", type=str, default=os.path.join(BUNDLE_DIR, "sample_input_L1200.npz"))
    p.add_argument("--out", type=str, default=os.path.join(BUNDLE_DIR, "android_rebench_results.json"))
    args = p.parse_args()

    if args.worker:
        rec = run_worker(args.model, args.precision, args.threads, args.warmup, args.runs, args.input_kind, args.sample)
        print("__BENCH_JSON__" + json.dumps(rec))
        return

    import onnxruntime as ort
    info = {{"python": platform.python_version(), "machine": platform.machine(), "onnxruntime": ort.__version__}}
    for prop in ("ro.product.manufacturer", "ro.product.model", "ro.soc.model", "ro.build.version.release"):
        try:
            r = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=2)
            if r.returncode == 0 and r.stdout.strip():
                info[prop] = r.stdout.strip()
        except Exception:
            pass
    print("Device info:", json.dumps(info, indent=2), flush=True)

    records = []
    for m in MODELS:
        if args.model and m["key"] != args.model:
            continue
        for prec in m["precisions"]:
            if args.precision and prec != args.precision:
                continue
            for th in THREAD_COUNTS:
                cmd = [
                    sys.executable, os.path.abspath(__file__), "--worker",
                    "--model", m["key"], "--precision", prec, "--threads", str(th),
                    "--warmup", str(args.warmup), "--runs", str(m["runs"]),
                    "--input-kind", m["input_kind"], "--sample", args.sample,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(f"ERROR {{m['key']}} {{prec}} T={{th}}: {{proc.stderr.strip()[-500:]}}", flush=True)
                    records.append({{"model": m["key"], "precision": prec, "threads": th, "error": proc.stderr.strip()[-1000:]}})
                    continue
                line = [l for l in proc.stdout.splitlines() if l.startswith("__BENCH_JSON__")][-1]
                rec = json.loads(line[len("__BENCH_JSON__"):])
                records.append(rec)
                print(
                    f"{{rec['model']:<18}} {{rec['precision']:<5}} T={{rec['threads']}} | "
                    f"{{rec['mean_ms']:>8.2f}} ± {{rec['sd_ms']:<6.2f}} ms (P95={{rec['p95_ms']:.2f}}, PeakRSS={{rec['peak_rss_mib']:.1f}} MiB)",
                    flush=True,
                )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({{"device_info": info, "results": records}}, f, indent=2)
    print(f"Saved: {{args.out}}", flush=True)


if __name__ == "__main__":
    main()
'''
    out_path.write_text(script, encoding="utf-8")
    os.chmod(out_path, 0o755)


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.time()

    # 1. Inspect EXP-035 unrolled SLAMSS-IFS ONNX
    exp035_slamss_fp32 = REPO_ROOT / "experiments" / "EXP-035_edge_onnx" / "bundle" / "slamss_ifs_fp32.onnx"
    exp035_sample = REPO_ROOT / "experiments" / "EXP-035_edge_onnx" / "bundle" / "sample_input_L1200.npz"
    shutil.copy2(exp035_sample, BUNDLE_DIR / "sample_input_L1200.npz")
    sample = dict(np.load(BUNDLE_DIR / "sample_input_L1200.npz"))

    old_proto = onnx.load(str(exp035_slamss_fp32))
    old_total, old_counts = count_onnx_nodes_recursive(old_proto.graph)
    old_size_bytes = exp035_slamss_fp32.stat().st_size
    print(
        f"[EXP-035 UNROLLED SLAMSS-IFS] size={old_size_bytes/1024/1024:.2f} MiB | "
        f"total_nodes={old_total:,d} | GRU_nodes={old_counts['GRU']:,d} | Loop_nodes={old_counts['Loop']}",
        flush=True,
    )

    # 2. Load Official SLAMSS-IFS (fold1_seed42) and compute reference PyTorch logits
    ckpt_slamss = REPO_ROOT / "experiments" / "EXP-021" / "checkpoints" / "slamss_ifs_official_L1200_fold1_seed42.pt"
    slamss_model = OfficialSLAMSSIFSWrapper(device=torch.device("cpu")).eval()
    st = torch.load(ckpt_slamss, map_location="cpu", weights_only=True)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    slamss_model.load_state_dict(st)
    slamss_model.eval()

    with torch.no_grad():
        ref_slamss = slamss_model(
            torch.from_numpy(sample["x_signal"]),
            torch.from_numpy(sample["x_meta"]),
        ).numpy()

    # 3. Build compact Loop-based FP32 ONNX
    new_fp32_path = BUNDLE_DIR / "slamss_ifs_loop_fp32.onnx"
    new_proto = build_slamss_loop_onnx(slamss_model, sample, new_fp32_path)
    new_total, new_counts = count_onnx_nodes_recursive(new_proto.graph)
    new_size_bytes = new_fp32_path.stat().st_size

    feed_slamss = {"x_signal": sample["x_signal"], "x_meta": sample["x_meta"]}
    ort_fp32, fp32_ms = run_ort_once(new_fp32_path, feed_slamss, threads=1)
    fp32_par = compute_parity(ref_slamss, ort_fp32)
    print(
        f"[EXP-037 LOOP SLAMSS-IFS FP32] size={new_size_bytes/1024/1024:.2f} MiB ({old_size_bytes/new_size_bytes:.2f}x smaller) | "
        f"total_nodes={new_total:,d} ({old_total/new_total:.1f}x fewer) | GRU_nodes={new_counts['GRU']} | Loop_nodes={new_counts['Loop']} | "
        f"max|d|={fp32_par['max_abs_logit_diff']:.3e} | argmax={fp32_par['argmax_match_pct']:.2f}% | host_1T={fp32_ms:.1f}ms",
        flush=True,
    )
    assert fp32_par["max_abs_logit_diff"] < 1e-4, f"Parity failed: {fp32_par}"
    assert fp32_par["argmax_match_pct"] == 100.0, f"Argmax mismatch: {fp32_par}"

    # Also time old unrolled FP32 on host 1T for direct comparison
    _, old_fp32_ms = run_ort_once(exp035_slamss_fp32, feed_slamss, threads=1)
    print(f"  [HOST 1T SPEEDUP] Unrolled={old_fp32_ms:.1f}ms -> Loop={fp32_ms:.1f}ms ({old_fp32_ms/fp32_ms:.2f}x)", flush=True)

    # 4. Attempt Dynamic INT8 quantization of Loop SLAMSS-IFS
    new_int8_path = BUNDLE_DIR / "slamss_ifs_loop_int8.onnx"
    slamss_int8_info: Dict[str, Any] = {"exported": False}
    try:
        quantize_dynamic(
            model_input=str(new_fp32_path),
            model_output=str(new_int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        onnx.checker.check_model(onnx.load(str(new_int8_path)))
        ort_int8, int8_ms = run_ort_once(new_int8_path, feed_slamss, threads=1)
        int8_par = compute_parity(ref_slamss, ort_int8)
        slamss_int8_info = {
            "exported": True,
            "file": new_int8_path.name,
            "sha256": sha256_file(new_int8_path),
            "size_bytes": new_int8_path.stat().st_size,
            "size_mib": round(new_int8_path.stat().st_size / (1024.0 * 1024.0), 2),
            "quant_mode": "op_types=MatMul,Gemm;weight_type=QInt8",
            "parity_vs_pytorch": int8_par,
            "host_1t_ms": round(int8_ms, 2),
        }
        print(
            f"[EXP-037 LOOP SLAMSS-IFS INT8] size={slamss_int8_info['size_mib']:.2f} MiB | "
            f"max|d|={int8_par['max_abs_logit_diff']:.3e} | argmax={int8_par['argmax_match_pct']:.2f}% | host_1T={int8_ms:.1f}ms",
            flush=True,
        )
    except Exception as exc:
        slamss_int8_info = {"exported": False, "error": str(exc)}
        if new_int8_path.exists():
            new_int8_path.unlink()
        print(f"[EXP-037 LOOP SLAMSS-IFS INT8] Skipped/failed: {exc}", flush=True)

    # 5. Export BiGRU-10k, BiGRU-25k, BiGRU-50k (fold1_seed42)
    print("\n[Exporting BiGRU-10k, BiGRU-25k, BiGRU-50k for Android Re-Benchmark]", flush=True)
    small_specs = [
        (
            "bigru_10k",
            {
                "d_enc": 16, "d_temp": 20, "head_hidden": 16, "expected_params": 10124,
                "ckpt_rel": "experiments/EXP-034_professor_audit/part2_runs/W_10k/checkpoints/W_10k_fold1_seed42.pt",
            },
        ),
        (
            "bigru_25k",
            {
                "d_enc": 24, "d_temp": 36, "head_hidden": 24, "expected_params": 25060,
                "ckpt_rel": "experiments/EXP-034_professor_audit/part2_runs/W_25k/checkpoints/W_25k_fold1_seed42.pt",
            },
        ),
        (
            "bigru_50k",
            {
                "d_enc": 32, "d_temp": 56, "head_hidden": 32, "expected_params": 50388,
                "ckpt_rel": "experiments/EXP-034_professor_audit/part2_runs/W_50k/checkpoints/W_50k_fold1_seed42.pt",
            },
        ),
    ]
    small_results = [export_small_bigru(k, cfg, sample) for k, cfg in small_specs]

    # 6. Write Android benchmark script
    bench_script = BUNDLE_DIR / "bench_android_rebench.py"
    write_android_bench_script(bench_script, has_slamss_int8=bool(slamss_int8_info.get("exported")))

    termux_cmd = (
        "cd ~/sleep_rebench && python bench_android_rebench.py "
        "--out ~/sleep_rebench/android_rebench_results.json 2>&1 | tee ~/sleep_rebench/rebench_live.log"
    )
    adb_push_cmd = (
        "adb push experiments/EXP-037_engineering_fixes/android_rebench_bundle /sdcard/sleep_rebench && "
        "adb shell 'cp -r /sdcard/sleep_rebench ~/sleep_rebench'  # or in Termux: cp -r /sdcard/sleep_rebench ~/sleep_rebench"
    )

    summary = {
        "experiment": "EXP-037 Part 2 — Compact ONNX Loop Export for SLAMSS-IFS & BiGRU-10k..50k",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "exp035_unrolled_slamss_ifs": {
            "file": str(exp035_slamss_fp32.relative_to(REPO_ROOT)),
            "size_bytes": old_size_bytes,
            "size_mib": round(old_size_bytes / (1024.0 * 1024.0), 2),
            "total_nodes": old_total,
            "gru_nodes": old_counts["GRU"],
            "loop_nodes": old_counts["Loop"],
            "host_1t_ms": round(old_fp32_ms, 2),
            "unrolling_cause": (
                "export_and_verify_onnx.py::SLAMSSExportWrapper used a Python `for t in range(L):` loop "
                "traced with torch.onnx.export(..., dynamo=False), which statically unrolled all 1,200 "
                "autoregressive decoder steps into 1,200 static GRU + 1,200 Bahdanau Attention blocks "
                "(62,530 total nodes; 1,206 GRU nodes = 3 CNN BiGRU + 2 micro-GRU + 1 Encoder GRU + 1,200 Decoder GRU)."
            ),
        },
        "exp037_loop_slamss_ifs": {
            "fp32": {
                "file": new_fp32_path.name,
                "sha256": sha256_file(new_fp32_path),
                "size_bytes": new_size_bytes,
                "size_mib": round(new_size_bytes / (1024.0 * 1024.0), 2),
                "total_nodes": new_total,
                "gru_nodes": new_counts["GRU"],
                "loop_nodes": new_counts["Loop"],
                "node_reduction_factor": round(old_total / new_total, 2),
                "parity_vs_pytorch": fp32_par,
                "host_1t_ms": round(fp32_ms, 2),
                "host_1t_speedup_vs_unrolled": round(old_fp32_ms / fp32_ms, 2),
            },
            "int8": slamss_int8_info,
        },
        "small_bigru_models": small_results,
        "android_rebenchmark": {
            "bundle_dir": str(BUNDLE_DIR.relative_to(REPO_ROOT)),
            "device_target": "Infinix X6831 (MediaTek MT6769H aarch64, Termux + onnxruntime)",
            "adb_transfer_cmd": adb_push_cmd,
            "termux_benchmark_cmd": termux_cmd,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    summary_path = EXP_DIR / "onnx_loop_export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[EXP-037 PART 2 COMPLETE in {time.time()-t0:.1f}s]")
    print(f"Saved: {summary_path}")
    print(f"Termux command:\n  {termux_cmd}")


if __name__ == "__main__":
    main()
