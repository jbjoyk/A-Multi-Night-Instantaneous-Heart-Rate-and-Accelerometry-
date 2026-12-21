#!/usr/bin/env python3
"""
Android / Termux ONNX Runtime CPU Latency & Peak-RSS Benchmark
File: experiments/EXP-035_edge_onnx/bundle/bench_android_onnx.py

Requires ONLY numpy and onnxruntime (no PyTorch needed on Android/Termux).

Protocol:
  - Fixed full-night sequence length L=1200, batch=1 (from sample_input_L1200.npz)
  - warmup=30, runs=150 (runs=50 for slamss_ifs to avoid thermal throttling)
  - Tests threads=1 and threads=4 for all 6 models x {fp32, int8} = 24 configs
  - Runs each (model, precision, threads) config in an isolated subprocess to
    measure true unpolluted OS peak RSS via resource.getrusage(RUSAGE_SELF).ru_maxrss
  - Reports Mean ± SD (ms), Median (ms), P95 (ms), CV%, and Peak RSS (MiB)
  - Writes android_onnx_benchmark_results.json in the bundle directory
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
    {"key": "compact_p1_100k", "input_kind": "split", "runs": 150},
    {"key": "baseline_w100", "input_kind": "split", "runs": 150},
    {"key": "pyramid_only", "input_kind": "split", "runs": 150},
    {"key": "pyramid_full_v5", "input_kind": "split", "runs": 150},
    {"key": "param_matched_p190", "input_kind": "split", "runs": 150},
    {"key": "slamss_ifs", "input_kind": "slamss", "runs": 50},
]

PRECISIONS = ["fp32", "int8"]
THREAD_COUNTS = [1, 4]
WARMUP = 30


def _build_feed(sample: np.lib.npyio.NpzFile, input_kind: str) -> Dict[str, np.ndarray]:
    if input_kind == "slamss":
        return {
            "x_signal": np.ascontiguousarray(sample["x_signal"], dtype=np.float32),
            "x_meta": np.ascontiguousarray(sample["x_meta"], dtype=np.float32),
        }
    return {
        "x_ihr": np.ascontiguousarray(sample["x_ihr"], dtype=np.float32),
        "x_accel": np.ascontiguousarray(sample["x_accel"], dtype=np.float32),
        "x_meta": np.ascontiguousarray(sample["x_meta"], dtype=np.float32),
    }


def run_worker(
    model_key: str,
    precision: str,
    threads: int,
    warmup: int,
    runs: int,
    input_kind: str,
    sample_path: str,
) -> Dict[str, Any]:
    import onnxruntime as ort

    onnx_path = os.path.join(BUNDLE_DIR, f"{model_key}_{precision}.onnx")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Missing ONNX file: {onnx_path}")

    sample = np.load(sample_path)
    feed = _build_feed(sample, input_kind)

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    rss_before_load_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    rss_after_load_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Warmup
    out = None
    for _ in range(warmup):
        out = sess.run(None, feed)[0]

    # Timed runs
    lat_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter_ns()
        out = sess.run(None, feed)[0]
        t1 = time.perf_counter_ns()
        lat_ms[i] = (t1 - t0) / 1e6

    rss_peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux/Android Termux reports KiB
    kb_div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0

    mean_ms = float(np.mean(lat_ms))
    sd_ms = float(np.std(lat_ms, ddof=1)) if runs > 1 else 0.0
    cv_pct = float(100.0 * sd_ms / mean_ms) if mean_ms > 0 else 0.0

    return {
        "model": model_key,
        "precision": precision,
        "threads": int(threads),
        "warmup": int(warmup),
        "runs": int(runs),
        "onnx_file": os.path.basename(onnx_path),
        "onnx_size_kib": round(os.path.getsize(onnx_path) / 1024.0, 2),
        "output_shape": list(out.shape) if out is not None else [],
        "mean_ms": round(mean_ms, 3),
        "sd_ms": round(sd_ms, 3),
        "cv_pct": round(cv_pct, 2),
        "median_ms": round(float(np.median(lat_ms)), 3),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "min_ms": round(float(np.min(lat_ms)), 3),
        "max_ms": round(float(np.max(lat_ms)), 3),
        "rss_before_load_mib": round(rss_before_load_kb / kb_div, 2),
        "rss_after_load_mib": round(rss_after_load_kb / kb_div, 2),
        "peak_rss_mib": round(rss_peak_kb / kb_div, 2),
        "rss_delta_mib": round((rss_peak_kb - rss_before_load_kb) / kb_div, 2),
    }


def _collect_device_info() -> Dict[str, Any]:
    import onnxruntime as ort

    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "onnxruntime": ort.__version__,
        "ort_providers": ort.get_available_providers(),
        "numpy": np.__version__,
    }
    # Optional Android getprop metadata
    for prop in ("ro.product.manufacturer", "ro.product.model", "ro.soc.model", "ro.build.version.release"):
        try:
            res = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=2)
            val = res.stdout.strip()
            if res.returncode == 0 and val:
                info[prop] = val
        except Exception:
            pass
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX Runtime CPU benchmark (isolated peak RSS)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--runs", type=int, default=150)
    parser.add_argument("--input-kind", type=str, default="split")
    parser.add_argument("--sample", type=str, default=os.path.join(BUNDLE_DIR, "sample_input_L1200.npz"))
    parser.add_argument("--out", type=str, default=os.path.join(BUNDLE_DIR, "android_onnx_benchmark_results.json"))
    args = parser.parse_args()

    if args.worker:
        rec = run_worker(
            model_key=args.model,
            precision=args.precision,
            threads=args.threads,
            warmup=args.warmup,
            runs=args.runs,
            input_kind=args.input_kind,
            sample_path=args.sample,
        )
        print("__BENCH_JSON__" + json.dumps(rec))
        return

    if not os.path.exists(args.sample):
        raise FileNotFoundError(f"Sample input not found: {args.sample}")

    device_info = _collect_device_info()
    print("Device info:", json.dumps(device_info, indent=2))
    print(
        f"\nRunning isolated subprocess benchmarks (warmup={args.warmup}, "
        f"runs=150 [50 for slamss_ifs], threads={THREAD_COUNTS})..."
    )
    print(
        f"{'Model':<20} {'Prec':<5} {'T':>2} {'Runs':>4} {'Mean±SD (ms)':>18} "
        f"{'CV%':>7} {'P95 (ms)':>10} {'PeakRSS MiB':>12}"
    )
    print("-" * 86)

    records: List[Dict[str, Any]] = []
    selected_models = [m for m in MODELS if args.model is None or m["key"] == args.model]
    selected_precs = [p for p in PRECISIONS if args.precision is None or p == args.precision]

    for m in selected_models:
        for prec in selected_precs:
            for th in THREAD_COUNTS:
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--worker",
                    "--model",
                    m["key"],
                    "--precision",
                    prec,
                    "--threads",
                    str(th),
                    "--warmup",
                    str(args.warmup),
                    "--runs",
                    str(m["runs"]),
                    "--input-kind",
                    m["input_kind"],
                    "--sample",
                    args.sample,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(f"ERROR on {m['key']} {prec} T={th}: {proc.stderr.strip()}")
                    records.append(
                        {
                            "model": m["key"],
                            "precision": prec,
                            "threads": th,
                            "error": proc.stderr.strip()[-1000:],
                        }
                    )
                    continue

                payload_line = None
                for line in proc.stdout.splitlines():
                    if line.startswith("__BENCH_JSON__"):
                        payload_line = line[len("__BENCH_JSON__") :]
                if payload_line is None:
                    raise RuntimeError(f"Missing JSON payload from worker for {m['key']} {prec} T={th}")
                rec = json.loads(payload_line)
                records.append(rec)
                print(
                    f"{rec['model']:<20} {rec['precision']:<5} {rec['threads']:>2} {rec['runs']:>4} "
                    f"{rec['mean_ms']:>8.2f} ± {rec['sd_ms']:<6.2f} "
                    f"{rec['cv_pct']:>6.2f}% {rec['p95_ms']:>10.2f} {rec['peak_rss_mib']:>12.2f}"
                )

    out_obj = {
        "device_info": device_info,
        "protocol": {
            "seq_len": 1200,
            "batch_size": 1,
            "warmup": args.warmup,
            "runs_default": 150,
            "runs_slamss_ifs": 50,
            "threads": THREAD_COUNTS,
            "isolated_subprocess_rss": True,
        },
        "results": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved benchmark results to: {args.out}")


if __name__ == "__main__":
    main()
