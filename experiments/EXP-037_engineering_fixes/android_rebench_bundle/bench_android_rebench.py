#!/usr/bin/env python3
"""
EXP-037 Android / Termux ONNX Runtime Re-Benchmark Script (Infinix X6831)
Benchmarks fixed Loop-based SLAMSS-IFS + BiGRU-10k/25k/50k at L=1200, B=1,
isolated subprocess peak RSS, threads={1, 4}, precision={fp32, int8}.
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
    {"key": "bigru_10k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]},
    {"key": "bigru_25k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]},
    {"key": "bigru_50k", "input_kind": "split", "runs": 150, "precisions": ["fp32", "int8"]},
    {"key": "slamss_ifs_loop", "input_kind": "slamss", "runs": 50, "precisions": ["fp32", "int8"]},
]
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


def run_worker(model_key: str, precision: str, threads: int, warmup: int, runs: int, input_kind: str, sample_path: str) -> Dict[str, Any]:
    import onnxruntime as ort
    onnx_path = os.path.join(BUNDLE_DIR, f"{model_key}_{precision}.onnx")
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
    return {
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
    }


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
    info = {"python": platform.python_version(), "machine": platform.machine(), "onnxruntime": ort.__version__}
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
                    print(f"ERROR {m['key']} {prec} T={th}: {proc.stderr.strip()[-500:]}", flush=True)
                    records.append({"model": m["key"], "precision": prec, "threads": th, "error": proc.stderr.strip()[-1000:]})
                    continue
                line = [l for l in proc.stdout.splitlines() if l.startswith("__BENCH_JSON__")][-1]
                rec = json.loads(line[len("__BENCH_JSON__"):])
                records.append(rec)
                print(
                    f"{rec['model']:<18} {rec['precision']:<5} T={rec['threads']} | "
                    f"{rec['mean_ms']:>8.2f} ± {rec['sd_ms']:<6.2f} ms (P95={rec['p95_ms']:.2f}, PeakRSS={rec['peak_rss_mib']:.1f} MiB)",
                    flush=True,
                )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"device_info": info, "results": records}, f, indent=2)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
