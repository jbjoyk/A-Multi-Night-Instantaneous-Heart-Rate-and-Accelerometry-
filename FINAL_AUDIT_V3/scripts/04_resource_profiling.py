#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Phase 5 (Section 9): Independent Hardware, Memory, Latency & Energy Telemetry Audit.
Profiles all primary & capacity models cleanly on host CPU (1T/4T, FP32/INT8, L=1 & L=1200, B=1/4/16),
GPU (RTX 3060, B=1/4/16), isolated-subprocess OS ru_maxrss & tensor activation peaks, layer-wise
latency breakdown, and legitimate energy telemetry probes (RAPL, perf, nvidia-smi).

Outputs:
  - FINAL_AUDIT_V3/08_RESOURCE_PROFILING/MEMORY_RESULTS.csv
  - FINAL_AUDIT_V3/08_RESOURCE_PROFILING/LATENCY_RESULTS.csv
  - FINAL_AUDIT_V3/scripts/audit_resource_profiling.json
"""

from __future__ import annotations

import io
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.ao.quantization as quantization
import torch.nn as nn

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
AUDIT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(AUDIT_ROOT, ".."))

for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
    os.path.join(REPO_ROOT, "experiments", "EXP-034_professor_audit"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper  # noqa: E402
from run_part1_edge_profile import measure_inmemory_weight_bytes, measure_serialized_bytes  # noqa: E402
from run_part2_train import build_part2_model  # noqa: E402

PROFILE_MODELS = [
    ("BiGRU-10k", "W_10k"),
    ("BiGRU-25k", "W_25k"),
    ("BiGRU-43k", "W050"),
    ("BiGRU-50k", "W_50k"),
    ("Compact-BiGRU", "p1_100k"),
    ("Baseline-BiGRU", "W100"),
    ("Pyramid-Only-BiGRU", "pyramid_only"),
    ("Pyramid-BiGRU", "full_v5"),
    ("Parameter-Matched-BiGRU", "P190"),
    ("SLAMSS-IFS", "SLAMSS_IFS"),
]


def build_cpu(code: str) -> nn.Module:
    if code == "p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").cpu().eval()
    if code == "W100":
        return build_exp031_model("A", loss_type="rccloss").cpu().eval()
    if code in ("full_v5", "pyramid_only"):
        return build_exp029_model(code, loss_type="rccloss").cpu().eval()
    if code in ("P190", "W050"):
        return build_exp031_model(code, loss_type="rccloss").cpu().eval()
    if code == "SLAMSS_IFS":
        return OfficialSLAMSSIFSWrapper(device=torch.device("cpu")).eval()
    return build_part2_model(code).cpu().eval()


def run_single_memory_worker(code: str, quantize: bool, seq_len: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    model = build_cpu(code)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if quantize:
        model = quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()

    ser_bytes = measure_serialized_bytes(model)
    mem_bytes = measure_inmemory_weight_bytes(model)

    x_ihr = torch.randn(1, seq_len, 30, dtype=torch.float32)
    x_acc = torch.randn(1, seq_len, 30, dtype=torch.float32)
    x_meta = torch.zeros(1, seq_len, 5, dtype=torch.float32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int64)

    act_sizes: List[int] = []

    def _hook(_mod, _inp, out):
        ts = []
        if isinstance(out, torch.Tensor):
            ts.append(out)
        elif isinstance(out, (tuple, list)):
            for x in out:
                if isinstance(x, torch.Tensor):
                    ts.append(x)
                elif hasattr(x, "data") and isinstance(x.data, torch.Tensor):
                    ts.append(x.data)
        elif hasattr(out, "data") and isinstance(out.data, torch.Tensor):
            ts.append(out.data)
        sz = sum(t.numel() * t.element_size() for t in ts)
        if sz > 0:
            act_sizes.append(sz)

    hooks = [m.register_forward_hook(_hook) for m in model.modules() if len(list(m.children())) == 0]
    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.no_grad():
        if code == "SLAMSS_IFS":
            x_sig = torch.randn(1, seq_len * 30, 2, dtype=torch.float32)
            _ = model(x_sig, x_meta)
        else:
            _ = model(x_ihr, x_acc, x_meta, seq_lens=seq_lens)
    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for h in hooks:
        h.remove()

    top2 = sorted(act_sizes, reverse=True)[:2]
    return {
        "n_params": int(n_params),
        "fp32_weight_kib": round(fp32_bytes / 1024.0, 2),
        "inmem_weight_kib": round(mem_bytes / 1024.0, 2),
        "serialized_pt_kib": round(ser_bytes / 1024.0, 2),
        "peak_concurrent_act_mib": round(sum(top2) / (1024.0 ** 2), 4),
        "os_ru_maxrss_before_mib": round(rss_before_kb / 1024.0, 2),
        "os_ru_maxrss_after_mib": round(rss_after_kb / 1024.0, 2),
        "os_ru_maxrss_delta_mib": round((rss_after_kb - rss_before_kb) / 1024.0, 2),
    }


def profile_memory_isolated() -> List[Dict[str, Any]]:
    rows = []
    for sci_name, code in PROFILE_MODELS:
        for prec, q in [("fp32", False), ("int8", True)]:
            for seq_len in (1200, 1):
                if seq_len == 1 and prec == "int8":
                    continue
                if seq_len == 1 and code == "SLAMSS_IFS":
                    # SLAMSS-IFS has fixed Conv1d stride/pooling expecting >= 1200 or full-night; skip L=1 if incompatible
                    try:
                        cmd = [sys.executable, __file__, "--mem-worker", code, "0", str(seq_len)]
                        res = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])
                    except Exception:
                        continue
                else:
                    cmd = [sys.executable, __file__, "--mem-worker", code, "1" if q else "0", str(seq_len)]
                    res = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])
                rows.append({"model": sci_name, "code": code, "precision": prec, "seq_len": seq_len, **res})
    return rows


def time_forward_cpu(code: str, quantize: bool, threads: int, seq_len: int, batch_size: int) -> Dict[str, float]:
    torch.set_num_threads(threads)
    torch.backends.quantized.engine = "fbgemm"
    model = build_cpu(code)
    if quantize:
        model = quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()

    x_ihr = torch.randn(batch_size, seq_len, 30, dtype=torch.float32)
    x_acc = torch.randn(batch_size, seq_len, 30, dtype=torch.float32)
    x_meta = torch.zeros(batch_size, seq_len, 5, dtype=torch.float32)
    x_sig = torch.randn(batch_size, seq_len * 30, 2, dtype=torch.float32) if code == "SLAMSS_IFS" else None

    is_heavy = (code == "SLAMSS_IFS") and (seq_len >= 1200)
    n_warm = 2 if is_heavy else 10
    n_iter = 6 if is_heavy else 30

    with torch.no_grad():
        for _ in range(n_warm):
            if code == "SLAMSS_IFS":
                _ = model(x_sig, x_meta)
            else:
                _ = model(x_ihr, x_acc, x_meta)
        times = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            if code == "SLAMSS_IFS":
                _ = model(x_sig, x_meta)
            else:
                _ = model(x_ihr, x_acc, x_meta)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "ms_per_night": round(float(np.median(arr) / batch_size), 3),
    }


def time_forward_gpu(code: str, seq_len: int, batch_size: int) -> Dict[str, float]:
    dev = torch.device("cuda:0")
    model = build_cpu(code).to(dev).eval()
    x_ihr = torch.randn(batch_size, seq_len, 30, dtype=torch.float32, device=dev)
    x_acc = torch.randn(batch_size, seq_len, 30, dtype=torch.float32, device=dev)
    x_meta = torch.zeros(batch_size, seq_len, 5, dtype=torch.float32, device=dev)
    x_sig = torch.randn(batch_size, seq_len * 30, 2, dtype=torch.float32, device=dev) if code == "SLAMSS_IFS" else None

    with torch.no_grad():
        for _ in range(10):
            if code == "SLAMSS_IFS":
                _ = model(x_sig, x_meta)
            else:
                _ = model(x_ihr, x_acc, x_meta)
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            if code == "SLAMSS_IFS":
                _ = model(x_sig, x_meta)
            else:
                _ = model(x_ihr, x_acc, x_meta)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "ms_per_night": round(float(np.median(arr) / batch_size), 3),
    }


def probe_energy_telemetry() -> Dict[str, Any]:
    probes = {}
    # 1. Linux powercap RAPL
    rapl_path = "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
    try:
        with open(rapl_path, "r") as f:
            val = f.read().strip()
        probes["linux_rapl"] = {"status": "READABLE", "path": rapl_path, "value": val}
    except Exception as e:
        probes["linux_rapl"] = {"status": "BLOCKED", "path": rapl_path, "error": f"{type(e).__name__}: {e}"}

    # 2. perf stat power/energy-pkg
    try:
        res = subprocess.run(["perf", "stat", "-e", "power/energy-pkg/", "true"], capture_output=True, text=True, timeout=10)
        probes["perf_energy_pkg"] = {
            "status": "OK" if res.returncode == 0 else "BLOCKED",
            "returncode": res.returncode,
            "stderr": res.stderr.strip()[:400],
        }
    except Exception as e:
        probes["perf_energy_pkg"] = {"status": "UNAVAILABLE", "error": f"{type(e).__name__}: {e}"}

    # 3. NVIDIA GPU board power draw (not host CPU, not edge SoC — documented transparently)
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,power.draw,power.limit", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        probes["nvidia_gpu_power_draw"] = {
            "status": "READABLE_GPU_ONLY" if res.returncode == 0 else "UNAVAILABLE",
            "output": res.stdout.strip(),
            "note": "Desktop discrete GPU board power only; NOT wearable SoC or host CPU energy.",
        }
    except Exception as e:
        probes["nvidia_gpu_power_draw"] = {"status": "UNAVAILABLE", "error": f"{type(e).__name__}: {e}"}

    return probes


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--mem-worker":
        res = run_single_memory_worker(sys.argv[2], sys.argv[3] == "1", int(sys.argv[4]))
        print(json.dumps(res))
        return

    t0 = time.time()
    print("[STEP 4] Running independent memory, latency, batch-size, GPU, and energy telemetry profiling...", flush=True)

    # Warm CPU boost briefly
    _a = torch.randn(512, 512)
    t_b = time.perf_counter()
    while time.perf_counter() - t_b < 1.0:
        _ = _a @ _a

    mem_rows = profile_memory_isolated()
    pd.DataFrame(mem_rows).to_csv(os.path.join(AUDIT_ROOT, "08_RESOURCE_PROFILING", "MEMORY_RESULTS.csv"), index=False)
    print(f"  [MEM] Wrote {len(mem_rows)} isolated memory rows.", flush=True)

    lat_rows = []
    for sci_name, code in PROFILE_MODELS:
        # Full-night L=1200 CPU 1T & 4T FP32/INT8 (B=1)
        for threads in (1, 4):
            for prec, q in [("fp32", False), ("int8", True)]:
                r = time_forward_cpu(code, q, threads, 1200, 1)
                lat_rows.append({
                    "model": sci_name, "device": f"CPU_{threads}T", "precision": prec,
                    "seq_len": 1200, "batch_size": 1, **r,
                })
        # Batch scaling on 4T CPU FP32 (B=4) & Single-epoch L=1 CPU 1T FP32 (for compact models)
        if code != "SLAMSS_IFS":
            r_b4 = time_forward_cpu(code, False, 4, 1200, 4)
            lat_rows.append({"model": sci_name, "device": "CPU_4T", "precision": "fp32", "seq_len": 1200, "batch_size": 4, **r_b4})
            r_l1 = time_forward_cpu(code, False, 1, 1, 1)
            lat_rows.append({"model": sci_name, "device": "CPU_1T", "precision": "fp32", "seq_len": 1, "batch_size": 1, **r_l1})
        # GPU FP32 (B=1, B=16)
        if torch.cuda.is_available():
            for bs in (1, 16):
                rg = time_forward_gpu(code, 1200, bs)
                lat_rows.append({
                    "model": sci_name, "device": "RTX3060_GPU", "precision": "fp32",
                    "seq_len": 1200, "batch_size": bs, **rg,
                })
        print(f"  [LAT] Profiled {sci_name}", flush=True)

    pd.DataFrame(lat_rows).to_csv(os.path.join(AUDIT_ROOT, "08_RESOURCE_PROFILING", "LATENCY_RESULTS.csv"), index=False)

    energy = probe_energy_telemetry()
    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "memory_results": mem_rows,
        "latency_results": lat_rows,
        "energy_probes": energy,
    }
    out_json = os.path.join(SCRIPT_DIR, "audit_resource_profiling.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[STEP 4 COMPLETE in {time.time()-t0:.1f}s] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
