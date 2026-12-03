#!/usr/bin/env python3
"""
EXP-034 Professor Audit — PART 1 (Task 4b): True Edge Profiling, Layer-Wise Latency Breakdown,
Software/Hardware Verification & BIDSleep Raw vs. Sensor-Valid Stage Distributions.
File: experiments/EXP-034_professor_audit/run_part1_edge_profile.py
"""

from __future__ import annotations

import copy
import glob
import io
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Dict, List

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.ao.quantization as quantization

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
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
from run_exp029_cv import CACHE_DIR_DEFAULT  # noqa: E402


def build_model_cpu(name: str) -> nn.Module:
    if name == "p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").cpu().eval()
    if name == "W100":
        return build_exp031_model("A", loss_type="rccloss").cpu().eval()
    if name == "full_v5":
        return build_exp029_model("full_v5", loss_type="rccloss").cpu().eval()
    if name == "P190":
        return build_exp031_model("P190", loss_type="rccloss").cpu().eval()
    if name == "Official_SLAMSS_IFS":
        return OfficialSLAMSSIFSWrapper(device=torch.device("cpu")).eval()
    raise ValueError(name)


def measure_serialized_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def measure_inmemory_weight_bytes(model: nn.Module) -> int:
    """
    Accurately counts all in-memory parameter/weight bytes including packed INT8
    weights inside torch.ao.nn.quantized.dynamic.{Linear, GRU} modules.
    """
    total = 0
    seen = set()
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel() * p.element_size()
    for m in model.modules():
        if hasattr(m, "_packed_params"):
            # Dynamic Linear or GRU
            pp = m._packed_params
            if isinstance(pp, nn.ModuleList):
                for item in pp:
                    for w in item._weight_bias():
                        if isinstance(w, torch.Tensor) and w.data_ptr() not in seen:
                            seen.add(w.data_ptr())
                            total += w.numel() * w.element_size()
            elif hasattr(pp, "_weight_bias"):
                for w in pp._weight_bias():
                    if isinstance(w, torch.Tensor) and w.data_ptr() not in seen:
                        seen.add(w.data_ptr())
                        total += w.numel() * w.element_size()
        elif hasattr(m, "_all_weight_values"):
            for pv in m._all_weight_values:
                if hasattr(pv, "param") and hasattr(pv.param, "__getstate__"):
                    st = pv.param.__getstate__()
                    for obj in st:
                        if isinstance(obj, torch.Tensor) and obj.data_ptr() not in seen:
                            seen.add(obj.data_ptr())
                            total += obj.numel() * obj.element_size()
    return total


def worker_profile_single_model(model_name: str, quantize: bool) -> Dict[str, Any]:
    """
    Runs in an isolated fresh subprocess to measure true OS ru_maxrss delta,
    tracemalloc peak, and analytic tensor activation peak for a single L=1200 forward pass (1x1200x30).
    """
    torch.set_num_threads(1)
    model = build_model_cpu(model_name)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if quantize:
        model = quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()

    ser_bytes = measure_serialized_bytes(model)
    mem_bytes = measure_inmemory_weight_bytes(model)

    # Prepare single-night input: (1, 1200, 30)
    x_ihr = torch.randn(1, 1200, 30, dtype=torch.float32)
    x_acc = torch.randn(1, 1200, 30, dtype=torch.float32)
    x_meta = torch.zeros(1, 1200, 5, dtype=torch.float32)
    seq_lens = torch.tensor([1200], dtype=torch.int64)

    # Analytic activation tensor peak via forward hooks (leaf modules)
    act_sizes: List[int] = []
    max_single_act = 0
    total_act_sum = 0

    def _hook(_mod, _inp, out):
        nonlocal max_single_act, total_act_sum
        tensors = []
        if isinstance(out, torch.Tensor):
            tensors.append(out)
        elif isinstance(out, (tuple, list)):
            for x in out:
                if isinstance(x, torch.Tensor):
                    tensors.append(x)
                elif hasattr(x, "data") and isinstance(x.data, torch.Tensor):
                    tensors.append(x.data)
        elif hasattr(out, "data") and isinstance(out.data, torch.Tensor):
            tensors.append(out.data)
        sz = sum(t.numel() * t.element_size() for t in tensors)
        if sz > 0:
            act_sizes.append(sz)
            if sz > max_single_act:
                max_single_act = sz
            total_act_sum += sz

    hooks = []
    for m in model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(_hook))

    # Measure ru_maxrss before forward pass
    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    with torch.no_grad():
        if model_name == "Official_SLAMSS_IFS":
            x_signal = torch.randn(1, 1200 * 30, 2, dtype=torch.float32)
            _ = model(x_signal, x_meta)
        else:
            _ = model(x_ihr, x_acc, x_meta, seq_lens=seq_lens)
    tm_curr, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    for h in hooks:
        h.remove()

    # Peak concurrent activation estimate: top-2 largest adjacent buffers (input+output of peak layer)
    top2 = sorted(act_sizes, reverse=True)[:2]
    est_peak_concurrent_bytes = int(sum(top2))

    return {
        "model": model_name,
        "precision": "int8" if quantize else "fp32",
        "n_params": int(n_params),
        "fp32_weight_kib": float(fp32_param_bytes / 1024.0),
        "theoretical_all_int8_kib": float(n_params / 1024.0),
        "empirical_inmem_weight_kib": float(mem_bytes / 1024.0),
        "serialized_state_dict_kib": float(ser_bytes / 1024.0),
        "tracemalloc_peak_kib": float(tm_peak / 1024.0),
        "ru_maxrss_before_mib": float(rss_before_kb / 1024.0),
        "ru_maxrss_after_mib": float(rss_after_kb / 1024.0),
        "ru_maxrss_delta_mib": float((rss_after_kb - rss_before_kb) / 1024.0),
        "analytic_max_single_tensor_kib": float(max_single_act / 1024.0),
        "analytic_peak_concurrent_act_kib": float(est_peak_concurrent_bytes / 1024.0),
        "analytic_sum_all_activations_mib": float(total_act_sum / (1024.0 ** 2)),
    }


def profile_layerwise_latency() -> Dict[str, Any]:
    """
    Empirically decomposes CPU latency (1T & 4T, FP32 & Dynamic INT8) into:
      - CNN Encoders (hr_encoder + acc_encoder + meta_proj [+ FiLM])
      - Recurrent Core (temporal_gru OR fine_gru + pool + coarse_gru + fusion_proj)
      - Classifier Head (temp_norm + classifier_head)
    Directly explains:
      1. Why full_v5 (190.8k params, 847.7 MMACs) is faster than p1_100k (98.9k, 456.1 MMACs)
      2. Why 4T INT8 nn.GRU has overhead vs. 4T FP32 on small hidden dimensions
    """
    models = ["p1_100k", "W100", "full_v5", "P190"]
    x_ihr = torch.randn(1, 1200, 30, dtype=torch.float32)
    x_acc = torch.randn(1, 1200, 30, dtype=torch.float32)
    x_meta = torch.zeros(1, 1200, 5, dtype=torch.float32)

    out: Dict[str, Any] = {}
    for n_threads in [1, 4]:
        torch.set_num_threads(n_threads)
        t_key = f"threads_{n_threads}"
        out[t_key] = {}
        for mname in models:
            out[t_key][mname] = {}
            for prec in ["fp32", "int8"]:
                m = build_model_cpu(mname)
                if prec == "int8":
                    m = quantization.quantize_dynamic(m, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()

                # Warmup
                with torch.no_grad():
                    for _ in range(10):
                        _ = m(x_ihr, x_acc, x_meta)

                cnn_ms, gru_ms, head_ms, total_ms = [], [], [], []
                n_iters = 50
                with torch.no_grad():
                    for _ in range(n_iters):
                        t0 = time.perf_counter()
                        if mname == "full_v5":
                            h_hr_seq = m.hr_encoder.forward_prepool(x_ihr)
                            h_acc_seq = m.acc_encoder.forward_prepool(x_acc)
                            h_hr_seq = m.intra_film(h_hr_seq, h_acc_seq)
                            h_hr = m.hr_encoder.pool_and_project(h_hr_seq, 1, 1200)
                            h_acc = m.acc_encoder.pool_and_project(h_acc_seq, 1, 1200)
                            h_meta = m.meta_proj(x_meta)
                            cat = torch.cat([h_hr, h_acc, h_meta], dim=-1)
                            t1 = time.perf_counter()
                            h_fine, _ = m.fine_gru(cat)
                            vm = torch.ones((1, 1200, 1), dtype=cat.dtype)
                            h_pool = m.mask_pool(h_fine, vm)
                            h_coarse, _ = m.coarse_gru(h_pool)
                            h_coarse_up = h_coarse.repeat_interleave(4, dim=1)[:, :1200, :]
                            temp_out = m.fusion_proj(torch.cat([h_fine, h_coarse_up], dim=-1))
                            t2 = time.perf_counter()
                            _ = m.classifier_head(m.temp_norm(temp_out))
                            t3 = time.perf_counter()
                        else:
                            h_hr = m.hr_encoder(x_ihr)
                            h_acc = m.acc_encoder(x_acc)
                            h_meta = m.meta_proj(x_meta)
                            cat = torch.cat([h_hr, h_acc, h_meta], dim=-1)
                            t1 = time.perf_counter()
                            temp_out, _ = m.temporal_gru(cat)
                            t2 = time.perf_counter()
                            _ = m.classifier_head(m.temp_norm(temp_out))
                            t3 = time.perf_counter()

                        cnn_ms.append((t1 - t0) * 1000.0)
                        gru_ms.append((t2 - t1) * 1000.0)
                        head_ms.append((t3 - t2) * 1000.0)
                        total_ms.append((t3 - t0) * 1000.0)

                out[t_key][mname][prec] = {
                    "cnn_median_ms": float(np.median(cnn_ms)),
                    "gru_median_ms": float(np.median(gru_ms)),
                    "head_median_ms": float(np.median(head_ms)),
                    "total_median_ms": float(np.median(total_ms)),
                    "gru_share_pct": float(np.median(gru_ms) / np.median(total_ms) * 100.0),
                }
    return out


def check_rapl_and_energy() -> Dict[str, Any]:
    rapl_path = "/sys/class/powercap/intel-rapl:0/energy_uj"
    info: Dict[str, Any] = {
        "rapl_path": rapl_path,
        "rapl_exists": os.path.exists(rapl_path),
        "rapl_readable": False,
        "rapl_error": None,
    }
    try:
        with open(rapl_path, "r", encoding="utf-8") as f:
            val = int(f.read().strip())
        info["rapl_readable"] = True
        info["sample_energy_uj"] = val
    except Exception as e:
        info["rapl_error"] = f"{type(e).__name__}: {e}"

    # Load verified EXP-031 interleaved CPU latency for transparent TDP-bounded analytical upper bound
    lat_path = os.path.join(REPO_ROOT, "experiments", "EXP-031", "interleaved_cpu_latency.json")
    with open(lat_path, "r", encoding="utf-8") as f:
        lat = json.load(f)

    # AMD Ryzen 7 7700 desktop package TDP = 65 W (65 mJ/ms upper bound); typical single-core active ~15 W
    tdp_w = 65.0
    bounds = {}
    for mname in ["p1_100k", "W100", "full_v5", "P190", "Official_SLAMSS_IFS"]:
        ms_1t_i8 = lat["threads_1"]["results"][mname]["int8"]["median_ms"]
        ms_4t_i8 = lat["threads_4"]["results"][mname]["int8"]["median_ms"]
        bounds[mname] = {
            "latency_1t_int8_ms": ms_1t_i8,
            "latency_4t_int8_ms": ms_4t_i8,
            "tdp_65w_upper_bound_1t_mj_per_night": float(tdp_w * ms_1t_i8),
            "tdp_65w_upper_bound_4t_mj_per_night": float(tdp_w * ms_4t_i8),
            "note": "Analytical upper bound (65W package TDP * latency); direct RAPL MSR energy_uj unreadable without root (CVE-2020-8694).",
        }
    info["analytical_tdp_bounds"] = bounds
    return info


def audit_bidsleep_stage_distributions() -> Dict[str, Any]:
    """
    Computes exact BIDSleep raw (253 nights) vs. usable (246 nights) vs. sensor-valid (246 nights cache)
    stage distributions.
    """
    raw_root = os.path.join(
        REPO_ROOT,
        "a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.0",
    )
    mat_files = sorted(glob.glob(os.path.join(raw_root, "Bidslab*", "*", "labels.mat")))
    cache_files = sorted(glob.glob(os.path.join(CACHE_DIR_DEFAULT, "*.npz")))
    usable_keys = set()
    for fp in cache_files:
        sub, night = os.path.basename(fp)[:-4].split("__")
        usable_keys.add((sub, night))

    raw_253_5cls = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, "other": 0}
    raw_246_5cls = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, "other": 0}
    n_253_epochs = 0
    n_246_raw_epochs = 0

    for mp in mat_files:
        parts = mp.split(os.sep)
        sub, night = parts[-3], parts[-2]
        m = sio.loadmat(mp)
        arr = np.asarray(m["expert_label"]).reshape(-1)
        n_253_epochs += len(arr)
        is_usable = (sub, night) in usable_keys
        if is_usable:
            n_246_raw_epochs += len(arr)
        vals, cnts = np.unique(arr, return_counts=True)
        for v, c in zip(vals, cnts):
            iv = int(v)
            k = iv if iv in (0, 1, 2, 3, 4) else "other"
            raw_253_5cls[k] += int(c)
            if is_usable:
                raw_246_5cls[k] += int(c)

    def _to_4cls(d5: Dict[Any, int]) -> Dict[str, Any]:
        c4 = {
            "Wake": d5[0],
            "Light": d5[1] + d5[2],
            "Deep": d5[3],
            "REM": d5[4],
        }
        tot_known = sum(c4.values())
        return {
            "counts": c4,
            "unknown_or_other": d5["other"],
            "total_known_epochs": tot_known,
            "pct_of_known": {k: float(v / tot_known * 100.0) for k, v in c4.items()},
            "n1_count": d5[1],
            "n2_count": d5[2],
        }

    # Sensor-valid cache (246 usable nights) via authoritative load_night_features()
    from slamss_ifs_train import load_night_features
    cache_4cls = {"Wake": 0, "Light": 0, "Deep": 0, "REM": 0}
    cache_invalid = 0
    cache_total = 0
    stage_names = ["Wake", "Light", "Deep", "REM"]
    for fp in cache_files:
        sub, night = os.path.basename(fp)[:-4].split("__")
        rec = load_night_features(CACHE_DIR_DEFAULT, sub, night)
        y = rec["y"]
        cache_total += len(y)
        valid = (y >= 0) & (y < 4)
        cache_invalid += int((~valid).sum())
        for i, sn in enumerate(stage_names):
            cache_4cls[sn] += int((y == i).sum())

    tot_cache_valid = sum(cache_4cls.values())
    return {
        "n_raw_nights": len(mat_files),
        "n_usable_nights": len(cache_files),
        "raw_all_253_nights": {
            "total_epochs": n_253_epochs,
            **_to_4cls(raw_253_5cls),
        },
        "raw_usable_246_nights": {
            "total_epochs": n_246_raw_epochs,
            **_to_4cls(raw_246_5cls),
        },
        "sensor_valid_cache_246_nights": {
            "total_epochs": cache_total,
            "valid_epochs": tot_cache_valid,
            "invalid_or_masked_epochs": cache_invalid,
            "counts": cache_4cls,
            "pct_of_valid": {k: float(v / tot_cache_valid * 100.0) for k, v in cache_4cls.items()},
        },
    }


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        mname = sys.argv[2]
        qflag = sys.argv[3] == "int8"
        res = worker_profile_single_model(mname, qflag)
        print(json.dumps(res))
        return

    print("[TASK 4b] Running subprocess-isolated edge RAM & Flash profiling...", flush=True)
    models = ["p1_100k", "W100", "full_v5", "P190", "Official_SLAMSS_IFS"]
    edge_profiles: Dict[str, Any] = {}
    for m in models:
        edge_profiles[m] = {}
        for prec in ["fp32", "int8"]:
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", m, prec]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            edge_profiles[m][prec] = json.loads(lines[-1])
            p = edge_profiles[m][prec]
            print(
                f"  -> {m} ({prec}): Flash={p['empirical_inmem_weight_kib']:.1f} KiB "
                f"(ser={p['serialized_state_dict_kib']:.1f} KiB), "
                f"PeakAct={p['analytic_peak_concurrent_act_kib']:.1f} KiB, "
                f"RSS_delta={p['ru_maxrss_delta_mib']:.2f} MiB, "
                f"tracemalloc={p['tracemalloc_peak_kib']:.1f} KiB",
                flush=True,
            )

    print("[TASK 4b] Profiling layer-wise CNN vs. GRU latency (1T & 4T, FP32 & INT8)...", flush=True)
    layerwise = profile_layerwise_latency()

    print("[TASK 4b] Checking RAPL energy & TDP bounds...", flush=True)
    energy = check_rapl_and_energy()

    print("[TASK 4b] Auditing BIDSleep raw vs. sensor-valid stage distributions...", flush=True)
    stage_dist = audit_bidsleep_stage_distributions()

    env_info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        "os_platform": platform.platform(),
        "cpu_processor": platform.processor(),
    }

    full_out = {
        "environment_verification": env_info,
        "edge_ram_and_flash_profiles": edge_profiles,
        "layerwise_cpu_latency_breakdown": layerwise,
        "energy_and_rapl": energy,
        "bidsleep_stage_distributions": stage_dist,
    }
    out_path = os.path.join(OUT_DIR, "part1_task4_edge_profile.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_out, f, indent=2)
    print(f"[TASK 4b] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
