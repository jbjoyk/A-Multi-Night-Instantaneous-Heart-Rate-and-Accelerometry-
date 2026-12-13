#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Phase 1: Complete Project Inventory, Environment Verification & Live Model Parameter Audit.
Outputs: FINAL_AUDIT_V3/scripts/audit_inventory.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
AUDIT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(AUDIT_ROOT, ".."))

for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-018"),
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
    os.path.join(REPO_ROOT, "experiments", "EXP-034_professor_audit"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp013_models import ConventionalCNNBiGRU  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model, ScaledConventionalCNNBiGRU  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper  # noqa: E402
from run_part2_train import build_part2_model  # noqa: E402


def run_cmd(cmd: List[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as e:
        return f"ERROR: {e}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def audit_live_models() -> Dict[str, Any]:
    cpu = torch.device("cpu")
    specs = {
        "Compact-BiGRU (p1_100k)": lambda: build_exp030_model("p1_100k", loss_type="rccloss"),
        "Legacy-BiGRU (ModelA)": lambda: ConventionalCNNBiGRU(
            d_model=64, d_temp=96, n_classes=4, n_meta=5, dropout=0.2, use_rcc_loss=True
        ),
        "Baseline-BiGRU (W100)": lambda: build_exp031_model("A", loss_type="rccloss"),
        "FiLM-BiGRU (film_only)": lambda: build_exp029_model("film_only", loss_type="rccloss"),
        "Pyramid-Only-BiGRU (pyramid_only)": lambda: build_exp029_model("pyramid_only", loss_type="rccloss"),
        "Pyramid-BiGRU (full_v5)": lambda: build_exp029_model("full_v5", loss_type="rccloss"),
        "Parameter-Matched-BiGRU (P190)": lambda: build_exp031_model("P190", loss_type="rccloss"),
        "SLAMSS-IFS (Official 5.47M)": lambda: OfficialSLAMSSIFSWrapper(device=cpu),
        "BiGRU-10k (W_10k)": lambda: build_part2_model("W_10k"),
        "BiGRU-25k (W_25k)": lambda: build_part2_model("W_25k"),
        "BiGRU-43k (W050)": lambda: build_exp031_model("W050", loss_type="rccloss"),
        "BiGRU-50k (W_50k)": lambda: build_part2_model("W_50k"),
    }
    out = {}
    for label, fn in specs.items():
        m = fn().to(cpu).eval()
        total_p = sum(p.numel() for p in m.parameters())
        train_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
        by_type: Dict[str, int] = {}
        for mod in m.modules():
            if len(list(mod.children())) == 0:
                p_cnt = sum(p.numel() for p in mod.parameters(recurse=False))
                if p_cnt > 0:
                    tname = type(mod).__name__
                    by_type[tname] = by_type.get(tname, 0) + p_cnt
        quant_eligible = by_type.get("Linear", 0) + by_type.get("GRU", 0)
        out[label] = {
            "total_params": int(total_p),
            "trainable_params": int(train_p),
            "fp32_param_bytes": int(total_p * 4),
            "fp32_param_kib": round(total_p * 4 / 1024.0, 2),
            "params_by_leaf_type": by_type,
            "quant_eligible_linear_gru_params": int(quant_eligible),
            "quant_eligible_pct": round(100.0 * quant_eligible / max(total_p, 1), 2),
        }
    return out


def main() -> None:
    # 1. Environment & Hardware
    env_info = {
        "python_version": sys.version,
        "python_short": platform.python_version(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_mem_mib": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 2), 1),
            }
            for i in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else [],
        "nvidia_smi": run_cmd(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]),
        "cpu_model": run_cmd(["bash", "-c", "lscpu | grep 'Model name' | sed 's/Model name:\\s*//'"]),
        "cpu_logical_count": os.cpu_count(),
        "ram_total_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 2),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "rapl_check": run_cmd(["bash", "-c", "cat /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj 2>&1"]),
        "requirements_txt": open(os.path.join(REPO_ROOT, "requirements.txt")).read().strip()
        if os.path.exists(os.path.join(REPO_ROOT, "requirements.txt")) else None,
    }

    # 2. Git state
    git_info = {
        "branch": run_cmd(["git", "-C", REPO_ROOT, "rev-parse", "--abbrev-ref", "HEAD"]),
        "head_commit": run_cmd(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"]),
        "remote_url": run_cmd(["git", "-C", REPO_ROOT, "remote", "get-url", "origin"]),
        "total_commits": int(run_cmd(["git", "-C", REPO_ROOT, "rev-list", "--count", "HEAD"])),
        "recent_commits": run_cmd(["git", "-C", REPO_ROOT, "log", "-n", "25", "--date=iso", "--format=%h | %ad | %s"]).splitlines(),
        "status_short": run_cmd(["git", "-C", REPO_ROOT, "status", "--short"]).splitlines(),
    }

    # 3. Datasets inventory
    raw_bidsleep_dirs = sorted(glob.glob(os.path.join(REPO_ROOT, "Bidslab*")))
    raw_bidsleep_dirs = [d for d in raw_bidsleep_dirs if os.path.isdir(d)]
    cache_dir = "/home/rj2826/ai-research/sleep/sleepchannelnet_v8_preprocessing_audit_work_REAL/cache/prep_57738d534b"
    cache_npz = sorted(glob.glob(os.path.join(cache_dir, "*.npz"))) if os.path.isdir(cache_dir) else []
    sa_raw_dir = os.path.join(REPO_ROOT, "data", "external", "sleepaccel_v1.0.0")
    sa_prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_prep_npz = sorted(glob.glob(os.path.join(sa_prep_dir, "*.npz"))) if os.path.isdir(sa_prep_dir) else []

    datasets_info = {
        "bidsleep_raw_subject_dirs": len(raw_bidsleep_dirs),
        "bidsleep_raw_subject_ids": [os.path.basename(d) for d in raw_bidsleep_dirs],
        "bidsleep_cache_dir": cache_dir,
        "bidsleep_cache_npz_count": len(cache_npz),
        "sleepaccel_raw_dir_exists": os.path.isdir(sa_raw_dir),
        "sleepaccel_raw_hr_files": len(glob.glob(os.path.join(sa_raw_dir, "heart_rate", "*_heartrate.txt"))),
        "sleepaccel_raw_motion_files": len(glob.glob(os.path.join(sa_raw_dir, "motion", "*_acceleration.txt"))),
        "sleepaccel_raw_label_files": len(glob.glob(os.path.join(sa_raw_dir, "labels", "*_labeled_sleep.txt"))),
        "sleepaccel_prep_dir": sa_prep_dir,
        "sleepaccel_prep_npz_count": len(sa_prep_npz),
        "fold_manifest_csv": os.path.join(REPO_ROOT, "review_package", "fold_manifests.csv"),
        "fold_manifest_sha256": sha256_file(os.path.join(REPO_ROOT, "review_package", "fold_manifests.csv")),
    }

    # 4. File counts across workspace (excluding .venv, .git, Bidslab*, FINAL_AUDIT_V3)
    py_files, ipynb_files, pt_files, md_files, csv_files, json_files = [], [], [], [], [], []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [
            d for d in dirs
            if not d.startswith("Bidslab")
            and d not in {".venv", ".git", "__pycache__", "FINAL_AUDIT_V3", ".pytest_cache", "graphify-out"}
        ]
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), REPO_ROOT)
            if fn.endswith(".py"):
                py_files.append(rel)
            elif fn.endswith(".ipynb"):
                ipynb_files.append(rel)
            elif fn.endswith(".pt"):
                pt_files.append(rel)
            elif fn.endswith(".md"):
                md_files.append(rel)
            elif fn.endswith(".csv"):
                csv_files.append(rel)
            elif fn.endswith(".json"):
                json_files.append(rel)

    # Group checkpoints by directory
    ckpt_by_dir: Dict[str, int] = {}
    for p in pt_files:
        d = os.path.dirname(p)
        ckpt_by_dir[d] = ckpt_by_dir.get(d, 0) + 1

    # 5. Live model parameter counts
    live_models = audit_live_models()

    payload = {
        "environment": env_info,
        "git": git_info,
        "datasets": datasets_info,
        "file_counts": {
            "python_files": len(py_files),
            "notebooks": len(ipynb_files),
            "checkpoints_pt": len(pt_files),
            "markdown_files": len(md_files),
            "csv_files": len(csv_files),
            "json_files": len(json_files),
        },
        "notebooks_list": sorted(ipynb_files),
        "checkpoints_by_dir": dict(sorted(ckpt_by_dir.items())),
        "live_model_parameters": live_models,
    }

    out_path = os.path.join(SCRIPT_DIR, "audit_inventory.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[INVENTORY COMPLETE] Saved {out_path}")
    print(f"  Python {env_info['python_short']} | PyTorch {env_info['torch_version']} | CUDA {env_info['torch_cuda_version']} | Driver: {env_info['nvidia_smi']}")
    print(f"  Files: {len(py_files)} .py, {len(ipynb_files)} .ipynb, {len(pt_files)} .pt, {len(md_files)} .md, {len(csv_files)} .csv, {len(json_files)} .json")
    print(f"  Datasets: BIDSleep raw={datasets_info['bidsleep_raw_subject_dirs']} subs / cache={datasets_info['bidsleep_cache_npz_count']} nights | SleepAccel raw={datasets_info['sleepaccel_raw_label_files']} / prep={datasets_info['sleepaccel_prep_npz_count']}")
    print("  Live Model Parameter Counts:")
    for k, v in live_models.items():
        print(f"    {k:<36}: {v['total_params']:>10,} params | FP32={v['fp32_param_kib']:>8.2f} KiB | Quant-eligible (Linear+GRU)={v['quant_eligible_pct']:>5.2f}%")


if __name__ == "__main__":
    main()
