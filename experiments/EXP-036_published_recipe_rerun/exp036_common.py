"""
exp036_common.py: Shared data loading, verified clock-proxy feature builder,
manifest verification, metrics, BatchNorm guard, and resume-safe checkpointing
for EXP-036 (Published Recipe Rerun).

Zero modifications to any locked EXP-018..EXP-035 or FINAL_AUDIT_V4 files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
import torch
import torch.nn as nn

EXP036_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP036_DIR, "..", ".."))

CACHE_DIR_DEFAULT = "/home/rj2826/ai-research/sleep/sleepchannelnet_v8_preprocessing_audit_work_REAL/cache/prep_57738d534b"
MANIFESTS_DIR_DEFAULT = os.path.join(REPO_ROOT, "experiments", "EXP-014", "EXP014_MANIFESTS")
AUTHORITATIVE_MANIFEST_CSV_DEFAULT = os.path.join(REPO_ROOT, "review_package", "fold_manifests.csv")
EXPECTED_MANIFEST_SHA256_PREFIX = "36d84020"
UMASS_TZ = ZoneInfo("America/New_York")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state(device: torch.device) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def set_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].detach().to("cpu", dtype=torch.uint8))
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"].detach().to("cpu", dtype=torch.uint8), device)


def assert_no_batchnorm(model: nn.Module, model_name: str) -> None:
    """Verifies model has zero BatchNorm layers so micro=4 x accum=5 == B=20 exactly."""
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    bns = [name for name, mod in model.named_modules() if isinstance(mod, bn_types)]
    assert len(bns) == 0, f"{model_name} contains BatchNorm layers: {bns}"


def verify_manifests_and_splits(
    manifests_dir: str = MANIFESTS_DIR_DEFAULT,
    authoritative_csv: str = AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
) -> Dict[int, Dict[str, Any]]:
    """
    Verifies review_package/fold_manifests.csv SHA-256 prefix 36d84020 and
    cross-checks all 5 folds against EXP014_MANIFESTS/fold_{1..5}.json.
    """
    if not os.path.exists(authoritative_csv):
        raise FileNotFoundError(f"Authoritative manifest CSV missing: {authoritative_csv}")
    digest = sha256_file(authoritative_csv)
    assert digest.startswith(EXPECTED_MANIFEST_SHA256_PREFIX), (
        f"Manifest SHA-256 mismatch: {digest} (expected prefix {EXPECTED_MANIFEST_SHA256_PREFIX})"
    )

    df_auth = pd.read_csv(authoritative_csv)
    manifests: Dict[int, Dict[str, Any]] = {}
    all_outer_test: List[str] = []

    for fold in range(1, 6):
        mpath = os.path.join(manifests_dir, f"fold_{fold}.json")
        with open(mpath, "r", encoding="utf-8") as f:
            m = json.load(f)

        tr = set(m["inner_train_subjects"])
        va = set(m["inner_val_subjects"])
        te = set(m["outer_test_subjects"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

        df_f = df_auth[df_auth["fold"] == fold]
        assert tr == set(df_f[df_f["role"] == "inner_train"]["subject_id"])
        assert va == set(df_f[df_f["role"] == "inner_val"]["subject_id"])
        assert te == set(df_f[df_f["role"] == "outer_test"]["subject_id"])

        manifests[fold] = m
        all_outer_test.extend(m["outer_test_subjects"])

    assert len(all_outer_test) == 47 and len(set(all_outer_test)) == 47
    return manifests


def compute_local_clock_proxy(rec_start_unix: float, n_epochs: int) -> np.ndarray:
    """
    Computes epoch-varying local clock-of-day proxy in UMass Amherst local time
    (America/New_York, DST-aware), strictly from rec_start_unix + 30*t (NEVER labels).

    Formula:
      local_hour(t) = hour + minute/60 + second/3600  for America/New_York at (rec_start_unix + 30*t)
      clock(t)      = ((local_hour(t) + 12.0) % 24.0) / 24.0  in [0, 1)
    Continuous across midnight (12:00->0.0, 22:00->0.417, 00:00->0.500, 06:00->0.750).
    Returns shape (n_epochs, 1) float32.
    """
    assert math.isfinite(rec_start_unix), f"Invalid rec_start_unix: {rec_start_unix}"
    clk = np.empty((n_epochs, 1), dtype=np.float32)
    for t in range(n_epochs):
        dt = datetime.fromtimestamp(rec_start_unix + 30.0 * t, tz=UMASS_TZ)
        local_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        clk[t, 0] = ((local_hour + 12.0) % 24.0) / 24.0
    assert np.all(np.isfinite(clk)), "Non-finite value in clock proxy!"
    return clk


def load_all_bidsleep_records_with_clock(
    cache_dir: str = CACHE_DIR_DEFAULT,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Loads all 246 usable BIDSleep nights from prep_57738d534b with verified
    non-zero clock (x_meta[:, 1]) and elapsed time (x_meta[:, 2]) features.
    Zero label leakage: neither clock nor time reads y.
    """
    all_files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".npz"))
    records_by_sub: Dict[str, List[Dict[str, Any]]] = {}
    all_clock: List[np.ndarray] = []
    all_time: List[np.ndarray] = []
    n_nights = 0

    for fn in all_files:
        stem = fn[:-4]
        sub, night = stem.split("__")
        npz_path = os.path.join(cache_dir, fn)
        json_path = os.path.join(cache_dir, f"{stem}.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Missing sidecar JSON for {fn}: {json_path}")

        with open(json_path, "r", encoding="utf-8") as jf:
            sidecar = json.load(jf)
        rec_start_unix = float(sidecar["rec_start_unix"])

        data = np.load(npz_path)
        X = data["X"]          # (T, 13, 30)
        y_raw = data["y"]      # (T,)
        meta = data["meta"]    # (T, 5)
        T = len(y_raw)
        if T < 600:
            continue

        # 4-class stage mapping: Wake=0, Light=(1,2)->1, Deep=3->2, REM=4->3
        y_4class = np.full_like(y_raw, -100, dtype=np.int64)
        y_4class[y_raw == 0] = 0
        y_4class[(y_raw == 1) | (y_raw == 2)] = 1
        y_4class[y_raw == 3] = 2
        y_4class[y_raw == 4] = 3

        ihr = X[:, 0, :].astype(np.float32)       # (T, 30)
        accel = X[:, 6, :].astype(np.float32)     # (T, 30)
        freq = meta[:, 0:1].astype(np.float32)    # (T, 1)
        time_feat = meta[:, 2:3].astype(np.float32)  # (T, 1) == arange(T)/1200.0
        clock_feat = compute_local_clock_proxy(rec_start_unix, T)  # (T, 1)

        # Verify time_feat is strictly elapsed epoch index / 1200.0 (zero label usage)
        expected_time = (np.arange(T, dtype=np.float32) / 1200.0)[:, None]
        assert np.max(np.abs(time_feat - expected_time)) < 1e-6, (
            f"Unexpected time_feat in {fn}: max diff {np.max(np.abs(time_feat - expected_time))}"
        )

        rec = {
            "subject": sub,
            "night": night,
            "ihr": ihr,
            "accel": accel,
            "freq": freq,
            "clock": clock_feat,
            "time": time_feat,
            "y": y_4class,
            "rec_start_unix": rec_start_unix,
        }
        records_by_sub.setdefault(sub, []).append(rec)
        all_clock.append(clock_feat[:, 0])
        all_time.append(time_feat[:, 0])
        n_nights += 1

    for sub in records_by_sub:
        records_by_sub[sub].sort(key=lambda r: int(r["night"]))

    c_cat = np.concatenate(all_clock)
    t_cat = np.concatenate(all_time)
    stats = {
        "n_nights": n_nights,
        "n_subjects": len(records_by_sub),
        "n_total_epochs": int(len(c_cat)),
        "clock_formula": "((local_hour_America_New_York(rec_start_unix + 30*t) + 12.0) % 24.0) / 24.0",
        "clock_min": float(c_cat.min()),
        "clock_max": float(c_cat.max()),
        "clock_mean": float(c_cat.mean()),
        "clock_std": float(c_cat.std()),
        "clock_nans": int(np.isnan(c_cat).sum()),
        "time_formula": "t / 1200.0",
        "time_min": float(t_cat.min()),
        "time_max": float(t_cat.max()),
        "time_mean": float(t_cat.mean()),
        "time_std": float(t_cat.std()),
        "time_nans": int(np.isnan(t_cat).sum()),
    }
    assert stats["clock_nans"] == 0 and stats["time_nans"] == 0
    assert stats["clock_max"] > 0.0 and stats["time_max"] > 0.0
    return records_by_sub, stats


def build_meta_5ch(
    ihr_slice: np.ndarray,
    freq_slice: np.ndarray,
    clock_slice: np.ndarray,
    time_slice: np.ndarray,
) -> np.ndarray:
    """
    Constructs the exact 5-channel epoch-level metadata tensor (L, 5):
      [freq, clock, time_feat, hr_mean, hr_std]
    with non-zero verified clock and elapsed-time channels.
    """
    hr_mean = ihr_slice.mean(axis=1, keepdims=True)
    hr_std = ihr_slice.std(axis=1, keepdims=True)
    return np.concatenate([freq_slice, clock_slice, time_slice, hr_mean, hr_std], axis=-1).astype(
        np.float32
    )


def compute_epoch_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    valid = (y_true >= 0) & (y_true < 4)
    yt = y_true[valid]
    yp = y_pred[valid]
    if len(yt) == 0:
        return {
            "n_valid_epochs": 0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "accuracy": 0.0,
            "kappa": 0.0,
            "f1_wake": 0.0,
            "f1_light": 0.0,
            "f1_deep": 0.0,
            "f1_rem": 0.0,
        }
    per_stage = f1_score(yt, yp, average=None, labels=[0, 1, 2, 3], zero_division=0)
    raw_kappa = float(cohen_kappa_score(yt, yp))
    kappa_safe = 0.0 if (math.isnan(raw_kappa) or math.isinf(raw_kappa)) else raw_kappa
    return {
        "n_valid_epochs": int(len(yt)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(yt, yp)),
        "kappa": kappa_safe,
        "f1_wake": float(per_stage[0]),
        "f1_light": float(per_stage[1]),
        "f1_deep": float(per_stage[2]),
        "f1_rem": float(per_stage[3]),
    }


def aggregate_night_predictions(
    night_preds: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    by_sub_preds: Dict[str, List[np.ndarray]] = {}
    by_sub_trues: Dict[str, List[np.ndarray]] = {}
    by_sub_nights: Dict[str, int] = {}

    for res in night_preds:
        sub = res["subject"]
        by_sub_preds.setdefault(sub, []).append(res["y_pred"])
        by_sub_trues.setdefault(sub, []).append(res["y_true"])
        by_sub_nights[sub] = by_sub_nights.get(sub, 0) + 1

    per_subject: Dict[str, Dict[str, Any]] = {}
    all_p, all_t = [], []
    for sub in sorted(by_sub_preds.keys()):
        sp = np.concatenate(by_sub_preds[sub])
        st = np.concatenate(by_sub_trues[sub])
        all_p.append(sp)
        all_t.append(st)
        per_subject[sub] = {
            "n_eval_nights": by_sub_nights[sub],
            **compute_epoch_metrics(st, sp),
        }

    pooled = compute_epoch_metrics(np.concatenate(all_t), np.concatenate(all_p))
    return pooled, per_subject


def atomic_torch_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
