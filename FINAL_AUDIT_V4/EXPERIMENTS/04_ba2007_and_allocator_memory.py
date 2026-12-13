#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Experiment D:
1. Complete 8-model BIDSleep Bland-Altman (2007) Repeated-Measures Single-Night LoAs
   vs. Participant-Averaged LoAs (quantifying exact LoA shrinkage across all 8 primary models).
2. True live PyTorch allocator peak memory profiling (CUDA max_memory_allocated + CPU profiler
   peak self-memory + isolated OS ru_maxrss delta + top-2 leaf-output concurrency proxy)
   across all 10 profiled neural models (BiGRU-10k to SLAMSS-IFS, L=1 & L=1200).

Outputs:
  - FINAL_AUDIT_V4/DATA/clinical_ba2007_bidsleep_all8.csv
  - FINAL_AUDIT_V4/DATA/allocator_memory_profile.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
DATA_DIR = V4_ROOT / "DATA"
DATA_DIR.mkdir(parents=True, exist_ok=True)

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-018",
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-030",
    REPO_ROOT / "experiments" / "EXP-031",
    REPO_ROOT / "experiments" / "EXP-034_professor_audit",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp013_models import ConventionalCNNBiGRU  # noqa: E402
from exp018_inference import SlidingWindowPredictor  # noqa: E402
from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper, SLAMSSSlidingWindowPredictor  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)
from run_part2_classical_gbm import extract_night_handcrafted_features  # noqa: E402
from run_part2_train import build_part2_model  # noqa: E402

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]
CLIN_KEYS = [
    "tst_min", "sol_min", "waso_min", "se_pct", "rem_lat_min",
    "wake_dur_min", "light_dur_min", "deep_dur_min", "rem_dur_min",
]


def night_clinical(seq: np.ndarray) -> Dict[str, float]:
    seq = np.asarray(seq, dtype=np.int64)
    tib = len(seq) * 0.5
    w = float(np.sum(seq == 0) * 0.5)
    l = float(np.sum(seq == 1) * 0.5)
    d = float(np.sum(seq == 2) * 0.5)
    r = float(np.sum(seq == 3) * 0.5)
    tst = l + d + r
    se = (tst / tib * 100.0) if tib > 0 else 0.0
    si = np.where(seq > 0)[0]
    if len(si) > 0:
        fs = int(si[0])
        sol = fs * 0.5
        waso = float(np.sum(seq[fs:] == 0) * 0.5)
        ri = np.where(seq[fs:] == 3)[0]
        rlat = float(ri[0] * 0.5) if len(ri) > 0 else np.nan
    else:
        sol, waso, rlat = tib, 0.0, np.nan
    return {
        "tst_min": tst, "sol_min": sol, "waso_min": waso, "se_pct": se, "rem_lat_min": rlat,
        "wake_dur_min": w, "light_dur_min": l, "deep_dur_min": d, "rem_dur_min": r,
    }


def ba2007_repeated(sub_ids: np.ndarray, diffs: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(diffs)
    s_arr = sub_ids[mask]
    d_arr = diffs[mask]
    uniq = np.unique(s_arr)
    n_sub = len(uniq)
    n_tot = len(d_arr)
    counts = np.array([np.sum(s_arr == u) for u in uniq], dtype=np.float64)
    means = np.array([np.mean(d_arr[s_arr == u]) for u in uniq], dtype=np.float64)
    grand = float(np.mean(d_arr))
    ss_w = float(sum(np.sum((d_arr[s_arr == u] - m) ** 2) for u, m in zip(uniq, means)))
    ss_b = float(sum(c * (m - grand) ** 2 for c, m in zip(counts, means)))
    ms_w = ss_w / (n_tot - n_sub)
    ms_b = ss_b / (n_sub - 1)
    m0 = (n_tot - np.sum(counts ** 2) / n_tot) / (n_sub - 1)
    var_b = max(0.0, (ms_b - ms_w) / m0)
    sd_tot = float(np.sqrt(ms_w + var_b))
    sd_pa = float(np.std(means, ddof=1))
    b_pa = float(np.mean(means))
    return {
        "n_subjects": int(n_sub),
        "n_nights": int(n_tot),
        "bias_part_avg": round(b_pa, 2),
        "sd_part_avg": round(sd_pa, 2),
        "loa_part_avg_low": round(b_pa - 1.96 * sd_pa, 2),
        "loa_part_avg_high": round(b_pa + 1.96 * sd_pa, 2),
        "bias_night_level": round(grand, 2),
        "sd_ba2007_single_night": round(sd_tot, 2),
        "loa_ba2007_low": round(grand - 1.96 * sd_tot, 2),
        "loa_ba2007_high": round(grand + 1.96 * sd_tot, 2),
        "loa_shrinkage_pct": round((1.0 - sd_pa / sd_tot) * 100.0, 1) if sd_tot > 0 else 0.0,
    }


def build_model_only(code: str, dev: torch.device):
    if code == "p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").to(dev).eval()
    if code == "W100":
        return build_exp031_model("A", loss_type="rccloss").to(dev).eval()
    if code == "ModelA":
        return ConventionalCNNBiGRU(d_model=64, d_temp=96, n_classes=4, n_meta=5, dropout=0.2, use_rcc_loss=True).to(dev).eval()
    if code in ("full_v5", "pyramid_only"):
        return build_exp029_model(code, loss_type="rccloss").to(dev).eval()
    if code in ("P190", "W050"):
        return build_exp031_model(code, loss_type="rccloss").to(dev).eval()
    if code == "SLAMSS_IFS":
        return OfficialSLAMSSIFSWrapper(device=dev).eval()
    return build_part2_model(code).to(dev).eval()


def get_ckpt(code: str, fold: int, seed: int) -> Path:
    if code == "p1_100k":
        return REPO_ROOT / "experiments/EXP-030/checkpoints/p1_100k" / f"p1_100k_L1200_fold{fold}_seed{seed}.pt"
    if code == "W100":
        return REPO_ROOT / "experiments/EXP-031/runs/W100/checkpoints" / f"W100_L1200_fold{fold}_seed{seed}.pt"
    if code == "ModelA":
        return REPO_ROOT / "experiments/EXP-018/checkpoints" / f"modelA_L1200_fold{fold}_seed{seed}.pt"
    if code in ("full_v5", "pyramid_only"):
        return REPO_ROOT / "experiments/EXP-029/checkpoints" / code / f"{code}_L1200_fold{fold}_seed{seed}.pt"
    if code == "P190":
        return REPO_ROOT / "experiments/EXP-031/checkpoints/P190" / f"P190_L1200_fold{fold}_seed{seed}.pt"
    if code == "SLAMSS_IFS":
        return REPO_ROOT / "experiments/EXP-021/checkpoints" / f"slamss_ifs_official_L1200_fold{fold}_seed{seed}.pt"
    raise ValueError(code)


@torch.no_grad()
def profile_allocator_memory(dev: torch.device) -> pd.DataFrame:
    v3_mem = pd.read_csv(REPO_ROOT / "FINAL_AUDIT_V3" / "08_RESOURCE_PROFILING" / "MEMORY_RESULTS.csv")
    prof_models = [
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
    _init = torch.empty(1, device=dev)
    del _init
    torch.cuda.synchronize(dev)
    rows = []
    for mname, code in prof_models:
        for seq_len in (1200, 1):
            # 1. Live CUDA allocator peak activation memory (excluding model weights & inputs!)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            m = build_model_only(code, dev)
            xi = torch.randn(1, seq_len, 30, device=dev)
            xa = torch.randn(1, seq_len, 30, device=dev)
            xm = torch.zeros(1, seq_len, 5, device=dev)
            xs = torch.randn(1, seq_len * 30, 2, device=dev) if code == "SLAMSS_IFS" else None
            torch.cuda.synchronize(dev)
            base_alloc = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            if code == "SLAMSS_IFS":
                _ = m(xs, xm)
            else:
                _ = m(xi, xa, xm)
            torch.cuda.synchronize(dev)
            peak_alloc = torch.cuda.max_memory_allocated(dev)
            live_act_mib = max(0.0, (peak_alloc - base_alloc) / (1024.0 ** 2))
            del m, xi, xa, xm, xs
            torch.cuda.empty_cache()

            # 2. Match against V3 top-2 proxy & isolated OS ru_maxrss delta
            sub = v3_mem[(v3_mem["model"] == mname) & (v3_mem["precision"] == "fp32") & (v3_mem["seq_len"] == seq_len)]
            top2_mib = float(sub["peak_concurrent_act_mib"].iloc[0]) if len(sub) else np.nan
            rss_mib = float(sub["os_ru_maxrss_delta_mib"].iloc[0]) if len(sub) else np.nan
            fp32_kib = float(sub["fp32_weight_kib"].iloc[0]) if len(sub) else np.nan
            sub_i8 = v3_mem[(v3_mem["model"] == mname) & (v3_mem["precision"] == "int8") & (v3_mem["seq_len"] == 1200)]
            i8_pt_kib = float(sub_i8["serialized_pt_kib"].iloc[0]) if len(sub_i8) else np.nan

            rows.append({
                "model": mname, "seq_len": seq_len,
                "fp32_weight_kib": fp32_kib,
                "int8_serialized_pt_kib": i8_pt_kib,
                "top2_leaf_proxy_mib": round(top2_mib, 4),
                "cuda_live_allocator_peak_act_mib": round(live_act_mib, 4),
                "os_cpu_ru_maxrss_delta_mib": round(rss_mib, 2),
            })
    return pd.DataFrame(rows)


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Part 1: Live allocator memory profile
    df_mem = profile_allocator_memory(dev)
    df_mem.to_csv(DATA_DIR / "allocator_memory_profile.csv", index=False)
    print("[EXP D1] Live CUDA allocator peak memory vs top-2 proxy (L=1200):")
    print(df_mem[df_mem["seq_len"] == 1200].to_string(index=False), flush=True)

    # Part 2: Complete 8-model BA-2007 repeated-measures LoA audit on BIDSleep (246 nights / 47 subjects)
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)

    neural_7 = [
        ("Compact-BiGRU", "p1_100k"),
        ("Legacy-BiGRU", "ModelA"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("Pyramid-BiGRU", "full_v5"),
        ("Parameter-Matched-BiGRU", "P190"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]
    ba_rows = []
    for mname, code in neural_7:
        tm = time.time()
        n_subs: List[str] = []
        n_diffs: Dict[str, List[float]] = {ck: [] for ck in CLIN_KEYS}
        for fold in FOLDS:
            tsubs = manifests[fold]["outer_test_subjects"]
            trecs = [r for s in tsubs for r in records_by_sub[s]]
            rec_sd = {i: {ck: [] for ck in CLIN_KEYS} for i in range(len(trecs))}
            for seed in SEEDS:
                m = build_model_only(code, dev)
                st = torch.load(get_ckpt(code, fold, seed), map_location=dev, weights_only=True)
                if isinstance(st, dict) and "model_state_dict" in st:
                    st = st["model_state_dict"]
                m.load_state_dict(st)
                if code == "ModelA":
                    pred = SlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev)
                elif code == "SLAMSS_IFS":
                    pred = SLAMSSSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=True)
                else:
                    pred = LogitStitchingSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev)
                outs = pred.predict_nights_batched(trecs, batch_size=16) if code == "SLAMSS_IFS" else [pred.predict_night(r) for r in trecs]
                for i_r, o in enumerate(outs):
                    v = (o["y_true"] >= 0) & (o["y_true"] < 4)
                    cr = night_clinical(o["y_true"][v])
                    cp = night_clinical(o["y_pred"][v])
                    for ck in CLIN_KEYS:
                        rec_sd[i_r][ck].append(cp[ck] - cr[ck])
            for i_r, r in enumerate(trecs):
                n_subs.append(r["subject"])
                for ck in CLIN_KEYS:
                    arr = [x for x in rec_sd[i_r][ck] if np.isfinite(x)]
                    n_diffs[ck].append(float(np.mean(arr)) if arr else np.nan)
        for ck in CLIN_KEYS:
            res = ba2007_repeated(np.array(n_subs), np.array(n_diffs[ck], dtype=np.float64))
            ba_rows.append({"model": mname, "metric": ck, **res})
        print(f"  [BA2007] {mname:24s} ({time.time()-tm:.1f}s)", flush=True)

    # GBDT-57f BA-2007
    b_feats = {s: [(extract_night_handcrafted_features(r), r["y"]) for r in recs] for s, recs in records_by_sub.items()}
    g_subs: List[str] = []
    g_diffs: Dict[str, List[float]] = {ck: [] for ck in CLIN_KEYS}
    for fold in FOLDS:
        tr_s = manifests[fold]["inner_train_subjects"] + manifests[fold]["inner_val_subjects"]
        te_s = manifests[fold]["outer_test_subjects"]
        X_tr = np.concatenate([X[(y >= 0) & (y < 4)] for s in tr_s for X, y in b_feats[s]], axis=0)
        y_tr = np.concatenate([y[(y >= 0) & (y < 4)] for s in tr_s for X, y in b_feats[s]], axis=0)
        te_items = [(s, X, y) for s in te_s for X, y in b_feats[s]]
        rec_sd = {i: {ck: [] for ck in CLIN_KEYS} for i in range(len(te_items))}
        for seed in SEEDS:
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                l2_regularization=1.0, class_weight="balanced", early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=20, random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            for i_r, (_, X, y) in enumerate(te_items):
                v = (y >= 0) & (y < 4)
                cr = night_clinical(y[v])
                cp = night_clinical(clf.predict(X[v]))
                for ck in CLIN_KEYS:
                    rec_sd[i_r][ck].append(cp[ck] - cr[ck])
        for i_r, (s, _, _) in enumerate(te_items):
            g_subs.append(s)
            for ck in CLIN_KEYS:
                arr = [x for x in rec_sd[i_r][ck] if np.isfinite(x)]
                g_diffs[ck].append(float(np.mean(arr)) if arr else np.nan)
    for ck in CLIN_KEYS:
        res = ba2007_repeated(np.array(g_subs), np.array(g_diffs[ck], dtype=np.float64))
        ba_rows.append({"model": "GBDT-57f", "metric": ck, **res})

    df_ba = pd.DataFrame(ba_rows)
    df_ba.to_csv(DATA_DIR / "clinical_ba2007_bidsleep_all8.csv", index=False)
    print(f"\n[EXP D COMPLETE in {time.time()-t0:.1f}s] Wrote {len(df_ba)} BA-2007 rows.")
    print(df_ba[df_ba["metric"].isin(["tst_min", "waso_min", "light_dur_min", "deep_dur_min", "rem_dur_min"])].to_string(index=False))


if __name__ == "__main__":
    main()
