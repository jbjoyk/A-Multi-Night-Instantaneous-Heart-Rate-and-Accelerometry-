#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Experiment B:
1. Forensic causal dissection of SleepAccel subject 7749105 (original 960-ep with 825-ep zero tail
   vs. truncated 135-ep active prefix) across 6 primary neural models.
2. Controlled synthetic sensor-dropout stress curves across N=47 BIDSleep and n=25 SleepAccel
   for Compact-BiGRU, Baseline-BiGRU, Pyramid-Only-BiGRU, and SLAMSS-IFS under 3 dropout regimes:
     - joint_tail_zero: 0%, 25%, 50%, 75%, 86.4% tail zero-fill (scored on untouched active prefix)
     - accel_mid_zero:  0%, 25%, 50%, 75%, 100% centered accelerometry block zero-fill (all valid epochs)
     - ihr_mid_zero:    0%, 25%, 50%, 75%, 100% centered IHR block zero-fill (all valid epochs)

Outputs:
  - FINAL_AUDIT_V4/DATA/dropout_7749105_forensics.json
  - FINAL_AUDIT_V4/DATA/dropout_stress_results.csv
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import torch

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
DATA_DIR = V4_ROOT / "DATA"
DATA_DIR.mkdir(parents=True, exist_ok=True)

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-018",
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-027",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-030",
    REPO_ROOT / "experiments" / "EXP-031",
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
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]


def build_and_load(code: str, fold: int, seed: int, dev: torch.device):
    if code == "p1_100k":
        m = build_exp030_model("p1_100k", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-030/checkpoints/p1_100k" / f"p1_100k_L1200_fold{fold}_seed{seed}.pt"
    elif code == "W100":
        m = build_exp031_model("A", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-031/runs/W100/checkpoints" / f"W100_L1200_fold{fold}_seed{seed}.pt"
    elif code == "pyramid_only":
        m = build_exp029_model("pyramid_only", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-029/checkpoints/pyramid_only" / f"pyramid_only_L1200_fold{fold}_seed{seed}.pt"
    elif code == "P190":
        m = build_exp031_model("P190", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-031/checkpoints/P190" / f"P190_L1200_fold{fold}_seed{seed}.pt"
    elif code == "ModelA":
        m = ConventionalCNNBiGRU(d_model=64, d_temp=96, n_classes=4, n_meta=5, dropout=0.2, use_rcc_loss=True).to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-018/checkpoints" / f"modelA_L1200_fold{fold}_seed{seed}.pt"
    elif code == "SLAMSS_IFS":
        m = OfficialSLAMSSIFSWrapper(device=dev).eval()
        ck = REPO_ROOT / "experiments/EXP-021/checkpoints" / f"slamss_ifs_official_L1200_fold{fold}_seed{seed}.pt"
    else:
        raise ValueError(code)
    st = torch.load(ck, map_location=dev, weights_only=True)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    m.load_state_dict(st)
    m.eval()
    if code == "ModelA":
        pred = SlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev)
    elif code == "SLAMSS_IFS":
        pred = SLAMSSSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=(dev.type == "cuda"))
    else:
        pred = LogitStitchingSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev)
    return pred


def corrupt_record(rec: Dict[str, Any], mode: str, frac: float) -> Tuple[Dict[str, Any], np.ndarray]:
    """Return corrupted shallow copy and boolean mask of epochs to score."""
    r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in rec.items()}
    T = len(r["y"])
    valid_orig = (r["y"] >= 0) & (r["y"] < 4)
    if frac <= 0.0:
        return r, valid_orig

    if mode == "joint_tail_zero":
        keep = max(10, int(round(T * (1.0 - frac))))
        r["ihr"][keep:] = 0.0
        r["accel"][keep:] = 0.0
        score_mask = valid_orig.copy()
        score_mask[keep:] = False
        return r, score_mask

    # Centered contiguous block dropout on single modality
    drop_len = int(round(T * frac))
    start = max(0, (T - drop_len) // 2)
    end = min(T, start + drop_len)
    if mode == "accel_mid_zero":
        r["accel"][start:end] = 0.0
    elif mode == "ihr_mid_zero":
        r["ihr"][start:end] = 0.0
    else:
        raise ValueError(mode)
    return r, valid_orig


def score_3class_or_4class(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
    v = (yt >= 0) & (yt < 4)
    y_t, y_p = yt[v].astype(np.int64), yp[v].astype(np.int64)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3])
    per_f1 = f1_score(y_t, y_p, labels=[0, 1, 2, 3], average=None, zero_division=0)
    present = [c for c in range(4) if np.sum(y_t == c) > 0]
    f1_present = float(np.mean([per_f1[c] for c in present])) * 100.0
    return {
        "n_valid": int(len(y_t)),
        "macro_f1_4class_pct": round(float(np.mean(per_f1)) * 100.0, 2),
        "macro_f1_present_classes_pct": round(f1_present, 2),
        "accuracy_pct": round(float(accuracy_score(y_t, y_p)) * 100.0, 2),
        "kappa": round(float(cohen_kappa_score(y_t, y_p, labels=[0, 1, 2, 3])), 4),
        "true_counts": [int(np.sum(y_t == c)) for c in range(4)],
        "pred_counts": [int(np.sum(y_p == c)) for c in range(4)],
        "per_stage_f1_pct": [round(float(x) * 100.0, 2) for x in per_f1],
        "cm": cm.tolist(),
    }


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    sa_all = load_preprocessed_sleepaccel(
        str(REPO_ROOT / "experiments" / "EXP-027" / "cache" / "preprocessed"), qc_only=False
    )
    sa_25 = [r for r in sa_all if r["qc_pass"]]
    r77 = [r for r in sa_all if r["subject"] == "7749105"][0]
    r77_trunc = {k: (v[:135].copy() if isinstance(v, np.ndarray) else v) for k, v in r77.items()}

    # --- PART B1: Forensic Dissection of 7749105 (Original 960 ep vs Tail-Truncated 135 ep) ---
    forensic_models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("Parameter-Matched-BiGRU", "P190"),
        ("Legacy-BiGRU", "ModelA"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]
    forensics: Dict[str, Any] = {
        "subject": "7749105",
        "original_len": int(len(r77["y"])),
        "active_prefix_len": 135,
        "zero_tail_len": int(len(r77["y"]) - 135),
        "n_valid_labels": int(np.sum((r77["y"] >= 0) & (r77["y"] < 4))),
        "true_stage_counts_W_L_D_R": [int(np.sum(r77["y"] == c)) for c in range(4)],
        "models": {},
    }
    for mname, code in forensic_models:
        p_orig_list, p_trunc_list = [], []
        for fold in FOLDS:
            for seed in SEEDS:
                pred = build_and_load(code, fold, seed, dev)
                if code == "SLAMSS_IFS":
                    o1 = pred.predict_nights_batched([r77], batch_size=1)[0]
                    o2 = pred.predict_nights_batched([r77_trunc], batch_size=1)[0]
                else:
                    o1 = pred.predict_night(r77)
                    o2 = pred.predict_night(r77_trunc)
                p_orig_list.append(o1["probs"].astype(np.float32))
                p_trunc_list.append(o2["probs"].astype(np.float32))
        ep_orig = np.argmax(np.mean(p_orig_list, axis=0), axis=-1)
        ep_trunc = np.argmax(np.mean(p_trunc_list, axis=0), axis=-1)
        forensics["models"][mname] = {
            "original_960ep_with_zero_tail": score_3class_or_4class(r77["y"], ep_orig),
            "truncated_135ep_no_zero_tail": score_3class_or_4class(r77_trunc["y"], ep_trunc),
        }
        mo = forensics["models"][mname]["original_960ep_with_zero_tail"]
        mt = forensics["models"][mname]["truncated_135ep_no_zero_tail"]
        print(
            f"  [7749105] {mname:24s} | Orig(960): F1={mo['macro_f1_4class_pct']:5.2f}% Acc={mo['accuracy_pct']:5.2f}% Pred={mo['pred_counts']}"
            f" | Trunc(135): F1={mt['macro_f1_4class_pct']:5.2f}% Acc={mt['accuracy_pct']:5.2f}% Pred={mt['pred_counts']}",
            flush=True,
        )
    (DATA_DIR / "dropout_7749105_forensics.json").write_text(json.dumps(forensics, indent=2), encoding="utf-8")

    # --- PART B2: Controlled Synthetic Dropout Stress Curves (4 Models x 3 Regimes x 2 Cohorts) ---
    stress_models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]
    regimes = [
        ("joint_tail_zero", [0.0, 0.25, 0.50, 0.75, 0.864]),
        ("accel_mid_zero", [0.0, 0.25, 0.50, 0.75, 1.00]),
        ("ihr_mid_zero", [0.0, 0.25, 0.50, 0.75, 1.00]),
    ]

    # Pre-build corrupted datasets once for speed & determinism
    sa_corrupt = {}
    b_corrupt = {}
    for mode, fracs in regimes:
        for fr in fracs:
            sa_corrupt[(mode, fr)] = [corrupt_record(r, mode, fr) for r in sa_25]
            b_corrupt[(mode, fr)] = {
                s: [corrupt_record(r, mode, fr) for r in recs] for s, recs in records_by_sub.items()
            }

    stress_rows = []
    for mname, code in stress_models:
        tm = time.time()
        # Storage: (mode, fr) -> bidsleep sub_seed_f1 & sleepaccel probs
        b_sub_seed: Dict[Any, Dict[str, List[float]]] = {(m, fr): {} for m, fs in regimes for fr in fs}
        b_sub_seed_w: Dict[Any, Dict[str, List[float]]] = {(m, fr): {} for m, fs in regimes for fr in fs}
        b_sub_seed_r: Dict[Any, Dict[str, List[float]]] = {(m, fr): {} for m, fs in regimes for fr in fs}
        sa_probs_all: Dict[Any, Dict[str, List[np.ndarray]]] = {
            (m, fr): {r["subject"]: [] for r in sa_25} for m, fs in regimes for fr in fs
        }

        for fold in FOLDS:
            tsubs = manifests[fold]["outer_test_subjects"]
            for seed in SEEDS:
                pred = build_and_load(code, fold, seed, dev)
                for mode, fracs in regimes:
                    for fr in fracs:
                        # BIDSleep fold test
                        pairs = [(s, cr, sm) for s in tsubs for (cr, sm) in b_corrupt[(mode, fr)][s]]
                        recs_in = [x[1] for x in pairs]
                        if code == "SLAMSS_IFS":
                            outs = pred.predict_nights_batched(recs_in, batch_size=16)
                        else:
                            outs = [pred.predict_night(r) for r in recs_in]
                        by_t, by_p = {}, {}
                        for (s, _, sm), o in zip(pairs, outs):
                            by_t.setdefault(s, []).append(o["y_true"][sm])
                            by_p.setdefault(s, []).append(o["y_pred"][sm])
                        for s in tsubs:
                            yt, yp = np.concatenate(by_t[s]), np.concatenate(by_p[s])
                            if len(yt) > 0:
                                pf1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
                                b_sub_seed[(mode, fr)].setdefault(s, []).append(float(np.mean(pf1)) * 100.0)
                                b_sub_seed_w[(mode, fr)].setdefault(s, []).append(float(pf1[0]) * 100.0)
                                b_sub_seed_r[(mode, fr)].setdefault(s, []).append(float(pf1[3]) * 100.0)

                        # SleepAccel n=25
                        sa_pairs = sa_corrupt[(mode, fr)]
                        sa_in = [x[0] for x in sa_pairs]
                        if code == "SLAMSS_IFS":
                            outs_s = pred.predict_nights_batched(sa_in, batch_size=16)
                        else:
                            outs_s = [pred.predict_night(r) for r in sa_in]
                        for (cr, _), o in zip(sa_pairs, outs_s):
                            sa_probs_all[(mode, fr)][cr["subject"]].append(o["probs"].astype(np.float32))

        # Aggregate per (mode, fr)
        for mode, fracs in regimes:
            base_b = None
            base_s = None
            for fr in fracs:
                subs_47 = sorted(b_sub_seed[(mode, fr)].keys())
                vb = np.array([np.mean(b_sub_seed[(mode, fr)][s]) for s in subs_47])
                vw = np.array([np.mean(b_sub_seed_w[(mode, fr)][s]) for s in subs_47])
                vr = np.array([np.mean(b_sub_seed_r[(mode, fr)][s]) for s in subs_47])
                if fr == 0.0:
                    base_b = vb.copy()
                stress_rows.append({
                    "model": mname, "cohort": "BIDSleep_N47", "regime": mode, "dropout_frac": fr,
                    "macro_f1_mean": round(float(np.mean(vb)), 2),
                    "macro_f1_sd": round(float(np.std(vb, ddof=1)), 2),
                    "delta_vs_0pct_pp": round(float(np.mean(vb - base_b)), 2),
                    "wake_f1_mean": round(float(np.mean(vw)), 2),
                    "rem_f1_mean": round(float(np.mean(vr)), 2),
                })

                # SleepAccel n=25 ensemble
                vs, vsw, vsr = [], [], []
                for cr, sm in sa_corrupt[(mode, fr)]:
                    s = cr["subject"]
                    ep = np.argmax(np.mean(sa_probs_all[(mode, fr)][s], axis=0), axis=-1)
                    yt, yp = cr["y"][sm], ep[sm]
                    pf1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
                    vs.append(float(np.mean(pf1)) * 100.0)
                    vsw.append(float(pf1[0]) * 100.0)
                    vsr.append(float(pf1[3]) * 100.0)
                vs = np.array(vs)
                if fr == 0.0:
                    base_s = vs.copy()
                stress_rows.append({
                    "model": mname, "cohort": "SleepAccel_n25_Ens", "regime": mode, "dropout_frac": fr,
                    "macro_f1_mean": round(float(np.mean(vs)), 2),
                    "macro_f1_sd": round(float(np.std(vs, ddof=1)), 2),
                    "delta_vs_0pct_pp": round(float(np.mean(vs - base_s)), 2),
                    "wake_f1_mean": round(float(np.mean(vsw)), 2),
                    "rem_f1_mean": round(float(np.mean(vsr)), 2),
                })
        print(f"  [STRESS] Completed {mname} in {time.time()-tm:.1f}s", flush=True)

    df_st = pd.DataFrame(stress_rows)
    df_st.to_csv(DATA_DIR / "dropout_stress_results.csv", index=False)
    print(f"\n[EXP B COMPLETE in {time.time()-t0:.1f}s] Saved {len(df_st)} rows to dropout_stress_results.csv")
    print(df_st[df_st["dropout_frac"].isin([0.0, 0.50, 0.75, 0.864, 1.0])].to_string(index=False))


if __name__ == "__main__":
    main()
