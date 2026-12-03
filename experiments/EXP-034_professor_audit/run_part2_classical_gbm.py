#!/usr/bin/env python3
"""
EXP-034 Professor Audit — PART 2 (Task 7): Classical Feature-Based Baseline
(HistGradientBoostingClassifier — LightGBM-equivalent Histogram GBDT on Handcrafted Epoch Features)
File: experiments/EXP-034_professor_audit/run_part2_classical_gbm.py

Features per 30-s epoch (strictly circadian-neutralized, matching neural models):
  - IHR (30 samples/epoch): mean, std, min, max, median, IQR (Q75-Q25), linear slope
  - ACC magnitude (30 samples/epoch): mean, std, min, max, IQR, energy (mean(x^2)), log1p(energy)
  - Rolling 5-min (10-epoch centered) & 15-min (30-epoch centered) context windows:
    rolling mean, std, min, max, and (value - rolling_mean) for [ihr_mean, ihr_std, acc_mean, acc_energy]
  - Plus sampling-rate metadata (freq)

Evaluated on:
  - BIDSleep 5-fold CV (review_package/fold_manifests.csv, N=47, 3 seeds: 42, 123, 2024)
  - SleepAccel v1.0.0 strictly zero-shot (n=25 QC-clean & N=31 all; mean_single_model & prob_ensemble)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d, maximum_filter1d, minimum_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-027"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_tsk08_paired_benchmark import participant_bootstrap_ci  # noqa: E402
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


def extract_night_handcrafted_features(rec: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Extracts handcrafted epoch + rolling 5-min/15-min context features for one night.
    Input rec has 'ihr' (T, 30), 'accel' (T, 30), 'freq' (T, 1).
    Returns float32 array of shape (T, n_features).
    """
    ihr = np.asarray(rec["ihr"], dtype=np.float32)    # (T, 30)
    acc = np.asarray(rec["accel"], dtype=np.float32)  # (T, 30)
    freq = np.asarray(rec["freq"], dtype=np.float32).reshape(-1)  # (T,)
    T, L = ihr.shape

    # Linear slope across 30s epoch
    t_ax = np.linspace(-1.0, 1.0, L, dtype=np.float32)
    t_var = float(np.mean(t_ax ** 2))
    ihr_mean = np.mean(ihr, axis=1)
    ihr_std = np.std(ihr, axis=1)
    ihr_min = np.min(ihr, axis=1)
    ihr_max = np.max(ihr, axis=1)
    ihr_med = np.median(ihr, axis=1)
    ihr_q75, ihr_q25 = np.percentile(ihr, [75, 25], axis=1)
    ihr_iqr = ihr_q75 - ihr_q25
    ihr_slope = np.mean((ihr - ihr_mean[:, None]) * t_ax[None, :], axis=1) / t_var

    acc_mean = np.mean(acc, axis=1)
    acc_std = np.std(acc, axis=1)
    acc_min = np.min(acc, axis=1)
    acc_max = np.max(acc, axis=1)
    acc_q75, acc_q25 = np.percentile(acc, [75, 25], axis=1)
    acc_iqr = acc_q75 - acc_q25
    acc_energy = np.mean(acc ** 2, axis=1)
    acc_log_energy = np.log1p(np.maximum(acc_energy, 0.0))

    # Night-level relative normalization (z-score within night, causal-free matching full-night BiGRU)
    ihr_night_z = (ihr_mean - np.mean(ihr_mean)) / (np.std(ihr_mean) + 1e-6)
    acc_night_z = (acc_mean - np.mean(acc_mean)) / (np.std(acc_mean) + 1e-6)

    base_feats = [
        ihr_mean, ihr_std, ihr_min, ihr_max, ihr_med, ihr_iqr, ihr_slope, ihr_night_z,
        acc_mean, acc_std, acc_min, acc_max, acc_iqr, acc_energy, acc_log_energy, acc_night_z,
        freq,
    ]

    # Rolling 5-min (10-epoch) & 15-min (30-epoch) context windows on 4 core channels
    core_channels = [ihr_mean, ihr_std, acc_mean, acc_energy]
    ctx_feats: List[np.ndarray] = []
    for win in [10, 30]:
        for ch in core_channels:
            c = ch.astype(np.float64)
            rmean = uniform_filter1d(c, size=win, mode="nearest")
            rmean_sq = uniform_filter1d(c * c, size=win, mode="nearest")
            rstd = np.sqrt(np.maximum(rmean_sq - rmean * rmean, 0.0))
            rmin = minimum_filter1d(c, size=win, mode="nearest")
            rmax = maximum_filter1d(c, size=win, mode="nearest")
            rdiff = c - rmean
            ctx_feats.extend([
                rmean.astype(np.float32),
                rstd.astype(np.float32),
                rmin.astype(np.float32),
                rmax.astype(np.float32),
                rdiff.astype(np.float32),
            ])

    X = np.stack(base_feats + ctx_feats, axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    valid = (y_true >= 0) & (y_true < 4)
    yt = y_true[valid].astype(np.int64)
    yp = y_pred[valid].astype(np.int64)
    per_f1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return {
        "macro_f1": float(np.mean(per_f1)),
        "accuracy": float(accuracy_score(yt, yp)),
        "kappa": float(cohen_kappa_score(yt, yp, labels=[0, 1, 2, 3])),
        "f1_wake": float(per_f1[0]),
        "f1_light": float(per_f1[1]),
        "f1_deep": float(per_f1[2]),
        "f1_rem": float(per_f1[3]),
        "cm": confusion_matrix(yt, yp, labels=[0, 1, 2, 3]),
    }


def main() -> None:
    t0 = time.time()
    print("[TASK 7] Extracting handcrafted features for BIDSleep & SleepAccel...", flush=True)
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)

    # Pre-extract features
    b_feats: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for sub, recs in records_by_sub.items():
        b_feats[sub] = [(extract_night_handcrafted_features(r), r["y"]) for r in recs]

    sa_feats: Dict[str, Tuple[np.ndarray, np.ndarray, bool]] = {}
    for r in sa_records:
        sa_feats[r["subject"]] = (extract_night_handcrafted_features(r), r["y"], bool(r["qc_pass"]))

    n_features = next(iter(b_feats.values()))[0][0].shape[1]
    print(f"[TASK 7] Extracted {n_features} features/epoch across {len(b_feats)} BIDSleep & {len(sa_feats)} SleepAccel subjects.", flush=True)

    b_sub_seed_metrics: Dict[str, List[Dict[str, float]]] = {}
    b_cm_total = np.zeros((4, 4), dtype=np.int64)
    sa_probs: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_records}

    for fold in FOLDS:
        tr_subs = manifests[fold]["inner_train_subjects"]
        va_subs = manifests[fold]["inner_val_subjects"]
        te_subs = manifests[fold]["outer_test_subjects"]

        X_tr_list, y_tr_list = [], []
        for s in tr_subs + va_subs:
            for X, y in b_feats[s]:
                v = (y >= 0) & (y < 4)
                X_tr_list.append(X[v])
                y_tr_list.append(y[v])
        X_tr = np.concatenate(X_tr_list, axis=0)
        y_tr = np.concatenate(y_tr_list, axis=0)

        for seed in SEEDS:
            ts = time.time()
            clf = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                l2_regularization=1.0,
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                random_state=seed,
            )
            clf.fit(X_tr, y_tr)

            # Outer test BIDSleep
            for s in te_subs:
                yt_list, yp_list = [], []
                for X, y in b_feats[s]:
                    yp = clf.predict(X)
                    yt_list.append(y)
                    yp_list.append(yp)
                m = compute_metrics(np.concatenate(yt_list), np.concatenate(yp_list))
                b_cm_total += m["cm"]
                b_sub_seed_metrics.setdefault(s, []).append({k: v for k, v in m.items() if k != "cm"})

            # Zero-shot SleepAccel
            for sub, (X_sa, _, _) in sa_feats.items():
                sa_probs[sub].append(clf.predict_proba(X_sa).astype(np.float32))

            print(f"  [GBM F{fold} S{seed}] fit+eval done in {time.time()-ts:.1f}s (n_iter={clf.n_iter_})", flush=True)

    # Aggregate BIDSleep (N=47)
    subs_47 = sorted(b_sub_seed_metrics.keys())
    mkeys = ["macro_f1", "accuracy", "kappa", "f1_wake", "f1_light", "f1_deep", "f1_rem"]
    b_sub_means = {
        s: {k: float(np.mean([r[k] for r in b_sub_seed_metrics[s]])) for k in mkeys}
        for s in subs_47
    }
    b_summary = {}
    for k in mkeys:
        vals = np.array([b_sub_means[s][k] for s in subs_47])
        scale = 1.0 if k == "kappa" else 100.0
        ci_lo, ci_hi = participant_bootstrap_ci(vals * scale, n_boot=10000, alpha=0.05, seed=42)
        b_summary[k] = {
            "mean": float(np.mean(vals) * scale),
            "sd": float(np.std(vals, ddof=1) * scale),
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
        }

    # Aggregate SleepAccel
    sa_summary = {}
    for cohort_name, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        c_subs = sorted([s for s, (_, _, qp) in sa_feats.items() if (not qc_only) or qp])
        sa_summary[cohort_name] = {"n_subjects": len(c_subs)}
        for eval_mode in ["mean_single_model", "prob_ensemble"]:
            sub_m = {}
            for s in c_subs:
                _, yt, _ = sa_feats[s]
                p_stack = np.stack(sa_probs[s], axis=0)
                if eval_mode == "mean_single_model":
                    preds = np.argmax(p_stack, axis=-1)
                    ms = [compute_metrics(yt, preds[c]) for c in range(p_stack.shape[0])]
                    sub_m[s] = {k: float(np.mean([x[k] for x in ms])) for k in mkeys}
                else:
                    ep = np.argmax(np.mean(p_stack, axis=0), axis=-1)
                    m = compute_metrics(yt, ep)
                    sub_m[s] = {k: float(m[k]) for k in mkeys}
            mode_out = {}
            for k in mkeys:
                vals = np.array([sub_m[s][k] for s in c_subs])
                scale = 1.0 if k == "kappa" else 100.0
                ci_lo, ci_hi = participant_bootstrap_ci(vals * scale, n_boot=10000, alpha=0.05, seed=42)
                mode_out[k] = {
                    "mean": float(np.mean(vals) * scale),
                    "sd": float(np.std(vals, ddof=1) * scale),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                }
            sa_summary[cohort_name][eval_mode] = {
                "subject_mean_metrics": mode_out,
                "subject_macro_f1": {s: sub_m[s]["macro_f1"] for s in c_subs},
            }

    out = {
        "model": "HistGradientBoostingClassifier (LightGBM-equivalent)",
        "n_features": n_features,
        "elapsed_sec": float(time.time() - t0),
        "bidsleep_N47": {
            "n_subjects": len(subs_47),
            "subject_mean_metrics": b_summary,
            "subject_macro_f1": {s: b_sub_means[s]["macro_f1"] for s in subs_47},
            "cm_counts_3seed_sum": b_cm_total.tolist(),
        },
        "sleepaccel": sa_summary,
    }
    out_path = os.path.join(OUT_DIR, "part2_task7_classical_gbm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"[TASK 7 DONE in {time.time()-t0:.1f}s] BIDSleep F1={b_summary['macro_f1']['mean']:.2f}% ± {b_summary['macro_f1']['sd']:.2f}% | "
        f"SA(n=25) {sa_summary['qc_clean_n25']['mean_single_model']['subject_mean_metrics']['macro_f1']['mean']:.2f}% / "
        f"{sa_summary['qc_clean_n25']['prob_ensemble']['subject_mean_metrics']['macro_f1']['mean']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
