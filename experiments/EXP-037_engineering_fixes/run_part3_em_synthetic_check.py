#!/usr/bin/env python3
"""
EXP-037 Part 3 — Synthetic Pure Label-Shift Sanity Check for Saerens EM
File: experiments/EXP-037_engineering_fixes/run_part3_em_synthetic_check.py

Constructs a pure synthetic label-shift test on BIDSleep OOF predictions by
resampling within each true class to match SleepAccel's [8.24%, 57.74%, 11.08%, 22.94%]
class prior without altering sensor distributions P(x | y).

Uses each fold's training-fold class prior (inner_train_subjects, and also reports
outer_train_subjects sensitivity) as pi_src, and runs the exact Saerens EM implementation
from FINAL_AUDIT_V4/EXPERIMENTS/03_calibration_and_clinical_remediation.py on BOTH:
  1. Raw OOF probabilities
  2. Inner-val temperature-scaled OOF probabilities

Saves results to:
  - experiments/EXP-037_engineering_fixes/em_synthetic_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import optimize
from sklearn.metrics import accuracy_score, f1_score
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-030",
    REPO_ROOT / "experiments" / "EXP-031",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]
TARGET_PRIOR = np.array([0.0824, 0.5774, 0.1108, 0.2294], dtype=np.float64)
assert abs(TARGET_PRIOR.sum() - 1.0) < 1e-12
SYN_N_PER_FOLD = 20_000
RESAMPLE_SEED = 2026037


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
    if code == "SLAMSS_IFS":
        return SLAMSSSlidingWindowPredictor(
            model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=(dev.type == "cuda")
        )
    return LogitStitchingSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def probs_to_logprobs(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-7, 1.0))


def fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    lp = probs_to_logprobs(probs)

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        q = softmax_np(lp / t)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0))))

    res = optimize.minimize_scalar(nll, bounds=(math.log(0.25), math.log(5.0)), method="bounded")
    return float(math.exp(res.x))


def saerens_em(
    probs: np.ndarray,
    pi_src: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Exact Saerens et al. (2002) EM from FINAL_AUDIT_V4/EXPERIMENTS/03_calibration_and_clinical_remediation.py."""
    pi_t = pi_src.copy()
    p = np.clip(probs, 1e-7, 1.0)
    n_iters = 0
    for it in range(1, max_iter + 1):
        n_iters = it
        ratio = np.clip(pi_t / np.clip(pi_src, 1e-7, 1.0), 1e-4, 1e4)
        q = p * ratio[None, :]
        q /= np.sum(q, axis=1, keepdims=True)
        pi_new = np.mean(q, axis=0)
        if np.max(np.abs(pi_new - pi_t)) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new
    ratio = np.clip(pi_t / np.clip(pi_src, 1e-7, 1.0), 1e-4, 1e4)
    q = p * ratio[None, :]
    q /= np.sum(q, axis=1, keepdims=True)
    return q, pi_t, n_iters


def eval_probs(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    p = np.clip(probs, 1e-12, 1.0)
    pred = np.argmax(p, axis=1)
    nll = float(-np.mean(np.log(p[np.arange(len(y)), y])))
    oh = np.eye(4)[y]
    brier = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    conf = np.max(p, axis=1)
    acc_vec = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc_vec[m])) - float(np.mean(conf[m])))
    mf1 = float(f1_score(y, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)) * 100.0
    acc = float(accuracy_score(y, pred)) * 100.0
    return {"macro_f1_pct": mf1, "accuracy_pct": acc, "nll": nll, "brier": brier, "ece": ece}


def resample_pure_label_shift(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    y: np.ndarray,
    target_prior: np.ndarray,
    n_total: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure synthetic label shift: resample epochs with replacement strictly within each true class c
    to match target_prior without altering sensor-conditional distributions P(x | y=c).
    """
    counts = np.floor(target_prior * n_total).astype(np.int64)
    # Assign remainder to largest class so sum == n_total
    counts[np.argmax(target_prior)] += n_total - int(counts.sum())

    idx_chunks = []
    for c in range(4):
        c_idx = np.flatnonzero(y == c)
        assert len(c_idx) > 0, f"Class {c} absent in OOF fold!"
        sampled = rng.choice(c_idx, size=int(counts[c]), replace=True)
        idx_chunks.append(sampled)
    all_idx = np.concatenate(idx_chunks, axis=0)
    realized_prior = np.array([np.mean(y[all_idx] == c) for c in range(4)], dtype=np.float64)
    return probs_raw[all_idx], probs_cal[all_idx], y[all_idx], realized_prior


def compute_class_prior(records_by_sub: Dict[str, List[Dict[str, Any]]], subjects: List[str]) -> np.ndarray:
    ys = np.concatenate([
        r["y"][(r["y"] >= 0) & (r["y"] < 4)]
        for s in subjects
        for r in records_by_sub[s]
    ])
    return np.array([np.mean(ys == c) for c in range(4)], dtype=np.float64)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:1")
    args = parser.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[EXP-037 Part 3] Device: {dev}", flush=True)

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)

    # Precompute per-fold training priors (inner_train_subjects = exact training fold)
    fold_pi_src_inner: Dict[int, np.ndarray] = {}
    fold_pi_src_outer: Dict[int, np.ndarray] = {}
    for fold in FOLDS:
        fold_pi_src_inner[fold] = compute_class_prior(records_by_sub, manifests[fold]["inner_train_subjects"])
        fold_pi_src_outer[fold] = compute_class_prior(records_by_sub, manifests[fold]["outer_train_subjects"])

    models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]

    results: Dict[str, Any] = {
        "experiment": "EXP-037 Part 3 — Synthetic Pure Label-Shift Sanity Check for Saerens EM",
        "target_prior_sleepaccel": [round(float(x), 4) for x in TARGET_PRIOR],
        "stage_order": ["Wake", "Light", "Deep", "REM"],
        "source_prior_definition": "Per-fold training-fold class prior (inner_train_subjects; outer_train_subjects sensitivity also checked)",
        "n_resampled_epochs_per_fold_seed": SYN_N_PER_FOLD,
        "resample_rng_seed": RESAMPLE_SEED,
        "scientific_interpretation_caveat": (
            "Passing this synthetic pure label-shift check makes a basic Saerens EM implementation bug "
            "much less likely, WITHOUT proving that conditional shift P(x|y) caused the SleepAccel EM failure "
            "(other factors such as miscalibration under domain shift, temporal dependence, or device/PSG "
            "differences may also contribute)."
        ),
        "per_fold_training_priors_inner_train": {
            f"fold{f}": [round(float(x), 4) for x in fold_pi_src_inner[f]] for f in FOLDS
        },
        "models": {},
    }

    for mname, code in models:
        tm = time.time()
        run_records: List[Dict[str, Any]] = []
        temps: List[float] = []

        for fold in FOLDS:
            vsubs = manifests[fold]["inner_val_subjects"]
            tsubs = manifests[fold]["outer_test_subjects"]
            vrecs = [r for s in vsubs for r in records_by_sub[s]]
            trecs = [r for s in tsubs for r in records_by_sub[s]]
            pi_src_fold = fold_pi_src_inner[fold]

            for seed in SEEDS:
                pred = build_and_load(code, fold, seed, dev)

                # 1. Fit inner-val temperature strictly on 5 inner_val subjects
                v_outs = (
                    pred.predict_nights_batched(vrecs, batch_size=16)
                    if code == "SLAMSS_IFS"
                    else [pred.predict_night(r) for r in vrecs]
                )
                vp = np.concatenate([o["probs"][(o["y_true"] >= 0) & (o["y_true"] < 4)] for o in v_outs], axis=0)
                vy = np.concatenate([o["y_true"][(o["y_true"] >= 0) & (o["y_true"] < 4)] for o in v_outs], axis=0)
                T_val = fit_temperature(vp, vy)
                temps.append(T_val)

                # 2. Disjoint BIDSleep outer_test OOF probabilities
                t_outs = (
                    pred.predict_nights_batched(trecs, batch_size=16)
                    if code == "SLAMSS_IFS"
                    else [pred.predict_night(r) for r in trecs]
                )
                raw_chunks, cal_chunks, y_chunks = [], [], []
                for o in t_outs:
                    v = (o["y_true"] >= 0) & (o["y_true"] < 4)
                    pr = o["probs"][v].astype(np.float64)
                    pc = softmax_np(probs_to_logprobs(pr) / T_val)
                    raw_chunks.append(pr)
                    cal_chunks.append(pc)
                    y_chunks.append(o["y_true"][v].astype(np.int64))
                oof_raw = np.concatenate(raw_chunks, axis=0)
                oof_cal = np.concatenate(cal_chunks, axis=0)
                oof_y = np.concatenate(y_chunks, axis=0)

                # 3. Pure synthetic label shift (within-class resampling)
                rng = np.random.default_rng(RESAMPLE_SEED + fold * 1000 + seed)
                syn_raw, syn_cal, syn_y, realized_pi = resample_pure_label_shift(
                    oof_raw, oof_cal, oof_y, TARGET_PRIOR, SYN_N_PER_FOLD, rng
                )

                # 4. Run exact Saerens EM on BOTH raw and inner-val temp-scaled probabilities
                em_raw_q, pi_est_raw, it_raw = saerens_em(syn_raw, pi_src_fold)
                em_cal_q, pi_est_cal, it_cal = saerens_em(syn_cal, pi_src_fold)

                m_raw_pre = eval_probs(syn_raw, syn_y)
                m_raw_post = eval_probs(em_raw_q, syn_y)
                m_cal_pre = eval_probs(syn_cal, syn_y)
                m_cal_post = eval_probs(em_cal_q, syn_y)

                run_records.append({
                    "fold": fold,
                    "seed": seed,
                    "T_val": T_val,
                    "pi_src": pi_src_fold.tolist(),
                    "pi_target_realized": realized_pi.tolist(),
                    "raw": {
                        "pi_est": pi_est_raw.tolist(),
                        "prior_l1_err": float(np.sum(np.abs(pi_est_raw - realized_pi))),
                        "prior_tv_err": float(0.5 * np.sum(np.abs(pi_est_raw - realized_pi))),
                        "prior_max_abs_err": float(np.max(np.abs(pi_est_raw - realized_pi))),
                        "n_iters": it_raw,
                        "pre_em": m_raw_pre,
                        "post_em": m_raw_post,
                        "delta_macro_f1_pp": m_raw_post["macro_f1_pct"] - m_raw_pre["macro_f1_pct"],
                        "delta_accuracy_pp": m_raw_post["accuracy_pct"] - m_raw_pre["accuracy_pct"],
                        "delta_nll": m_raw_post["nll"] - m_raw_pre["nll"],
                        "delta_brier": m_raw_post["brier"] - m_raw_pre["brier"],
                        "delta_ece": m_raw_post["ece"] - m_raw_pre["ece"],
                    },
                    "temp_scaled": {
                        "pi_est": pi_est_cal.tolist(),
                        "prior_l1_err": float(np.sum(np.abs(pi_est_cal - realized_pi))),
                        "prior_tv_err": float(0.5 * np.sum(np.abs(pi_est_cal - realized_pi))),
                        "prior_max_abs_err": float(np.max(np.abs(pi_est_cal - realized_pi))),
                        "n_iters": it_cal,
                        "pre_em": m_cal_pre,
                        "post_em": m_cal_post,
                        "delta_macro_f1_pp": m_cal_post["macro_f1_pct"] - m_cal_pre["macro_f1_pct"],
                        "delta_accuracy_pp": m_cal_post["accuracy_pct"] - m_cal_pre["accuracy_pct"],
                        "delta_nll": m_cal_post["nll"] - m_cal_pre["nll"],
                        "delta_brier": m_cal_post["brier"] - m_cal_pre["brier"],
                        "delta_ece": m_cal_post["ece"] - m_cal_pre["ece"],
                    },
                })

        # Summarize across 15 runs (5 folds x 3 seeds)
        def agg_branch(branch: str) -> Dict[str, Any]:
            pi_ests = np.array([r[branch]["pi_est"] for r in run_records])
            pi_trues = np.array([r["pi_target_realized"] for r in run_records])
            signed_err = pi_ests - pi_trues
            return {
                "mean_pi_est": [round(float(x), 4) for x in pi_ests.mean(axis=0)],
                "sd_pi_est": [round(float(x), 4) for x in pi_ests.std(axis=0, ddof=1)],
                "mean_signed_prior_err_pp": [round(float(x) * 100.0, 2) for x in signed_err.mean(axis=0)],
                "mean_prior_l1_err": round(float(np.mean([r[branch]["prior_l1_err"] for r in run_records])), 4),
                "mean_prior_tv_err": round(float(np.mean([r[branch]["prior_tv_err"] for r in run_records])), 4),
                "mean_prior_max_abs_err": round(float(np.mean([r[branch]["prior_max_abs_err"] for r in run_records])), 4),
                "pre_em_macro_f1_pct": round(float(np.mean([r[branch]["pre_em"]["macro_f1_pct"] for r in run_records])), 2),
                "post_em_macro_f1_pct": round(float(np.mean([r[branch]["post_em"]["macro_f1_pct"] for r in run_records])), 2),
                "delta_macro_f1_pp": round(float(np.mean([r[branch]["delta_macro_f1_pp"] for r in run_records])), 2),
                "pre_em_accuracy_pct": round(float(np.mean([r[branch]["pre_em"]["accuracy_pct"] for r in run_records])), 2),
                "post_em_accuracy_pct": round(float(np.mean([r[branch]["post_em"]["accuracy_pct"] for r in run_records])), 2),
                "delta_accuracy_pp": round(float(np.mean([r[branch]["delta_accuracy_pp"] for r in run_records])), 2),
                "pre_em_nll": round(float(np.mean([r[branch]["pre_em"]["nll"] for r in run_records])), 4),
                "post_em_nll": round(float(np.mean([r[branch]["post_em"]["nll"] for r in run_records])), 4),
                "delta_nll": round(float(np.mean([r[branch]["delta_nll"] for r in run_records])), 4),
                "pre_em_brier": round(float(np.mean([r[branch]["pre_em"]["brier"] for r in run_records])), 4),
                "post_em_brier": round(float(np.mean([r[branch]["post_em"]["brier"] for r in run_records])), 4),
                "delta_brier": round(float(np.mean([r[branch]["delta_brier"] for r in run_records])), 4),
                "pre_em_ece": round(float(np.mean([r[branch]["pre_em"]["ece"] for r in run_records])), 4),
                "post_em_ece": round(float(np.mean([r[branch]["post_em"]["ece"] for r in run_records])), 4),
                "delta_ece": round(float(np.mean([r[branch]["delta_ece"] for r in run_records])), 4),
                "mean_em_iters": round(float(np.mean([r[branch]["n_iters"] for r in run_records])), 1),
            }

        raw_agg = agg_branch("raw")
        cal_agg = agg_branch("temp_scaled")
        results["models"][mname] = {
            "mean_inner_val_T": round(float(np.mean(temps)), 3),
            "raw_probs": raw_agg,
            "temp_scaled_probs": cal_agg,
            "per_fold_seed_runs": run_records,
        }
        print(
            f"  [EM-SYN] {mname:18s} ({time.time()-tm:.1f}s, T={np.mean(temps):.3f})\n"
            f"    RAW: pi_est={raw_agg['mean_pi_est']} (TV={raw_agg['mean_prior_tv_err']:.4f}) | "
            f"F1: {raw_agg['pre_em_macro_f1_pct']:.2f}% -> {raw_agg['post_em_macro_f1_pct']:.2f}% ({raw_agg['delta_macro_f1_pp']:+.2f} pp) | "
            f"Acc: {raw_agg['pre_em_accuracy_pct']:.2f}% -> {raw_agg['post_em_accuracy_pct']:.2f}% ({raw_agg['delta_accuracy_pp']:+.2f} pp) | "
            f"NLL: {raw_agg['pre_em_nll']:.4f} -> {raw_agg['post_em_nll']:.4f} ({raw_agg['delta_nll']:+.4f})\n"
            f"    CAL: pi_est={cal_agg['mean_pi_est']} (TV={cal_agg['mean_prior_tv_err']:.4f}) | "
            f"F1: {cal_agg['pre_em_macro_f1_pct']:.2f}% -> {cal_agg['post_em_macro_f1_pct']:.2f}% ({cal_agg['delta_macro_f1_pp']:+.2f} pp) | "
            f"Acc: {cal_agg['pre_em_accuracy_pct']:.2f}% -> {cal_agg['post_em_accuracy_pct']:.2f}% ({cal_agg['delta_accuracy_pp']:+.2f} pp) | "
            f"NLL: {cal_agg['pre_em_nll']:.4f} -> {cal_agg['post_em_nll']:.4f} ({cal_agg['delta_nll']:+.4f})",
            flush=True,
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = EXP_DIR / "em_synthetic_check.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[EXP-037 PART 3 COMPLETE in {time.time() - t0:.1f}s] Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
