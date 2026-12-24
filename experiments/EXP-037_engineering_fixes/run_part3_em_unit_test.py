#!/usr/bin/env python3
"""
EXP-037 Part 3b — Saerens EM Implementation Unit Test & Source-Prior Skew Diagnostic (CPU-Only)
File: experiments/EXP-037_engineering_fixes/run_part3_em_unit_test.py

Tests the exact `saerens_em` function from `run_part3_em_synthetic_check.py`:
  1. Synthetic perfectly calibrated Bayes posteriors shifted from BIDSleep source prior
     [0.1083, 0.4420, 0.1891, 0.2606] to SleepAccel target prior [0.0824, 0.5774, 0.1108, 0.2294]
     (both exact deterministic quadrature and N=200,000 Monte Carlo) to verify the EM
     implementation itself is mathematically bug-free.
  2. Re-runs the BIDSleep synthetic pure label-shift check (all 4 models x 5 folds x 3 seeds,
     CPU-only via multiprocessing) comparing:
       (a) pi_src = pi_train (training-fold true label prior, matching em_synthetic_check.json)
       (b) pi_src = mean(P_inner_val) (empirical predicted source prior on disjoint inner_val)
       (c) pi_src = mean(P_oof_unshifted) (diagnostic oracle source predicted mean on unshifted OOF)
     to directly test whether asymmetric RCCLoss posterior-mean skew accounts for the EM bias.

Saves outputs to:
  experiments/EXP-037_engineering_fixes/em_unit_test.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import multivariate_normal

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from run_part3_em_synthetic_check import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    FOLDS,
    MANIFESTS_DIR_DEFAULT,
    RESAMPLE_SEED,
    SEEDS,
    SYN_N_PER_FOLD,
    TARGET_PRIOR,
    build_and_load,
    compute_class_prior,
    eval_probs,
    fit_temperature,
    load_all_records_by_subject,
    probs_to_logprobs,
    resample_pure_label_shift,
    saerens_em,
    softmax_np,
    verify_manifests_and_splits,
)

SOURCE_PRIOR_BIDSLEEP = np.array([0.1083, 0.4420, 0.1891, 0.2606], dtype=np.float64)


def run_synthetic_bayes_unit_test() -> Dict[str, Any]:
    """Verify saerens_em on perfectly calibrated Bayes posteriors from a 4-class Gaussian mixture."""
    # Well-separated yet overlapping 2D 4-class Gaussian mixture (realistic ~70% accuracy)
    means = np.array([
        [-1.4, -0.8],   # Wake
        [0.0, 0.0],     # Light
        [1.5, -0.9],    # Deep
        [0.2, 1.5],     # REM
    ], dtype=np.float64)
    covs = [
        np.array([[0.9, 0.15], [0.15, 0.9]]),
        np.array([[1.1, -0.1], [-0.1, 1.0]]),
        np.array([[0.85, 0.05], [0.05, 0.85]]),
        np.array([[0.95, -0.12], [-0.12, 0.95]]),
    ]

    # --- 1A: Exact deterministic 2D grid quadrature (zero Monte Carlo noise) ---
    xs = np.linspace(-6.0, 6.0, 181)
    gx, gy = np.meshgrid(xs, xs)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (32761, 2)
    lik_grid = np.stack([multivariate_normal.pdf(grid, mean=means[c], cov=covs[c]) for c in range(4)], axis=1)
    # Exact Bayes source posteriors P_src(y|x)
    num_src = lik_grid * SOURCE_PRIOR_BIDSLEEP[None, :]
    p_src_grid = num_src / np.clip(num_src.sum(axis=1, keepdims=True), 1e-300, None)
    # Exact Bayes target posteriors P_tgt(y|x) and target density weights p_tgt(x)
    num_tgt = lik_grid * TARGET_PRIOR[None, :]
    w_tgt = num_tgt.sum(axis=1)
    w_tgt /= w_tgt.sum()
    p_tgt_true_grid = num_tgt / np.clip(num_tgt.sum(axis=1, keepdims=True), 1e-300, None)

    # Exact weighted EM using identical update rule on grid
    pi_t = SOURCE_PRIOR_BIDSLEEP.copy()
    p_clip = np.clip(p_src_grid, 1e-7, 1.0)
    q_grid = p_clip
    iters_quad = 0
    for it in range(1, 501):
        iters_quad = it
        ratio = np.clip(pi_t / np.clip(SOURCE_PRIOR_BIDSLEEP, 1e-7, 1.0), 1e-4, 1e4)
        q_grid = p_clip * ratio[None, :]
        q_grid /= np.sum(q_grid, axis=1, keepdims=True)
        pi_new = np.sum(q_grid * w_tgt[:, None], axis=0)
        if np.max(np.abs(pi_new - pi_t)) < 1e-10:
            pi_t = pi_new
            break
        pi_t = pi_new
    quad_tv_err = float(0.5 * np.sum(np.abs(pi_t - TARGET_PRIOR)))
    quad_max_abs_prior_err = float(np.max(np.abs(pi_t - TARGET_PRIOR)))
    quad_weighted_post_err = float(np.sum(w_tgt * np.max(np.abs(q_grid - p_tgt_true_grid), axis=1)))

    # --- 1B: Exact saerens_em() call on N=200,000 Monte Carlo target samples ---
    rng = np.random.default_rng(42)
    n_mc = 200_000
    counts = np.floor(TARGET_PRIOR * n_mc).astype(np.int64)
    counts[np.argmax(TARGET_PRIOR)] += n_mc - int(counts.sum())
    x_chunks, y_chunks = [], []
    for c in range(4):
        x_chunks.append(rng.multivariate_normal(means[c], covs[c], size=int(counts[c])))
        y_chunks.append(np.full(int(counts[c]), c, dtype=np.int64))
    X_mc = np.concatenate(x_chunks, axis=0)
    y_mc = np.concatenate(y_chunks, axis=0)

    lik_mc = np.stack([multivariate_normal.pdf(X_mc, mean=means[c], cov=covs[c]) for c in range(4)], axis=1)
    p_src_mc = (lik_mc * SOURCE_PRIOR_BIDSLEEP[None, :])
    p_src_mc /= np.clip(p_src_mc.sum(axis=1, keepdims=True), 1e-300, None)
    p_tgt_oracle_mc = (lik_mc * TARGET_PRIOR[None, :])
    p_tgt_oracle_mc /= np.clip(p_tgt_oracle_mc.sum(axis=1, keepdims=True), 1e-300, None)

    q_mc, pi_est_mc, iters_mc = saerens_em(p_src_mc, SOURCE_PRIOR_BIDSLEEP)
    mc_tv_err = float(0.5 * np.sum(np.abs(pi_est_mc - TARGET_PRIOR)))
    mc_max_abs_prior_err = float(np.max(np.abs(pi_est_mc - TARGET_PRIOR)))
    mc_max_post_diff = float(np.max(np.abs(q_mc - p_tgt_oracle_mc)))
    mc_mean_post_diff = float(np.mean(np.abs(q_mc - p_tgt_oracle_mc)))

    m_pre = eval_probs(p_src_mc, y_mc)
    m_post = eval_probs(q_mc, y_mc)
    m_oracle = eval_probs(p_tgt_oracle_mc, y_mc)

    passed = (quad_tv_err < 1e-5) and (mc_tv_err < 0.005) and (m_post["nll"] < m_pre["nll"])

    return {
        "passed": bool(passed),
        "source_prior": [round(float(x), 4) for x in SOURCE_PRIOR_BIDSLEEP],
        "target_prior_true": [round(float(x), 4) for x in TARGET_PRIOR],
        "exact_quadrature": {
            "n_iters": int(iters_quad),
            "pi_est": [round(float(x), 6) for x in pi_t],
            "tv_error": round(quad_tv_err, 8),
            "max_abs_prior_error": round(quad_max_abs_prior_err, 8),
            "weighted_mean_max_posterior_diff": round(quad_weighted_post_err, 8),
        },
        "monte_carlo_saerens_em": {
            "n_samples": int(n_mc),
            "seed": 42,
            "n_iters": int(iters_mc),
            "pi_est": [round(float(x), 6) for x in pi_est_mc],
            "tv_error": round(mc_tv_err, 6),
            "max_abs_prior_error": round(mc_max_abs_prior_err, 6),
            "max_abs_posterior_diff_vs_bayes_oracle": round(mc_max_post_diff, 6),
            "mean_abs_posterior_diff_vs_bayes_oracle": round(mc_mean_post_diff, 6),
            "pre_em": {k: round(float(v), 4) for k, v in m_pre.items()},
            "post_em": {k: round(float(v), 4) for k, v in m_post.items()},
            "bayes_oracle": {k: round(float(v), 4) for k, v in m_oracle.items()},
        },
    }


def _worker_eval_fold_seed(task: Tuple[str, str, int, int]) -> Dict[str, Any]:
    """Evaluate one (model, fold, seed) strictly on CPU (1 thread per worker)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    mname, code, fold, seed = task
    dev = torch.device("cpu")

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)

    vsubs = manifests[fold]["inner_val_subjects"]
    tsubs = manifests[fold]["outer_test_subjects"]
    vrecs = [r for s in vsubs for r in records_by_sub[s]]
    trecs = [r for s in tsubs for r in records_by_sub[s]]
    pi_train = compute_class_prior(records_by_sub, manifests[fold]["inner_train_subjects"])
    pi_val_true = compute_class_prior(records_by_sub, vsubs)

    with torch.no_grad():
        pred = build_and_load(code, fold, seed, dev)
        v_outs = (
            pred.predict_nights_batched(vrecs, batch_size=8)
            if code == "SLAMSS_IFS"
            else [pred.predict_night(r) for r in vrecs]
        )
        vp_raw = np.concatenate([o["probs"][(o["y_true"] >= 0) & (o["y_true"] < 4)].astype(np.float64) for o in v_outs], axis=0)
        vy = np.concatenate([o["y_true"][(o["y_true"] >= 0) & (o["y_true"] < 4)].astype(np.int64) for o in v_outs], axis=0)
        T_val = fit_temperature(vp_raw, vy)
        vp_cal = softmax_np(probs_to_logprobs(vp_raw) / T_val)

        # Empirical predicted source priors on inner_val (zero outer_test leakage)
        pi_val_pred_raw = np.mean(vp_raw, axis=0)
        pi_val_pred_cal = np.mean(vp_cal, axis=0)

        t_outs = (
            pred.predict_nights_batched(trecs, batch_size=8)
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

    pi_oof_true = np.array([np.mean(oof_y == c) for c in range(4)], dtype=np.float64)
    pi_oof_pred_raw = np.mean(oof_raw, axis=0)
    pi_oof_pred_cal = np.mean(oof_cal, axis=0)

    # Exact same pure synthetic label shift as run_part3_em_synthetic_check.py
    rng = np.random.default_rng(RESAMPLE_SEED + fold * 1000 + seed)
    syn_raw, syn_cal, syn_y, realized_pi = resample_pure_label_shift(
        oof_raw, oof_cal, oof_y, TARGET_PRIOR, SYN_N_PER_FOLD, rng
    )

    def _run_em_variant(probs: np.ndarray, pi_src: np.ndarray) -> Dict[str, Any]:
        q, pi_est, n_it = saerens_em(probs, pi_src)
        pre = eval_probs(probs, syn_y)
        post = eval_probs(q, syn_y)
        tv = float(0.5 * np.sum(np.abs(pi_est - realized_pi)))
        light_err = float(pi_est[1] - realized_pi[1])
        return {
            "pi_src_used": [float(x) for x in pi_src],
            "pi_est": [float(x) for x in pi_est],
            "tv_err": tv,
            "light_err": light_err,
            "n_iters": int(n_it),
            "pre": pre,
            "post": post,
        }

    return {
        "model": mname,
        "fold": fold,
        "seed": seed,
        "T_val": float(T_val),
        "pi_train": [float(x) for x in pi_train],
        "pi_val_true": [float(x) for x in pi_val_true],
        "pi_val_pred_raw": [float(x) for x in pi_val_pred_raw],
        "pi_val_pred_cal": [float(x) for x in pi_val_pred_cal],
        "pi_oof_true": [float(x) for x in pi_oof_true],
        "pi_oof_pred_raw": [float(x) for x in pi_oof_pred_raw],
        "pi_oof_pred_cal": [float(x) for x in pi_oof_pred_cal],
        "raw_pi_train": _run_em_variant(syn_raw, pi_train),
        "raw_pi_val_pred": _run_em_variant(syn_raw, pi_val_pred_raw),
        "raw_pi_oof_pred": _run_em_variant(syn_raw, pi_oof_pred_raw),
        "cal_pi_train": _run_em_variant(syn_cal, pi_train),
        "cal_pi_val_pred": _run_em_variant(syn_cal, pi_val_pred_cal),
        "cal_pi_oof_pred": _run_em_variant(syn_cal, pi_oof_pred_cal),
    }


def _agg_runs(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    pi_est = np.mean([r[key]["pi_est"] for r in runs], axis=0)
    pi_src = np.mean([r[key]["pi_src_used"] for r in runs], axis=0)
    tv = float(np.mean([r[key]["tv_err"] for r in runs]))
    light_err = float(np.mean([r[key]["light_err"] for r in runs]))
    pre_f1 = float(np.mean([r[key]["pre"]["macro_f1_pct"] for r in runs]))
    post_f1 = float(np.mean([r[key]["post"]["macro_f1_pct"] for r in runs]))
    pre_acc = float(np.mean([r[key]["pre"]["accuracy_pct"] for r in runs]))
    post_acc = float(np.mean([r[key]["post"]["accuracy_pct"] for r in runs]))
    pre_nll = float(np.mean([r[key]["pre"]["nll"] for r in runs]))
    post_nll = float(np.mean([r[key]["post"]["nll"] for r in runs]))
    return {
        "mean_pi_src_used": [round(float(x), 4) for x in pi_src],
        "mean_pi_est": [round(float(x), 4) for x in pi_est],
        "mean_tv_err": round(tv, 4),
        "mean_light_prior_err_pp": round(light_err * 100.0, 2),
        "macro_f1_pre_pct": round(pre_f1, 2),
        "macro_f1_post_pct": round(post_f1, 2),
        "macro_f1_delta_pp": round(post_f1 - pre_f1, 2),
        "accuracy_pre_pct": round(pre_acc, 2),
        "accuracy_post_pct": round(post_acc, 2),
        "accuracy_delta_pp": round(post_acc - pre_acc, 2),
        "nll_pre": round(pre_nll, 4),
        "nll_post": round(post_nll, 4),
        "nll_delta": round(post_nll - pre_nll, 4),
    }


def main() -> None:
    t0 = time.time()
    print("[Step 1A] Running exact synthetic calibrated Bayes posterior unit test (CPU)...", flush=True)
    unit_res = run_synthetic_bayes_unit_test()
    print(
        f"  Exact quadrature TV err = {unit_res['exact_quadrature']['tv_error']:.2e}, "
        f"MC (N=200k) TV err = {unit_res['monte_carlo_saerens_em']['tv_error']:.6f}, "
        f"NLL {unit_res['monte_carlo_saerens_em']['pre_em']['nll']:.4f} -> "
        f"{unit_res['monte_carlo_saerens_em']['post_em']['nll']:.4f} "
        f"(oracle {unit_res['monte_carlo_saerens_em']['bayes_oracle']['nll']:.4f}), "
        f"PASSED={unit_res['passed']}",
        flush=True,
    )

    print("[Step 1B] Running BIDSleep pure label-shift check: pi_train vs mean(P_inner_val) (CPU-only, 8 workers)...", flush=True)
    models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]
    tasks = [(mname, code, fold, seed) for mname, code in models for fold in FOLDS for seed in SEEDS]

    all_runs: Dict[str, List[Dict[str, Any]]] = {mname: [] for mname, _ in models}
    # Use spawn context for clean CPU-only PyTorch workers
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        for res in ex.map(_worker_eval_fold_seed, tasks):
            all_runs[res["model"]].append(res)

    summary_models: Dict[str, Any] = {}
    for mname, _ in models:
        runs = sorted(all_runs[mname], key=lambda r: (r["fold"], r["seed"]))
        pi_train_m = np.mean([r["pi_train"] for r in runs], axis=0)
        pi_val_true_m = np.mean([r["pi_val_true"] for r in runs], axis=0)
        pi_val_pred_raw_m = np.mean([r["pi_val_pred_raw"] for r in runs], axis=0)
        pi_val_pred_cal_m = np.mean([r["pi_val_pred_cal"] for r in runs], axis=0)
        pi_oof_true_m = np.mean([r["pi_oof_true"] for r in runs], axis=0)
        pi_oof_pred_raw_m = np.mean([r["pi_oof_pred_raw"] for r in runs], axis=0)

        entry = {
            "n_fold_seed_runs": len(runs),
            "mean_T_val": round(float(np.mean([r["T_val"] for r in runs])), 4),
            "mean_pi_train_true": [round(float(x), 4) for x in pi_train_m],
            "mean_pi_inner_val_true": [round(float(x), 4) for x in pi_val_true_m],
            "mean_P_inner_val_raw": [round(float(x), 4) for x in pi_val_pred_raw_m],
            "mean_P_inner_val_cal": [round(float(x), 4) for x in pi_val_pred_cal_m],
            "mean_pi_oof_true": [round(float(x), 4) for x in pi_oof_true_m],
            "mean_P_oof_raw": [round(float(x), 4) for x in pi_oof_pred_raw_m],
            "rcc_light_skew_inner_val_pp": round(float((pi_val_pred_raw_m[1] - pi_val_true_m[1]) * 100.0), 2),
            "rcc_light_skew_oof_pp": round(float((pi_oof_pred_raw_m[1] - pi_oof_true_m[1]) * 100.0), 2),
            "raw_with_pi_train": _agg_runs(runs, "raw_pi_train"),
            "raw_with_mean_P_inner_val": _agg_runs(runs, "raw_pi_val_pred"),
            "raw_with_mean_P_oof_oracle": _agg_runs(runs, "raw_pi_oof_pred"),
            "cal_with_pi_train": _agg_runs(runs, "cal_pi_train"),
            "cal_with_mean_P_inner_val": _agg_runs(runs, "cal_pi_val_pred"),
            "cal_with_mean_P_oof_oracle": _agg_runs(runs, "cal_pi_oof_pred"),
        }
        summary_models[mname] = entry
        print(
            f"  {mname:20s} | Light skew (P_val - y_val)={entry['rcc_light_skew_inner_val_pp']:+.2f} pp | "
            f"Raw TV: pi_train={entry['raw_with_pi_train']['mean_tv_err']:.4f} -> "
            f"mean(P_val)={entry['raw_with_mean_P_inner_val']['mean_tv_err']:.4f} -> "
            f"mean(P_oof)={entry['raw_with_mean_P_oof_oracle']['mean_tv_err']:.4f} | "
            f"Raw dF1: pi_train={entry['raw_with_pi_train']['macro_f1_delta_pp']:+.2f} -> "
            f"mean(P_val)={entry['raw_with_mean_P_inner_val']['macro_f1_delta_pp']:+.2f} pp",
            flush=True,
        )

    out = {
        "experiment": "EXP-037 Part 3b — Saerens EM Implementation Unit Test & Empirical Source-Prior Check (CPU-Only)",
        "device": "cpu",
        "stage_order": ["Wake", "Light", "Deep", "REM"],
        "target_prior_sleepaccel": [round(float(x), 4) for x in TARGET_PRIOR],
        "unit_test_calibrated_bayes": unit_res,
        "bidsleep_empirical_source_prior_check": summary_models,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = EXP_DIR / "em_unit_test.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
