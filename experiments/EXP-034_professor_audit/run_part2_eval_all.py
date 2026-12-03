#!/usr/bin/env python3
"""
EXP-034 Professor Audit — PART 2 Unified Evaluation (BIDSleep OOF N=47 + Zero-Shot SleepAccel n=25 & N=31)
File: experiments/EXP-034_professor_audit/run_part2_eval_all.py

Evaluates all Part 2 arms:
  - Capacity sweep: W_10k (10.1k), W_25k (25.1k), W050 (43.1k, EXP-031), W_50k (50.4k),
                    p1_100k (98.9k, EXP-030), W100 (163.9k, EXP-031)
  - Component isolation: W100 (base), W100 + FiLM only (EXP-029 film_only, 172.3k),
                         W100 + 2-scale Pyramid only (EXP-029 pyramid_only, 182.5k),
                         full_v5 (190.8k)
  - Modality ablations: W100_ihr_only, W100_acc_only, W100_no_meta vs. W100 (full)
  - Context ablations: W100_L60 (30 min), W100_L600 (5 h) vs. W100 (L=1200, 10 h)
  - Classical GBDT baseline (loaded from part2_task7_classical_gbm.json)

Computes exact BIDSleep OOF (N=47) & SleepAccel zero-shot (n=25 & N=31) metrics + paired deltas vs. W100 / p1_100k.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
for _p in [
    OUT_DIR,
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-027"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_tsk08_paired_benchmark import participant_bootstrap_ci  # noqa: E402
from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)
from run_part1_eval import compute_detailed_metrics, paired_stats_dict  # noqa: E402
from run_part2_train import PART2_ARMS, build_part2_model  # noqa: E402

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]


def _load_arm_model_and_ckpt(arm: str, fold: int, seed: int, device: torch.device):
    if arm in PART2_ARMS:
        model = build_part2_model(arm).to(device).eval()
        ckpt = os.path.join(OUT_DIR, "part2_runs", arm, "checkpoints", f"{arm}_fold{fold}_seed{seed}.pt")
        ctx_len = int(PART2_ARMS[arm]["context_len"])
    elif arm == "W050":
        model = build_exp031_model("W050", loss_type="rccloss").to(device).eval()
        ckpt = os.path.join(REPO_ROOT, "experiments", "EXP-031", "checkpoints", "W050", f"W050_L1200_fold{fold}_seed{seed}.pt")
        ctx_len = 1200
    elif arm == "film_only":
        model = build_exp029_model("film_only", loss_type="rccloss").to(device).eval()
        ckpt = os.path.join(REPO_ROOT, "experiments", "EXP-029", "checkpoints", "film_only", f"film_only_L1200_fold{fold}_seed{seed}.pt")
        ctx_len = 1200
    elif arm == "pyramid_only":
        model = build_exp029_model("pyramid_only", loss_type="rccloss").to(device).eval()
        ckpt = os.path.join(REPO_ROOT, "experiments", "EXP-029", "checkpoints", "pyramid_only", f"pyramid_only_L1200_fold{fold}_seed{seed}.pt")
        ctx_len = 1200
    else:
        raise ValueError(arm)

    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model, ctx_len


@torch.no_grad()
def eval_arm_both_datasets(
    arm: str,
    manifests: Dict[int, Dict[str, Any]],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    sa_records: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    b_sub_seed: Dict[str, List[Dict[str, float]]] = {}
    sa_probs: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_records}
    n_params = None
    ctx_len = 1200

    for fold in FOLDS:
        test_subs = manifests[fold]["outer_test_subjects"]
        test_records = [r for s in test_subs for r in records_by_sub[s]]
        for seed in SEEDS:
            model, ctx_len = _load_arm_model_and_ckpt(arm, fold, seed, device)
            if n_params is None:
                n_params = int(sum(p.numel() for p in model.parameters()))
            pred = LogitStitchingSlidingWindowPredictor(
                model=model, context_len=ctx_len, neutralize_circadian=True, device=device
            )
            # BIDSleep OOF
            by_sub_t: Dict[str, List[np.ndarray]] = {}
            by_sub_p: Dict[str, List[np.ndarray]] = {}
            for rec in test_records:
                out = pred.predict_night(rec)
                by_sub_t.setdefault(rec["subject"], []).append(out["y_true"])
                by_sub_p.setdefault(rec["subject"], []).append(out["y_pred"])
            for sub in test_subs:
                dm = compute_detailed_metrics(np.concatenate(by_sub_t[sub]), np.concatenate(by_sub_p[sub]))
                b_sub_seed.setdefault(sub, []).append({k: v for k, v in dm.items() if k != "cm"})

            # SleepAccel zero-shot
            for rec in sa_records:
                out = pred.predict_night(rec)
                sa_probs[rec["subject"]].append(out["probs"].astype(np.float32))

    # Aggregate BIDSleep (N=47)
    mkeys = ["macro_f1", "accuracy", "kappa", "f1_wake", "f1_light", "f1_deep", "f1_rem"]
    subs_47 = sorted(b_sub_seed.keys())
    b_sub_means = {
        s: {k: float(np.mean([r[k] for r in b_sub_seed[s]])) for k in mkeys}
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
        recs = [r for r in sa_records if (not qc_only) or r["qc_pass"]]
        c_subs = sorted([r["subject"] for r in recs])
        rec_map = {r["subject"]: r for r in recs}
        sa_summary[cohort_name] = {"n_subjects": len(c_subs)}
        for eval_mode in ["mean_single_model", "prob_ensemble"]:
            sub_m = {}
            for s in c_subs:
                yt = rec_map[s]["y"]
                p_stack = np.stack(sa_probs[s], axis=0)
                if eval_mode == "mean_single_model":
                    preds = np.argmax(p_stack, axis=-1)
                    ms = [compute_detailed_metrics(yt, preds[c]) for c in range(p_stack.shape[0])]
                    sub_m[s] = {k: float(np.mean([x[k] for x in ms])) for k in mkeys}
                else:
                    ep = np.argmax(np.mean(p_stack, axis=0), axis=-1)
                    dm = compute_detailed_metrics(yt, ep)
                    sub_m[s] = {k: float(dm[k]) for k in mkeys}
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

    return {
        "arm": arm,
        "n_params": n_params,
        "context_len": ctx_len,
        "bidsleep_N47": {
            "n_subjects": len(subs_47),
            "subject_mean_metrics": b_summary,
            "subject_macro_f1": {s: b_sub_means[s]["macro_f1"] for s in subs_47},
        },
        "sleepaccel": sa_summary,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)

    # Load Part 1 W100, p1_100k, full_v5 reference scores for paired deltas
    with open(os.path.join(OUT_DIR, "part1_task3_perstage_cm_ba.json"), "r", encoding="utf-8") as f:
        p1 = json.load(f)
    w100_b_map = p1["bidsleep_N47"]["W100"]["subject_macro_f1"]
    p100_b_map = p1["bidsleep_N47"]["p1_100k"]["subject_macro_f1"]
    subs_47 = sorted(w100_b_map.keys())
    w100_b_arr = np.array([w100_b_map[s] for s in subs_47])
    p100_b_arr = np.array([p100_b_map[s] for s in subs_47])

    eval_arms = [
        "W_10k", "W_25k", "W050", "W_50k",
        "film_only", "pyramid_only",
        "W100_ihr_only", "W100_acc_only", "W100_no_meta",
        "W100_L60", "W100_L600",
    ]
    results: Dict[str, Any] = {}
    for arm in eval_arms:
        ta = time.time()
        res = eval_arm_both_datasets(arm, manifests, records_by_sub, sa_records, device)
        arr = np.array([res["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        res["paired_bidsleep_vs_W100"] = paired_stats_dict(arr, w100_b_arr, scale=100.0, seed=42, n_boot=10000)
        res["paired_bidsleep_vs_p1_100k"] = paired_stats_dict(arr, p100_b_arr, scale=100.0, seed=42, n_boot=10000)
        results[arm] = res
        bf1 = res["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_sm = res["sleepaccel"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = res["sleepaccel"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        print(
            f"[PART 2 EVAL {arm}] ({res['n_params']:,} params) BIDSleep={bf1:.2f}% | "
            f"SA(n=25)={s25_sm:.2f}%/{s25_en:.2f}% | d_vs_W100={res['paired_bidsleep_vs_W100']['mean_diff']:+.2f} pp ({time.time()-ta:.1f}s)",
            flush=True,
        )

    # Also include classical GBM paired vs W100
    gbm_path = os.path.join(OUT_DIR, "part2_task7_classical_gbm.json")
    if os.path.exists(gbm_path):
        with open(gbm_path, "r", encoding="utf-8") as f:
            gbm = json.load(f)
        g_arr = np.array([gbm["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        gbm["paired_bidsleep_vs_W100"] = paired_stats_dict(g_arr, w100_b_arr, scale=100.0, seed=42, n_boot=10000)
        gbm["paired_bidsleep_vs_p1_100k"] = paired_stats_dict(g_arr, p100_b_arr, scale=100.0, seed=42, n_boot=10000)
        results["classical_gbm"] = gbm

    out_path = os.path.join(OUT_DIR, "part2_all_ablations_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[PART 2 EVAL DONE in {time.time()-t0:.1f}s] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
