#!/usr/bin/env python3
"""
EXP-034 Professor Audit — PART 1: Fast Evaluation from Existing Checkpoints (No Retraining)
File: experiments/EXP-034_professor_audit/run_part1_eval.py

Covers:
  Task 1: W100 Zero-Shot on SleepAccel (n=25 QC-clean & N=31 All-Subject)
  Task 2: Dynamic INT8 Quantized Accuracy Across p1_100k, W100, full_v5, P190 on Both Datasets
  Task 3: Complete Per-Stage Metrics (F1, Sensitivity, Specificity), 4x4 Confusion Matrices,
          Cohen's kappa, Accuracy & Bland-Altman Sleep Summaries (TST, SOL, WASO, SE, Deep%, REM%)
          for p1_100k, W100, Model A, full_v5, P190, and Official SLAMSS-IFS on Both Datasets
  Task 4a: Full BIDSleep (N=47) Paired Statistics (Holm-adjusted, Cohen's d_z, Win/Loss,
           Non-Inferiority Delta=-1.5/-2.0 pp) & Subject-Level Distribution Quantiles / Worst-Case Subjects
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.ao.quantization as quantization

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-018"),
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-027"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
    os.path.join(REPO_ROOT, "experiments", "STAGE2_FINAL_MODEL"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyze_tsk08_paired_benchmark import participant_bootstrap_ci  # noqa: E402
from evaluator import ClinicalHypnogramEvaluator  # noqa: E402
from exp013_models import ConventionalCNNBiGRU  # noqa: E402
from exp018_inference import SlidingWindowPredictor  # noqa: E402
from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import (  # noqa: E402
    OfficialSLAMSSIFSWrapper,
    SLAMSSSlidingWindowPredictor,
)
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp028_sleepaccel_bland_altman import SUMMARY_METRICS, compute_bland_altman_stats  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]
STAGES = ["Wake", "Light", "Deep", "REM"]
STAGE_KEYS = ["wake", "light", "deep", "rem"]
BA_METRICS = [
    "tst_min",
    "sol_min",
    "waso_min",
    "sleep_efficiency_pct",
    "deep_pct_tst",
    "rem_pct_tst",
]


def build_model_by_name(model_name: str, device: torch.device) -> nn.Module:
    if model_name == "p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").to(device).eval()
    if model_name == "W100":
        return build_exp031_model("A", loss_type="rccloss").to(device).eval()
    if model_name == "ModelA":
        return ConventionalCNNBiGRU(
            d_model=64, d_temp=96, n_classes=4, n_meta=5, dropout=0.2, use_rcc_loss=True
        ).to(device).eval()
    if model_name == "full_v5":
        return build_exp029_model("full_v5", loss_type="rccloss").to(device).eval()
    if model_name == "P190":
        return build_exp031_model("P190", loss_type="rccloss").to(device).eval()
    if model_name == "SLAMSS_IFS":
        return OfficialSLAMSSIFSWrapper(device=device).eval()
    raise ValueError(f"Unknown model_name: {model_name}")


def get_checkpoint_path(model_name: str, fold: int, seed: int) -> str:
    if model_name == "p1_100k":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-030", "checkpoints", "p1_100k", f"p1_100k_L1200_fold{fold}_seed{seed}.pt")
    elif model_name == "W100":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-031", "runs", "W100", "checkpoints", f"W100_L1200_fold{fold}_seed{seed}.pt")
    elif model_name == "ModelA":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-018", "checkpoints", f"modelA_L1200_fold{fold}_seed{seed}.pt")
    elif model_name == "full_v5":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-029", "checkpoints", "full_v5", f"full_v5_L1200_fold{fold}_seed{seed}.pt")
    elif model_name == "P190":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-031", "checkpoints", "P190", f"P190_L1200_fold{fold}_seed{seed}.pt")
    elif model_name == "SLAMSS_IFS":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-021", "checkpoints", f"slamss_ifs_official_L1200_fold{fold}_seed{seed}.pt")
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Checkpoint missing: {p}")
    return p


def load_weights_into_model(model: nn.Module, ckpt_path: str, device: torch.device) -> nn.Module:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def make_predictor(model_name: str, model: nn.Module, device: torch.device):
    if model_name == "ModelA":
        return SlidingWindowPredictor(model=model, context_len=1200, neutralize_circadian=True, device=device)
    if model_name == "SLAMSS_IFS":
        return SLAMSSSlidingWindowPredictor(model=model, context_len=1200, neutralize_circadian=True, device=device)
    return LogitStitchingSlidingWindowPredictor(model=model, context_len=1200, neutralize_circadian=True, device=device)


def compute_detailed_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    valid = (y_true >= 0) & (y_true < 4)
    yt = y_true[valid].astype(np.int64)
    yp = y_pred[valid].astype(np.int64)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    total = int(cm.sum())
    acc = float(accuracy_score(yt, yp)) if total > 0 else 0.0
    kap = float(cohen_kappa_score(yt, yp, labels=[0, 1, 2, 3])) if total > 0 else 0.0
    per_f1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    macro_f1 = float(np.mean(per_f1))

    sens = []
    spec = []
    for c in range(4):
        tp = float(cm[c, c])
        fn = float(cm[c, :].sum() - tp)
        fp = float(cm[:, c].sum() - tp)
        tn = float(total - tp - fn - fp)
        sens.append(tp / (tp + fn) if (tp + fn) > 0 else np.nan)
        spec.append(tn / (tn + fp) if (tn + fp) > 0 else np.nan)

    out = {
        "n_valid_epochs": total,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "kappa": kap,
        "cm": cm,
    }
    for i, sk in enumerate(STAGE_KEYS):
        out[f"f1_{sk}"] = float(per_f1[i])
        out[f"sens_{sk}"] = float(sens[i])
        out[f"spec_{sk}"] = float(spec[i])
    return out


def cm_to_pooled_stage_metrics(cm: np.ndarray) -> Dict[str, Any]:
    cm = np.asarray(cm, dtype=np.int64)
    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm.sum(axis=0).astype(np.float64)
    pe = float(np.sum(row_sums * col_sums) / (total * total)) if total > 0 else 0.0
    kap = float((acc - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else 0.0

    per_stage = {}
    f1s = []
    for i, sk in enumerate(STAGE_KEYS):
        tp = float(cm[i, i])
        fn = float(row_sums[i] - tp)
        fp = float(col_sums[i] - tp)
        tn = float(total - tp - fn - fp)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
        per_stage[sk] = {
            "f1_pct": f1 * 100.0,
            "sensitivity_pct": sens * 100.0,
            "specificity_pct": spec * 100.0,
            "precision_pct": prec * 100.0,
            "support": int(row_sums[i]),
        }

    row_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums[:, None], 1.0)) * 100.0
    return {
        "n_valid_epochs_total": total,
        "pooled_macro_f1_pct": float(np.mean(f1s) * 100.0),
        "pooled_accuracy_pct": acc * 100.0,
        "pooled_kappa": kap,
        "per_stage_pooled": per_stage,
        "cm_counts": cm.tolist(),
        "cm_row_norm_pct": np.round(row_norm, 2).tolist(),
    }


def paired_stats_dict(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    scale: float = 100.0,
    seed: int = 42,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64) * scale
    b = np.asarray(b_vals, dtype=np.float64) * scale
    diff = a - b
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0
    ci_low, ci_high = participant_bootstrap_ci(diff, n_boot=n_boot, alpha=0.05, seed=seed)
    if np.any(diff != 0):
        _, p_wil = stats.wilcoxon(diff, alternative="two-sided")
        p_wil = float(p_wil)
    else:
        p_wil = 1.0
    return {
        "n_subjects": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "sd_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "sd_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_p": p_wil,
        "cohens_dz": dz,
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
    }


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def non_inferiority_check(diff_pp: np.ndarray, margin_pp: float, ci_low_pp: float) -> Dict[str, Any]:
    # H0: mean_diff <= margin_pp (e.g. -1.5 pp) vs H1: mean_diff > margin_pp
    shifted = diff_pp - margin_pp
    if np.any(shifted != 0):
        _, p_one = stats.wilcoxon(shifted, alternative="greater")
        p_one = float(p_one)
    else:
        p_one = 1.0
    return {
        "margin_pp": float(margin_pp),
        "ci95_low_exceeds_margin": bool(ci_low_pp > margin_pp),
        "wilcoxon_one_sided_p": p_one,
        "non_inferior_at_alpha_025": bool((ci_low_pp > margin_pp) and (p_one < 0.025)),
    }


def summarize_subject_distribution(sub_scores: Dict[str, float]) -> Dict[str, Any]:
    items = sorted(sub_scores.items(), key=lambda x: x[1])
    vals = np.array([v * 100.0 for _, v in items], dtype=np.float64)
    return {
        "n_subjects": int(len(vals)),
        "mean_pct": float(np.mean(vals)),
        "sd_pct": float(np.std(vals, ddof=1)),
        "min_pct": float(np.min(vals)),
        "p10_pct": float(np.percentile(vals, 10)),
        "p25_pct": float(np.percentile(vals, 25)),
        "median_pct": float(np.percentile(vals, 50)),
        "p75_pct": float(np.percentile(vals, 75)),
        "p90_pct": float(np.percentile(vals, 90)),
        "max_pct": float(np.max(vals)),
        "worst_3_subjects": [
            {"subject_id": s, "macro_f1_pct": float(v * 100.0)} for s, v in items[:3]
        ],
        "best_3_subjects": [
            {"subject_id": s, "macro_f1_pct": float(v * 100.0)} for s, v in items[-3:][::-1]
        ],
    }


def compute_bidsleep_ba_for_predictions(
    sub_night_pairs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Any]:
    """
    Computes participant-level multi-night averaged Bland-Altman agreement (N=47)
    for TST, SOL, WASO, SE, Deep%, REM%.
    Each subject has list of (y_true_valid, y_pred_valid) across nights*seeds;
    average ref and pred metrics within each subject first (resolving repeated-measures clustering).
    """
    subs = sorted(sub_night_pairs.keys())
    ba_out = {}
    for metric in BA_METRICS:
        ref_means = []
        pred_means = []
        for s in subs:
            r_list = []
            p_list = []
            for yt, yp in sub_night_pairs[s]:
                valid = (yt >= 0) & (yt < 4)
                rm = ClinicalHypnogramEvaluator.compute_night_metrics(yt[valid])
                pm = ClinicalHypnogramEvaluator.compute_night_metrics(yp[valid])
                r_list.append(rm[metric])
                p_list.append(pm[metric])
            ref_means.append(float(np.mean(r_list)))
            pred_means.append(float(np.mean(p_list)))
        ba_out[metric] = compute_bland_altman_stats(np.array(ref_means), np.array(pred_means))
    return ba_out


def compute_sleepaccel_ba(
    all_records: List[Dict[str, Any]],
    probs_by_sub: Dict[str, np.ndarray],  # sub -> (15, N_i, 4)
) -> Dict[str, Any]:
    out = {}
    for cohort_name, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        recs = [r for r in all_records if (not qc_only) or r["qc_pass"]]
        out[cohort_name] = {}
        for eval_mode in ["mean_single_model", "prob_ensemble"]:
            mode_ba = {}
            for metric in BA_METRICS:
                refs = []
                preds = []
                for rec in recs:
                    sub = rec["subject"]
                    yt = rec["y"]
                    valid = (yt >= 0) & (yt < 4)
                    yt_v = yt[valid]
                    ref_val = ClinicalHypnogramEvaluator.compute_night_metrics(yt_v)[metric]
                    p_stack = probs_by_sub[sub]
                    if eval_mode == "mean_single_model":
                        ckpt_preds = np.argmax(p_stack, axis=-1)
                        pred_val = float(np.mean([
                            ClinicalHypnogramEvaluator.compute_night_metrics(ckpt_preds[c][valid])[metric]
                            for c in range(p_stack.shape[0])
                        ]))
                    else:
                        ens_pred = np.argmax(np.mean(p_stack, axis=0), axis=-1)
                        pred_val = float(ClinicalHypnogramEvaluator.compute_night_metrics(ens_pred[valid])[metric])
                    refs.append(ref_val)
                    preds.append(pred_val)
                mode_ba[metric] = compute_bland_altman_stats(np.array(refs), np.array(preds))
            out[cohort_name][eval_mode] = mode_ba
    return out


@torch.no_grad()
def evaluate_model_bidsleep_oof(
    model_name: str,
    manifests: Dict[int, Dict[str, Any]],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    device: torch.device,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    """
    Runs 15-checkpoint OOF evaluation on BIDSleep (N=47).
    Returns subject-averaged metrics, summed 4x4 CM, and per-subject night pairs for Bland-Altman.
    """
    sub_seed_rows: Dict[str, List[Dict[str, float]]] = {}
    sub_night_pairs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    total_cm = np.zeros((4, 4), dtype=np.int64)

    for fold in FOLDS:
        test_subs = manifests[fold]["outer_test_subjects"]
        test_records = [r for s in test_subs for r in records_by_sub[s]]
        for seed in SEEDS:
            ckpt = get_checkpoint_path(model_name, fold, seed)
            eval_dev = torch.device("cpu") if quantize_int8 else device
            model = build_model_by_name(model_name, eval_dev)
            load_weights_into_model(model, ckpt, eval_dev)
            if quantize_int8:
                model = quantization.quantize_dynamic(
                    model, {nn.Linear, nn.GRU}, dtype=torch.qint8
                ).eval()

            predictor = make_predictor(model_name, model, eval_dev)

            by_sub_t: Dict[str, List[np.ndarray]] = {}
            by_sub_p: Dict[str, List[np.ndarray]] = {}
            if model_name == "SLAMSS_IFS":
                outs = predictor.predict_nights_batched(test_records, batch_size=16)
                for rec, out in zip(test_records, outs):
                    sub = rec["subject"]
                    yt = out["y_true"]
                    yp = out["y_pred"]
                    by_sub_t.setdefault(sub, []).append(yt)
                    by_sub_p.setdefault(sub, []).append(yp)
                    sub_night_pairs.setdefault(sub, []).append((yt, yp))
            else:
                for rec in test_records:
                    out = predictor.predict_night(rec)
                    sub = rec["subject"]
                    yt = out["y_true"]
                    yp = out["y_pred"]
                    by_sub_t.setdefault(sub, []).append(yt)
                    by_sub_p.setdefault(sub, []).append(yp)
                    sub_night_pairs.setdefault(sub, []).append((yt, yp))

            for sub in test_subs:
                yt_cat = np.concatenate(by_sub_t[sub])
                yp_cat = np.concatenate(by_sub_p[sub])
                dm = compute_detailed_metrics(yt_cat, yp_cat)
                total_cm += dm["cm"]
                row = {k: v for k, v in dm.items() if k != "cm"}
                sub_seed_rows.setdefault(sub, []).append(row)

    # Subject-averaged metrics across 3 seeds
    subs = sorted(sub_seed_rows.keys())
    metric_keys = [
        "macro_f1", "accuracy", "kappa",
        "f1_wake", "f1_light", "f1_deep", "f1_rem",
        "sens_wake", "sens_light", "sens_deep", "sens_rem",
        "spec_wake", "spec_light", "spec_deep", "spec_rem",
    ]
    sub_means: Dict[str, Dict[str, float]] = {}
    for s in subs:
        sub_means[s] = {
            k: float(np.nanmean([r[k] for r in sub_seed_rows[s]]))
            for k in metric_keys
        }

    summary_sub = {}
    for k in metric_keys:
        vals = np.array([sub_means[s][k] for s in subs], dtype=np.float64)
        scale = 1.0 if k == "kappa" else 100.0
        summary_sub[k] = {
            "mean": float(np.nanmean(vals) * scale),
            "sd": float(np.nanstd(vals, ddof=1) * scale),
        }

    ba = compute_bidsleep_ba_for_predictions(sub_night_pairs) if not quantize_int8 else None

    return {
        "model": model_name,
        "precision": "int8" if quantize_int8 else "fp32",
        "n_subjects": len(subs),
        "subject_mean_metrics": summary_sub,
        "pooled_cm_metrics": cm_to_pooled_stage_metrics(total_cm),
        "subject_macro_f1": {s: sub_means[s]["macro_f1"] for s in subs},
        "subject_accuracy": {s: sub_means[s]["accuracy"] for s in subs},
        "subject_kappa": {s: sub_means[s]["kappa"] for s in subs},
        "bland_altman": ba,
    }


@torch.no_grad()
def evaluate_model_sleepaccel(
    model_name: str,
    all_records: List[Dict[str, Any]],
    device: torch.device,
    quantize_int8: bool = False,
) -> Dict[str, Any]:
    """
    Runs 15-checkpoint strictly zero-shot evaluation on SleepAccel (n=25 & N=31).
    """
    probs_raw: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in all_records}
    eval_dev = torch.device("cpu") if quantize_int8 else device

    for fold in FOLDS:
        for seed in SEEDS:
            ckpt = get_checkpoint_path(model_name, fold, seed)
            model = build_model_by_name(model_name, eval_dev)
            load_weights_into_model(model, ckpt, eval_dev)
            if quantize_int8:
                model = quantization.quantize_dynamic(
                    model, {nn.Linear, nn.GRU}, dtype=torch.qint8
                ).eval()
            predictor = make_predictor(model_name, model, eval_dev)
            if model_name == "SLAMSS_IFS":
                outs = predictor.predict_nights_batched(all_records, batch_size=16)
                for rec, out in zip(all_records, outs):
                    probs_raw[rec["subject"]].append(out["probs"].astype(np.float32))
            else:
                for rec in all_records:
                    out = predictor.predict_night(rec)
                    probs_raw[rec["subject"]].append(out["probs"].astype(np.float32))

    probs_by_sub = {s: np.stack(v, axis=0) for s, v in probs_raw.items()}

    metric_keys = [
        "macro_f1", "accuracy", "kappa",
        "f1_wake", "f1_light", "f1_deep", "f1_rem",
        "sens_wake", "sens_light", "sens_deep", "sens_rem",
        "spec_wake", "spec_light", "spec_deep", "spec_rem",
    ]

    cohorts_out = {}
    per_subject_store: Dict[str, Dict[str, Dict[str, float]]] = {
        "mean_single_model": {},
        "prob_ensemble": {},
    }

    # Precompute per-subject single-model-mean and ensemble metrics + CMs
    sub_cm_single: Dict[str, np.ndarray] = {}
    sub_cm_ens: Dict[str, np.ndarray] = {}
    for rec in all_records:
        sub = rec["subject"]
        yt = rec["y"]
        p_stack = probs_by_sub[sub]
        ckpt_preds = np.argmax(p_stack, axis=-1)
        ens_pred = np.argmax(np.mean(p_stack, axis=0), axis=-1)

        dm_list = [compute_detailed_metrics(yt, ckpt_preds[c]) for c in range(p_stack.shape[0])]
        per_subject_store["mean_single_model"][sub] = {
            k: float(np.nanmean([d[k] for d in dm_list])) for k in metric_keys
        }
        sub_cm_single[sub] = np.sum([d["cm"] for d in dm_list], axis=0)

        dm_ens = compute_detailed_metrics(yt, ens_pred)
        per_subject_store["prob_ensemble"][sub] = {k: float(dm_ens[k]) for k in metric_keys}
        sub_cm_ens[sub] = dm_ens["cm"]

    for cohort_name, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        subs = sorted([r["subject"] for r in all_records if (not qc_only) or r["qc_pass"]])
        cohorts_out[cohort_name] = {"n_subjects": len(subs)}
        for eval_mode, cm_map in [("mean_single_model", sub_cm_single), ("prob_ensemble", sub_cm_ens)]:
            mode_summary = {}
            for k in metric_keys:
                vals = np.array([per_subject_store[eval_mode][s][k] for s in subs], dtype=np.float64)
                scale = 1.0 if k == "kappa" else 100.0
                ci_lo, ci_hi = participant_bootstrap_ci(vals * scale, n_boot=10000, alpha=0.05, seed=42)
                mode_summary[k] = {
                    "mean": float(np.nanmean(vals) * scale),
                    "sd": float(np.nanstd(vals, ddof=1) * scale),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                }
            cm_tot = np.sum([cm_map[s] for s in subs], axis=0)
            cohorts_out[cohort_name][eval_mode] = {
                "subject_mean_metrics": mode_summary,
                "pooled_cm_metrics": cm_to_pooled_stage_metrics(cm_tot),
                "subject_macro_f1": {s: per_subject_store[eval_mode][s]["macro_f1"] for s in subs},
                "subject_accuracy": {s: per_subject_store[eval_mode][s]["accuracy"] for s in subs},
                "subject_kappa": {s: per_subject_store[eval_mode][s]["kappa"] for s in subs},
            }

    ba = compute_sleepaccel_ba(all_records, probs_by_sub) if not quantize_int8 else None

    return {
        "model": model_name,
        "precision": "int8" if quantize_int8 else "fp32",
        "cohorts": cohorts_out,
        "bland_altman": ba,
    }


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[PART 1] Starting evaluation on gpu_dev={gpu_dev}, cpu_threads={torch.get_num_threads()}", flush=True)

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)
    print(f"[PART 1] Loaded BIDSleep ({len(records_by_sub)} subjects) and SleepAccel ({len(sa_records)} subjects, {sum(r['qc_pass'] for r in sa_records)} QC-clean).", flush=True)

    # 1. Evaluate all 6 models FP32 on BIDSleep and SleepAccel
    all_6_models = ["p1_100k", "W100", "ModelA", "full_v5", "P190", "SLAMSS_IFS"]
    fp32_bidsleep: Dict[str, Any] = {}
    fp32_sleepaccel: Dict[str, Any] = {}

    for m in all_6_models:
        tm = time.time()
        print(f"[FP32] Evaluating {m} on BIDSleep (N=47) & SleepAccel (N=31)...", flush=True)
        fp32_bidsleep[m] = evaluate_model_bidsleep_oof(m, manifests, records_by_sub, gpu_dev, quantize_int8=False)
        fp32_sleepaccel[m] = evaluate_model_sleepaccel(m, sa_records, gpu_dev, quantize_int8=False)
        b_f1 = fp32_bidsleep[m]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_sm = fp32_sleepaccel[m]["cohorts"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = fp32_sleepaccel[m]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        print(f"  -> {m} done in {time.time()-tm:.1f}s | BIDSleep F1={b_f1:.2f}% | SA(n=25) {s25_sm:.2f}% / {s25_en:.2f}%", flush=True)

    # 2. Task 1: W100 Zero-Shot on SleepAccel paired comparisons vs ModelA, p1_100k, SLAMSS_IFS
    task1_out: Dict[str, Any] = {
        "W100_sleepaccel": fp32_sleepaccel["W100"],
        "paired_comparisons": {},
    }
    for cohort_name in ["qc_clean_n25", "all_N31"]:
        task1_out["paired_comparisons"][cohort_name] = {}
        for eval_mode in ["mean_single_model", "prob_ensemble"]:
            w_map = fp32_sleepaccel["W100"]["cohorts"][cohort_name][eval_mode]["subject_macro_f1"]
            subs = sorted(w_map.keys())
            w_arr = np.array([w_map[s] for s in subs])
            comp = {}
            for ref in ["ModelA", "p1_100k", "SLAMSS_IFS"]:
                r_map = fp32_sleepaccel[ref]["cohorts"][cohort_name][eval_mode]["subject_macro_f1"]
                r_arr = np.array([r_map[s] for s in subs])
                comp[f"W100_vs_{ref}"] = paired_stats_dict(w_arr, r_arr, scale=100.0, seed=42, n_boot=10000)
            task1_out["paired_comparisons"][cohort_name][eval_mode] = comp

    with open(os.path.join(OUT_DIR, "part1_task1_w100_sleepaccel.json"), "w", encoding="utf-8") as f:
        json.dump(task1_out, f, indent=2)
    print("[TASK 1] Saved part1_task1_w100_sleepaccel.json", flush=True)

    # 3. Task 2: Dynamic INT8 Quantized Accuracy Across p1_100k, W100, full_v5, P190 on Both Datasets
    int8_models = ["p1_100k", "W100", "full_v5", "P190"]
    task2_out: Dict[str, Any] = {"models": {}}
    for m in int8_models:
        tm = time.time()
        print(f"[INT8] Evaluating Dynamic INT8 {m} on BIDSleep (N=47) & SleepAccel (N=31) on CPU...", flush=True)
        # Also evaluate FP32 on CPU? No, GPU FP32 vs CPU FP32 is ~1e-6; we compare INT8 (CPU) vs FP32!
        int8_b = evaluate_model_bidsleep_oof(m, manifests, records_by_sub, torch.device("cpu"), quantize_int8=True)
        int8_s = evaluate_model_sleepaccel(m, sa_records, torch.device("cpu"), quantize_int8=True)

        # Paired INT8 - FP32 deltas on BIDSleep
        b_subs = sorted(fp32_bidsleep[m]["subject_macro_f1"].keys())
        b_deltas = {}
        for metric_key, field, scale in [
            ("macro_f1_pp", "subject_macro_f1", 100.0),
            ("accuracy_pp", "subject_accuracy", 100.0),
            ("kappa", "subject_kappa", 1.0),
        ]:
            v_i8 = np.array([int8_b[field][s] for s in b_subs])
            v_f32 = np.array([fp32_bidsleep[m][field][s] for s in b_subs])
            b_deltas[metric_key] = paired_stats_dict(v_i8, v_f32, scale=scale, seed=42, n_boot=10000)

        # Paired INT8 - FP32 deltas on SleepAccel
        s_deltas: Dict[str, Any] = {}
        for cohort_name in ["qc_clean_n25", "all_N31"]:
            s_deltas[cohort_name] = {}
            for eval_mode in ["mean_single_model", "prob_ensemble"]:
                s_subs = sorted(fp32_sleepaccel[m]["cohorts"][cohort_name][eval_mode]["subject_macro_f1"].keys())
                m_deltas = {}
                for metric_key, field, scale in [
                    ("macro_f1_pp", "subject_macro_f1", 100.0),
                    ("accuracy_pp", "subject_accuracy", 100.0),
                    ("kappa", "subject_kappa", 1.0),
                ]:
                    v_i8 = np.array([int8_s["cohorts"][cohort_name][eval_mode][field][s] for s in s_subs])
                    v_f32 = np.array([fp32_sleepaccel[m]["cohorts"][cohort_name][eval_mode][field][s] for s in s_subs])
                    m_deltas[metric_key] = paired_stats_dict(v_i8, v_f32, scale=scale, seed=42, n_boot=10000)
                s_deltas[cohort_name][eval_mode] = m_deltas

        task2_out["models"][m] = {
            "bidsleep_int8": {
                "subject_mean_metrics": int8_b["subject_mean_metrics"],
                "pooled_cm_metrics": int8_b["pooled_cm_metrics"],
                "int8_minus_fp32": b_deltas,
            },
            "sleepaccel_int8": {
                "cohorts": {
                    c: {
                        em: {
                            "subject_mean_metrics": int8_s["cohorts"][c][em]["subject_mean_metrics"],
                            "int8_minus_fp32": s_deltas[c][em],
                        }
                        for em in ["mean_single_model", "prob_ensemble"]
                    }
                    for c in ["qc_clean_n25", "all_N31"]
                }
            },
        }
        print(
            f"  -> INT8 {m} done in {time.time()-tm:.1f}s | "
            f"BIDSleep dF1={b_deltas['macro_f1_pp']['mean_diff']:+.4f} pp | "
            f"SA(n=25,sm) dF1={s_deltas['qc_clean_n25']['mean_single_model']['macro_f1_pp']['mean_diff']:+.4f} pp",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "part1_task2_int8_accuracy.json"), "w", encoding="utf-8") as f:
        json.dump(task2_out, f, indent=2)
    print("[TASK 2] Saved part1_task2_int8_accuracy.json", flush=True)

    # 4. Task 3: Save complete per-stage metrics, 4x4 CMs, and Bland-Altman for all 6 models on both datasets
    task3_out = {
        "bidsleep_N47": fp32_bidsleep,
        "sleepaccel": fp32_sleepaccel,
    }
    with open(os.path.join(OUT_DIR, "part1_task3_perstage_cm_ba.json"), "w", encoding="utf-8") as f:
        json.dump(task3_out, f, indent=2)
    print("[TASK 3] Saved part1_task3_perstage_cm_ba.json", flush=True)

    # 5. Task 4a: Full BIDSleep (N=47) Paired Statistics + Holm + Non-Inferiority + Subject Quantiles
    pairs = [
        ("p1_100k_vs_SLAMSS_IFS", "p1_100k", "SLAMSS_IFS"),
        ("W100_vs_SLAMSS_IFS", "W100", "SLAMSS_IFS"),
        ("W100_vs_ModelA", "W100", "ModelA"),
        ("full_v5_vs_P190", "full_v5", "P190"),
    ]
    subs_47 = sorted(fp32_bidsleep["W100"]["subject_macro_f1"].keys())
    paired_rows = []
    raw_ps = []
    for label, ma, mb in pairs:
        va = np.array([fp32_bidsleep[ma]["subject_macro_f1"][s] for s in subs_47])
        vb = np.array([fp32_bidsleep[mb]["subject_macro_f1"][s] for s in subs_47])
        ps = paired_stats_dict(va, vb, scale=100.0, seed=42, n_boot=10000)
        diff_pp = (va - vb) * 100.0
        ps["pair"] = label
        ps["model_a"] = ma
        ps["model_b"] = mb
        ps["non_inferiority_neg1_5pp"] = non_inferiority_check(diff_pp, -1.5, ps["ci95_low"])
        ps["non_inferiority_neg2_0pp"] = non_inferiority_check(diff_pp, -2.0, ps["ci95_low"])
        paired_rows.append(ps)
        raw_ps.append(ps["wilcoxon_p"])

    holm_ps = holm_bonferroni(raw_ps)
    for row, hp in zip(paired_rows, holm_ps):
        row["holm_adjusted_p"] = float(hp)

    distributions = {
        m: summarize_subject_distribution(fp32_bidsleep[m]["subject_macro_f1"])
        for m in all_6_models
    }

    task4a_out = {
        "bidsleep_paired_table": paired_rows,
        "subject_level_distributions_N47": distributions,
    }
    with open(os.path.join(OUT_DIR, "part1_task4_paired_stats_dist.json"), "w", encoding="utf-8") as f:
        json.dump(task4a_out, f, indent=2)
    print(f"[TASK 4a] Saved part1_task4_paired_stats_dist.json (Total elapsed: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
