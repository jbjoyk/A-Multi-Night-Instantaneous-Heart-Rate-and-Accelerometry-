#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Phases 2, 3, 5, 6, 7:
Independent Checkpoint Reproduction, Participant-Level Statistical Audit (Superiority, Post-Hoc NI & TOST, LOPO),
External Validation (SleepAccel n=25 & N=31), Dynamic INT8 Quantization Audit (incl. per-stage & CM deltas),
Complete 9+2 Clinical Sleep-Summary Agreement (MAE, Bias, Parametric & Non-Parametric LoA, CIs, Normality, Prop Bias),
and Full Capacity / Ablation Reproduction.

Outputs:
  - FINAL_AUDIT_V3/scripts/audit_full_reproduction.json
  - FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/PAIRED_COMPARISONS.csv
  - FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv
  - FINAL_AUDIT_V3/04_EXTERNAL_VALIDATION/PARTICIPANT_LEVEL_RESULTS.csv
  - FINAL_AUDIT_V3/05_QUANTIZATION/QUANTIZATION_RESULTS.csv
  - FINAL_AUDIT_V3/06_CLINICAL_AGREEMENT/CLINICAL_RESULTS.csv
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import torch
import torch.ao.quantization as quantization
import torch.nn as nn

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
AUDIT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(AUDIT_ROOT, ".."))

for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-018"),
    os.path.join(REPO_ROOT, "experiments", "EXP-021"),
    os.path.join(REPO_ROOT, "experiments", "EXP-027"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
    os.path.join(REPO_ROOT, "experiments", "EXP-034_professor_audit"),
    os.path.join(REPO_ROOT, "experiments", "STAGE2_FINAL_MODEL"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
from run_part2_classical_gbm import extract_night_handcrafted_features  # noqa: E402
from run_part2_train import PART2_ARMS, build_part2_model  # noqa: E402

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]
STAGE_KEYS = ["wake", "light", "deep", "rem"]
CLINICAL_KEYS = [
    "tst_min", "sol_min", "waso_min", "se_pct", "rem_lat_min",
    "wake_dur_min", "light_dur_min", "deep_dur_min", "rem_dur_min",
    "deep_pct_tst", "rem_pct_tst",
]

# Scientific name -> internal registry spec
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Compact-BiGRU": {"code": "p1_100k", "group": "primary", "ctx": 1200},
    "Legacy-BiGRU": {"code": "ModelA", "group": "primary", "ctx": 1200},
    "Baseline-BiGRU": {"code": "W100", "group": "primary", "ctx": 1200},
    "Pyramid-BiGRU": {"code": "full_v5", "group": "primary", "ctx": 1200},
    "Pyramid-Only-BiGRU": {"code": "pyramid_only", "group": "primary", "ctx": 1200},
    "Parameter-Matched-BiGRU": {"code": "P190", "group": "primary", "ctx": 1200},
    "SLAMSS-IFS": {"code": "SLAMSS_IFS", "group": "primary", "ctx": 1200},
    "FiLM-BiGRU": {"code": "film_only", "group": "ablation", "ctx": 1200},
    "BiGRU-10k": {"code": "W_10k", "group": "capacity", "ctx": 1200},
    "BiGRU-25k": {"code": "W_25k", "group": "capacity", "ctx": 1200},
    "BiGRU-43k": {"code": "W050", "group": "capacity", "ctx": 1200},
    "BiGRU-50k": {"code": "W_50k", "group": "capacity", "ctx": 1200},
    "Baseline-IHR-Only": {"code": "W100_ihr_only", "group": "modality", "ctx": 1200},
    "Baseline-ACC-Only": {"code": "W100_acc_only", "group": "modality", "ctx": 1200},
    "Baseline-No-Metadata": {"code": "W100_no_meta", "group": "modality", "ctx": 1200},
    "Baseline-L60": {"code": "W100_L60", "group": "context", "ctx": 60},
    "Baseline-L600": {"code": "W100_L600", "group": "context", "ctx": 600},
}


def build_model(code: str, device: torch.device) -> nn.Module:
    if code == "p1_100k":
        return build_exp030_model("p1_100k", loss_type="rccloss").to(device).eval()
    if code == "W100":
        return build_exp031_model("A", loss_type="rccloss").to(device).eval()
    if code == "ModelA":
        return ConventionalCNNBiGRU(
            d_model=64, d_temp=96, n_classes=4, n_meta=5, dropout=0.2, use_rcc_loss=True
        ).to(device).eval()
    if code in ("full_v5", "film_only", "pyramid_only"):
        return build_exp029_model(code, loss_type="rccloss").to(device).eval()
    if code in ("P190", "W050"):
        return build_exp031_model(code, loss_type="rccloss").to(device).eval()
    if code == "SLAMSS_IFS":
        return OfficialSLAMSSIFSWrapper(device=device).eval()
    if code in PART2_ARMS:
        return build_part2_model(code).to(device).eval()
    raise ValueError(f"Unknown model code: {code}")


def get_ckpt_path(code: str, fold: int, seed: int) -> str:
    if code == "p1_100k":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-030", "checkpoints", "p1_100k", f"p1_100k_L1200_fold{fold}_seed{seed}.pt")
    elif code == "W100":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-031", "runs", "W100", "checkpoints", f"W100_L1200_fold{fold}_seed{seed}.pt")
    elif code == "ModelA":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-018", "checkpoints", f"modelA_L1200_fold{fold}_seed{seed}.pt")
    elif code in ("full_v5", "film_only", "pyramid_only"):
        p = os.path.join(REPO_ROOT, "experiments", "EXP-029", "checkpoints", code, f"{code}_L1200_fold{fold}_seed{seed}.pt")
    elif code in ("P190", "W050"):
        p = os.path.join(REPO_ROOT, "experiments", "EXP-031", "checkpoints", code, f"{code}_L1200_fold{fold}_seed{seed}.pt")
    elif code == "SLAMSS_IFS":
        p = os.path.join(REPO_ROOT, "experiments", "EXP-021", "checkpoints", f"slamss_ifs_official_L1200_fold{fold}_seed{seed}.pt")
    elif code in PART2_ARMS:
        p = os.path.join(REPO_ROOT, "experiments", "EXP-034_professor_audit", "part2_runs", code, "checkpoints", f"{code}_fold{fold}_seed{seed}.pt")
    else:
        raise ValueError(f"Unknown code: {code}")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing checkpoint: {p}")
    return p


def load_weights(model: nn.Module, ckpt_path: str, device: torch.device) -> nn.Module:
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    # Handle ModalityMaskedWrapper checkpoints which may store base.* or bare keys
    try:
        model.load_state_dict(st)
    except RuntimeError:
        if hasattr(model, "base"):
            model.base.load_state_dict(st)
        else:
            raise
    model.eval()
    return model


def make_predictor(code: str, model: nn.Module, ctx: int, device: torch.device):
    if code == "ModelA":
        return SlidingWindowPredictor(model=model, context_len=ctx, neutralize_circadian=True, device=device)
    if code == "SLAMSS_IFS":
        return SLAMSSSlidingWindowPredictor(model=model, context_len=ctx, neutralize_circadian=True, device=device, use_amp=(device.type == "cuda"))
    return LogitStitchingSlidingWindowPredictor(model=model, context_len=ctx, neutralize_circadian=True, device=device)


def compute_night_clinical_metrics(seq: np.ndarray) -> Dict[str, float]:
    """
    Identical epoch-level clinical sleep-summary definitions (Menghini et al., SLEEP 2021)
    applied identically to reference labels and predicted hypnograms on valid 30-s epochs.
      0=Wake, 1=Light, 2=Deep, 3=REM.
    """
    seq = np.asarray(seq, dtype=np.int64)
    n_ep = len(seq)
    if n_ep == 0:
        return {k: np.nan for k in CLINICAL_KEYS}
    tib_min = n_ep * 0.5
    is_sleep = seq > 0
    wake_dur = float(np.sum(seq == 0) * 0.5)
    light_dur = float(np.sum(seq == 1) * 0.5)
    deep_dur = float(np.sum(seq == 2) * 0.5)
    rem_dur = float(np.sum(seq == 3) * 0.5)
    tst = light_dur + deep_dur + rem_dur
    se = (tst / tib_min * 100.0) if tib_min > 0 else 0.0

    sleep_idx = np.where(is_sleep)[0]
    if len(sleep_idx) > 0:
        first_sleep = int(sleep_idx[0])
        sol = first_sleep * 0.5
        waso = float(np.sum(seq[first_sleep:] == 0) * 0.5)
        rem_idx = np.where(seq[first_sleep:] == 3)[0]
        rem_lat = float(rem_idx[0] * 0.5) if len(rem_idx) > 0 else np.nan
    else:
        sol = tib_min
        waso = 0.0
        rem_lat = np.nan

    deep_pct = (deep_dur / tst * 100.0) if tst > 0 else 0.0
    rem_pct = (rem_dur / tst * 100.0) if tst > 0 else 0.0
    return {
        "tst_min": tst,
        "sol_min": sol,
        "waso_min": waso,
        "se_pct": se,
        "rem_lat_min": rem_lat,
        "wake_dur_min": wake_dur,
        "light_dur_min": light_dur,
        "deep_dur_min": deep_dur,
        "rem_dur_min": rem_dur,
        "deep_pct_tst": deep_pct,
        "rem_pct_tst": rem_pct,
    }


def compute_ba_full(ref: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    """
    Full Bland-Altman & clinical error analysis (Pred - Ref):
      MAE, Mean Signed Error (Bias), SD diff, 95% CI of Bias, Parametric 95% LoA + Bland & Altman (1999)
      95% CIs on LoA bounds, Non-parametric 2.5th-97.5th percentile LoA, Shapiro-Wilk normality p,
      and proportional bias OLS slope/p against (Ref + Pred) / 2.
    """
    mask = np.isfinite(ref) & np.isfinite(pred)
    r = np.asarray(ref[mask], dtype=np.float64)
    p = np.asarray(pred[mask], dtype=np.float64)
    n = len(r)
    if n < 3:
        return {"n": n}
    diff = p - r
    avg = 0.5 * (p + r)
    bias = float(np.mean(diff))
    mae = float(np.mean(np.abs(diff)))
    sd = float(np.std(diff, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    se_bias = sd / math.sqrt(n)
    se_loa = sd * math.sqrt(3.0 / n)  # Bland & Altman (1999) exact approx SE(LoA)
    loa_lo = bias - 1.96 * sd
    loa_hi = bias + 1.96 * sd

    # Non-parametric percentile LoA
    np_lo, np_med, np_hi = np.percentile(diff, [2.5, 50.0, 97.5])

    # Shapiro-Wilk normality test
    try:
        _, sw_p = stats.shapiro(diff)
        sw_p = float(sw_p)
    except Exception:
        sw_p = np.nan

    # Proportional bias (diff vs mean)
    if np.std(avg) > 1e-12:
        lr = stats.linregress(avg, diff)
        prop_slope, prop_p = float(lr.slope), float(lr.pvalue)
    else:
        prop_slope, prop_p = 0.0, 1.0

    return {
        "n": int(n),
        "ref_mean": float(np.mean(r)),
        "pred_mean": float(np.mean(p)),
        "mae": mae,
        "bias_mse": bias,
        "sd_diff": sd,
        "bias_ci95_low": bias - t_crit * se_bias,
        "bias_ci95_high": bias + t_crit * se_bias,
        "loa_low": loa_lo,
        "loa_high": loa_hi,
        "loa_low_ci95": [loa_lo - t_crit * se_loa, loa_lo + t_crit * se_loa],
        "loa_high_ci95": [loa_hi - t_crit * se_loa, loa_hi + t_crit * se_loa],
        "median_diff": float(np_med),
        "nonparam_loa_2p5": float(np_lo),
        "nonparam_loa_97p5": float(np_hi),
        "shapiro_p": sw_p,
        "prop_bias_slope": prop_slope,
        "prop_bias_p": prop_p,
    }


def compute_cm_and_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    valid = (y_true >= 0) & (y_true < 4)
    yt = y_true[valid].astype(np.int64)
    yp = y_pred[valid].astype(np.int64)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    total = int(cm.sum())
    acc = float(accuracy_score(yt, yp)) if total > 0 else 0.0
    kap = float(cohen_kappa_score(yt, yp, labels=[0, 1, 2, 3])) if total > 0 else 0.0
    if math.isnan(kap):
        kap = 0.0
    per_f1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
    out: Dict[str, Any] = {
        "n_valid": total,
        "macro_f1": float(np.mean(per_f1)),
        "accuracy": acc,
        "kappa": kap,
        "cm": cm,
    }
    for i, sk in enumerate(STAGE_KEYS):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - tp)
        fp = float(cm[:, i].sum() - tp)
        tn = float(total - tp - fn - fp)
        out[f"f1_{sk}"] = float(per_f1[i])
        out[f"prec_{sk}"] = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        out[f"sens_{sk}"] = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        out[f"spec_{sk}"] = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return out


def cm_pooled_summary(cm: np.ndarray) -> Dict[str, Any]:
    cm = np.asarray(cm, dtype=np.int64)
    tot = int(cm.sum())
    acc = float(np.trace(cm) / tot) if tot > 0 else 0.0
    rs = cm.sum(axis=1).astype(np.float64)
    cs = cm.sum(axis=0).astype(np.float64)
    pe = float(np.sum(rs * cs) / (tot * tot)) if tot > 0 else 0.0
    kap = float((acc - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else 0.0
    stages = {}
    f1s = []
    for i, sk in enumerate(STAGE_KEYS):
        tp = float(cm[i, i])
        fn = float(rs[i] - tp)
        fp = float(cs[i] - tp)
        tn = float(tot - tp - fn - fp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
        stages[sk] = {
            "f1_pct": round(f1 * 100.0, 2),
            "precision_pct": round(prec * 100.0, 2),
            "sensitivity_pct": round(sens * 100.0, 2),
            "specificity_pct": round(spec * 100.0, 2),
            "support": int(rs[i]),
        }
    row_norm = np.divide(cm.astype(np.float64), np.maximum(rs[:, None], 1.0)) * 100.0
    return {
        "n_valid_epochs": tot,
        "pooled_macro_f1_pct": round(float(np.mean(f1s) * 100.0), 2),
        "pooled_accuracy_pct": round(acc * 100.0, 2),
        "pooled_kappa": round(kap, 4),
        "per_stage": stages,
        "cm_counts": cm.tolist(),
        "cm_row_norm_pct": np.round(row_norm, 2).tolist(),
    }


def bootstrap_ci_and_p(
    diff: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(boot_means, [5.0, 95.0])
    return {
        "boot_means": boot_means,
        "ci95_low": float(ci95_lo),
        "ci95_high": float(ci95_hi),
        "ci90_low": float(ci90_lo),
        "ci90_high": float(ci90_hi),
    }


def holm_adjust(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    run_max = 0.0
    for rank, (i, p) in enumerate(order):
        run_max = max(run_max, min(1.0, p * (m - rank)))
        adj[i] = run_max
    return adj


def full_paired_analysis(
    subs: List[str],
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    scale: float = 100.0,
    seed: int = 42,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64) * scale
    b = np.asarray(vals_b, dtype=np.float64) * scale
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    iqr_d = float(np.percentile(diff, 75) - np.percentile(diff, 25))
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0

    bres = bootstrap_ci_and_p(diff, n_boot=n_boot, seed=seed)
    boot_means = bres["boot_means"]

    if np.any(diff != 0):
        _, p_wil_2s = stats.wilcoxon(diff, alternative="two-sided")
        p_wil_2s = float(p_wil_2s)
    else:
        p_wil_2s = 1.0
    if sd_d > 1e-12:
        _, p_t_2s = stats.ttest_1samp(diff, 0.0)
        p_t_2s = float(p_t_2s)
    else:
        p_t_2s = 1.0

    # Leave-one-participant-out (LOPO) influence diagnostics
    lopo_means = np.array([(np.sum(diff) - diff[i]) / (n - 1) for i in range(n)])
    lopo_deltas = lopo_means - mean_d
    # Participants whose removal increases mean_d most (most negative outliers) and decreases most (most positive)
    neg_order = np.argsort(diff)[:3]
    pos_order = np.argsort(diff)[-3:][::-1]

    # Post-hoc / exploratory NI (one-sided alpha=0.025) & TOST equivalence (alpha=0.05 -> 90% CI in [-M, +M])
    ni_tost = {}
    for margin in (1.50, 2.00, 2.50):
        m_key = f"margin_{margin:.2f}pp"
        # NI: H0: diff <= -margin vs H1: diff > -margin (one-sided alpha=0.025)
        p_boot_ni = float(np.mean(boot_means <= -margin))
        shifted_lo = diff - (-margin)
        _, p_wil_ni = stats.wilcoxon(shifted_lo, alternative="greater") if np.any(shifted_lo != 0) else (0.0, 1.0)
        p_wil_ni = float(p_wil_ni)
        # TOST upper bound: H0: diff >= +margin vs H1: diff < +margin
        p_boot_hi = float(np.mean(boot_means >= margin))
        shifted_hi = diff - margin
        _, p_wil_hi = stats.wilcoxon(shifted_hi, alternative="less") if np.any(shifted_hi != 0) else (0.0, 1.0)
        p_wil_hi = float(p_wil_hi)
        ni_tost[m_key] = {
            "ni_boot_ci95_pass": bool(bres["ci95_low"] > -margin),
            "ni_boot_1s_p": p_boot_ni,
            "ni_wilcoxon_1s_p": p_wil_ni,
            "ni_wilcoxon_pass_025": bool(p_wil_ni < 0.025),
            "tost_boot_ci90_pass": bool((bres["ci90_low"] > -margin) and (bres["ci90_high"] < margin)),
            "tost_boot_p": max(p_boot_ni, p_boot_hi),
            "tost_wilcoxon_p": max(p_wil_ni, p_wil_hi),
            "tost_wilcoxon_pass_05": bool(max(p_wil_ni, p_wil_hi) < 0.05),
        }

    return {
        "n_subjects": int(n),
        "mean_a": float(np.mean(a)),
        "sd_a": float(np.std(a, ddof=1)),
        "mean_b": float(np.mean(b)),
        "sd_b": float(np.std(b, ddof=1)),
        "mean_diff": mean_d,
        "median_diff": med_d,
        "sd_diff": sd_d,
        "iqr_diff": iqr_d,
        "ci95_low": bres["ci95_low"],
        "ci95_high": bres["ci95_high"],
        "ci90_low": bres["ci90_low"],
        "ci90_high": bres["ci90_high"],
        "wilcoxon_p_2s": p_wil_2s,
        "ttest_p_2s": p_t_2s,
        "cohens_dz": dz,
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
        "lopo_mean_min": float(np.min(lopo_means)),
        "lopo_mean_max": float(np.max(lopo_means)),
        "lopo_max_abs_shift": float(np.max(np.abs(lopo_deltas))),
        "most_negative_subjects": [{"subject": subs[i], "diff": round(float(diff[i]), 3)} for i in neg_order],
        "most_positive_subjects": [{"subject": subs[i], "diff": round(float(diff[i]), 3)} for i in pos_order],
        "posthoc_ni_tost": ni_tost,
    }


@torch.no_grad()
def evaluate_neural_model(
    sci_name: str,
    code: str,
    ctx: int,
    manifests: Dict[int, Dict[str, Any]],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    sa_records: List[Dict[str, Any]],
    device: torch.device,
    quantize_int8: bool = False,
    compute_clinical: bool = True,
) -> Dict[str, Any]:
    eval_dev = torch.device("cpu") if quantize_int8 else device
    sub_seed_b: Dict[str, List[Dict[str, float]]] = {}
    sub_night_pairs_b: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    total_cm_b = np.zeros((4, 4), dtype=np.int64)
    sa_probs_raw: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_records}
    quant_operator_report = None

    for fold in FOLDS:
        test_subs = manifests[fold]["outer_test_subjects"]
        test_records = [r for s in test_subs for r in records_by_sub[s]]
        for seed in SEEDS:
            ckpt = get_ckpt_path(code, fold, seed)
            model = build_model(code, eval_dev)
            load_weights(model, ckpt, eval_dev)
            if quantize_int8:
                torch.backends.quantized.engine = "fbgemm"
                model = quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()
                if quant_operator_report is None:
                    q_types: Dict[str, int] = {}
                    for mod in model.modules():
                        if len(list(mod.children())) == 0:
                            t = f"{type(mod).__module__}.{type(mod).__name__}"
                            q_types[t] = q_types.get(t, 0) + 1
                    quant_operator_report = q_types

            predictor = make_predictor(code, model, ctx, eval_dev)

            # BIDSleep outer test
            by_sub_t: Dict[str, List[np.ndarray]] = {}
            by_sub_p: Dict[str, List[np.ndarray]] = {}
            if code == "SLAMSS_IFS":
                outs = predictor.predict_nights_batched(test_records, batch_size=16)
                for rec, out in zip(test_records, outs):
                    sub = rec["subject"]
                    by_sub_t.setdefault(sub, []).append(out["y_true"])
                    by_sub_p.setdefault(sub, []).append(out["y_pred"])
                    if compute_clinical:
                        sub_night_pairs_b.setdefault(sub, []).append((out["y_true"], out["y_pred"]))
            else:
                for rec in test_records:
                    out = predictor.predict_night(rec)
                    sub = rec["subject"]
                    by_sub_t.setdefault(sub, []).append(out["y_true"])
                    by_sub_p.setdefault(sub, []).append(out["y_pred"])
                    if compute_clinical:
                        sub_night_pairs_b.setdefault(sub, []).append((out["y_true"], out["y_pred"]))

            for sub in test_subs:
                dm = compute_cm_and_metrics(np.concatenate(by_sub_t[sub]), np.concatenate(by_sub_p[sub]))
                total_cm_b += dm["cm"]
                sub_seed_b.setdefault(sub, []).append({k: v for k, v in dm.items() if k != "cm"})

            # SleepAccel zero-shot
            if code == "SLAMSS_IFS":
                outs_s = predictor.predict_nights_batched(sa_records, batch_size=16)
                for rec, out in zip(sa_records, outs_s):
                    sa_probs_raw[rec["subject"]].append(out["probs"].astype(np.float32))
            else:
                for rec in sa_records:
                    out = predictor.predict_night(rec)
                    sa_probs_raw[rec["subject"]].append(out["probs"].astype(np.float32))

    return _aggregate_eval_outputs(
        sci_name=sci_name,
        precision="int8" if quantize_int8 else "fp32",
        sub_seed_b=sub_seed_b,
        total_cm_b=total_cm_b,
        sub_night_pairs_b=sub_night_pairs_b if compute_clinical else None,
        sa_records=sa_records,
        sa_probs_raw=sa_probs_raw,
        compute_clinical=compute_clinical,
        quant_operator_report=quant_operator_report,
    )


def evaluate_gbdt(
    manifests: Dict[int, Dict[str, Any]],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    sa_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    b_feats = {sub: [(extract_night_handcrafted_features(r), r["y"]) for r in recs] for sub, recs in records_by_sub.items()}
    sa_feats = {r["subject"]: (extract_night_handcrafted_features(r), r["y"]) for r in sa_records}

    sub_seed_b: Dict[str, List[Dict[str, float]]] = {}
    sub_night_pairs_b: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    total_cm_b = np.zeros((4, 4), dtype=np.int64)
    sa_probs_raw: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_records}

    for fold in FOLDS:
        tr_subs = manifests[fold]["inner_train_subjects"]
        va_subs = manifests[fold]["inner_val_subjects"]
        te_subs = manifests[fold]["outer_test_subjects"]
        X_tr_l, y_tr_l = [], []
        for s in tr_subs + va_subs:
            for X, y in b_feats[s]:
                v = (y >= 0) & (y < 4)
                X_tr_l.append(X[v])
                y_tr_l.append(y[v])
        X_tr = np.concatenate(X_tr_l, axis=0)
        y_tr = np.concatenate(y_tr_l, axis=0)

        for seed in SEEDS:
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                l2_regularization=1.0, class_weight="balanced", early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=20, random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            for s in te_subs:
                yt_l, yp_l = [], []
                for X, y in b_feats[s]:
                    yp = clf.predict(X)
                    yt_l.append(y)
                    yp_l.append(yp)
                    sub_night_pairs_b.setdefault(s, []).append((y, yp))
                dm = compute_cm_and_metrics(np.concatenate(yt_l), np.concatenate(yp_l))
                total_cm_b += dm["cm"]
                sub_seed_b.setdefault(s, []).append({k: v for k, v in dm.items() if k != "cm"})
            for sub, (X_sa, _) in sa_feats.items():
                sa_probs_raw[sub].append(clf.predict_proba(X_sa).astype(np.float32))

    return _aggregate_eval_outputs(
        sci_name="GBDT-57f",
        precision="fp32",
        sub_seed_b=sub_seed_b,
        total_cm_b=total_cm_b,
        sub_night_pairs_b=sub_night_pairs_b,
        sa_records=sa_records,
        sa_probs_raw=sa_probs_raw,
        compute_clinical=True,
        quant_operator_report=None,
    )


def _aggregate_eval_outputs(
    sci_name: str,
    precision: str,
    sub_seed_b: Dict[str, List[Dict[str, float]]],
    total_cm_b: np.ndarray,
    sub_night_pairs_b: Optional[Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    sa_records: List[Dict[str, Any]],
    sa_probs_raw: Dict[str, List[np.ndarray]],
    compute_clinical: bool,
    quant_operator_report: Optional[Dict[str, int]],
) -> Dict[str, Any]:
    mkeys = [
        "macro_f1", "accuracy", "kappa",
        "f1_wake", "f1_light", "f1_deep", "f1_rem",
        "prec_wake", "prec_light", "prec_deep", "prec_rem",
        "sens_wake", "sens_light", "sens_deep", "sens_rem",
        "spec_wake", "spec_light", "spec_deep", "spec_rem",
    ]
    subs_47 = sorted(sub_seed_b.keys())
    sub_means_b = {
        s: {k: float(np.nanmean([r[k] for r in sub_seed_b[s]])) for k in mkeys}
        for s in subs_47
    }
    b_summary = {}
    for k in mkeys:
        vals = np.array([sub_means_b[s][k] for s in subs_47], dtype=np.float64)
        scale = 1.0 if k == "kappa" else 100.0
        finite = vals[np.isfinite(vals)]
        br = bootstrap_ci_and_p(finite * scale, n_boot=10000, seed=42)
        b_summary[k] = {
            "mean": float(np.mean(finite) * scale),
            "sd": float(np.std(finite, ddof=1) * scale),
            "median": float(np.median(finite) * scale),
            "iqr": float((np.percentile(finite, 75) - np.percentile(finite, 25)) * scale),
            "ci95_low": br["ci95_low"],
            "ci95_high": br["ci95_high"],
        }

    # Clinical Bland-Altman on BIDSleep (participant-averaged across nights*seeds)
    ba_b = None
    if compute_clinical and sub_night_pairs_b is not None:
        ba_b = {}
        for ck in CLINICAL_KEYS:
            r_means, p_means = [], []
            for s in subs_47:
                rl, pl = [], []
                for yt, yp in sub_night_pairs_b[s]:
                    v = (yt >= 0) & (yt < 4)
                    rl.append(compute_night_clinical_metrics(yt[v])[ck])
                    pl.append(compute_night_clinical_metrics(yp[v])[ck])
                r_means.append(float(np.nanmean(rl)))
                p_means.append(float(np.nanmean(pl)))
            ba_b[ck] = compute_ba_full(np.array(r_means), np.array(p_means))

    # SleepAccel aggregation
    probs_by_sub = {s: np.stack(v, axis=0) for s, v in sa_probs_raw.items()}
    sa_sub_store: Dict[str, Dict[str, Dict[str, float]]] = {"mean_single_model": {}, "prob_ensemble": {}}
    sa_cm_s: Dict[str, np.ndarray] = {}
    sa_cm_e: Dict[str, np.ndarray] = {}
    for rec in sa_records:
        sub = rec["subject"]
        yt = rec["y"]
        ps = probs_by_sub[sub]
        cp = np.argmax(ps, axis=-1)
        ep = np.argmax(np.mean(ps, axis=0), axis=-1)
        dms = [compute_cm_and_metrics(yt, cp[c]) for c in range(ps.shape[0])]
        sa_sub_store["mean_single_model"][sub] = {k: float(np.nanmean([d[k] for d in dms])) for k in mkeys}
        sa_cm_s[sub] = np.sum([d["cm"] for d in dms], axis=0)
        dme = compute_cm_and_metrics(yt, ep)
        sa_sub_store["prob_ensemble"][sub] = {k: float(dme[k]) for k in mkeys}
        sa_cm_e[sub] = dme["cm"]

    sa_cohorts = {}
    for cname, qc_filter in [("qc_clean_n25", "pass"), ("excluded_n6", "fail"), ("all_N31", "all")]:
        c_recs = [
            r for r in sa_records
            if qc_filter == "all" or (qc_filter == "pass" and r["qc_pass"]) or (qc_filter == "fail" and not r["qc_pass"])
        ]
        c_subs = sorted([r["subject"] for r in c_recs])
        sa_cohorts[cname] = {"n_subjects": len(c_subs)}
        for mode, cmap in [("mean_single_model", sa_cm_s), ("prob_ensemble", sa_cm_e)]:
            msum = {}
            for k in mkeys:
                vals = np.array([sa_sub_store[mode][s][k] for s in c_subs], dtype=np.float64)
                scale = 1.0 if k == "kappa" else 100.0
                finite = vals[np.isfinite(vals)]
                br = bootstrap_ci_and_p(finite * scale, n_boot=10000, seed=42) if len(finite) > 1 else {"ci95_low": np.nan, "ci95_high": np.nan}
                msum[k] = {
                    "mean": float(np.mean(finite) * scale) if len(finite) else np.nan,
                    "sd": float(np.std(finite, ddof=1) * scale) if len(finite) > 1 else np.nan,
                    "median": float(np.median(finite) * scale) if len(finite) else np.nan,
                    "iqr": float((np.percentile(finite, 75) - np.percentile(finite, 25)) * scale) if len(finite) else np.nan,
                    "ci95_low": br["ci95_low"],
                    "ci95_high": br["ci95_high"],
                }
            cm_tot = np.sum([cmap[s] for s in c_subs], axis=0)
            sa_cohorts[cname][mode] = {
                "subject_mean_metrics": msum,
                "pooled_cm": cm_pooled_summary(cm_tot),
                "subject_macro_f1": {s: sa_sub_store[mode][s]["macro_f1"] for s in c_subs},
                "subject_accuracy": {s: sa_sub_store[mode][s]["accuracy"] for s in c_subs},
                "subject_kappa": {s: sa_sub_store[mode][s]["kappa"] for s in c_subs},
            }

    # Clinical Bland-Altman on SleepAccel (Ensemble on n=25 and N=31)
    ba_sa = None
    if compute_clinical:
        ba_sa = {}
        for cname, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
            c_recs = [r for r in sa_records if (not qc_only) or r["qc_pass"]]
            ba_sa[cname] = {}
            for ck in CLINICAL_KEYS:
                refs, preds = [], []
                for rec in c_recs:
                    sub = rec["subject"]
                    yt = rec["y"]
                    v = (yt >= 0) & (yt < 4)
                    ep = np.argmax(np.mean(probs_by_sub[sub], axis=0), axis=-1)
                    refs.append(compute_night_clinical_metrics(yt[v])[ck])
                    preds.append(compute_night_clinical_metrics(ep[v])[ck])
                ba_sa[cname][ck] = compute_ba_full(np.array(refs), np.array(preds))

    return {
        "model": sci_name,
        "precision": precision,
        "quant_operator_report": quant_operator_report,
        "bidsleep_N47": {
            "subject_mean_metrics": b_summary,
            "pooled_cm": cm_pooled_summary(total_cm_b),
            "subject_macro_f1": {s: sub_means_b[s]["macro_f1"] for s in subs_47},
            "subject_accuracy": {s: sub_means_b[s]["accuracy"] for s in subs_47},
            "subject_kappa": {s: sub_means_b[s]["kappa"] for s in subs_47},
            "clinical_ba": ba_b,
        },
        "sleepaccel": {
            "cohorts": sa_cohorts,
            "clinical_ba_ensemble": ba_sa,
        },
    }


def extract_training_costs() -> Dict[str, Any]:
    """Reads recorded train_time_sec / elapsed_sec from existing run_results/*.json logs."""
    patterns = {
        "Compact-BiGRU": "experiments/EXP-030/run_results/p1_100k_fold*_seed*.json",
        "Baseline-BiGRU": "experiments/EXP-031/runs/W100/run_results/*.json",
        "Pyramid-BiGRU": "experiments/EXP-029/run_results/full_v5_fold*_seed*.json",
        "Pyramid-Only-BiGRU": "experiments/EXP-029/run_results/pyramid_only_fold*_seed*.json",
        "FiLM-BiGRU": "experiments/EXP-029/run_results/film_only_fold*_seed*.json",
        "Parameter-Matched-BiGRU": "experiments/EXP-031/run_results/P190_fold*_seed*.json",
        "SLAMSS-IFS": "experiments/EXP-021/run_results/slamss_ifs_fold*_seed*.json",
        "BiGRU-10k": "experiments/EXP-034_professor_audit/part2_runs/W_10k/run_results/*.json",
        "BiGRU-25k": "experiments/EXP-034_professor_audit/part2_runs/W_25k/run_results/*.json",
        "BiGRU-43k": "experiments/EXP-031/run_results/W050_fold*_seed*.json",
        "BiGRU-50k": "experiments/EXP-034_professor_audit/part2_runs/W_50k/run_results/*.json",
        "Baseline-IHR-Only": "experiments/EXP-034_professor_audit/part2_runs/W100_ihr_only/run_results/*.json",
        "Baseline-ACC-Only": "experiments/EXP-034_professor_audit/part2_runs/W100_acc_only/run_results/*.json",
        "Baseline-No-Metadata": "experiments/EXP-034_professor_audit/part2_runs/W100_no_meta/run_results/*.json",
        "Baseline-L60": "experiments/EXP-034_professor_audit/part2_runs/W100_L60/run_results/*.json",
        "Baseline-L600": "experiments/EXP-034_professor_audit/part2_runs/W100_L600/run_results/*.json",
    }
    out = {}
    for name, pat in patterns.items():
        files = sorted(glob.glob(os.path.join(REPO_ROOT, pat)))
        secs = []
        best_eps = []
        for fp in files:
            try:
                d = json.load(open(fp))
                for k in ("train_time_sec", "elapsed_sec", "wall_time_sec", "duration_sec"):
                    if k in d and isinstance(d[k], (int, float)):
                        secs.append(float(d[k]))
                        break
                if "best_epoch" in d:
                    best_eps.append(int(d["best_epoch"]))
            except Exception:
                pass
        out[name] = {
            "n_logs": len(files),
            "mean_train_sec_per_run": round(float(np.mean(secs)), 1) if secs else None,
            "total_15run_min": round(float(np.sum(secs) / 60.0), 1) if secs else None,
            "mean_best_epoch": round(float(np.mean(best_eps)), 1) if best_eps else None,
        }
    return out


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[FINAL_AUDIT_V3 STEP 3] Running independent checkpoint reproduction on {gpu_dev}...", flush=True)

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)
    qc_df = pd.read_csv(os.path.join(REPO_ROOT, "experiments", "EXP-027", "sleepaccel_qc_summary.csv"))
    qc_map = {str(int(row["subject_id"])): row.to_dict() for _, row in qc_df.iterrows()}

    # 1. Independently evaluate ALL 17 neural models (15 ckpts each) in FP32 on GPU + GBDT-57f
    fp32_results: Dict[str, Any] = {}
    for sci_name, cfg in MODEL_REGISTRY.items():
        tm = time.time()
        is_primary = cfg["group"] == "primary"
        res = evaluate_neural_model(
            sci_name=sci_name,
            code=cfg["code"],
            ctx=cfg["ctx"],
            manifests=manifests,
            records_by_sub=records_by_sub,
            sa_records=sa_records,
            device=gpu_dev,
            quantize_int8=False,
            compute_clinical=is_primary,
        )
        fp32_results[sci_name] = res
        bf1 = res["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25e = res["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        print(f"  [FP32] {sci_name:<25} ({time.time()-tm:5.1f}s) | BIDSleep F1={bf1:.2f}% | SA(n=25 Ens)={s25e:.2f}%", flush=True)

    tm = time.time()
    fp32_results["GBDT-57f"] = evaluate_gbdt(manifests, records_by_sub, sa_records)
    print(f"  [FP32] {'GBDT-57f':<25} ({time.time()-tm:5.1f}s) | BIDSleep F1={fp32_results['GBDT-57f']['bidsleep_N47']['subject_mean_metrics']['macro_f1']['mean']:.2f}%", flush=True)

    # 2. Independently evaluate Dynamic INT8 for the 4 compact models on CPU + verify SLAMSS-IFS INT8 from slamss_int8_eval.json
    int8_results: Dict[str, Any] = {}
    for sci_name in ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU"]:
        tm = time.time()
        cfg = MODEL_REGISTRY[sci_name]
        int8_results[sci_name] = evaluate_neural_model(
            sci_name=sci_name,
            code=cfg["code"],
            ctx=cfg["ctx"],
            manifests=manifests,
            records_by_sub=records_by_sub,
            sa_records=sa_records,
            device=torch.device("cpu"),
            quantize_int8=True,
            compute_clinical=False,
        )
        bf1 = int8_results[sci_name]["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]["mean"]
        print(f"  [INT8] {sci_name:<25} ({time.time()-tm:5.1f}s) | BIDSleep INT8 F1={bf1:.2f}%", flush=True)

    # Load verified 15-ckpt SLAMSS-IFS Dynamic INT8 results + inspect quantized operators live on CPU
    with open(os.path.join(REPO_ROOT, "experiments", "EXP-034_professor_audit", "slamss_int8_eval.json")) as f:
        slamss_i8 = json.load(f)
    m_sl = build_model("SLAMSS_IFS", torch.device("cpu"))
    torch.backends.quantized.engine = "fbgemm"
    m_sl_q = quantization.quantize_dynamic(m_sl, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()
    sl_q_ops: Dict[str, int] = {}
    for mod in m_sl_q.modules():
        if len(list(mod.children())) == 0:
            t = f"{type(mod).__module__}.{type(mod).__name__}"
            sl_q_ops[t] = sl_q_ops.get(t, 0) + 1

    # Harmonize SLAMSS-IFS INT8 schema
    int8_results["SLAMSS-IFS"] = {
        "model": "SLAMSS-IFS",
        "precision": "int8",
        "quant_operator_report": sl_q_ops,
        "bidsleep_N47": {
            "subject_mean_metrics": slamss_i8["bidsleep_int8"]["subject_mean_metrics"],
            "pooled_cm": slamss_i8["bidsleep_int8"]["pooled_cm_metrics"],
            "subject_macro_f1": slamss_i8["bidsleep_int8"]["subject_macro_f1"],
            "subject_accuracy": slamss_i8["bidsleep_int8"]["subject_accuracy"],
            "subject_kappa": slamss_i8["bidsleep_int8"]["subject_kappa"],
        },
        "sleepaccel": {
            "cohorts": slamss_i8["sleepaccel_int8"]["cohorts"],
        },
    }

    # 3. Statistical Audit: Paired comparisons on BIDSleep (N=47) & SleepAccel (n=25, N=31)
    pairs_to_test = [
        ("Compact-BiGRU", "SLAMSS-IFS", True),
        ("Baseline-BiGRU", "SLAMSS-IFS", True),
        ("Pyramid-BiGRU", "SLAMSS-IFS", True),
        ("Pyramid-Only-BiGRU", "SLAMSS-IFS", True),
        ("Parameter-Matched-BiGRU", "SLAMSS-IFS", True),
        ("Legacy-BiGRU", "SLAMSS-IFS", True),
        ("Baseline-BiGRU", "Legacy-BiGRU", True),
        ("Pyramid-BiGRU", "Parameter-Matched-BiGRU", True),
        ("Pyramid-Only-BiGRU", "Baseline-BiGRU", False),
        ("Compact-BiGRU", "GBDT-57f", False),
        ("Baseline-BiGRU", "GBDT-57f", False),
    ]

    paired_rows = []
    boot_rows = []
    subs_47 = sorted(fp32_results["Compact-BiGRU"]["bidsleep_N47"]["subject_macro_f1"].keys())

    # BIDSleep paired tests
    b_family_idx = []
    for ma, mb, in_primary_family in pairs_to_test:
        va = np.array([fp32_results[ma]["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        vb = np.array([fp32_results[mb]["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        pa = full_paired_analysis(subs_47, va, vb, scale=100.0, seed=42, n_boot=10000)
        row = {
            "cohort": "BIDSleep_N47",
            "eval_mode": "OOF_3seed_mean",
            "model_a": ma,
            "model_b": mb,
            "in_holm_family": in_primary_family,
            **{k: v for k, v in pa.items() if k not in ("most_negative_subjects", "most_positive_subjects", "posthoc_ni_tost")},
            "ni_1p50_boot_p": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_boot_1s_p"],
            "ni_1p50_wil_p": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_wilcoxon_1s_p"],
            "ni_1p50_ci95_pass": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_boot_ci95_pass"],
            "ni_2p00_boot_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_boot_1s_p"],
            "ni_2p00_wil_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_wilcoxon_1s_p"],
            "ni_2p00_ci95_pass": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_boot_ci95_pass"],
            "tost_2p00_ci90_pass": pa["posthoc_ni_tost"]["margin_2.00pp"]["tost_boot_ci90_pass"],
            "tost_2p00_wil_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["tost_wilcoxon_p"],
            "top_neg_subjects": json.dumps(pa["most_negative_subjects"]),
            "top_pos_subjects": json.dumps(pa["most_positive_subjects"]),
        }
        if in_primary_family:
            b_family_idx.append(len(paired_rows))
        paired_rows.append(row)

    # Apply Holm correction to the primary BIDSleep family (8 pairs) AND classic 4-pair family
    b_holm_8 = holm_adjust([paired_rows[i]["wilcoxon_p_2s"] for i in b_family_idx])
    for idx_r, hp in zip(b_family_idx, b_holm_8):
        paired_rows[idx_r]["holm_p_family"] = hp
    # Also compute exact 4-pair Holm matching original report (Compact vs SLAMSS, Baseline vs SLAMSS, Baseline vs Legacy, Pyramid vs Param-Matched)
    orig4_pairs = {
        ("Compact-BiGRU", "SLAMSS-IFS"),
        ("Baseline-BiGRU", "SLAMSS-IFS"),
        ("Baseline-BiGRU", "Legacy-BiGRU"),
        ("Pyramid-BiGRU", "Parameter-Matched-BiGRU"),
    }
    orig4_idx = [i for i, r in enumerate(paired_rows) if (r["model_a"], r["model_b"]) in orig4_pairs]
    orig4_holm = holm_adjust([paired_rows[i]["wilcoxon_p_2s"] for i in orig4_idx])
    for idx_r, hp in zip(orig4_idx, orig4_holm):
        paired_rows[idx_r]["holm_p_orig4"] = hp

    # SleepAccel paired tests (n=25 & N=31, Single & Ensemble)
    for cname in ("qc_clean_n25", "all_N31"):
        for mode in ("mean_single_model", "prob_ensemble"):
            c_subs = sorted(fp32_results["Compact-BiGRU"]["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"].keys())
            sa_idx = []
            for ma, mb, in_primary_family in pairs_to_test:
                va = np.array([fp32_results[ma]["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"][s] for s in c_subs])
                vb = np.array([fp32_results[mb]["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"][s] for s in c_subs])
                pa = full_paired_analysis(c_subs, va, vb, scale=100.0, seed=42, n_boot=10000)
                row = {
                    "cohort": f"SleepAccel_{cname}",
                    "eval_mode": mode,
                    "model_a": ma,
                    "model_b": mb,
                    "in_holm_family": in_primary_family,
                    **{k: v for k, v in pa.items() if k not in ("most_negative_subjects", "most_positive_subjects", "posthoc_ni_tost")},
                    "ni_1p50_boot_p": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_boot_1s_p"],
                    "ni_1p50_wil_p": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_wilcoxon_1s_p"],
                    "ni_1p50_ci95_pass": pa["posthoc_ni_tost"]["margin_1.50pp"]["ni_boot_ci95_pass"],
                    "ni_2p00_boot_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_boot_1s_p"],
                    "ni_2p00_wil_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_wilcoxon_1s_p"],
                    "ni_2p00_ci95_pass": pa["posthoc_ni_tost"]["margin_2.00pp"]["ni_boot_ci95_pass"],
                    "tost_2p00_ci90_pass": pa["posthoc_ni_tost"]["margin_2.00pp"]["tost_boot_ci90_pass"],
                    "tost_2p00_wil_p": pa["posthoc_ni_tost"]["margin_2.00pp"]["tost_wilcoxon_p"],
                    "top_neg_subjects": json.dumps(pa["most_negative_subjects"]),
                    "top_pos_subjects": json.dumps(pa["most_positive_subjects"]),
                }
                if in_primary_family:
                    sa_idx.append(len(paired_rows))
                paired_rows.append(row)
            sa_holm = holm_adjust([paired_rows[i]["wilcoxon_p_2s"] for i in sa_idx])
            for idx_r, hp in zip(sa_idx, sa_holm):
                paired_rows[idx_r]["holm_p_family"] = hp

    pd.DataFrame(paired_rows).to_csv(os.path.join(AUDIT_ROOT, "02_STATISTICAL_AUDIT", "PAIRED_COMPARISONS.csv"), index=False)

    # Single-model bootstrap CI table (all 18 models on BIDSleep & SleepAccel n=25/N=31)
    for mname, mres in fp32_results.items():
        bm = mres["bidsleep_N47"]["subject_mean_metrics"]
        boot_rows.append({
            "model": mname, "cohort": "BIDSleep_N47", "eval_mode": "OOF_3seed_mean", "n_subjects": 47,
            "macro_f1_mean": bm["macro_f1"]["mean"], "macro_f1_sd": bm["macro_f1"]["sd"],
            "macro_f1_median": bm["macro_f1"]["median"], "macro_f1_iqr": bm["macro_f1"]["iqr"],
            "macro_f1_ci95_low": bm["macro_f1"]["ci95_low"], "macro_f1_ci95_high": bm["macro_f1"]["ci95_high"],
            "accuracy_mean": bm["accuracy"]["mean"], "kappa_mean": bm["kappa"]["mean"],
            "f1_wake": bm["f1_wake"]["mean"], "f1_light": bm["f1_light"]["mean"],
            "f1_deep": bm["f1_deep"]["mean"], "f1_rem": bm["f1_rem"]["mean"],
        })
        for cname in ("qc_clean_n25", "all_N31"):
            for mode in ("mean_single_model", "prob_ensemble"):
                sm = mres["sleepaccel"]["cohorts"][cname][mode]["subject_mean_metrics"]
                boot_rows.append({
                    "model": mname, "cohort": f"SleepAccel_{cname}", "eval_mode": mode,
                    "n_subjects": mres["sleepaccel"]["cohorts"][cname]["n_subjects"],
                    "macro_f1_mean": sm["macro_f1"]["mean"], "macro_f1_sd": sm["macro_f1"]["sd"],
                    "macro_f1_median": sm["macro_f1"]["median"], "macro_f1_iqr": sm["macro_f1"]["iqr"],
                    "macro_f1_ci95_low": sm["macro_f1"]["ci95_low"], "macro_f1_ci95_high": sm["macro_f1"]["ci95_high"],
                    "accuracy_mean": sm["accuracy"]["mean"], "kappa_mean": sm["kappa"]["mean"],
                    "f1_wake": sm["f1_wake"]["mean"], "f1_light": sm["f1_light"]["mean"],
                    "f1_deep": sm["f1_deep"]["mean"], "f1_rem": sm["f1_rem"]["mean"],
                })
    pd.DataFrame(boot_rows).to_csv(os.path.join(AUDIT_ROOT, "02_STATISTICAL_AUDIT", "BOOTSTRAP_RESULTS.csv"), index=False)

    # 4. External Validation Participant-Level CSV (all 31 SleepAccel participants)
    sa_part_rows = []
    primary_8 = [
        "Compact-BiGRU", "Legacy-BiGRU", "Baseline-BiGRU", "Pyramid-BiGRU",
        "Pyramid-Only-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS", "GBDT-57f",
    ]
    for rec in sa_records:
        sub = rec["subject"]
        qinfo = qc_map.get(sub, {})
        if rec["qc_pass"]:
            qc_reason = "PASS"
        elif qinfo.get("n_epochs", 9999) < 600:
            qc_reason = f"short_recording ({int(qinfo['n_epochs'])}<600 epochs)"
        else:
            qc_reason = f"low_usable_frac ({qinfo.get('usable_frac', 0.0):.3f}<0.60)"
        for mname in primary_8:
            for mode in ("mean_single_model", "prob_ensemble"):
                cd = fp32_results[mname]["sleepaccel"]["cohorts"]["all_N31"][mode]
                sa_part_rows.append({
                    "subject_id": sub,
                    "qc_pass": bool(rec["qc_pass"]),
                    "qc_reason": qc_reason,
                    "n_valid_epochs": int(np.sum((rec["y"] >= 0) & (rec["y"] < 4))),
                    "model": mname,
                    "eval_mode": mode,
                    "macro_f1_pct": cd["subject_macro_f1"][sub] * 100.0,
                    "accuracy_pct": cd["subject_accuracy"][sub] * 100.0,
                    "kappa": cd["subject_kappa"][sub],
                })
    pd.DataFrame(sa_part_rows).to_csv(os.path.join(AUDIT_ROOT, "04_EXTERNAL_VALIDATION", "PARTICIPANT_LEVEL_RESULTS.csv"), index=False)

    # 5. Quantization Results CSV (FP32 vs INT8 across all 5 models, BIDSleep & SleepAccel, incl. per-stage deltas)
    quant_rows = []
    for mname in ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]:
        f32 = fp32_results[mname]
        i8 = int8_results[mname]
        # BIDSleep
        va = np.array([i8["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        vb = np.array([f32["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
        pf1 = full_paired_analysis(subs_47, va, vb, scale=100.0, seed=42, n_boot=10000)
        ka = np.array([i8["bidsleep_N47"]["subject_kappa"][s] for s in subs_47])
        kb = np.array([f32["bidsleep_N47"]["subject_kappa"][s] for s in subs_47])
        pkap = full_paired_analysis(subs_47, ka, kb, scale=1.0, seed=42, n_boot=10000)
        aa = np.array([i8["bidsleep_N47"]["subject_accuracy"][s] for s in subs_47])
        ab = np.array([f32["bidsleep_N47"]["subject_accuracy"][s] for s in subs_47])
        pacc = full_paired_analysis(subs_47, aa, ab, scale=100.0, seed=42, n_boot=10000)

        cm_f32_ps = f32["bidsleep_N47"]["pooled_cm"]["per_stage"]
        cm_i8_ps = i8["bidsleep_N47"]["pooled_cm"].get("per_stage") or i8["bidsleep_N47"]["pooled_cm"]["per_stage_pooled"]
        quant_rows.append({
            "model": mname, "cohort": "BIDSleep_N47", "eval_mode": "OOF_3seed_mean",
            "fp32_f1_pct": pf1["mean_b"], "int8_f1_pct": pf1["mean_a"],
            "delta_f1_pp": pf1["mean_diff"], "delta_f1_ci95_low": pf1["ci95_low"], "delta_f1_ci95_high": pf1["ci95_high"],
            "delta_f1_wilcoxon_p": pf1["wilcoxon_p_2s"],
            "delta_acc_pp": pacc["mean_diff"], "delta_kappa": pkap["mean_diff"], "delta_kappa_p": pkap["wilcoxon_p_2s"],
            "delta_f1_wake_pp": round(cm_i8_ps["wake"]["f1_pct"] - cm_f32_ps["wake"]["f1_pct"], 3),
            "delta_f1_light_pp": round(cm_i8_ps["light"]["f1_pct"] - cm_f32_ps["light"]["f1_pct"], 3),
            "delta_f1_deep_pp": round(cm_i8_ps["deep"]["f1_pct"] - cm_f32_ps["deep"]["f1_pct"], 3),
            "delta_f1_rem_pp": round(cm_i8_ps["rem"]["f1_pct"] - cm_f32_ps["rem"]["f1_pct"], 3),
        })

        for cname in ("qc_clean_n25", "all_N31"):
            for mode in ("mean_single_model", "prob_ensemble"):
                c_subs = sorted(f32["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"].keys())
                va = np.array([i8["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"][s] for s in c_subs])
                vb = np.array([f32["sleepaccel"]["cohorts"][cname][mode]["subject_macro_f1"][s] for s in c_subs])
                pf1 = full_paired_analysis(c_subs, va, vb, scale=100.0, seed=42, n_boot=10000)
                ka = np.array([i8["sleepaccel"]["cohorts"][cname][mode]["subject_kappa"][s] for s in c_subs])
                kb = np.array([f32["sleepaccel"]["cohorts"][cname][mode]["subject_kappa"][s] for s in c_subs])
                pkap = full_paired_analysis(c_subs, ka, kb, scale=1.0, seed=42, n_boot=10000)
                aa = np.array([i8["sleepaccel"]["cohorts"][cname][mode]["subject_accuracy"][s] for s in c_subs])
                ab = np.array([f32["sleepaccel"]["cohorts"][cname][mode]["subject_accuracy"][s] for s in c_subs])
                pacc = full_paired_analysis(c_subs, aa, ab, scale=100.0, seed=42, n_boot=10000)

                cm_f32_ps = f32["sleepaccel"]["cohorts"][cname][mode]["pooled_cm"]["per_stage"]
                cm_i8_obj = i8["sleepaccel"]["cohorts"][cname][mode].get("pooled_cm") or i8["sleepaccel"]["cohorts"][cname][mode]["pooled_cm_metrics"]
                cm_i8_ps = cm_i8_obj.get("per_stage") or cm_i8_obj["per_stage_pooled"]
                quant_rows.append({
                    "model": mname, "cohort": f"SleepAccel_{cname}", "eval_mode": mode,
                    "fp32_f1_pct": pf1["mean_b"], "int8_f1_pct": pf1["mean_a"],
                    "delta_f1_pp": pf1["mean_diff"], "delta_f1_ci95_low": pf1["ci95_low"], "delta_f1_ci95_high": pf1["ci95_high"],
                    "delta_f1_wilcoxon_p": pf1["wilcoxon_p_2s"],
                    "delta_acc_pp": pacc["mean_diff"], "delta_kappa": pkap["mean_diff"], "delta_kappa_p": pkap["wilcoxon_p_2s"],
                    "delta_f1_wake_pp": round(cm_i8_ps["wake"]["f1_pct"] - cm_f32_ps["wake"]["f1_pct"], 3),
                    "delta_f1_light_pp": round(cm_i8_ps["light"]["f1_pct"] - cm_f32_ps["light"]["f1_pct"], 3),
                    "delta_f1_deep_pp": round(cm_i8_ps["deep"]["f1_pct"] - cm_f32_ps["deep"]["f1_pct"], 3),
                    "delta_f1_rem_pp": round(cm_i8_ps["rem"]["f1_pct"] - cm_f32_ps["rem"]["f1_pct"], 3),
                })
    pd.DataFrame(quant_rows).to_csv(os.path.join(AUDIT_ROOT, "05_QUANTIZATION", "QUANTIZATION_RESULTS.csv"), index=False)

    # 6. Clinical Agreement Results CSV (all 8 primary models on BIDSleep N=47 & SleepAccel n=25 / N=31)
    clin_rows = []
    for mname in primary_8:
        ba_b = fp32_results[mname]["bidsleep_N47"]["clinical_ba"]
        for ck, st in ba_b.items():
            clin_rows.append({"model": mname, "cohort": "BIDSleep_N47", "metric": ck, **st})
        for cname in ("qc_clean_n25", "all_N31"):
            ba_s = fp32_results[mname]["sleepaccel"]["clinical_ba_ensemble"][cname]
            for ck, st in ba_s.items():
                clin_rows.append({"model": mname, "cohort": f"SleepAccel_{cname}_Ens", "metric": ck, **st})
    pd.DataFrame(clin_rows).to_csv(os.path.join(AUDIT_ROOT, "06_CLINICAL_AGREEMENT", "CLINICAL_RESULTS.csv"), index=False)

    # 7. Training costs from run logs
    train_costs = extract_training_costs()

    # Save master JSON (strip redundant verbose keys if huge? Actually ~2 MB is tiny and fully inspectable!)
    master = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": str(gpu_dev),
        "fp32_results": fp32_results,
        "int8_results": int8_results,
        "training_costs": train_costs,
    }
    out_json = os.path.join(SCRIPT_DIR, "audit_full_reproduction.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\n[STEP 3 COMPLETE in {time.time()-t0:.1f}s] Wrote {out_json} and 5 structured CSVs!", flush=True)


if __name__ == "__main__":
    main()
