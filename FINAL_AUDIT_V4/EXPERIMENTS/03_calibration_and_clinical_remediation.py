#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Experiment C:
Methodologically Permissible (Zero Test-Set Leakage) Probability Calibration &
Clinical Prior-Shift Remediation Analysis.

1. Inner-Val Temperature Scaling (fit strictly on 5 inner_val subjects/fold -> evaluated on
   disjoint BIDSleep outer_test N=47 and frozen SleepAccel n=25): ECE (15 bins), Brier, NLL.
2. SleepAccel n=25 Clinical Remediation (4 strictly leakage-free modes):
     - uncalibrated_em_off:   raw frozen 15-model ensemble
     - temp_scaled_inner_val: BIDSleep inner_val temperature scaling
     - unsupervised_em_cohort: Saerens et al. (2002) EM prior-shift adaptation (ZERO PSG labels!)
     - unsupervised_em_night:  Per-night Saerens EM (ZERO PSG labels!)
     - lopo_normative_prior:   Leave-One-Participant-Out normative PSG prior Bayes logit adjustment
                               (estimates target prior strictly from the other 24 participants!)
3. Saves per-participant clinical (ref, pred) scatter arrays for true Bland-Altman scatter plots.

Outputs:
  - FINAL_AUDIT_V4/DATA/calibration_ece_brier.csv
  - FINAL_AUDIT_V4/DATA/clinical_prior_remediation.csv
  - FINAL_AUDIT_V4/DATA/ba_scatter_points.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
import torch

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
DATA_DIR = V4_ROOT / "DATA"
DATA_DIR.mkdir(parents=True, exist_ok=True)

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-027",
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
CLINICAL_KEYS = [
    "tst_min", "sol_min", "waso_min", "se_pct", "rem_lat_min",
    "wake_dur_min", "light_dur_min", "deep_dur_min", "rem_dur_min",
]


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
        return SLAMSSSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=(dev.type == "cuda"))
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


def calibration_metrics(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    p = np.clip(probs, 1e-12, 1.0)
    nll = float(-np.mean(np.log(p[np.arange(len(y)), y])))
    oh = np.eye(4)[y]
    brier = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return {"ece": ece, "brier": brier, "nll": nll}


def saerens_em(probs: np.ndarray, pi_src: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Unsupervised Saerens et al. (2002) EM label-shift adaptation (uses ZERO target labels)."""
    pi_t = pi_src.copy()
    p = np.clip(probs, 1e-7, 1.0)
    for _ in range(max_iter):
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
    return q, pi_t


def bayes_prior_adjust(probs: np.ndarray, pi_src: np.ndarray, pi_tgt: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0)
    ratio = np.clip(pi_tgt / np.clip(pi_src, 1e-7, 1.0), 1e-4, 1e4)
    q = p * ratio[None, :]
    q /= np.sum(q, axis=1, keepdims=True)
    return q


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


def ba_summary(ref: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(ref) & np.isfinite(pred)
    d = pred[m] - ref[m]
    bias = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    mae = float(np.mean(np.abs(d)))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    np_lo, np_hi = np.percentile(d, [2.5, 97.5])
    return {
        "n": int(len(d)), "bias": round(bias, 2), "mae": round(mae, 2),
        "sd_diff": round(sd, 2), "loa_low": round(lo, 2), "loa_high": round(hi, 2),
        "np_loa_low": round(float(np_lo), 2), "np_loa_high": round(float(np_hi), 2),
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
    sa_25 = sorted([r for r in sa_all if r["qc_pass"]], key=lambda x: x["subject"])

    # Exact BIDSleep source training class prior across all 246 usable nights
    all_b_y = np.concatenate([r["y"][(r["y"] >= 0) & (r["y"] < 4)] for recs in records_by_sub.values() for r in recs])
    pi_src = np.array([np.mean(all_b_y == c) for c in range(4)], dtype=np.float64)
    print(f"Verified BIDSleep source prior: {np.round(pi_src, 4).tolist()}", flush=True)

    models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]

    cal_rows = []
    rem_rows = []
    scatter_store: Dict[str, Any] = {"bidsleep_N47": {}, "sleepaccel_n25_uncal": {}, "sleepaccel_n25_lopo_prior": {}}

    for mname, code in models:
        tm = time.time()
        temps = []
        b_raw_p, b_cal_p, b_y_all = [], [], []
        sa_raw_list: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_25}
        sa_cal_list: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_25}
        b_clin_pairs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}

        for fold in FOLDS:
            vsubs = manifests[fold]["inner_val_subjects"]
            tsubs = manifests[fold]["outer_test_subjects"]
            vrecs = [r for s in vsubs for r in records_by_sub[s]]
            trecs = [r for s in tsubs for r in records_by_sub[s]]
            for seed in SEEDS:
                pred = build_and_load(code, fold, seed, dev)
                # 1. Fit temperature strictly on 5 inner_val subjects
                v_outs = pred.predict_nights_batched(vrecs, batch_size=16) if code == "SLAMSS_IFS" else [pred.predict_night(r) for r in vrecs]
                vp = np.concatenate([o["probs"][(o["y_true"] >= 0) & (o["y_true"] < 4)] for o in v_outs], axis=0)
                vy = np.concatenate([o["y_true"][(o["y_true"] >= 0) & (o["y_true"] < 4)] for o in v_outs], axis=0)
                T_val = fit_temperature(vp, vy)
                temps.append(T_val)

                # 2. Apply frozen to disjoint BIDSleep outer_test
                t_outs = pred.predict_nights_batched(trecs, batch_size=16) if code == "SLAMSS_IFS" else [pred.predict_night(r) for r in trecs]
                for rec, o in zip(trecs, t_outs):
                    v = (o["y_true"] >= 0) & (o["y_true"] < 4)
                    pr = o["probs"][v].astype(np.float64)
                    pc = softmax_np(probs_to_logprobs(pr) / T_val)
                    yt = o["y_true"][v].astype(np.int64)
                    b_raw_p.append(pr)
                    b_cal_p.append(pc)
                    b_y_all.append(yt)
                    b_clin_pairs.setdefault(rec["subject"], []).append((yt, np.argmax(pr, axis=-1)))

                # 3. Apply frozen to external SleepAccel n=25
                s_outs = pred.predict_nights_batched(sa_25, batch_size=16) if code == "SLAMSS_IFS" else [pred.predict_night(r) for r in sa_25]
                for rec, o in zip(sa_25, s_outs):
                    pr = o["probs"].astype(np.float64)
                    pc = softmax_np(probs_to_logprobs(pr) / T_val)
                    sa_raw_list[rec["subject"]].append(pr)
                    sa_cal_list[rec["subject"]].append(pc)

        # Save BIDSleep scatter points (participant-averaged Ref vs Pred)
        if mname in ("Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            subs_47 = sorted(b_clin_pairs.keys())
            sc_b = {ck: {"ref": [], "pred": []} for ck in ("tst_min", "waso_min", "light_dur_min", "deep_dur_min", "rem_dur_min")}
            for s in subs_47:
                for ck in sc_b:
                    rm = float(np.nanmean([night_clinical(yt)[ck] for yt, _ in b_clin_pairs[s]]))
                    pm = float(np.nanmean([night_clinical(yp)[ck] for _, yp in b_clin_pairs[s]]))
                    sc_b[ck]["ref"].append(round(rm, 2))
                    sc_b[ck]["pred"].append(round(pm, 2))
            scatter_store["bidsleep_N47"][mname] = sc_b

        # Calibration metrics on BIDSleep outer_test
        b_rp = np.concatenate(b_raw_p, axis=0)
        b_cp = np.concatenate(b_cal_p, axis=0)
        b_yy = np.concatenate(b_y_all, axis=0)
        cm_b_raw = calibration_metrics(b_rp, b_yy)
        cm_b_cal = calibration_metrics(b_cp, b_yy)
        cal_rows.append({
            "model": mname, "cohort": "BIDSleep_N47_OOF", "mean_inner_val_T": round(float(np.mean(temps)), 3),
            "raw_ece": round(cm_b_raw["ece"], 4), "cal_ece": round(cm_b_cal["ece"], 4),
            "raw_brier": round(cm_b_raw["brier"], 4), "cal_brier": round(cm_b_cal["brier"], 4),
            "raw_nll": round(cm_b_raw["nll"], 4), "cal_nll": round(cm_b_cal["nll"], 4),
        })

        # Ensemble probabilities on SleepAccel n=25
        sa_ens_raw = {}
        sa_ens_cal = {}
        sa_valid_y = {}
        for rec in sa_25:
            s = rec["subject"]
            v = (rec["y"] >= 0) & (rec["y"] < 4)
            sa_ens_raw[s] = np.mean(sa_raw_list[s], axis=0)[v]
            sa_ens_cal[s] = np.mean(sa_cal_list[s], axis=0)[v]
            sa_valid_y[s] = rec["y"][v].astype(np.int64)

        sa_rp = np.concatenate([sa_ens_raw[r["subject"]] for r in sa_25], axis=0)
        sa_cp = np.concatenate([sa_ens_cal[r["subject"]] for r in sa_25], axis=0)
        sa_yy = np.concatenate([sa_valid_y[r["subject"]] for r in sa_25], axis=0)
        cm_s_raw = calibration_metrics(sa_rp, sa_yy)
        cm_s_cal = calibration_metrics(sa_cp, sa_yy)
        cal_rows.append({
            "model": mname, "cohort": "SleepAccel_n25_Ens", "mean_inner_val_T": round(float(np.mean(temps)), 3),
            "raw_ece": round(cm_s_raw["ece"], 4), "cal_ece": round(cm_s_cal["ece"], 4),
            "raw_brier": round(cm_s_raw["brier"], 4), "cal_brier": round(cm_s_cal["brier"], 4),
            "raw_nll": round(cm_s_raw["nll"], 4), "cal_nll": round(cm_s_cal["nll"], 4),
        })

        # --- C2: 5 Leakage-Free Clinical Remediation Modes on SleepAccel n=25 Ensemble ---
        # Cohort-wide unsupervised EM (uses ZERO labels)
        _, pi_em_cohort = saerens_em(sa_rp, pi_src)
        sa_em_cohort = {s: bayes_prior_adjust(sa_ens_raw[s], pi_src, pi_em_cohort) for s in sa_ens_raw}
        # Per-night unsupervised EM (uses ZERO labels)
        sa_em_night = {s: saerens_em(sa_ens_raw[s], pi_src)[0] for s in sa_ens_raw}
        # LOPO normative PSG prior adjustment (zero label leakage from test subject i)
        sa_lopo_prior = {}
        for rec in sa_25:
            si = rec["subject"]
            other_y = np.concatenate([sa_valid_y[r["subject"]] for r in sa_25 if r["subject"] != si])
            pi_lopo = np.array([np.mean(other_y == c) for c in range(4)], dtype=np.float64)
            sa_lopo_prior[si] = bayes_prior_adjust(sa_ens_raw[si], pi_src, pi_lopo)

        modes = [
            ("uncalibrated_em_off", sa_ens_raw),
            ("temp_scaled_inner_val", sa_ens_cal),
            ("unsupervised_em_cohort", sa_em_cohort),
            ("unsupervised_em_night", sa_em_night),
            ("lopo_normative_prior", sa_lopo_prior),
        ]

        for mode_name, pmap in modes:
            f1s, accs, kaps = [], [], []
            c_refs = {ck: [] for ck in CLINICAL_KEYS}
            c_preds = {ck: [] for ck in CLINICAL_KEYS}
            for rec in sa_25:
                s = rec["subject"]
                yt = sa_valid_y[s]
                yp = np.argmax(pmap[s], axis=-1)
                f1s.append(float(f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)) * 100.0)
                accs.append(float(accuracy_score(yt, yp)) * 100.0)
                kaps.append(float(cohen_kappa_score(yt, yp, labels=[0, 1, 2, 3])))
                cr = night_clinical(yt)
                cp = night_clinical(yp)
                for ck in CLINICAL_KEYS:
                    c_refs[ck].append(cr[ck])
                    c_preds[ck].append(cp[ck])

            if mname in ("Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS") and mode_name in ("uncalibrated_em_off", "lopo_normative_prior"):
                sk_key = "sleepaccel_n25_uncal" if mode_name == "uncalibrated_em_off" else "sleepaccel_n25_lopo_prior"
                scatter_store[sk_key][mname] = {
                    ck: {"ref": [round(float(x), 2) for x in c_refs[ck]], "pred": [round(float(x), 2) for x in c_preds[ck]]}
                    for ck in ("tst_min", "waso_min", "light_dur_min", "deep_dur_min", "rem_dur_min")
                }

            all_p_mode = np.concatenate([pmap[r["subject"]] for r in sa_25], axis=0)
            cm_mode = calibration_metrics(all_p_mode, sa_yy)
            row = {
                "model": mname, "mode": mode_name,
                "macro_f1_pct": round(float(np.mean(f1s)), 2),
                "accuracy_pct": round(float(np.mean(accs)), 2),
                "kappa": round(float(np.mean(kaps)), 4),
                "ece": round(cm_mode["ece"], 4),
                "brier": round(cm_mode["brier"], 4),
                "nll": round(cm_mode["nll"], 4),
            }
            for ck in CLINICAL_KEYS:
                bs = ba_summary(np.array(c_refs[ck]), np.array(c_preds[ck]))
                row[f"{ck}_bias"] = bs["bias"]
                row[f"{ck}_mae"] = bs["mae"]
                row[f"{ck}_loa_low"] = bs["loa_low"]
                row[f"{ck}_loa_high"] = bs["loa_high"]
            rem_rows.append(row)

        print(f"  [CAL/REM] Completed {mname} in {time.time()-tm:.1f}s (mean T={np.mean(temps):.3f}, EM_cohort_prior={np.round(pi_em_cohort,3).tolist()})", flush=True)

    df_cal = pd.DataFrame(cal_rows)
    df_rem = pd.DataFrame(rem_rows)
    df_cal.to_csv(DATA_DIR / "calibration_ece_brier.csv", index=False)
    df_rem.to_csv(DATA_DIR / "clinical_prior_remediation.csv", index=False)
    (DATA_DIR / "ba_scatter_points.json").write_text(json.dumps(scatter_store, indent=2), encoding="utf-8")

    print(f"\n[EXP C COMPLETE in {time.time()-t0:.1f}s]")
    print("\n--- CALIBRATION (ECE / Brier / NLL) ---")
    print(df_cal.to_string(index=False))
    print("\n--- SLEEPACCEL n=25 CLINICAL PRIOR-SHIFT REMEDIATION ---")
    cols = ["model", "mode", "macro_f1_pct", "accuracy_pct", "kappa", "ece", "tst_min_bias", "light_dur_min_bias", "light_dur_min_mae", "deep_dur_min_bias", "rem_dur_min_bias"]
    print(df_rem[cols].to_string(index=False))


if __name__ == "__main__":
    main()
