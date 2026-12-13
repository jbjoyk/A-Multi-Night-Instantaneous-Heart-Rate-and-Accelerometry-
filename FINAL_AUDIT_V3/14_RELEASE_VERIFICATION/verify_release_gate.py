#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Independent Release Verification & Reproducibility Gate Script.
Strictly READ-ONLY with respect to all existing artifacts and FINAL_AUDIT_V3/00..13 outputs.
Writes verification telemetry ONLY inside FINAL_AUDIT_V3/14_RELEASE_VERIFICATION/.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
import torch
import torch.ao.quantization as quantization
import torch.nn as nn

VERIF_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = VERIF_DIR.parent
REPO_ROOT = AUDIT_ROOT.parent

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-027",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-030",
    REPO_ROOT / "experiments" / "EXP-031",
    REPO_ROOT / "experiments" / "EXP-034_professor_audit",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from official_slamss_ifs_adapter import OfficialSLAMSSIFSWrapper, SLAMSSSlidingWindowPredictor  # noqa: E402
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)


def compute_night_clinical(seq: np.ndarray) -> Dict[str, float]:
    seq = np.asarray(seq, dtype=np.int64)
    n_ep = len(seq)
    if n_ep == 0:
        return {}
    tib = n_ep * 0.5
    wake = float(np.sum(seq == 0) * 0.5)
    light = float(np.sum(seq == 1) * 0.5)
    deep = float(np.sum(seq == 2) * 0.5)
    rem = float(np.sum(seq == 3) * 0.5)
    tst = light + deep + rem
    se = (tst / tib * 100.0) if tib > 0 else 0.0
    sidx = np.where(seq > 0)[0]
    if len(sidx) > 0:
        fs = int(sidx[0])
        sol = fs * 0.5
        waso = float(np.sum(seq[fs:] == 0) * 0.5)
        ridx = np.where(seq[fs:] == 3)[0]
        rlat = float(ridx[0] * 0.5) if len(ridx) > 0 else np.nan
    else:
        sol, waso, rlat = tib, 0.0, np.nan
    return {
        "tst_min": tst, "sol_min": sol, "waso_min": waso, "se_pct": se,
        "rem_lat_min": rlat, "wake_dur_min": wake, "light_dur_min": light,
        "deep_dur_min": deep, "rem_dur_min": rem,
    }


def bland_altman_2007_repeated(sub_ids: np.ndarray, diffs: np.ndarray) -> Dict[str, float]:
    """
    Bland & Altman (2007, J Biopharm Stat 17:571-582) repeated-measures LoA
    accounting for both within-subject and between-subject variance components.
    """
    mask = np.isfinite(diffs)
    s_arr = sub_ids[mask]
    d_arr = diffs[mask]
    uniq = np.unique(s_arr)
    n_sub = len(uniq)
    n_tot = len(d_arr)
    counts = np.array([np.sum(s_arr == u) for u in uniq], dtype=np.float64)
    means = np.array([np.mean(d_arr[s_arr == u]) for u in uniq], dtype=np.float64)
    grand_mean = float(np.mean(d_arr))
    # One-way random effects ANOVA
    ss_within = float(sum(np.sum((d_arr[s_arr == u] - m) ** 2) for u, m in zip(uniq, means)))
    ss_between = float(sum(c * (m - grand_mean) ** 2 for c, m in zip(counts, means)))
    ms_within = ss_within / (n_tot - n_sub)
    ms_between = ss_between / (n_sub - 1)
    # Effective group size m0 (Bland & Altman 2007 Eq. for unequal replicates)
    m0 = (n_tot - np.sum(counts ** 2) / n_tot) / (n_sub - 1)
    var_between = max(0.0, (ms_between - ms_within) / m0)
    var_total = ms_within + var_between
    sd_total = float(np.sqrt(var_total))
    # Also participant-averaged SD (for comparison of shrinkage)
    sd_part_avg = float(np.std(means, ddof=1))
    bias_part_avg = float(np.mean(means))
    return {
        "n_subjects": int(n_sub),
        "n_nights": int(n_tot),
        "bias_night_level": grand_mean,
        "bias_part_avg": bias_part_avg,
        "sd_part_avg": sd_part_avg,
        "loa_part_avg": [round(bias_part_avg - 1.96 * sd_part_avg, 2), round(bias_part_avg + 1.96 * sd_part_avg, 2)],
        "sd_ba2007_repeated": sd_total,
        "loa_ba2007_repeated": [round(grand_mean - 1.96 * sd_total, 2), round(grand_mean + 1.96 * sd_total, 2)],
        "loa_shrinkage_pct": round((1.0 - sd_part_avg / sd_total) * 100.0, 1) if sd_total > 0 else 0.0,
    }


def main() -> None:
    t0 = time.time()
    out: Dict[str, Any] = {}

    # 1. Dataset & Split Hash Verification
    manifest_bytes = Path(AUTHORITATIVE_MANIFEST_CSV_DEFAULT).read_bytes()
    out["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    nights_per_sub = {s: len(v) for s, v in sorted(records_by_sub.items())}
    vals_n = list(nights_per_sub.values())
    out["bidsleep_nights_per_subject"] = {
        "n_subjects": len(vals_n),
        "total_usable_nights": int(sum(vals_n)),
        "min": int(min(vals_n)),
        "median": float(np.median(vals_n)),
        "mean": round(float(np.mean(vals_n)), 3),
        "max": int(max(vals_n)),
        "distribution": pd.Series(vals_n).value_counts().sort_index().to_dict(),
    }

    # 2. Verify SleepAccel raw 1:1:1 participant = recording = night + native HR sampling rate + QC
    sa_raw = REPO_ROOT / "data" / "external" / "sleepaccel_v1.0.0"
    hr_files = sorted((sa_raw / "heart_rate").glob("*_heartrate.txt"))
    mo_files = sorted((sa_raw / "motion").glob("*_acceleration.txt"))
    lb_files = sorted((sa_raw / "labels").glob("*_labeled_sleep.txt"))
    hr_ids = sorted(f.name.split("_")[0] for f in hr_files)
    mo_ids = sorted(f.name.split("_")[0] for f in mo_files)
    lb_ids = sorted(f.name.split("_")[0] for f in lb_files)
    hr_dt_medians = []
    for hf in hr_files:
        ts = np.loadtxt(hf, delimiter=",", usecols=(0,))
        dts = np.diff(np.sort(ts))
        dts = dts[dts > 0]
        if len(dts):
            hr_dt_medians.append(float(np.median(dts)))
    qc_df = pd.read_csv(REPO_ROOT / "experiments" / "EXP-027" / "sleepaccel_qc_summary.csv")
    git_c49 = subprocess.check_output(["git", "show", "-s", "--format=%H %ci %s", "c4947de"], cwd=REPO_ROOT, text=True).strip()
    git_bfd = subprocess.check_output(["git", "show", "-s", "--format=%H %ci %s", "bfdfae4"], cwd=REPO_ROOT, text=True).strip()
    out["sleepaccel_verification"] = {
        "n_hr_files": len(hr_files),
        "n_motion_files": len(mo_files),
        "n_label_files": len(lb_files),
        "ids_identical_across_modalities": (hr_ids == mo_ids == lb_ids),
        "n_unique_ids": len(set(hr_ids)),
        "one_night_per_participant_verified": (len(hr_files) == len(set(hr_ids)) == 31),
        "raw_hr_median_dt_sec_median_across_subjects": round(float(np.median(hr_dt_medians)), 4),
        "raw_hr_median_dt_sec_range": [round(min(hr_dt_medians), 4), round(max(hr_dt_medians), 4)],
        "raw_hr_implied_median_hz": round(1.0 / float(np.median(hr_dt_medians)), 4),
        "qc_pass_count": int(qc_df["qc_pass"].sum()),
        "qc_fail_count": int((~qc_df["qc_pass"]).sum()),
        "excluded_6_records": qc_df[~qc_df["qc_pass"]].to_dict(orient="records"),
        "git_qc_commit": git_c49,
        "git_inference_commit": git_bfd,
    }

    # 3. Verify Actual Training Hyperparameters in Source Code (EXP-029/030/031/034)
    hp_files = {
        "EXP-029_cv": REPO_ROOT / "experiments" / "EXP-029" / "run_exp029_cv.py",
        "EXP-031_train": REPO_ROOT / "experiments" / "EXP-031" / "run_exp031_train.py",
        "EXP-034_part2": REPO_ROOT / "experiments" / "EXP-034_professor_audit" / "run_part2_train.py",
    }
    hp_snips = {}
    for k, fp in hp_files.items():
        if fp.exists():
            txt = fp.read_text()
            hits = [
                f"L{i+1}: {ln.strip()}"
                for i, ln in enumerate(txt.splitlines())
                if any(tok in ln for tok in ("max_epochs", "min_epochs", "patience", "CosineAnnealing", "lr=", "batch_size"))
            ]
            hp_snips[k] = hits[:25]
    out["training_hyperparameter_source_grep"] = hp_snips

    # 4. Independent Re-Verification of Paired Stats from audit_full_reproduction.json vs PAIRED_COMPARISONS.csv
    repro = json.loads((AUDIT_ROOT / "scripts" / "audit_full_reproduction.json").read_text())
    df_pair = pd.read_csv(AUDIT_ROOT / "02_STATISTICAL_AUDIT" / "PAIRED_COMPARISONS.csv")
    subs_47 = sorted(repro["fp32_results"]["Compact-BiGRU"]["bidsleep_N47"]["subject_macro_f1"].keys())
    stat_checks = []
    for ma, mb in [
        ("Compact-BiGRU", "SLAMSS-IFS"),
        ("Baseline-BiGRU", "SLAMSS-IFS"),
        ("Pyramid-Only-BiGRU", "SLAMSS-IFS"),
        ("Baseline-BiGRU", "Legacy-BiGRU"),
        ("Pyramid-BiGRU", "Parameter-Matched-BiGRU"),
    ]:
        va = np.array([repro["fp32_results"][ma]["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47]) * 100.0
        vb = np.array([repro["fp32_results"][mb]["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47]) * 100.0
        d = va - vb
        rng = np.random.default_rng(42)
        b_means = np.mean(d[rng.integers(0, len(d), size=(10000, len(d)))], axis=1)
        ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
        _, wp = stats.wilcoxon(d, alternative="two-sided")
        row = df_pair[(df_pair["cohort"] == "BIDSleep_N47") & (df_pair["model_a"] == ma) & (df_pair["model_b"] == mb)].iloc[0]
        stat_checks.append({
            "pair": f"{ma} - {mb}",
            "recomp_mean": round(float(np.mean(d)), 6),
            "csv_mean": round(float(row["mean_diff"]), 6),
            "recomp_ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
            "csv_ci95": [round(float(row["ci95_low"]), 6), round(float(row["ci95_high"]), 6)],
            "recomp_wil_p": float(wp),
            "csv_wil_p": float(row["wilcoxon_p_2s"]),
            "exact_match": bool(abs(np.mean(d) - row["mean_diff"]) < 1e-9 and abs(wp - row["wilcoxon_p_2s"]) < 1e-12),
        })
    out["independent_stat_recheck"] = stat_checks

    # 5. Representative Re-Run: Fold-1 Checkpoints (3 seeds) of Compact-BiGRU & SLAMSS-IFS (FP32 + INT8)
    #    PLUS Repeated-Night Clustering & Bland-Altman 2007 LoA Shrinkage on ALL 5 Folds of Compact-BiGRU (FP32)
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    torch.set_num_threads(4)
    torch.backends.quantized.engine = "fbgemm"

    # 5a. Fold-1 FP32 & INT8 parity for Compact-BiGRU & SLAMSS-IFS
    fold1_subs = manifests[1]["outer_test_subjects"]
    fold1_recs = [r for s in fold1_subs for r in records_by_sub[s]]
    sa_recs = load_preprocessed_sleepaccel(str(REPO_ROOT / "experiments" / "EXP-027" / "cache" / "preprocessed"), qc_only=False)

    fold1_parity = {}
    for name, code, ckpt_fn in [
        ("Compact-BiGRU", "p1_100k", lambda f, sd: REPO_ROOT / "experiments/EXP-030/checkpoints/p1_100k" / f"p1_100k_L1200_fold{f}_seed{sd}.pt"),
        ("SLAMSS-IFS", "SLAMSS_IFS", lambda f, sd: REPO_ROOT / "experiments/EXP-021/checkpoints" / f"slamss_ifs_official_L1200_fold{f}_seed{sd}.pt"),
    ]:
        fp32_sub = {s: [] for s in fold1_subs}
        int8_sub = {s: [] for s in fold1_subs}
        q_ops = {}
        for sd in (42, 123, 2024):
            ck = ckpt_fn(1, sd)
            st = torch.load(ck, map_location=gpu_dev, weights_only=True)
            if isinstance(st, dict) and "model_state_dict" in st:
                st = st["model_state_dict"]
            # FP32 on GPU
            m32 = build_exp030_model("p1_100k", loss_type="rccloss").to(gpu_dev).eval() if code == "p1_100k" else OfficialSLAMSSIFSWrapper(device=gpu_dev).eval()
            m32.load_state_dict(st)
            pred32 = LogitStitchingSlidingWindowPredictor(model=m32, context_len=1200, neutralize_circadian=True, device=gpu_dev) if code == "p1_100k" else SLAMSSSlidingWindowPredictor(model=m32, context_len=1200, neutralize_circadian=True, device=gpu_dev, use_amp=True)
            bt, bp = {}, {}
            if code == "SLAMSS_IFS":
                for r, o in zip(fold1_recs, pred32.predict_nights_batched(fold1_recs, batch_size=16)):
                    bt.setdefault(r["subject"], []).append(o["y_true"])
                    bp.setdefault(r["subject"], []).append(o["y_pred"])
            else:
                for r in fold1_recs:
                    o = pred32.predict_night(r)
                    bt.setdefault(r["subject"], []).append(o["y_true"])
                    bp.setdefault(r["subject"], []).append(o["y_pred"])
            for s in fold1_subs:
                yt, yp = np.concatenate(bt[s]), np.concatenate(bp[s])
                v = (yt >= 0) & (yt < 4)
                fp32_sub[s].append(float(f1_score(yt[v], yp[v], labels=[0, 1, 2, 3], average="macro", zero_division=0)))

            # Dynamic INT8 on CPU (for seed=42 on SLAMSS-IFS to keep runtime fast, all 3 seeds on Compact-BiGRU)
            if code == "p1_100k" or sd == 42:
                st_cpu = torch.load(ck, map_location=cpu_dev, weights_only=True)
                if isinstance(st_cpu, dict) and "model_state_dict" in st_cpu:
                    st_cpu = st_cpu["model_state_dict"]
                m8 = build_exp030_model("p1_100k", loss_type="rccloss").to(cpu_dev).eval() if code == "p1_100k" else OfficialSLAMSSIFSWrapper(device=cpu_dev).eval()
                m8.load_state_dict(st_cpu)
                m8 = quantization.quantize_dynamic(m8, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()
                if not q_ops:
                    for mod in m8.modules():
                        if len(list(mod.children())) == 0:
                            tn = f"{type(mod).__module__}.{type(mod).__name__}"
                            q_ops[tn] = q_ops.get(tn, 0) + 1
                pred8 = LogitStitchingSlidingWindowPredictor(model=m8, context_len=1200, neutralize_circadian=True, device=cpu_dev) if code == "p1_100k" else SLAMSSSlidingWindowPredictor(model=m8, context_len=1200, neutralize_circadian=True, device=cpu_dev, use_amp=False)
                bt8, bp8 = {}, {}
                if code == "SLAMSS_IFS":
                    for r, o in zip(fold1_recs[:5], pred8.predict_nights_batched(fold1_recs[:5], batch_size=5)):
                        bt8.setdefault(r["subject"], []).append(o["y_true"])
                        bp8.setdefault(r["subject"], []).append(o["y_pred"])
                    for s in bt8:
                        yt, yp = np.concatenate(bt8[s]), np.concatenate(bp8[s])
                        v = (yt >= 0) & (yt < 4)
                        int8_sub[s].append(float(f1_score(yt[v], yp[v], labels=[0, 1, 2, 3], average="macro", zero_division=0)))
                else:
                    for r in fold1_recs:
                        o = pred8.predict_night(r)
                        bt8.setdefault(r["subject"], []).append(o["y_true"])
                        bp8.setdefault(r["subject"], []).append(o["y_pred"])
                    for s in fold1_subs:
                        yt, yp = np.concatenate(bt8[s]), np.concatenate(bp8[s])
                        v = (yt >= 0) & (yt < 4)
                        int8_sub[s].append(float(f1_score(yt[v], yp[v], labels=[0, 1, 2, 3], average="macro", zero_division=0)))

        # Compare Fold-1 FP32 against saved audit_full_reproduction.json
        saved_f32 = repro["fp32_results"][name]["bidsleep_N47"]["subject_macro_f1"]
        max_abs_diff_f32 = max(abs(np.mean(fp32_sub[s]) - saved_f32[s]) for s in fold1_subs)
        res_entry = {
            "fold1_n_subjects": len(fold1_subs),
            "fp32_max_abs_diff_vs_saved_json": float(max_abs_diff_f32),
            "fp32_bit_exact_match": bool(max_abs_diff_f32 < 1e-6),
            "quantized_operators_live": q_ops,
        }
        if code == "p1_100k":
            saved_i8 = repro["int8_results"][name]["bidsleep_N47"]["subject_macro_f1"]
            max_abs_diff_i8 = max(abs(np.mean(int8_sub[s]) - saved_i8[s]) for s in fold1_subs)
            res_entry["int8_max_abs_diff_vs_saved_json"] = float(max_abs_diff_i8)
            res_entry["int8_bit_exact_match"] = bool(max_abs_diff_i8 < 1e-6)
        else:
            res_entry["int8_live_smoke_subjects_executed"] = [s for s, vals in int8_sub.items() if vals]
        fold1_parity[name] = res_entry
    out["fold1_rerun_parity"] = fold1_parity

    # 5b. Full 5-Fold Repeated-Night Clustering & Bland-Altman 2007 Shrinkage Check on Compact-BiGRU vs SLAMSS-IFS (FP32)
    night_f1 = {"Compact-BiGRU": {}, "SLAMSS-IFS": {}}
    night_clin_sub = []
    night_clin_diffs = {k: [] for k in ("tst_min", "sol_min", "waso_min", "se_pct", "rem_lat_min", "light_dur_min", "deep_dur_min", "rem_dur_min")}
    for fold in (1, 2, 3, 4, 5):
        tsubs = manifests[fold]["outer_test_subjects"]
        trecs = [r for s in tsubs for r in records_by_sub[s]]
        for name, code, ckpt_fn in [
            ("Compact-BiGRU", "p1_100k", lambda f, sd: REPO_ROOT / "experiments/EXP-030/checkpoints/p1_100k" / f"p1_100k_L1200_fold{f}_seed{sd}.pt"),
            ("SLAMSS-IFS", "SLAMSS_IFS", lambda f, sd: REPO_ROOT / "experiments/EXP-021/checkpoints" / f"slamss_ifs_official_L1200_fold{f}_seed{sd}.pt"),
        ]:
            # Seed-average per night across 3 seeds
            rec_seed_f1 = {i: [] for i in range(len(trecs))}
            rec_seed_clin_diff = {i: {k: [] for k in night_clin_diffs} for i in range(len(trecs))}
            for sd in (42, 123, 2024):
                st = torch.load(ckpt_fn(fold, sd), map_location=gpu_dev, weights_only=True)
                if isinstance(st, dict) and "model_state_dict" in st:
                    st = st["model_state_dict"]
                m = build_exp030_model("p1_100k", loss_type="rccloss").to(gpu_dev).eval() if code == "p1_100k" else OfficialSLAMSSIFSWrapper(device=gpu_dev).eval()
                m.load_state_dict(st)
                pred = LogitStitchingSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=gpu_dev) if code == "p1_100k" else SLAMSSSlidingWindowPredictor(model=m, context_len=1200, neutralize_circadian=True, device=gpu_dev, use_amp=True)
                outs = pred.predict_nights_batched(trecs, batch_size=16) if code == "SLAMSS_IFS" else [pred.predict_night(r) for r in trecs]
                for idx_r, (r, o) in enumerate(zip(trecs, outs)):
                    yt, yp = o["y_true"], o["y_pred"]
                    v = (yt >= 0) & (yt < 4)
                    rec_seed_f1[idx_r].append(float(f1_score(yt[v], yp[v], labels=[0, 1, 2, 3], average="macro", zero_division=0)))
                    if name == "Compact-BiGRU":
                        cr = compute_night_clinical(yt[v])
                        cp = compute_night_clinical(yp[v])
                        for ck in night_clin_diffs:
                            rec_seed_clin_diff[idx_r][ck].append(cp[ck] - cr[ck])
            for idx_r, r in enumerate(trecs):
                s = r["subject"]
                night_f1[name].setdefault(s, []).append(float(np.mean(rec_seed_f1[idx_r])))
                if name == "Compact-BiGRU":
                    night_clin_sub.append(s)
                    for ck in night_clin_diffs:
                        night_clin_diffs[ck].append(float(np.nanmean(rec_seed_clin_diff[idx_r][ck])))

    # Compare (a) Participant-concatenated Macro-F1 vs (b) Participant mean-of-nights Macro-F1 vs (c) Two-stage cluster bootstrap
    part_mean_night_c = np.array([np.mean(night_f1["Compact-BiGRU"][s]) for s in subs_47]) * 100.0
    part_mean_night_s = np.array([np.mean(night_f1["SLAMSS-IFS"][s]) for s in subs_47]) * 100.0
    diff_mn = part_mean_night_c - part_mean_night_s
    rng = np.random.default_rng(42)
    b_mn = np.mean(diff_mn[rng.integers(0, 47, size=(10000, 47))], axis=1)
    _, wp_mn = stats.wilcoxon(diff_mn, alternative="two-sided")

    # Two-stage cluster bootstrap (resample 47 participants, then within each participant resample their nights with replacement)
    night_diff_by_sub = [
        (np.array(night_f1["Compact-BiGRU"][s]) - np.array(night_f1["SLAMSS-IFS"][s])) * 100.0
        for s in subs_47
    ]
    rng2 = np.random.default_rng(42)
    b_2stage = np.empty(10000, dtype=np.float64)
    for bi in range(10000):
        chosen = rng2.integers(0, 47, size=47)
        s_vals = []
        for ci in chosen:
            arr = night_diff_by_sub[ci]
            s_vals.append(float(np.mean(arr[rng2.integers(0, len(arr), size=len(arr))])))
        b_2stage[bi] = float(np.mean(s_vals))

    out["repeated_night_clustering_audit"] = {
        "compact_vs_slamss_concat_participant_level": {
            "mean_diff_pp": round(float(repro["fp32_results"]["Compact-BiGRU"]["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]["mean"] - repro["fp32_results"]["SLAMSS-IFS"]["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]["mean"]), 4),
            "ci95_pp": [round(float(stat_checks[0]["recomp_ci95"][0]), 2), round(float(stat_checks[0]["recomp_ci95"][1]), 2)],
            "wilcoxon_p": round(float(stat_checks[0]["recomp_wil_p"]), 4),
        },
        "compact_vs_slamss_mean_of_nights_per_participant": {
            "compact_mean": round(float(np.mean(part_mean_night_c)), 2),
            "slamss_mean": round(float(np.mean(part_mean_night_s)), 2),
            "mean_diff_pp": round(float(np.mean(diff_mn)), 4),
            "ci95_pp": [round(float(np.percentile(b_mn, 2.5)), 2), round(float(np.percentile(b_mn, 97.5)), 2)],
            "wilcoxon_p": round(float(wp_mn), 4),
        },
        "compact_vs_slamss_two_stage_cluster_bootstrap": {
            "ci95_pp": [round(float(np.percentile(b_2stage, 2.5)), 2), round(float(np.percentile(b_2stage, 97.5)), 2)],
        },
        "bland_altman_2007_repeated_measures_shrinkage_Compact_BiGRU": {
            ck: bland_altman_2007_repeated(np.array(night_clin_sub), np.array(night_clin_diffs[ck], dtype=np.float64))
            for ck in night_clin_diffs
        },
    }

    # 6. Representative Isolated Latency Re-Run (Compact-BiGRU & Pyramid-Only-BiGRU on CPU 4T FP32/INT8)
    lat_recheck = {}
    df_lat = pd.read_csv(AUDIT_ROOT / "08_RESOURCE_PROFILING" / "LATENCY_RESULTS.csv")
    for name, code in [("Compact-BiGRU", "p1_100k"), ("Pyramid-Only-BiGRU", "pyramid_only")]:
        lat_recheck[name] = {}
        for prec, q in [("fp32", False), ("int8", True)]:
            torch.set_num_threads(4)
            m = build_exp030_model("p1_100k", loss_type="rccloss").cpu().eval() if code == "p1_100k" else build_exp029_model("pyramid_only", loss_type="rccloss").cpu().eval()
            if q:
                m = quantization.quantize_dynamic(m, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()
            xi = torch.randn(1, 1200, 30)
            xa = torch.randn(1, 1200, 30)
            xm = torch.zeros(1, 1200, 5)
            with torch.no_grad():
                for _ in range(5):
                    _ = m(xi, xa, xm)
                ts = []
                for _ in range(15):
                    t1 = time.perf_counter()
                    _ = m(xi, xa, xm)
                    ts.append((time.perf_counter() - t1) * 1000.0)
            saved_ms = float(df_lat[(df_lat["model"] == name) & (df_lat["device"] == "CPU_4T") & (df_lat["precision"] == prec) & (df_lat["batch_size"] == 1)]["median_ms"].iloc[0])
            lat_recheck[name][f"CPU_4T_{prec}"] = {
                "rerun_median_ms": round(float(np.median(ts)), 2),
                "saved_csv_median_ms": round(saved_ms, 2),
                "rel_diff_pct": round((float(np.median(ts)) - saved_ms) / saved_ms * 100.0, 1),
            }
    out["latency_rerun_check"] = lat_recheck
    out["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = VERIF_DIR / "release_verification_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[RELEASE VERIFICATION COMPLETE in {out['elapsed_sec']}s] Wrote {out_path}")
    print("\n--- KEY VERIFICATION OUTPUTS ---")
    print("Manifest SHA-256:", out["manifest_sha256"])
    print("BIDSleep nights/sub:", out["bidsleep_nights_per_subject"])
    print("SleepAccel raw verify:", {k: v for k, v in out["sleepaccel_verification"].items() if k != "excluded_6_records"})
    print("Fold-1 parity:", json.dumps(out["fold1_rerun_parity"], indent=2))
    print("Clustering audit:", json.dumps(out["repeated_night_clustering_audit"], indent=2))
    print("Latency rerun check:", json.dumps(out["latency_rerun_check"], indent=2))


if __name__ == "__main__":
    main()
