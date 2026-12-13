#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Phase 2/4/6: Independent Dataset, Preprocessing, Split Integrity & Leakage Audit.
Reads raw BIDSleep (.mat/.csv), BIDSleep cache (prep_57738d534b), raw SleepAccel v1.0.0,
SleepAccel preprocessed cache, and 5-fold manifests (review_package/fold_manifests.csv + EXP014_MANIFESTS).
Outputs: FINAL_AUDIT_V3/scripts/audit_dataset_pipeline.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.io as sio

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
AUDIT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(AUDIT_ROOT, ".."))

RAW_BIDSLEEP_DIR = os.path.join(
    REPO_ROOT,
    "a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.0",
)
BIDSLEEP_CACHE_DIR = "/home/rj2826/ai-research/sleep/sleepchannelnet_v8_preprocessing_audit_work_REAL/cache/prep_57738d534b"
RAW_SLEEPACCEL_DIR = os.path.join(REPO_ROOT, "data", "external", "sleepaccel_v1.0.0")
SA_PREP_DIR = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
SA_QC_CSV = os.path.join(REPO_ROOT, "experiments", "EXP-027", "sleepaccel_qc_summary.csv")
FOLD_CSV = os.path.join(REPO_ROOT, "review_package", "fold_manifests.csv")
FOLD_JSON_DIR = os.path.join(REPO_ROOT, "experiments", "EXP-014", "EXP014_MANIFESTS")

STAGE_NAMES = ["Wake", "Light", "Deep", "REM"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def map_bidsleep_raw_labels(arr: np.ndarray) -> np.ndarray:
    """
    Official BIDSleep README.md encoding for expert_label:
      0=Wake, 1=N1, 2=N2, 3=N3, 4=REM, 5=Unknown (-100).
    4-class map: 0->0 (Wake), {1,2}->1 (Light), 3->2 (Deep), 4->3 (REM), 5/other->-100.
    """
    flat = np.asarray(arr).reshape(-1).astype(np.float64)
    y = np.full(len(flat), -100, dtype=np.int64)
    y[flat == 0] = 0
    y[(flat == 1) | (flat == 2)] = 1
    y[flat == 3] = 2
    y[flat == 4] = 3
    return y


def audit_raw_bidsleep() -> Dict[str, Any]:
    sub_dirs = sorted([d for d in glob.glob(os.path.join(RAW_BIDSLEEP_DIR, "Bidslab*")) if os.path.isdir(d)])
    n_nights_total = 0
    raw_value_set = set()
    pooled_counts = np.zeros(4, dtype=np.int64)
    unlabeled_total = 0
    sub_stage_pcts = []
    hr_dt_medians = []
    hr_sample_rates = []
    nights_per_sub: Dict[str, int] = {}
    raw_night_ids = set()

    for sd in sub_dirs:
        sub = os.path.basename(sd)
        # Night directories are numeric (1, 2, 3...)
        night_dirs = sorted(
            [nd for nd in glob.glob(os.path.join(sd, "*")) if os.path.isdir(nd) and os.path.basename(nd).isdigit()],
            key=lambda p: int(os.path.basename(p)),
        )
        nights_per_sub[sub] = len(night_dirs)
        sub_counts = np.zeros(4, dtype=np.int64)
        for nd in night_dirs:
            nid = os.path.basename(nd)
            n_nights_total += 1
            raw_night_ids.add(f"{sub}__{nid}")
            lbl_path = os.path.join(nd, "labels.mat")
            if os.path.exists(lbl_path):
                mat = sio.loadmat(lbl_path)
                lbl_arr = mat.get("expert_label")
                if lbl_arr is not None:
                    for u in np.unique(lbl_arr.reshape(-1)):
                        raw_value_set.add(str(u))
                    y4 = map_bidsleep_raw_labels(lbl_arr)
                    valid = (y4 >= 0) & (y4 < 4)
                    unlabeled_total += int(np.sum(~valid))
                    c = np.bincount(y4[valid], minlength=4)
                    pooled_counts += c
                    sub_counts += c

            # Check native IHR sampling frequency from hr.csv (no header: col0=timestamp, col1=bpm)
            hf = os.path.join(nd, "hr.csv")
            if os.path.exists(hf):
                try:
                    df_hr = pd.read_csv(hf, header=None, usecols=[0])
                    ts = pd.to_numeric(df_hr.iloc[:, 0], errors="coerce").dropna().values
                    if len(ts) > 10:
                        dts = np.diff(np.sort(ts))
                        dts = dts[(dts > 0.1) & (dts < 60.0)]
                        if len(dts) > 5:
                            med_dt = float(np.median(dts))
                            hr_dt_medians.append(med_dt)
                            hr_sample_rates.append(1.0 / med_dt)
                except Exception:
                    pass

        if sub_counts.sum() > 0:
            sub_stage_pcts.append(sub_counts / sub_counts.sum() * 100.0)

    sub_stage_arr = np.array(sub_stage_pcts) if sub_stage_pcts else np.zeros((0, 4))
    pooled_tot = int(pooled_counts.sum())
    pooled_pct = (pooled_counts / max(pooled_tot, 1) * 100.0).tolist()

    # Check top-level files in raw BIDSleep dir (version / README)
    top_files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(RAW_BIDSLEEP_DIR, "*")) if os.path.isfile(p)])

    return {
        "raw_dir_name": os.path.basename(RAW_BIDSLEEP_DIR),
        "top_level_files": top_files,
        "n_subjects": len(sub_dirs),
        "n_recorded_nights": n_nights_total,
        "nights_per_subject_min": min(nights_per_sub.values()) if nights_per_sub else 0,
        "nights_per_subject_max": max(nights_per_sub.values()) if nights_per_sub else 0,
        "raw_label_unique_values": sorted(list(raw_value_set)),
        "raw_valid_epochs_total": pooled_tot,
        "raw_unlabeled_epochs_total": unlabeled_total,
        "raw_pooled_stage_counts": {STAGE_NAMES[i]: int(pooled_counts[i]) for i in range(4)},
        "raw_pooled_stage_pct": {STAGE_NAMES[i]: round(pooled_pct[i], 2) for i in range(4)},
        "raw_participant_avg_stage_pct": {
            STAGE_NAMES[i]: round(float(np.mean(sub_stage_arr[:, i])), 2) for i in range(4)
        } if len(sub_stage_arr) > 0 else {},
        "raw_participant_sd_stage_pct": {
            STAGE_NAMES[i]: round(float(np.std(sub_stage_arr[:, i], ddof=1)), 2) for i in range(4)
        } if len(sub_stage_arr) > 1 else {},
        "native_ihr_nights_measured": len(hr_sample_rates),
        "native_ihr_median_dt_sec": round(float(np.median(hr_dt_medians)), 3) if hr_dt_medians else None,
        "native_ihr_median_hz": round(float(np.median(hr_sample_rates)), 4) if hr_sample_rates else None,
        "native_ihr_iqr_hz": round(float(np.percentile(hr_sample_rates, 75) - np.percentile(hr_sample_rates, 25)), 4) if hr_sample_rates else None,
        "native_ihr_samples_per_30s": round(float(np.median(hr_sample_rates) * 30.0), 2) if hr_sample_rates else None,
        "raw_night_ids": sorted(list(raw_night_ids)),
    }


def audit_bidsleep_cache(raw_night_ids: List[str]) -> Dict[str, Any]:
    files = sorted(glob.glob(os.path.join(BIDSLEEP_CACHE_DIR, "*.npz")))
    cache_night_ids = [os.path.basename(f)[:-4] for f in files]
    excluded_nights = sorted(list(set(raw_night_ids) - set(cache_night_ids)))

    pooled_counts = np.zeros(4, dtype=np.int64)
    invalid_epochs = 0
    total_slots = 0
    sub_counts_map: Dict[str, np.ndarray] = {}
    per_night_ihr_meds = []
    per_night_acc_meds = []
    shapes = set()

    for fp in files:
        stem = os.path.basename(fp)[:-4]
        sub, _nid = stem.split("__")
        d = np.load(fp)
        X = d["X"]
        y_raw = d["y"]
        shapes.add((X.shape[1], X.shape[2]))
        y4 = np.full_like(y_raw, -100)
        y4[y_raw == 0] = 0
        y4[(y_raw == 1) | (y_raw == 2)] = 1
        y4[y_raw == 3] = 2
        y4[y_raw == 4] = 3
        total_slots += len(y4)
        valid = (y4 >= 0) & (y4 < 4)
        invalid_epochs += int(np.sum(~valid))
        c = np.bincount(y4[valid], minlength=4)
        pooled_counts += c
        sub_counts_map.setdefault(sub, np.zeros(4, dtype=np.int64))
        sub_counts_map[sub] += c

        # Verify per-night normalization (median should be near 0 for robust-scaled channels)
        per_night_ihr_meds.append(float(np.median(X[:, 0, :])))
        per_night_acc_meds.append(float(np.median(X[:, 6, :])))

    sub_pcts = np.array([c / c.sum() * 100.0 for c in sub_counts_map.values() if c.sum() > 0])
    valid_total = int(pooled_counts.sum())
    return {
        "n_usable_nights": len(files),
        "n_unique_subjects": len(sub_counts_map),
        "excluded_nights_from_raw": excluded_nights,
        "n_excluded_nights": len(excluded_nights),
        "feature_shapes_C_by_S": [list(s) for s in sorted(shapes)],
        "total_epoch_slots": total_slots,
        "valid_epochs_total": valid_total,
        "invalid_or_unknown_epochs": invalid_epochs,
        "valid_epochs_x3_seeds": valid_total * 3,
        "pooled_stage_counts": {STAGE_NAMES[i]: int(pooled_counts[i]) for i in range(4)},
        "pooled_stage_pct": {STAGE_NAMES[i]: round(float(pooled_counts[i] / valid_total * 100.0), 2) for i in range(4)},
        "participant_avg_stage_pct": {STAGE_NAMES[i]: round(float(np.mean(sub_pcts[:, i])), 2) for i in range(4)},
        "per_night_ihr_median_range": [round(min(per_night_ihr_meds), 4), round(max(per_night_ihr_meds), 4)],
        "per_night_acc_median_range": [round(min(per_night_acc_meds), 4), round(max(per_night_acc_meds), 4)],
    }


def audit_splits() -> Dict[str, Any]:
    df = pd.read_csv(FOLD_CSV)
    digest = sha256_file(FOLD_CSV)
    folds_summary = {}
    all_outer = []
    disjoint_ok = True
    json_match_ok = True

    for fold in range(1, 6):
        df_f = df[df["fold"] == fold]
        tr = set(df_f[df_f["role"] == "inner_train"]["subject_id"])
        va = set(df_f[df_f["role"] == "inner_val"]["subject_id"])
        te = set(df_f[df_f["role"] == "outer_test"]["subject_id"])
        if not (tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)):
            disjoint_ok = False
        jpath = os.path.join(FOLD_JSON_DIR, f"fold_{fold}.json")
        with open(jpath, "r", encoding="utf-8") as f:
            jm = json.load(f)
        if not (tr == set(jm["inner_train_subjects"]) and va == set(jm["inner_val_subjects"]) and te == set(jm["outer_test_subjects"])):
            json_match_ok = False
        all_outer.extend(sorted(te))
        folds_summary[f"fold_{fold}"] = {
            "n_inner_train": len(tr),
            "n_inner_val": len(va),
            "n_outer_test": len(te),
            "total": len(tr) + len(va) + len(te),
        }

    return {
        "fold_manifests_sha256": digest,
        "all_folds_strictly_disjoint": disjoint_ok,
        "csv_matches_json_manifests": json_match_ok,
        "n_outer_test_total": len(all_outer),
        "n_outer_test_unique": len(set(all_outer)),
        "exact_47_subject_partition": (len(all_outer) == 47 and len(set(all_outer)) == 47),
        "folds": folds_summary,
    }


def audit_sleepaccel() -> Dict[str, Any]:
    files = sorted(glob.glob(os.path.join(SA_PREP_DIR, "*.npz")))
    df_qc = pd.read_csv(SA_QC_CSV) if os.path.exists(SA_QC_CSV) else None

    cohorts = {}
    excluded_list = []
    for cohort_name, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        counts = np.zeros(4, dtype=np.int64)
        invalid = 0
        sub_pcts = []
        n_subs = 0
        zero_deep_subs = []
        for fp in files:
            sub = os.path.basename(fp)[:-4]
            d = np.load(fp)
            qp = bool(d["qc_pass"])
            if (not qp) and (cohort_name == "all_N31"):
                excluded_list.append(sub)
            if qc_only and (not qp):
                continue
            n_subs += 1
            y = d["y"]
            v = (y >= 0) & (y < 4)
            invalid += int(np.sum(~v))
            c = np.bincount(y[v], minlength=4)
            if c[2] == 0:
                zero_deep_subs.append(sub)
            counts += c
            if c.sum() > 0:
                sub_pcts.append(c / c.sum() * 100.0)
        tot = int(counts.sum())
        sub_arr = np.array(sub_pcts)
        cohorts[cohort_name] = {
            "n_subjects": n_subs,
            "valid_epochs_total": tot,
            "invalid_epochs": invalid,
            "pooled_stage_counts": {STAGE_NAMES[i]: int(counts[i]) for i in range(4)},
            "pooled_stage_pct": {STAGE_NAMES[i]: round(float(counts[i] / tot * 100.0), 2) for i in range(4)},
            "participant_avg_stage_pct": {STAGE_NAMES[i]: round(float(np.mean(sub_arr[:, i])), 2) for i in range(4)},
            "zero_deep_subjects": zero_deep_subs,
        }

    # Check raw SleepAccel HR native sampling rate
    hr_rates = []
    for hf in sorted(glob.glob(os.path.join(RAW_SLEEPACCEL_DIR, "heart_rate", "*_heartrate.txt"))):
        try:
            arr = np.loadtxt(hf, delimiter=",", dtype=np.float64)
            ts = np.sort(arr[:, 0])
            dts = np.diff(ts)
            dts = dts[(dts > 0.1) & (dts < 60.0)]
            if len(dts) > 5:
                hr_rates.append(1.0 / float(np.median(dts)))
        except Exception:
            pass

    # Git provenance check for EXP-027 QC lock vs inference commit
    def git_log_first(path_rel: str) -> str:
        try:
            out = subprocess.check_output(
                ["git", "-C", REPO_ROOT, "log", "--diff-filter=A", "--date=iso", "--format=%h | %ad | %s", "--", path_rel],
                text=True,
            ).strip()
            return out
        except Exception as e:
            return f"ERROR: {e}"

    return {
        "n_preprocessed_files": len(files),
        "excluded_subjects": sorted(excluded_list),
        "cohorts": cohorts,
        "qc_summary_rows": df_qc.to_dict(orient="records") if df_qc is not None else [],
        "raw_hr_median_hz": round(float(np.median(hr_rates)), 4) if hr_rates else None,
        "git_provenance": {
            "exp027_design_doc": git_log_first("docs/designs/exp027_exp028_sleepaccel_external_validation.md"),
            "exp027_inference_results": git_log_first("experiments/EXP-027/exp027_summary.json"),
        },
    }


def main() -> None:
    raw_b = audit_raw_bidsleep()
    cache_b = audit_bidsleep_cache(raw_b["raw_night_ids"])
    raw_b_clean = {k: v for k, v in raw_b.items() if k != "raw_night_ids"}
    splits = audit_splits()
    sa = audit_sleepaccel()

    payload = {
        "bidsleep_raw": raw_b_clean,
        "bidsleep_cache": cache_b,
        "five_fold_splits": splits,
        "sleepaccel": sa,
    }
    out_path = os.path.join(SCRIPT_DIR, "audit_dataset_pipeline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[DATASET & PIPELINE AUDIT COMPLETE] Saved {out_path}")
    print(f"  BIDSleep Raw dir: {raw_b_clean['raw_dir_name']} | {raw_b_clean['n_subjects']} subs, {raw_b_clean['n_recorded_nights']} nights")
    print(f"  BIDSleep Raw participant-avg: {raw_b_clean['raw_participant_avg_stage_pct']} | native HR median Hz={raw_b_clean['native_ihr_median_hz']} ({raw_b_clean['native_ihr_samples_per_30s']} samples/30s)")
    print(f"  BIDSleep Cache: {cache_b['n_usable_nights']} usable nights ({cache_b['n_excluded_nights']} excluded: {cache_b['excluded_nights_from_raw']})")
    print(f"  BIDSleep Cache valid epochs: {cache_b['valid_epochs_total']:,} (x3 seeds = {cache_b['valid_epochs_x3_seeds']:,}) | pooled pct: {cache_b['pooled_stage_pct']}")
    print(f"  5-Fold Splits: disjoint={splits['all_folds_strictly_disjoint']}, csv==json={splits['csv_matches_json_manifests']}, 47-unique={splits['exact_47_subject_partition']}, SHA256={splits['fold_manifests_sha256'][:12]}")
    print(f"  SleepAccel n=25: valid={sa['cohorts']['qc_clean_n25']['valid_epochs_total']:,} | pct={sa['cohorts']['qc_clean_n25']['pooled_stage_pct']} | zero-Deep subs={sa['cohorts']['qc_clean_n25']['zero_deep_subjects']}")
    print(f"  SleepAccel N=31: valid={sa['cohorts']['all_N31']['valid_epochs_total']:,} | excluded={sa['excluded_subjects']} | raw HR Hz={sa['raw_hr_median_hz']}")
    print(f"  SleepAccel Git provenance: design={sa['git_provenance']['exp027_design_doc']} | results={sa['git_provenance']['exp027_inference_results']}")


if __name__ == "__main__":
    main()
