#!/usr/bin/env python3
"""
EXP-034 Professor Audit — Official SLAMSS-IFS Dynamic INT8 Evaluation (15 Checkpoints)
File: experiments/EXP-034_professor_audit/run_slamss_int8_eval.py

Evaluates all 15 Official SLAMSS-IFS checkpoints (5 folds x 3 seeds: 42, 123, 2024)
under PyTorch Dynamic INT8 (nn.Linear, nn.GRU -> torch.qint8, fbgemm) on:
  - BIDSleep OOF (N=47)
  - SleepAccel Zero-Shot (n=25 QC-clean & N=31 All-Subject, Single & 15-Model Ensemble, em_off)

Uses multiprocessing.get_context("spawn") with 8 single-threaded CPU workers
(OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, torch.set_num_threads(1)) and a strict
1-checkpoint FP32 parity gate before launching INT8 inference.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.ao.quantization as quantization
import torch.nn as nn

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
for _p in [
    REPO_ROOT,
    OUT_DIR,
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
from official_slamss_ifs_adapter import (  # noqa: E402
    OfficialSLAMSSIFSWrapper,
    SLAMSSSlidingWindowPredictor,
)
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)
from run_part1_eval import (  # noqa: E402
    FOLDS,
    SEEDS,
    cm_to_pooled_stage_metrics,
    compute_detailed_metrics,
    get_checkpoint_path,
    load_weights_into_model,
    paired_stats_dict,
)

METRIC_KEYS = [
    "macro_f1", "accuracy", "kappa",
    "f1_wake", "f1_light", "f1_deep", "f1_rem",
    "sens_wake", "sens_light", "sens_deep", "sens_rem",
    "spec_wake", "spec_light", "spec_deep", "spec_rem",
]


def _worker_eval_slamss_int8_one_ckpt(args: Tuple[int, int, List[str]]) -> Dict[str, Any]:
    """
    Spawned single-threaded CPU worker that evaluates one (fold, seed) Official SLAMSS-IFS
    checkpoint under Dynamic INT8 (fbgemm) on its BIDSleep outer-test fold and all 31 SleepAccel records.
    """
    fold, seed, test_subs = args

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.backends.quantized.engine = "fbgemm"

    t0 = time.time()
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    test_records = [r for s in test_subs for r in records_by_sub[s]]
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)

    cpu_dev = torch.device("cpu")
    ckpt_path = get_checkpoint_path("SLAMSS_IFS", fold, seed)
    model = OfficialSLAMSSIFSWrapper(device=cpu_dev).eval()
    load_weights_into_model(model, ckpt_path, cpu_dev)
    model = quantization.quantize_dynamic(
        model, {nn.Linear, nn.GRU}, dtype=torch.qint8
    ).eval()

    predictor = SLAMSSSlidingWindowPredictor(
        model=model,
        context_len=1200,
        neutralize_circadian=True,
        device=cpu_dev,
        use_amp=False,
    )

    # 1. BIDSleep outer-test fold
    t_b0 = time.time()
    outs_b = predictor.predict_nights_batched(test_records, batch_size=16)
    by_sub_t: Dict[str, List[np.ndarray]] = {}
    by_sub_p: Dict[str, List[np.ndarray]] = {}
    for rec, out in zip(test_records, outs_b):
        sub = rec["subject"]
        by_sub_t.setdefault(sub, []).append(out["y_true"])
        by_sub_p.setdefault(sub, []).append(out["y_pred"])

    bidsleep_sub_rows: Dict[str, Dict[str, float]] = {}
    fold_cm = np.zeros((4, 4), dtype=np.int64)
    for sub in test_subs:
        yt_cat = np.concatenate(by_sub_t[sub])
        yp_cat = np.concatenate(by_sub_p[sub])
        dm = compute_detailed_metrics(yt_cat, yp_cat)
        fold_cm += dm["cm"]
        bidsleep_sub_rows[sub] = {k: v for k, v in dm.items() if k != "cm"}
    t_b = time.time() - t_b0

    # 2. SleepAccel all N=31 records
    t_s0 = time.time()
    outs_s = predictor.predict_nights_batched(sa_records, batch_size=16)
    sa_probs: Dict[str, np.ndarray] = {}
    for rec, out in zip(sa_records, outs_s):
        sa_probs[rec["subject"]] = out["probs"].astype(np.float32)
    t_s = time.time() - t_s0

    elapsed = time.time() - t0
    return {
        "fold": fold,
        "seed": seed,
        "quantized_engine": str(torch.backends.quantized.engine),
        "bidsleep_sub_rows": bidsleep_sub_rows,
        "bidsleep_cm": fold_cm,
        "sa_probs": sa_probs,
        "elapsed_bidsleep_s": t_b,
        "elapsed_sleepaccel_s": t_s,
        "elapsed_total_s": elapsed,
    }


@torch.no_grad()
def run_fp32_parity_gate(
    manifests: Dict[int, Dict[str, Any]],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    sa_records: List[Dict[str, Any]],
    fp32_bidsleep_saved: Dict[str, Any],
    fp32_sleepaccel_saved: Dict[str, Any],
) -> Dict[str, Any]:
    """
    1) Verifies saved EXP-034 FP32 SLAMSS-IFS baselines match locked manuscript scores.
    2) Runs 1 checkpoint (fold=1, seed=42) in FP32 and confirms exact subject alignment
       against EXP-021 run_results/slamss_ifs_fold1_seed42.json and EXP-027 saved ckpt_preds[0].
    """
    # Check locked saved baseline means
    b_f1 = fp32_bidsleep_saved["subject_mean_metrics"]["macro_f1"]["mean"]
    sa25_sm = fp32_sleepaccel_saved["cohorts"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
    sa25_en = fp32_sleepaccel_saved["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
    sa31_en = fp32_sleepaccel_saved["cohorts"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]

    assert abs(b_f1 - 67.37) < 0.02, f"BIDSleep FP32 baseline mismatch: {b_f1:.4f} vs 67.37"
    assert abs(sa25_sm - 61.08) < 0.02, f"SleepAccel n=25 Single mismatch: {sa25_sm:.4f} vs 61.08"
    assert abs(sa25_en - 62.79) < 0.02, f"SleepAccel n=25 Ens mismatch: {sa25_en:.4f} vs 62.79"
    assert abs(sa31_en - 63.60) < 0.02, f"SleepAccel N=31 Ens mismatch: {sa31_en:.4f} vs 63.60"

    # Run fold=1, seed=42 in FP32 to verify loader/wrapper/predictor exact parity
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = get_checkpoint_path("SLAMSS_IFS", 1, 42)
    model = OfficialSLAMSSIFSWrapper(device=dev).eval()
    load_weights_into_model(model, ckpt_path, dev)
    predictor = SLAMSSSlidingWindowPredictor(
        model=model,
        context_len=1200,
        neutralize_circadian=True,
        device=dev,
        use_amp=(dev.type == "cuda"),
    )

    test_subs = manifests[1]["outer_test_subjects"]
    test_records = [r for s in test_subs for r in records_by_sub[s]]
    outs_b = predictor.predict_nights_batched(test_records, batch_size=16)
    by_sub_t: Dict[str, List[np.ndarray]] = {}
    by_sub_p: Dict[str, List[np.ndarray]] = {}
    for rec, out in zip(test_records, outs_b):
        by_sub_t.setdefault(rec["subject"], []).append(out["y_true"])
        by_sub_p.setdefault(rec["subject"], []).append(out["y_pred"])

    exp021_f1s42_path = os.path.join(REPO_ROOT, "experiments", "EXP-021", "run_results", "slamss_ifs_fold1_seed42.json")
    max_bidsleep_diff = 0.0
    with open(exp021_f1s42_path, "r", encoding="utf-8") as f:
        exp021_f1s42 = json.load(f)
    exp021_per_sub = exp021_f1s42["test_per_subject_metrics"]
    assert set(test_subs) == set(exp021_per_sub.keys()), "Fold 1 subject set mismatch vs EXP-021!"
    for sub in test_subs:
        dm = compute_detailed_metrics(np.concatenate(by_sub_t[sub]), np.concatenate(by_sub_p[sub]))
        ref_f1 = float(exp021_per_sub[sub]["macro_f1"])
        max_bidsleep_diff = max(max_bidsleep_diff, abs(dm["macro_f1"] - ref_f1))
    assert max_bidsleep_diff < 1e-4, f"BIDSleep Fold1 Seed42 FP32 parity failed: max diff={max_bidsleep_diff}"

    # Verify SleepAccel fold=1, seed=42 parity against EXP-027 saved ckpt_preds[0]
    outs_s = predictor.predict_nights_batched(sa_records, batch_size=16)
    exp027_pred_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "predictions")
    max_sa_diff = 0.0
    for rec, out in zip(sa_records, outs_s):
        sub = rec["subject"]
        dm_now = compute_detailed_metrics(rec["y"], np.argmax(out["probs"], axis=-1))
        d27 = np.load(os.path.join(exp027_pred_dir, f"{sub}__SLAMSS_IFS.npz"))
        dm_ref = compute_detailed_metrics(d27["y_true"], d27["ckpt_preds"][0])
        max_sa_diff = max(max_sa_diff, abs(dm_now["macro_f1"] - dm_ref["macro_f1"]))
    assert max_sa_diff < 1e-4, f"SleepAccel Fold1 Seed42 FP32 parity failed: max diff={max_sa_diff}"

    return {
        "passed": True,
        "parity_device": str(dev),
        "saved_bidsleep_N47_f1_pct": float(b_f1),
        "saved_sa_n25_single_f1_pct": float(sa25_sm),
        "saved_sa_n25_ens_f1_pct": float(sa25_en),
        "saved_sa_N31_ens_f1_pct": float(sa31_en),
        "fold1_seed42_bidsleep_max_abs_f1_diff": float(max_bidsleep_diff),
        "fold1_seed42_sleepaccel_max_abs_f1_diff": float(max_sa_diff),
    }


def main() -> None:
    t_start = time.time()
    print("[SLAMSS-IFS INT8] Loading manifests, BIDSleep, SleepAccel, and saved FP32 baselines...", flush=True)
    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    prep_dir = os.path.join(REPO_ROOT, "experiments", "EXP-027", "cache", "preprocessed")
    sa_records = load_preprocessed_sleepaccel(prep_dir, qc_only=False)

    with open(os.path.join(OUT_DIR, "part1_task3_perstage_cm_ba.json"), "r", encoding="utf-8") as f:
        t3 = json.load(f)
    fp32_bidsleep = t3["bidsleep_N47"]["SLAMSS_IFS"]
    fp32_sleepaccel = t3["sleepaccel"]["SLAMSS_IFS"]

    # Step 2: Parity Gate
    parity = run_fp32_parity_gate(manifests, records_by_sub, sa_records, fp32_bidsleep, fp32_sleepaccel)
    print(
        f"[PARITY GATE PASSED] Saved FP32: BIDSleep={parity['saved_bidsleep_N47_f1_pct']:.2f}%, "
        f"SA(n=25)={parity['saved_sa_n25_single_f1_pct']:.2f}%/{parity['saved_sa_n25_ens_f1_pct']:.2f}%, "
        f"SA(N=31 Ens)={parity['saved_sa_N31_ens_f1_pct']:.2f}% | "
        f"F1S42 max diff: BIDSleep={parity['fold1_seed42_bidsleep_max_abs_f1_diff']:.2e}, "
        f"SA={parity['fold1_seed42_sleepaccel_max_abs_f1_diff']:.2e}",
        flush=True,
    )

    # Step 3 & 4: Spawn 8 single-threaded CPU workers across 15 checkpoints
    tasks = [
        (fold, seed, list(manifests[fold]["outer_test_subjects"]))
        for fold in FOLDS
        for seed in SEEDS
    ]
    n_workers = 8
    print(f"[SLAMSS-IFS INT8] Launching {len(tasks)} checkpoints across {n_workers} spawn workers (1 thread/worker, fbgemm)...", flush=True)

    ctx = mp.get_context("spawn")
    results: List[Dict[str, Any]] = []
    with ctx.Pool(processes=n_workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(_worker_eval_slamss_int8_one_ckpt, tasks), start=1):
            results.append(res)
            print(
                f"  [{idx:02d}/15] fold={res['fold']} seed={res['seed']} done in {res['elapsed_total_s']:.1f}s "
                f"(BIDSleep {res['elapsed_bidsleep_s']:.1f}s, SA {res['elapsed_sleepaccel_s']:.1f}s)",
                flush=True,
            )

    # Sort deterministically by (fold, seed)
    results.sort(key=lambda r: (r["fold"], r["seed"]))

    # Aggregate BIDSleep (N=47)
    sub_seed_rows: Dict[str, List[Dict[str, float]]] = {}
    total_cm_b = np.zeros((4, 4), dtype=np.int64)
    for res in results:
        total_cm_b += res["bidsleep_cm"]
        for sub, row in res["bidsleep_sub_rows"].items():
            sub_seed_rows.setdefault(sub, []).append(row)

    subs_47 = sorted(sub_seed_rows.keys())
    assert len(subs_47) == 47, f"Expected 47 subjects, got {len(subs_47)}"
    assert subs_47 == sorted(fp32_bidsleep["subject_macro_f1"].keys()), "BIDSleep subject alignment mismatch!"

    sub_means_b: Dict[str, Dict[str, float]] = {
        s: {k: float(np.nanmean([r[k] for r in sub_seed_rows[s]])) for k in METRIC_KEYS}
        for s in subs_47
    }
    summary_sub_b = {}
    for k in METRIC_KEYS:
        vals = np.array([sub_means_b[s][k] for s in subs_47], dtype=np.float64)
        scale = 1.0 if k == "kappa" else 100.0
        summary_sub_b[k] = {
            "mean": float(np.nanmean(vals) * scale),
            "sd": float(np.nanstd(vals, ddof=1) * scale),
        }

    b_deltas = {}
    for metric_key, field, mkey, scale in [
        ("macro_f1_pp", "subject_macro_f1", "macro_f1", 100.0),
        ("accuracy_pp", "subject_accuracy", "accuracy", 100.0),
        ("kappa", "subject_kappa", "kappa", 1.0),
    ]:
        v_i8 = np.array([sub_means_b[s][mkey] for s in subs_47], dtype=np.float64)
        v_f32 = np.array([fp32_bidsleep[field][s] for s in subs_47], dtype=np.float64)
        b_deltas[metric_key] = paired_stats_dict(v_i8, v_f32, scale=scale, seed=42, n_boot=10000)

    # Aggregate SleepAccel (n=25 & N=31, Single & 15-Model Ensemble)
    probs_by_sub: Dict[str, np.ndarray] = {
        rec["subject"]: np.stack([res["sa_probs"][rec["subject"]] for res in results], axis=0)
        for rec in sa_records
    }

    per_subject_store: Dict[str, Dict[str, Dict[str, float]]] = {
        "mean_single_model": {},
        "prob_ensemble": {},
    }
    sub_cm_single: Dict[str, np.ndarray] = {}
    sub_cm_ens: Dict[str, np.ndarray] = {}
    for rec in sa_records:
        sub = rec["subject"]
        yt = rec["y"]
        p_stack = probs_by_sub[sub]
        ckpt_preds = np.argmax(p_stack, axis=-1)
        ens_pred = np.argmax(np.mean(p_stack, axis=0), axis=-1)

        dm_list = [compute_detailed_metrics(yt, ckpt_preds[c]) for c in range(p_stack.shape[0])]
        per_subject_store["mean_single_model"][sub] = {
            k: float(np.nanmean([d[k] for d in dm_list])) for k in METRIC_KEYS
        }
        sub_cm_single[sub] = np.sum([d["cm"] for d in dm_list], axis=0)

        dm_ens = compute_detailed_metrics(yt, ens_pred)
        per_subject_store["prob_ensemble"][sub] = {k: float(dm_ens[k]) for k in METRIC_KEYS}
        sub_cm_ens[sub] = dm_ens["cm"]

    sa_cohorts_out: Dict[str, Any] = {}
    for cohort_name, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        subs = sorted([r["subject"] for r in sa_records if (not qc_only) or r["qc_pass"]])
        sa_cohorts_out[cohort_name] = {"n_subjects": len(subs)}
        for eval_mode, cm_map in [("mean_single_model", sub_cm_single), ("prob_ensemble", sub_cm_ens)]:
            mode_summary = {}
            for k in METRIC_KEYS:
                vals = np.array([per_subject_store[eval_mode][s][k] for s in subs], dtype=np.float64)
                scale = 1.0 if k == "kappa" else 100.0
                ci_lo, ci_hi = participant_bootstrap_ci(vals * scale, n_boot=10000, alpha=0.05, seed=42)
                mode_summary[k] = {
                    "mean": float(np.nanmean(vals) * scale),
                    "sd": float(np.nanstd(vals, ddof=1) * scale),
                    "ci95_low": float(ci_lo),
                    "ci95_high": float(ci_hi),
                }

            # Paired INT8 - FP32 deltas
            fp32_mode = fp32_sleepaccel["cohorts"][cohort_name][eval_mode]
            assert subs == sorted(fp32_mode["subject_macro_f1"].keys()), f"SleepAccel {cohort_name} subject mismatch!"
            m_deltas = {}
            for metric_key, field, mkey, scale in [
                ("macro_f1_pp", "subject_macro_f1", "macro_f1", 100.0),
                ("accuracy_pp", "subject_accuracy", "accuracy", 100.0),
                ("kappa", "subject_kappa", "kappa", 1.0),
            ]:
                v_i8 = np.array([per_subject_store[eval_mode][s][mkey] for s in subs], dtype=np.float64)
                v_f32 = np.array([fp32_mode[field][s] for s in subs], dtype=np.float64)
                m_deltas[metric_key] = paired_stats_dict(v_i8, v_f32, scale=scale, seed=42, n_boot=10000)

            cm_tot = np.sum([cm_map[s] for s in subs], axis=0)
            sa_cohorts_out[cohort_name][eval_mode] = {
                "subject_mean_metrics": mode_summary,
                "pooled_cm_metrics": cm_to_pooled_stage_metrics(cm_tot),
                "int8_minus_fp32": m_deltas,
                "subject_macro_f1": {s: per_subject_store[eval_mode][s]["macro_f1"] for s in subs},
                "subject_accuracy": {s: per_subject_store[eval_mode][s]["accuracy"] for s in subs},
                "subject_kappa": {s: per_subject_store[eval_mode][s]["kappa"] for s in subs},
            }

    out_payload = {
        "model": "SLAMSS_IFS",
        "quantization": "torch.ao.quantization.quantize_dynamic({nn.Linear, nn.GRU}, dtype=torch.qint8, engine=fbgemm)",
        "torch_version": torch.__version__,
        "n_checkpoints": 15,
        "n_workers": n_workers,
        "elapsed_wall_s": float(time.time() - t_start),
        "parity_gate": parity,
        "bidsleep_int8": {
            "n_subjects": 47,
            "subject_mean_metrics": summary_sub_b,
            "pooled_cm_metrics": cm_to_pooled_stage_metrics(total_cm_b),
            "int8_minus_fp32": b_deltas,
            "subject_macro_f1": {s: sub_means_b[s]["macro_f1"] for s in subs_47},
            "subject_accuracy": {s: sub_means_b[s]["accuracy"] for s in subs_47},
            "subject_kappa": {s: sub_means_b[s]["kappa"] for s in subs_47},
        },
        "sleepaccel_int8": {
            "cohorts": sa_cohorts_out,
        },
    }

    out_path = os.path.join(OUT_DIR, "slamss_int8_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[DONE] Saved {out_path} (total wall time: {out_payload['elapsed_wall_s']:.1f}s)\n", flush=True)

    # Print side-by-side FP32 vs Dynamic INT8 comparison table across all 5 models
    with open(os.path.join(OUT_DIR, "part1_task2_int8_accuracy.json"), "r", encoding="utf-8") as f:
        t2 = json.load(f)

    all_models = ["p1_100k", "W100", "full_v5", "P190", "SLAMSS_IFS"]
    print("=== SIDE-BY-SIDE FP32 vs. DYNAMIC INT8 COMPARISON (ALL 5 MODELS) ===")
    header = (
        f"{'Model':<11} | {'BIDSleep N=47 dF1 (pp) [95% CI] (p)':<37} | "
        f"{'BIDSleep dKap':<13} | {'SA n=25 S dF1':<14} | {'SA n=25 E dF1':<14} | "
        f"{'SA N=31 S dF1':<14} | {'SA N=31 E dF1':<14}"
    )
    print(header)
    print("-" * len(header))
    for m in all_models:
        if m == "SLAMSS_IFS":
            bd = out_payload["bidsleep_int8"]["int8_minus_fp32"]
            sc = out_payload["sleepaccel_int8"]["cohorts"]
        else:
            bd = t2["models"][m]["bidsleep_int8"]["int8_minus_fp32"]
            sc = t2["models"][m]["sleepaccel_int8"]["cohorts"]

        bf = bd["macro_f1_pp"]
        bk = bd["kappa"]
        s25s = sc["qc_clean_n25"]["mean_single_model"]["int8_minus_fp32"]["macro_f1_pp"]["mean_diff"]
        s25e = sc["qc_clean_n25"]["prob_ensemble"]["int8_minus_fp32"]["macro_f1_pp"]["mean_diff"]
        s31s = sc["all_N31"]["mean_single_model"]["int8_minus_fp32"]["macro_f1_pp"]["mean_diff"]
        s31e = sc["all_N31"]["prob_ensemble"]["int8_minus_fp32"]["macro_f1_pp"]["mean_diff"]
        b_str = f"{bf['mean_diff']:+.4f} [{bf['ci95_low']:+.4f}, {bf['ci95_high']:+.4f}] (p={bf['wilcoxon_p']:.4f})"
        print(
            f"{m:<11} | {b_str:<37} | {bk['mean_diff']:+.5f}      | "
            f"{s25s:+.4f} pp     | {s25e:+.4f} pp     | {s31s:+.4f} pp     | {s31e:+.4f} pp"
        )


if __name__ == "__main__":
    main()
