"""
evaluate_exp036.py: Locked RERUN_RULE.md Evaluator for EXP-036 (Published Recipe Rerun).

Executes the exact decision rule locked in RERUN_RULE.md (commit f0b9143):
  1. Verifies all 15 completed run JSONs (5 folds x {slamss_pub, compact_orig, compact_pub})
     cover all N=47 unique outer_test subjects with status == "COMPLETED".
  2. Selects the winning Compact-BiGRU (p1_100k) recipe STRICTLY on mean inner_val Macro-F1
     across the 5 folds (never outer_test).
  3. Computes the 10,000-resample participant-level paired bootstrap 95% CI (seed=42) on
     Delta = Macro-F1(Compact-BiGRU winning) - Macro-F1(SLAMSS-IFS) in percentage points (pp)
     using each fold's best inner_val checkpoint:
       - PASS (No Worse): CI_low > -1.50 pp
       - FAIL:            CI_high < -1.50 pp
       - INCONCLUSIVE:    CI_low <= -1.50 pp <= CI_high
  4. Logs full transparency sensitivity checks (non-selected Compact recipe, final epoch 500
     checkpoints, per-fold breakdown, per-stage F1, accuracy, weighted-F1, kappa).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

EXP036_DIR = os.path.abspath(os.path.dirname(__file__))
RUN_RESULTS_DIR = os.path.join(EXP036_DIR, "run_results")
NI_MARGIN_PP = -1.50
N_BOOT = 10_000
BOOT_SEED = 42


def load_group(prefix: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    folds_data: List[Dict[str, Any]] = []
    best_by_sub: Dict[str, Dict[str, Any]] = {}
    final_by_sub: Dict[str, Dict[str, Any]] = {}

    for fold in range(1, 6):
        path = os.path.join(RUN_RESULTS_DIR, f"{prefix}_fold{fold}_seed42.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing run JSON: {path}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["status"] == "COMPLETED", f"{path} status={payload['status']}"
        assert int(payload["fold"]) == fold and int(payload["seed"]) == 42
        folds_data.append(payload)

        for sub, m in payload["best_ckpt_test_per_subject"].items():
            assert sub not in best_by_sub, f"Duplicate subject {sub} in {prefix}"
            best_by_sub[sub] = {"fold": fold, "best_epoch": int(payload["best_epoch"]), **m}
        for sub, m in payload["final_ckpt_test_per_subject"].items():
            assert sub not in final_by_sub, f"Duplicate subject {sub} in {prefix}"
            final_by_sub[sub] = {"fold": fold, "final_epoch": int(payload["final_epoch"]), **m}

    assert len(best_by_sub) == 47, f"Expected 47 subjects for {prefix}, got {len(best_by_sub)}"
    assert len(final_by_sub) == 47
    return folds_data, best_by_sub, final_by_sub


def subject_mean_metrics(by_sub: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    keys = ["macro_f1", "weighted_f1", "accuracy", "kappa", "f1_wake", "f1_light", "f1_deep", "f1_rem"]
    out: Dict[str, float] = {"n_subjects": len(by_sub)}
    for k in keys:
        vals = np.array([by_sub[s][k] for s in sorted(by_sub.keys())], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1))
    return out


def paired_bootstrap_pp(
    a_by_sub: Dict[str, Dict[str, Any]],
    b_by_sub: Dict[str, Dict[str, Any]],
    metric: str = "macro_f1",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    subs = sorted(a_by_sub.keys())
    assert subs == sorted(b_by_sub.keys()) and len(subs) == 47
    a_vals = np.array([a_by_sub[s][metric] for s in subs], dtype=np.float64) * 100.0
    b_vals = np.array([b_by_sub[s][metric] for s in subs], dtype=np.float64) * 100.0
    deltas = a_vals - b_vals

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(subs), size=(n_boot, len(subs)))
    boot_means = deltas[idx].mean(axis=1)

    mean_delta = float(deltas.mean())
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    n_pos = int(np.sum(deltas > 0))
    n_neg = int(np.sum(deltas < 0))

    if ci_low > NI_MARGIN_PP:
        verdict = "PASS (No Worse)"
    elif ci_high < NI_MARGIN_PP:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "metric": metric,
        "n_subjects": len(subs),
        "n_boot": n_boot,
        "seed": seed,
        "a_mean_pct": float(a_vals.mean()),
        "b_mean_pct": float(b_vals.mean()),
        "delta_mean_pp": mean_delta,
        "ci_low_pp": ci_low,
        "ci_high_pp": ci_high,
        "ni_margin_pp": NI_MARGIN_PP,
        "subjects_a_gt_b": n_pos,
        "subjects_a_lt_b": n_neg,
        "verdict": verdict,
    }


def main() -> None:
    slamss_folds, slamss_best, slamss_final = load_group("slamss_pub")
    orig_folds, orig_best, orig_final = load_group("compact_orig")
    pub_folds, pub_best, pub_final = load_group("compact_pub")

    # Step 1: Select winning Compact-BiGRU recipe STRICTLY on mean inner_val Macro-F1
    orig_val_f1s = [float(f["best_val_macro_f1"]) for f in orig_folds]
    pub_val_f1s = [float(f["best_val_macro_f1"]) for f in pub_folds]
    slamss_val_f1s = [float(f["best_val_macro_f1"]) for f in slamss_folds]

    orig_val_mean = float(np.mean(orig_val_f1s))
    pub_val_mean = float(np.mean(pub_val_f1s))
    slamss_val_mean = float(np.mean(slamss_val_f1s))

    winning_recipe = "recipe_orig" if orig_val_mean >= pub_val_mean else "recipe_pub"
    winning_best = orig_best if winning_recipe == "recipe_orig" else pub_best
    winning_final = orig_final if winning_recipe == "recipe_orig" else pub_final

    # Step 2: Primary & sensitivity paired bootstraps (Compact - SLAMSS)
    primary_boot = paired_bootstrap_pp(winning_best, slamss_best, metric="macro_f1")
    orig_vs_slamss_best = paired_bootstrap_pp(orig_best, slamss_best, metric="macro_f1")
    pub_vs_slamss_best = paired_bootstrap_pp(pub_best, slamss_best, metric="macro_f1")
    winning_vs_slamss_final500 = paired_bootstrap_pp(winning_final, slamss_final, metric="macro_f1")
    orig_vs_slamss_final500 = paired_bootstrap_pp(orig_final, slamss_final, metric="macro_f1")
    pub_vs_slamss_final500 = paired_bootstrap_pp(pub_final, slamss_final, metric="macro_f1")

    primary_acc_boot = paired_bootstrap_pp(winning_best, slamss_best, metric="accuracy")
    primary_wf1_boot = paired_bootstrap_pp(winning_best, slamss_best, metric="weighted_f1")
    primary_kappa_boot = paired_bootstrap_pp(winning_best, slamss_best, metric="kappa")

    # Export subject-level CSV
    rows = []
    for label, d_best, d_final in [
        ("slamss_pub", slamss_best, slamss_final),
        ("compact_orig", orig_best, orig_final),
        ("compact_pub", pub_best, pub_final),
    ]:
        for sub in sorted(d_best.keys()):
            mb = d_best[sub]
            mf = d_final[sub]
            rows.append(
                {
                    "model": label,
                    "subject_id": sub,
                    "fold": mb["fold"],
                    "best_epoch": mb["best_epoch"],
                    "n_eval_nights": mb["n_eval_nights"],
                    "n_valid_epochs": mb["n_valid_epochs"],
                    "best_macro_f1": mb["macro_f1"],
                    "best_weighted_f1": mb["weighted_f1"],
                    "best_accuracy": mb["accuracy"],
                    "best_kappa": mb["kappa"],
                    "best_f1_wake": mb["f1_wake"],
                    "best_f1_light": mb["f1_light"],
                    "best_f1_deep": mb["f1_deep"],
                    "best_f1_rem": mb["f1_rem"],
                    "final500_macro_f1": mf["macro_f1"],
                    "final500_accuracy": mf["accuracy"],
                    "final500_weighted_f1": mf["weighted_f1"],
                    "final500_kappa": mf["kappa"],
                }
            )
    csv_path = os.path.join(EXP036_DIR, "exp036_subject_metrics.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary = {
        "experiment_id": "EXP-036",
        "note": "Rerun decision rule (NOT a true preregistration; prior BIDSleep/SleepAccel results observed).",
        "n_subjects": 47,
        "seed": 42,
        "ni_margin_pp": NI_MARGIN_PP,
        "inner_val_selection": {
            "slamss_pub_mean_val_macro_f1": slamss_val_mean,
            "slamss_pub_fold_val_f1s": slamss_val_f1s,
            "slamss_pub_best_epochs": [int(f["best_epoch"]) for f in slamss_folds],
            "compact_orig_mean_val_macro_f1": orig_val_mean,
            "compact_orig_fold_val_f1s": orig_val_f1s,
            "compact_orig_best_epochs": [int(f["best_epoch"]) for f in orig_folds],
            "compact_pub_mean_val_macro_f1": pub_val_mean,
            "compact_pub_fold_val_f1s": pub_val_f1s,
            "compact_pub_best_epochs": [int(f["best_epoch"]) for f in pub_folds],
            "winning_compact_recipe": winning_recipe,
        },
        "oof_best_ckpt_summary": {
            "slamss_pub": subject_mean_metrics(slamss_best),
            "compact_orig": subject_mean_metrics(orig_best),
            "compact_pub": subject_mean_metrics(pub_best),
        },
        "oof_final500_summary": {
            "slamss_pub": subject_mean_metrics(slamss_final),
            "compact_orig": subject_mean_metrics(orig_final),
            "compact_pub": subject_mean_metrics(pub_final),
        },
        "primary_decision": primary_boot,
        "secondary_metrics_primary_pair": {
            "accuracy": primary_acc_boot,
            "weighted_f1": primary_wf1_boot,
            "kappa": primary_kappa_boot,
        },
        "sensitivity_checks": {
            "compact_orig_vs_slamss_best": orig_vs_slamss_best,
            "compact_pub_vs_slamss_best": pub_vs_slamss_best,
            "winning_vs_slamss_final500": winning_vs_slamss_final500,
            "compact_orig_vs_slamss_final500": orig_vs_slamss_final500,
            "compact_pub_vs_slamss_final500": pub_vs_slamss_final500,
        },
    }
    json_path = os.path.join(EXP036_DIR, "exp036_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print clean executive summary
    print("=" * 84)
    print("EXP-036 PUBLISHED RECIPE RERUN — FINAL RESULTS (N=47 OOF, seed=42)")
    print("=" * 84)
    print(f"Inner-Val Recipe Selection (5-fold mean inner_val Macro-F1):")
    print(f"  SLAMSS-IFS (pub):         {slamss_val_mean*100:.2f}%  (best epochs: {[int(f['best_epoch']) for f in slamss_folds]})")
    print(f"  Compact-BiGRU orig (B=4): {orig_val_mean*100:.2f}%  (best epochs: {[int(f['best_epoch']) for f in orig_folds]})")
    print(f"  Compact-BiGRU pub (B=20): {pub_val_mean*100:.2f}%  (best epochs: {[int(f['best_epoch']) for f in pub_folds]})")
    print(f"  --> WINNING COMPACT RECIPE (inner_val only): {winning_recipe}")
    print("-" * 84)
    for name, s in [
        ("SLAMSS-IFS (pub, best_ckpt)", summary["oof_best_ckpt_summary"]["slamss_pub"]),
        ("Compact-BiGRU (orig, best_ckpt)", summary["oof_best_ckpt_summary"]["compact_orig"]),
        ("Compact-BiGRU (pub, best_ckpt)", summary["oof_best_ckpt_summary"]["compact_pub"]),
        ("SLAMSS-IFS (pub, epoch 500)", summary["oof_final500_summary"]["slamss_pub"]),
        ("Compact-BiGRU (orig, epoch 500)", summary["oof_final500_summary"]["compact_orig"]),
        ("Compact-BiGRU (pub, epoch 500)", summary["oof_final500_summary"]["compact_pub"]),
    ]:
        print(
            f"  {name:34s} | Macro-F1: {s['macro_f1_mean']*100:5.2f}% | "
            f"Acc: {s['accuracy_mean']*100:5.2f}% | wF1: {s['weighted_f1_mean']*100:5.2f}% | "
            f"Kappa: {s['kappa_mean']:.4f} | W/L/D/R: "
            f"{s['f1_wake_mean']*100:.1f}/{s['f1_light_mean']*100:.1f}/{s['f1_deep_mean']*100:.1f}/{s['f1_rem_mean']*100:.1f}"
        )
    print("-" * 84)
    p = primary_boot
    print(f"PRIMARY DECISION ({winning_recipe} - SLAMSS-IFS, best inner_val ckpt, N=47, 10k boot):")
    print(
        f"  Delta Macro-F1 = {p['delta_mean_pp']:+.2f} pp  "
        f"[95% CI: {p['ci_low_pp']:+.2f}, {p['ci_high_pp']:+.2f} pp]  "
        f"(NI margin: {NI_MARGIN_PP:+.2f} pp, win/loss: {p['subjects_a_gt_b']}/{p['subjects_a_lt_b']})"
    )
    print(f"  >>> VERDICT: {p['verdict']} <<<")
    print("-" * 84)
    for label, b in [
        ("Compact_orig - SLAMSS (best_ckpt)", orig_vs_slamss_best),
        ("Compact_pub  - SLAMSS (best_ckpt)", pub_vs_slamss_best),
        (f"{winning_recipe} - SLAMSS (epoch 500)", winning_vs_slamss_final500),
        ("Compact_orig - SLAMSS (epoch 500)", orig_vs_slamss_final500),
        ("Compact_pub  - SLAMSS (epoch 500)", pub_vs_slamss_final500),
    ]:
        print(
            f"  {label:38s}: {b['delta_mean_pp']:+.2f} pp "
            f"[{b['ci_low_pp']:+.2f}, {b['ci_high_pp']:+.2f} pp] -> {b['verdict']}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()
