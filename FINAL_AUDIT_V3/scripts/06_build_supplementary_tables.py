#!/usr/bin/env python3
"""Programmatically build FINAL_AUDIT_V3/12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md
directly from verified JSON and CSV audit outputs (zero manual transcription)."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
OUT_PATH = ROOT / "12_SUPPLEMENTARY" / "SUPPLEMENTARY_TABLES.md"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

repro = json.loads((SCRIPTS / "audit_full_reproduction.json").read_text())
inv = json.loads((SCRIPTS / "audit_inventory.json").read_text())
df_boot = pd.read_csv(ROOT / "02_STATISTICAL_AUDIT" / "BOOTSTRAP_RESULTS.csv")
df_pair = pd.read_csv(ROOT / "02_STATISTICAL_AUDIT" / "PAIRED_COMPARISONS.csv")
df_quant = pd.read_csv(ROOT / "05_QUANTIZATION" / "QUANTIZATION_RESULTS.csv")
df_clin = pd.read_csv(ROOT / "06_CLINICAL_AGREEMENT" / "CLINICAL_RESULTS.csv")

PRIMARY_8 = [
    "Compact-BiGRU",
    "Legacy-BiGRU",
    "Baseline-BiGRU",
    "Pyramid-Only-BiGRU",
    "Pyramid-BiGRU",
    "Parameter-Matched-BiGRU",
    "SLAMSS-IFS",
    "GBDT-57f",
]
STAGES = ["wake", "light", "deep", "rem"]
STAGE_LABELS = ["Wake", "Light", "Deep", "REM"]

lines = []
lines.append("# Supplementary Material: Complete Verified Audit Tables\n")
lines.append("Generated programmatically by [`06_build_supplementary_tables.py`](../scripts/06_build_supplementary_tables.py) directly from verified JSON/CSV reproduction outputs with zero manual transcription.\n")

# Table S1: Full Per-Stage Precision, Sensitivity (Recall), Specificity, and F1 (Pooled) across all 3 cohorts
lines.append("## Table S1. Pooled Per-Stage Precision, Sensitivity (Recall), Specificity, and F1 (All 8 Primary Models)\n")
for cohort_title, getter in [
    ("S1a. BIDSleep Internal OOF (`N = 47`, 610,014 seed-pooled valid epochs = 203,338 unique epochs × 3 seeds)", lambda info: info["bidsleep_N47"]["pooled_cm"]),
    ("S1b. SleepAccel External Primary QC-Clean (`n = 25`, 15-Model Ensemble, 22,633 valid epochs)", lambda info: info["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]),
    ("S1c. SleepAccel External Sensitivity All-Subject (`N = 31`, 15-Model Ensemble, 25,138 valid epochs)", lambda info: info["sleepaccel"]["cohorts"]["all_N31"]["prob_ensemble"]["pooled_cm"]),
]:
    lines.append(f"### {cohort_title}\n")
    lines.append("| Model | Pooled Acc (%) | Pooled $\\kappa$ | Wake (P / R / Sp / F1) | Light (P / R / Sp / F1) | Deep (P / R / Sp / F1) | REM (P / R / Sp / F1) |")
    lines.append("| :--- | ---: | ---: | :--- | :--- | :--- | :--- |")
    for m in PRIMARY_8:
        c = getter(repro["fp32_results"][m])
        ps = c["per_stage"]
        cells = []
        for st in STAGES:
            s = ps[st]
            cells.append(f"{s['precision_pct']:.1f} / {s['sensitivity_pct']:.1f} / {s['specificity_pct']:.1f} / **{s['f1_pct']:.1f}**")
        lines.append(f"| **{m}** | {c['pooled_accuracy_pct']:.2f} | {c['pooled_kappa']:.4f} | " + " | ".join(cells) + " |")
    lines.append("")

# Table S2: Row-Normalized Confusion Matrices (%) for all 8 primary models on BIDSleep and SleepAccel n=25
lines.append("## Table S2. Row-Normalized 4×4 Confusion Matrices (%) — Reference Rows vs. Predicted Columns\n")
for cohort_title, getter in [
    ("S2a. BIDSleep (`N = 47`, Pooled Across 3 Seeds)", lambda info: info["bidsleep_N47"]["pooled_cm"]),
    ("S2b. SleepAccel QC-Clean (`n = 25`, 15-Model Ensemble)", lambda info: info["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]),
    ("S2c. SleepAccel All-Subject (`N = 31`, 15-Model Ensemble)", lambda info: info["sleepaccel"]["cohorts"]["all_N31"]["prob_ensemble"]["pooled_cm"]),
]:
    lines.append(f"### {cohort_title}\n")
    for m in PRIMARY_8:
        c = getter(repro["fp32_results"][m])
        rn = c["cm_row_norm_pct"]
        cnt = c["cm_counts"]
        lines.append(f"**{m}** (`n_epochs = {c['n_valid_epochs']:,}`):\n")
        lines.append("| Ref \\ Pred | Wake % (n) | Light % (n) | Deep % (n) | REM % (n) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for i, sl in enumerate(STAGE_LABELS):
            row_str = " | ".join(f"{rn[i][j]:.1f}% ({cnt[i][j]:,})" for j in range(4))
            lines.append(f"| **{sl}** | {row_str} |")
        lines.append("")

# Table S3: Complete Dynamic INT8 vs FP32 Quantization Summary (including per-stage deltas)
lines.append("## Table S3. Complete FP32 vs. Dynamic INT8 Evaluation (All 5 Audited Models)\n")
lines.append("| Model | Cohort | Mode | FP32 F1 (%) | INT8 F1 (%) | $\\Delta$ F1 (pp) [95% CI] | $\\Delta$ Acc (pp) | $\\Delta \\kappa$ | Wilc. $p$ | Per-Stage $\\Delta$ F1 (W / L / D / R pp) |")
lines.append("| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |")
for _, r in df_quant.iterrows():
    w_p = f"{r['delta_f1_wilcoxon_p']:.4f}" if pd.notna(r["delta_f1_wilcoxon_p"]) else "—"
    ci_s = f"[{r['delta_f1_ci95_low']:+.4f}, {r['delta_f1_ci95_high']:+.4f}]" if pd.notna(r["delta_f1_ci95_low"]) else "—"
    if pd.notna(r["delta_f1_wake_pp"]):
        ps_s = f"{r['delta_f1_wake_pp']:+.3f} / {r['delta_f1_light_pp']:+.3f} / {r['delta_f1_deep_pp']:+.3f} / {r['delta_f1_rem_pp']:+.3f}"
    else:
        ps_s = "—"
    lines.append(
        f"| **{r['model']}** | {r['cohort']} | {r['eval_mode']} | {r['fp32_f1_pct']:.2f} | {r['int8_f1_pct']:.2f} | "
        f"{r['delta_f1_pp']:+.4f} {ci_s} | {r['delta_acc_pp']:+.4f} | {r['delta_kappa']:+.5f} | {w_p} | {ps_s} |"
    )
lines.append("")

# Table S4: Complete Clinical Agreement Summary (All 8 Models x BIDSleep & SleepAccel n=25)
lines.append("## Table S4. Complete Clinical Sleep-Summary Agreement (Menghini et al., SLEEP 2021 Convention)\n")
lines.append("Signed Bias = `Predicted − Reference`. Parametric 95% LoA = `Bias ± 1.96 × SD`; Non-parametric 95% LoA = `[2.5th, 97.5th percentile]` of participant differences.\n")
for cohort_val, cohort_name in [
    ("BIDSleep_N47", "S4a. BIDSleep (`N = 47`, Dreem 2 EEG Reference)"),
    ("SleepAccel_qc_clean_n25", "S4b. SleepAccel QC-Clean (`n = 25`, 15-Model Ensemble, In-Lab PSG Reference)"),
]:
    lines.append(f"### {cohort_name}\n")
    lines.append("| Model | Metric | n | Bias [95% CI] | MAE | Parametric 95% LoA | Non-Parametric [P2.5, P97.5] | Shapiro $p$ | Prop. Slope ($p$) |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | :--- | :--- | ---: | :--- |")
    sub = df_clin[df_clin["cohort"] == cohort_val]
    for _, r in sub.iterrows():
        sh_p = f"{r['shapiro_p']:.4f}" if pd.notna(r["shapiro_p"]) else "—"
        pr_s = f"{r['prop_bias_slope']:+.2f} ({r['prop_bias_p']:.3f})" if pd.notna(r["prop_bias_slope"]) else "—"
        lines.append(
            f"| **{r['model']}** | {r['metric']} | {int(r['n'])} | {r['bias_mse']:+.2f} [{r['bias_ci95_low']:+.2f}, {r['bias_ci95_high']:+.2f}] | "
            f"{r['mae']:.2f} | [{r['loa_low']:+.1f}, {r['loa_high']:+.1f}] | [{r['nonparam_loa_2p5']:+.1f}, {r['nonparam_loa_97p5']:+.1f}] | {sh_p} | {pr_s} |"
        )
    lines.append("")

# Table S5: Complete Paired Comparisons Summary (All 55 Rows)
lines.append("## Table S5. Complete Paired Statistical Comparisons (Participant-Level Unit, 10,000 Bootstrap Resamples)\n")
lines.append("| Cohort | Eval Mode | Model A vs. Model B | Mean $\\Delta$ (pp) | 95% Boot CI | Median $\\Delta$ | Wilc. $p$ (2s) | Holm $p$ | Cohen's $d_z$ | W/L/T | LOPO Max Shift | Post-Hoc NI `-1.50` ($p_{boot}/p_{wil}$) | Post-Hoc NI `-2.00` ($p_{boot}/p_{wil}$) |")
lines.append("| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- |")
for _, r in df_pair.iterrows():
    hp = f"{r['holm_p_family']:.4f}" if pd.notna(r["holm_p_family"]) else "—"
    lines.append(
        f"| {r['cohort']} | {r['eval_mode']} | {r['model_a']} vs. {r['model_b']} | {r['mean_diff']:+.2f} | "
        f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['median_diff']:+.2f} | {r['wilcoxon_p_2s']:.4f} | {hp} | "
        f"{r['cohens_dz']:+.3f} | {int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])} | {r['lopo_max_abs_shift']:.2f} | "
        f"{r['ni_1p50_boot_p']:.4f} / {r['ni_1p50_wil_p']:.4f} | {r['ni_2p00_boot_p']:.4f} / {r['ni_2p00_wil_p']:.4f} |"
    )
lines.append("")

OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {OUT_PATH} ({len(lines)} lines, {OUT_PATH.stat().st_size:,} bytes)")
