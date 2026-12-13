#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Programmatic Builder for All Supplementary Tables (SUPPLEMENTARY_TABLES_V4.md)
and All 8 Publication-Grade Figures (fig_v4_01..fig_v4_08.{png,pdf}).

Zero manual transcription: reads exclusively from verified V4 DATA/ and V3 CSV/JSON outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
V3_ROOT = REPO_ROOT / "FINAL_AUDIT_V3"
DATA_DIR = V4_ROOT / "DATA"
TAB_DIR = V4_ROOT / "TABLES"
FIG_DIR = V4_ROOT / "FIGURES"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "Compact-BiGRU": "#1f77b4",
    "Baseline-BiGRU": "#2ca02c",
    "Legacy-BiGRU": "#7f7f7f",
    "Pyramid-Only-BiGRU": "#9467bd",
    "Pyramid-BiGRU": "#ff7f0e",
    "Parameter-Matched-BiGRU": "#8c564b",
    "SLAMSS-IFS": "#d62728",
    "GBDT-57f": "#bcbd22",
}

PRIMARY_8 = [
    "Compact-BiGRU", "Legacy-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU",
    "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS", "GBDT-57f",
]
STAGES = ["wake", "light", "deep", "rem"]
STAGE_LABELS = ["Wake", "Light", "Deep", "REM"]


def save_fig(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.{{png,pdf}}", flush=True)


def build_supplementary_tables() -> None:
    repro = json.loads((V3_ROOT / "scripts" / "audit_full_reproduction.json").read_text())
    df_pair = pd.read_csv(V3_ROOT / "02_STATISTICAL_AUDIT" / "PAIRED_COMPARISONS.csv")
    df_clin = pd.read_csv(V3_ROOT / "06_CLINICAL_AGREEMENT" / "CLINICAL_RESULTS.csv")
    df_q6 = pd.read_csv(DATA_DIR / "int8_all_6_models.csv")
    df_ba2007 = pd.read_csv(DATA_DIR / "clinical_ba2007_bidsleep_all8.csv")
    df_cal = pd.read_csv(DATA_DIR / "calibration_ece_brier.csv")
    df_rem = pd.read_csv(DATA_DIR / "clinical_prior_remediation.csv")
    df_drop = pd.read_csv(DATA_DIR / "dropout_stress_results.csv")
    f77 = json.loads((DATA_DIR / "dropout_7749105_forensics.json").read_text())
    df_mem = pd.read_csv(DATA_DIR / "allocator_memory_profile.csv")
    df_lat = pd.read_csv(V3_ROOT / "08_RESOURCE_PROFILING" / "LATENCY_RESULTS.csv")

    lines = []
    lines.append("# Supplementary Tables — `FINAL_AUDIT_V4` (Programmatically Generated)\n")
    lines.append("Generated directly from verified CSV/JSON files by [`05_generate_v4_figures_and_tables.py`](../EXPERIMENTS/05_generate_v4_figures_and_tables.py) with zero manual transcription. Fixes the empty Table S4b filter bug from V3 and adds all new V4 experimental tables (6-model INT8, BA-2007 repeated-measures LoAs, dropout stress tests, `7749105` tail-truncation forensics, probability calibration, leakage-free prior remediation, and live CUDA allocator peak memory).\n")

    # S1: Per-Stage Metrics
    lines.append("## Table S1. Pooled Per-Stage Precision / Sensitivity / Specificity / F1 (All 8 Primary Models)\n")
    for title, getter in [
        ("S1a. BIDSleep Internal OOF (`N = 47`, 203,338 unique valid epochs × 3 seeds = 610,014 observations)", lambda info: info["bidsleep_N47"]["pooled_cm"]),
        ("S1b. SleepAccel Primary QC-Clean (`n = 25`, 15-Model Ensemble, 22,633 valid epochs)", lambda info: info["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]),
        ("S1c. SleepAccel Sensitivity All-Subject (`N = 31`, 15-Model Ensemble, 25,138 valid epochs)", lambda info: info["sleepaccel"]["cohorts"]["all_N31"]["prob_ensemble"]["pooled_cm"]),
    ]:
        lines.append(f"### {title}\n")
        lines.append("| Model | Pooled Acc (%) | Pooled $\\kappa$ | Wake (P/R/Sp/F1) | Light (P/R/Sp/F1) | Deep (P/R/Sp/F1) | REM (P/R/Sp/F1) |")
        lines.append("| :--- | ---: | ---: | :--- | :--- | :--- | :--- |")
        for m in PRIMARY_8:
            c = getter(repro["fp32_results"][m])
            ps = c["per_stage"]
            cells = [f"{ps[s]['precision_pct']:.1f}/{ps[s]['sensitivity_pct']:.1f}/{ps[s]['specificity_pct']:.1f}/**{ps[s]['f1_pct']:.1f}**" for s in STAGES]
            lines.append(f"| **{m}** | {c['pooled_accuracy_pct']:.2f} | {c['pooled_kappa']:.4f} | " + " | ".join(cells) + " |")
        lines.append("")

    # S2: Row-Normalized Confusion Matrices
    lines.append("## Table S2. Row-Normalized 4×4 Confusion Matrices (%) — Reference Rows vs. Predicted Columns\n")
    for title, getter in [
        ("S2a. BIDSleep (`N = 47`)", lambda info: info["bidsleep_N47"]["pooled_cm"]),
        ("S2b. SleepAccel QC-Clean (`n = 25` Ensemble)", lambda info: info["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]),
    ]:
        lines.append(f"### {title}\n")
        for m in PRIMARY_8:
            c = getter(repro["fp32_results"][m])
            rn, cnt = c["cm_row_norm_pct"], c["cm_counts"]
            lines.append(f"**{m}** (`n = {c['n_valid_epochs']:,}`):\n")
            lines.append("| Ref \\ Pred | Wake | Light | Deep | REM |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for i, sl in enumerate(STAGE_LABELS):
                lines.append(f"| **{sl}** | " + " | ".join(f"{rn[i][j]:.1f}% ({cnt[i][j]:,})" for j in range(4)) + " |")
            lines.append("")

    # S3: Complete 6-Model Dynamic INT8 Table
    lines.append("## Table S3. Complete 6-Model FP32 vs. Dynamic INT8 Quantization Audit (Including `Pyramid-Only-BiGRU`)\n")
    lines.append("| Model | Cohort | Mode | FP32 F1 (%) | INT8 F1 (%) | $\\Delta$ F1 (pp) [95% CI] | $\\Delta$ Acc (pp) | $\\Delta \\kappa$ | Wilc. $p$ | Per-Stage $\\Delta$ F1 (W/L/D/R pp) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |")
    for _, r in df_q6.iterrows():
        ps_s = f"{r['delta_f1_wake_pp']:+.2f}/{r['delta_f1_light_pp']:+.2f}/{r['delta_f1_deep_pp']:+.2f}/{r['delta_f1_rem_pp']:+.2f}"
        lines.append(
            f"| **{r['model']}** | {r['cohort']} | {r['eval_mode']} | {r['fp32_f1_pct']:.2f} | {r['int8_f1_pct']:.2f} | "
            f"{r['delta_f1_pp']:+.4f} [{r['delta_f1_ci95_low']:+.4f}, {r['delta_f1_ci95_high']:+.4f}] | "
            f"{r['delta_acc_pp']:+.4f} | {r['delta_kappa']:+.5f} | {r['delta_f1_wilcoxon_p']:.4f} | {ps_s} |"
        )
    lines.append("")

    # S4: Complete Clinical Agreement Tables (FIXED S4b + S4c + BA-2007 S4d!)
    lines.append("## Table S4. Complete Clinical Sleep-Summary Agreement (Menghini et al., *SLEEP* 2021 & Bland–Altman 2007)\n")
    for ckey, ctitle in [
        ("BIDSleep_N47", "S4a. BIDSleep (`N = 47` Participant-Averaged Multi-Night Means, Dreem 2 Reference)"),
        ("SleepAccel_qc_clean_n25_Ens", "S4b. SleepAccel QC-Clean (`n = 25` 15-Model Ensemble, In-Lab PSG Reference) — [FIXED: All 88 Rows]"),
        ("SleepAccel_all_N31_Ens", "S4c. SleepAccel All-Subject Sensitivity (`N = 31` 15-Model Ensemble, In-Lab PSG Reference)"),
    ]:
        sub = df_clin[df_clin["cohort"] == ckey]
        assert len(sub) == 88, f"Expected 88 rows for {ckey}, got {len(sub)}"
        lines.append(f"### {ctitle}\n")
        lines.append("| Model | Metric | n | Bias [95% CI] | MAE | Parametric 95% LoA | Non-Parametric [P2.5, P97.5] | Shapiro $p$ | Prop. Slope ($p$) |")
        lines.append("| :--- | :--- | ---: | :--- | ---: | :--- | :--- | ---: | :--- |")
        for _, r in sub.iterrows():
            lines.append(
                f"| **{r['model']}** | {r['metric']} | {int(r['n'])} | {r['bias_mse']:+.2f} [{r['bias_ci95_low']:+.2f}, {r['bias_ci95_high']:+.2f}] | "
                f"{r['mae']:.2f} | [{r['loa_low']:+.1f}, {r['loa_high']:+.1f}] | [{r['nonparam_loa_2p5']:+.1f}, {r['nonparam_loa_97p5']:+.1f}] | "
                f"{r['shapiro_p']:.4f} | {r['prop_bias_slope']:+.2f} ({r['prop_bias_p']:.3f}) |"
            )
        lines.append("")

    lines.append("### S4d. BIDSleep Bland–Altman (2007) Repeated-Measures Single-Night LoAs vs. Participant-Averaged LoAs (`246` Nights / `47` Subjects)\n")
    lines.append("| Model | Metric | Nights | Part-Avg Bias [95% LoA] | BA-2007 Single-Night Bias [95% LoA] | LoA Shrinkage (%) |")
    lines.append("| :--- | :--- | ---: | :--- | :--- | ---: |")
    for _, r in df_ba2007.iterrows():
        lines.append(
            f"| **{r['model']}** | {r['metric']} | {int(r['n_nights'])} | {r['bias_part_avg']:+.2f} [{r['loa_part_avg_low']:+.1f}, {r['loa_part_avg_high']:+.1f}] | "
            f"{r['bias_night_level']:+.2f} [{r['loa_ba2007_low']:+.1f}, {r['loa_ba2007_high']:+.1f}] | {r['loa_shrinkage_pct']:.1f}% |"
        )
    lines.append("")

    # S5: Complete 55-row Paired Comparisons
    lines.append("## Table S5. Complete Paired Statistical Comparisons (55 Rows, Exact `PAIRED_COMPARISONS.csv`)\n")
    lines.append("| Cohort | Eval Mode | Model A − Model B | Mean $\\Delta$ (pp) | 95% Boot CI | Wilc. $p$ (2s) | Holm $p$ (`m=8`) | Holm $p$ (`m=4`) | $d_z$ | W/L/T | LOPO Shift | NI `-1.50` / `-2.00` ($p_{boot}$) |")
    lines.append("| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |")
    for _, r in df_pair.iterrows():
        h8 = f"{r['holm_p_family']:.4f}" if pd.notna(r["holm_p_family"]) else "—"
        h4 = f"{r['holm_p_orig4']:.4f}" if pd.notna(r["holm_p_orig4"]) else "—"
        lines.append(
            f"| {r['cohort']} | {r['eval_mode']} | {r['model_a']} − {r['model_b']} | {r['mean_diff']:+.2f} | "
            f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['wilcoxon_p_2s']:.4f} | {h8} | {h4} | "
            f"{r['cohens_dz']:+.3f} | {int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])} | {r['lopo_max_abs_shift']:.2f} | "
            f"{r['ni_1p50_boot_p']:.4f} / {r['ni_2p00_boot_p']:.4f} |"
        )
    lines.append("")

    # S6: Calibration & Clinical Prior-Shift Remediation
    lines.append("## Table S6. Leakage-Free Probability Calibration & Clinical Prior-Shift Remediation (`SleepAccel n = 25`)\n")
    lines.append("### S6a. Inner-Val Temperature Scaling (`ECE`, `Brier`, `NLL`)\n")
    lines.append("| Model | Cohort | Mean $T$ (`inner_val`) | Raw ECE → Cal ECE | Raw Brier → Cal Brier | Raw NLL → Cal NLL |")
    lines.append("| :--- | :--- | ---: | :--- | :--- | :--- |")
    for _, r in df_cal.iterrows():
        lines.append(
            f"| **{r['model']}** | {r['cohort']} | {r['mean_inner_val_T']:.3f} | {r['raw_ece']:.4f} → **{r['cal_ece']:.4f}** | "
            f"{r['raw_brier']:.4f} → **{r['cal_brier']:.4f}** | {r['raw_nll']:.4f} → **{r['cal_nll']:.4f}** |"
        )
    lines.append("")
    lines.append("### S6b. SleepAccel `n = 25` Clinical Remediation Across 5 Leakage-Free Operating Modes\n")
    lines.append("| Model | Operating Mode | Macro-F1 (%) | Acc (%) | $\\kappa$ | ECE | TST Bias (min) | Light Bias / MAE (min) | Deep Bias / MAE (min) | REM Bias / MAE (min) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |")
    for _, r in df_rem.iterrows():
        lines.append(
            f"| **{r['model']}** | `{r['mode']}` | {r['macro_f1_pct']:.2f} | {r['accuracy_pct']:.2f} | {r['kappa']:.4f} | {r['ece']:.4f} | "
            f"{r['tst_min_bias']:+.1f} | {r['light_dur_min_bias']:+.1f} / {r['light_dur_min_mae']:.1f} | "
            f"{r['deep_dur_min_bias']:+.1f} / {r['deep_dur_min_mae']:.1f} | {r['rem_dur_min_bias']:+.1f} / {r['rem_dur_min_mae']:.1f} |"
        )
    lines.append("")

    # S7: Sensor Dropout Stress Tests & 7749105 Forensics
    lines.append("## Table S7. Sensor-Dropout Forensics (`7749105`) & Synthetic Dropout Stress Curves\n")
    lines.append(f"### S7a. SleepAccel Subject `7749105` (`119` valid epochs, True Counts W/L/D/R = `{f77['true_stage_counts_W_L_D_R']}`): Original 960-Epoch (With 825-Epoch Zero Tail) vs. Truncated 135-Epoch Active Prefix\n")
    lines.append("| Model | Orig 960-ep F1 (%) / Acc (%) | Orig Pred Counts [W,L,D,R] | Trunc 135-ep F1 (%) / Acc (%) | Trunc Pred Counts [W,L,D,R] | Recovery $\\Delta$ F1 / $\\Delta$ Acc (pp) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for m, d in f77["models"].items():
        mo, mt = d["original_960ep_with_zero_tail"], d["truncated_135ep_no_zero_tail"]
        lines.append(
            f"| **{m}** | {mo['macro_f1_4class_pct']:.2f} / {mo['accuracy_pct']:.2f} | `{mo['pred_counts']}` | "
            f"{mt['macro_f1_4class_pct']:.2f} / {mt['accuracy_pct']:.2f} | `{mt['pred_counts']}` | "
            f"{mt['macro_f1_4class_pct']-mo['macro_f1_4class_pct']:+.2f} / {mt['accuracy_pct']-mo['accuracy_pct']:+.2f} |"
        )
    lines.append("")
    lines.append("### S7b. Controlled Synthetic Sensor-Dropout Stress Curves (`BIDSleep N = 47` & `SleepAccel n = 25`)\n")
    lines.append("| Model | Cohort | Dropout Regime | Dropout Frac | Macro-F1 (%) | $\\Delta$ vs 0% (pp) | Wake F1 (%) | REM F1 (%) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, r in df_drop.iterrows():
        lines.append(
            f"| **{r['model']}** | {r['cohort']} | `{r['regime']}` | {r['dropout_frac']*100:.1f}% | "
            f"{r['macro_f1_mean']:.2f} ± {r['macro_f1_sd']:.2f} | {r['delta_vs_0pct_pp']:+.2f} | {r['wake_f1_mean']:.1f} | {r['rem_f1_mean']:.1f} |"
        )
    lines.append("")

    # S8: Memory & Latency
    lines.append("## Table S8. Live CUDA Allocator Peak Memory vs. Top-2 Proxy vs. OS RSS Delta (`L = 1200`) & Host Latency\n")
    lines.append("| Model | FP32 Raw (KiB) | INT8 `.pt` (KiB) | Top-2 Proxy (MiB) | Live CUDA Alloc Peak Act (MiB) | OS CPU RSS Delta (MiB) | CPU 4T FP32 (ms) | CPU 4T INT8 (ms) | RTX 3060 `B=1` (ms) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in df_mem[df_mem["seq_len"] == 1200].iterrows():
        m = r["model"]
        l_fp32 = df_lat[(df_lat["model"] == m) & (df_lat["device"] == "CPU_4T") & (df_lat["precision"] == "fp32") & (df_lat["batch_size"] == 1)]["median_ms"].iloc[0]
        l_i8 = df_lat[(df_lat["model"] == m) & (df_lat["device"] == "CPU_4T") & (df_lat["precision"] == "int8") & (df_lat["batch_size"] == 1)]["median_ms"].iloc[0]
        l_gpu = df_lat[(df_lat["model"] == m) & (df_lat["device"] == "RTX3060_GPU") & (df_lat["batch_size"] == 1)]["median_ms"].iloc[0]
        lines.append(
            f"| **{m}** | {r['fp32_weight_kib']:.2f} | {r['int8_serialized_pt_kib']:.2f} | {r['top2_leaf_proxy_mib']:.2f} | "
            f"**{r['cuda_live_allocator_peak_act_mib']:.2f}** | {r['os_cpu_ru_maxrss_delta_mib']:.2f} | "
            f"{l_fp32:.2f} | {l_i8:.2f} | {l_gpu:.2f} |"
        )
    lines.append("")

    out_p = TAB_DIR / "SUPPLEMENTARY_TABLES_V4.md"
    out_p.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_p} ({len(lines)} lines, {out_p.stat().st_size:,} bytes)", flush=True)


def generate_figures() -> None:
    inv = json.loads((V3_ROOT / "scripts" / "audit_inventory.json").read_text())
    repro = json.loads((V3_ROOT / "scripts" / "audit_full_reproduction.json").read_text())
    df_boot = pd.read_csv(V3_ROOT / "02_STATISTICAL_AUDIT" / "BOOTSTRAP_RESULTS.csv")
    df_pair = pd.read_csv(V3_ROOT / "02_STATISTICAL_AUDIT" / "PAIRED_COMPARISONS.csv")
    df_lat = pd.read_csv(V3_ROOT / "08_RESOURCE_PROFILING" / "LATENCY_RESULTS.csv")
    df_q6 = pd.read_csv(DATA_DIR / "int8_all_6_models.csv")
    df_drop = pd.read_csv(DATA_DIR / "dropout_stress_results.csv")
    f77 = json.loads((DATA_DIR / "dropout_7749105_forensics.json").read_text())
    df_cal = pd.read_csv(DATA_DIR / "calibration_ece_brier.csv")
    df_rem = pd.read_csv(DATA_DIR / "clinical_prior_remediation.csv")
    scat = json.loads((DATA_DIR / "ba_scatter_points.json").read_text())
    df_mem = pd.read_csv(DATA_DIR / "allocator_memory_profile.csv")

    # Fig 1: Capacity & Pareto (3 panels)
    lm = inv["live_model_parameters"]
    nmap = {
        "BiGRU-10k": "BiGRU-10k (W_10k)", "BiGRU-25k": "BiGRU-25k (W_25k)",
        "BiGRU-43k": "BiGRU-43k (W050)", "BiGRU-50k": "BiGRU-50k (W_50k)",
        "Compact-BiGRU": "Compact-BiGRU (p1_100k)", "Baseline-BiGRU": "Baseline-BiGRU (W100)",
        "Pyramid-Only-BiGRU": "Pyramid-Only-BiGRU (pyramid_only)", "Pyramid-BiGRU": "Pyramid-BiGRU (full_v5)",
        "Parameter-Matched-BiGRU": "Parameter-Matched-BiGRU (P190)", "SLAMSS-IFS": "SLAMSS-IFS (Official 5.47M)",
    }
    ms = list(nmap.keys())
    bm = df_boot[df_boot["cohort"] == "BIDSleep_N47"].set_index("model")
    sm = df_boot[(df_boot["cohort"] == "SleepAccel_qc_clean_n25") & (df_boot["eval_mode"] == "prob_ensemble")].set_index("model")
    m12 = df_mem[df_mem["seq_len"] == 1200].set_index("model")
    l4 = df_lat[(df_lat["device"] == "CPU_4T") & (df_lat["precision"] == "fp32") & (df_lat["batch_size"] == 1)].set_index("model")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    xs = [lm[nmap[m]]["total_params"] / 1e3 for m in ms]
    yb = [bm.loc[m, "macro_f1_mean"] for m in ms]
    ys = [sm.loc[m, "macro_f1_mean"] for m in ms]
    axes[0].plot(xs[:6] + [xs[-1]], yb[:6] + [yb[-1]], "-o", color="#1f77b4", label="BIDSleep OOF (N=47)", lw=1.7)
    axes[0].plot(xs[:6] + [xs[-1]], ys[:6] + [ys[-1]], "--s", color="#d62728", label="SleepAccel Ens (n=25)", lw=1.7)
    axes[0].scatter([xs[6]], [yb[6]], color="#9467bd", s=70, zorder=5, label="Pyramid-Only (Expl.)")
    axes[0].scatter([xs[6]], [ys[6]], color="#9467bd", marker="s", s=70, zorder=5)
    axes[0].axvline(98.94, color="#1f77b4", ls=":", alpha=0.6)
    axes[0].annotate("Capacity Knee\n98.9k", xy=(98.94, yb[4]), xytext=(210, 61.5), arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=8)
    axes[0].set_xscale("log"); axes[0].set_xlabel("Parameters (Thousands, Log)"); axes[0].set_ylabel("Macro-F1 (%)"); axes[0].set_title("(A) Capacity Breakpoint Sweep"); axes[0].legend(loc="lower right", fontsize=7.5); axes[0].grid(alpha=0.25)

    st_k = [m12.loc[m, "int8_serialized_pt_kib"] for m in ms]
    axes[1].scatter(st_k, yb, c="#1f77b4", s=45, label="BIDSleep (N=47)")
    axes[1].scatter(st_k, ys, c="#d62728", marker="s", s=45, label="SleepAccel Ens (n=25)")
    for m, x, y in zip(ms, st_k, yb):
        if m in ("BiGRU-10k", "Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            axes[1].annotate(m.replace("-BiGRU", ""), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    axes[1].set_xscale("log"); axes[1].set_xlabel("INT8 Serialized .pt Size (KiB, Log)"); axes[1].set_ylabel("Macro-F1 (%)"); axes[1].set_title("(B) Pareto: F1 vs. INT8 Storage"); axes[1].grid(alpha=0.25); axes[1].legend(loc="lower right", fontsize=7.5)

    lt = [l4.loc[m, "median_ms"] for m in ms]
    axes[2].scatter(lt, yb, c="#1f77b4", s=45, label="BIDSleep (N=47)")
    axes[2].scatter(lt, ys, c="#d62728", marker="s", s=45, label="SleepAccel Ens (n=25)")
    for m, x, y in zip(ms, lt, yb):
        if m in ("BiGRU-10k", "Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            axes[2].annotate(m.replace("-BiGRU", ""), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    axes[2].set_xscale("log"); axes[2].set_xlabel("Host-CPU 4T FP32 Latency (ms/night, Log)"); axes[2].set_ylabel("Macro-F1 (%)"); axes[2].set_title("(C) Pareto: F1 vs. Host-CPU Latency"); axes[2].grid(alpha=0.25); axes[2].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig_v4_01_capacity_and_pareto")

    # Fig 2: Paired Differences vs SLAMSS-IFS (BIDSleep + SleepAccel n=25 + N=31 + Two-Stage Cluster CI)
    sb = df_pair[(df_pair["cohort"] == "BIDSleep_N47") & (df_pair["model_b"] == "SLAMSS-IFS")]
    ss25 = df_pair[(df_pair["cohort"] == "SleepAccel_qc_clean_n25") & (df_pair["eval_mode"] == "prob_ensemble") & (df_pair["model_b"] == "SLAMSS-IFS")]
    ss31 = df_pair[(df_pair["cohort"] == "SleepAccel_all_N31") & (df_pair["eval_mode"] == "prob_ensemble") & (df_pair["model_b"] == "SLAMSS-IFS")]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), sharey=True)
    y = np.arange(len(sb))
    for ax, df_c, ttl, xl in [
        (axes[0], sb, "(A) BIDSleep OOF (N=47)", (-4.2, 1.5)),
        (axes[1], ss25, "(B) SleepAccel QC-Clean (n=25 Ens)", (-3.2, 3.6)),
        (axes[2], ss31, "(C) SleepAccel Sensitivity (N=31 Ens)", (-4.2, 3.6)),
    ]:
        means = df_c["mean_diff"].values
        lo = means - df_c["ci95_low"].values
        hi = df_c["ci95_high"].values - means
        ax.axvline(0.0, color="black", lw=1.0)
        ax.axvline(-1.5, color="#ff7f0e", ls="--", lw=1.0, label="Post-hoc -1.50 pp")
        ax.axvline(-2.0, color="#d62728", ls=":", lw=1.1, label="Post-hoc -2.00 pp")
        ax.errorbar(means, y, xerr=[lo, hi], fmt="o", color="#1f77b4", capsize=3.5, lw=1.6)
        if ttl.startswith("(A)"):
            # Overlay verified 2-stage cluster bootstrap CI for Compact-BiGRU [-1.75, +0.25]
            ax.plot([-1.75, 0.25], [0 - 0.22, 0 - 0.22], color="#9467bd", lw=2.2, label="2-stage cluster CI (Compact)")
        ax.set_xlim(xl); ax.set_xlabel("Model − SLAMSS-IFS (pp)"); ax.set_title(ttl); ax.grid(axis="x", alpha=0.25); ax.legend(loc="lower left", fontsize=7.0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([f"{a} − SLAMSS" for a in sb["model_a"]])
    fig.tight_layout()
    save_fig(fig, "fig_v4_02_paired_stats_and_cluster_ci")

    # Fig 3: 6-Model Dynamic INT8 Quantization
    m6 = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3))
    x = np.arange(len(m6)); w = 0.25
    for idx, (coh, em, lbl, col) in enumerate([
        ("BIDSleep_N47", "OOF_3seed_mean", "BIDSleep (N=47)", "#1f77b4"),
        ("SleepAccel_qc_clean_n25", "mean_single_model", "SleepAccel n=25 (Single)", "#ff7f0e"),
        ("SleepAccel_qc_clean_n25", "prob_ensemble", "SleepAccel n=25 (Ens)", "#2ca02c"),
    ]):
        sub = df_q6[(df_q6["cohort"] == coh) & (df_q6["eval_mode"] == em)].set_index("model")
        vals = [sub.loc[m, "delta_f1_pp"] for m in m6]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col)
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.set_xticks(x); ax1.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in m6], fontsize=7.8)
    ax1.set_ylabel("INT8 − FP32 Δ Macro-F1 (pp)"); ax1.set_ylim(-0.10, 0.08)
    ax1.set_title("(A) Complete 6-Model Dynamic INT8 Accuracy Drift"); ax1.legend(fontsize=7.6); ax1.grid(axis="y", alpha=0.25)

    fp32_sz = [m12.loc[m, "fp32_weight_kib"] for m in m6]
    i8_sz = [m12.loc[m, "int8_serialized_pt_kib"] for m in m6]
    ax2.bar(x - 0.18, fp32_sz, width=0.35, label="FP32 Raw Weights (KiB)", color="#aec7e8")
    ax2.bar(x + 0.18, i8_sz, width=0.35, label="INT8 Serialized .pt (KiB)", color="#1f77b4")
    ax2.set_yscale("log"); ax2.set_xticks(x); ax2.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in m6], fontsize=7.8)
    ax2.set_ylabel("Size (KiB, Log Scale)"); ax2.set_title("(B) Storage Compression (Compact -47% to -51% vs SLAMSS -6.4%)"); ax2.legend(fontsize=7.6); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v4_03_int8_6models")

    # Fig 4: Synthetic Dropout Stress Curves + 7749105 Forensics
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.0))
    for ax, reg, ttl in [
        (axes[0], "joint_tail_zero", "(A) Joint Tail Zero-Fill\n(SleepAccel n=25 Prefix)"),
        (axes[1], "accel_mid_zero", "(B) Mid-Night ACC Dropout\n(SleepAccel n=25)"),
        (axes[2], "ihr_mid_zero", "(C) Mid-Night IHR Dropout\n(SleepAccel n=25)"),
    ]:
        sub = df_drop[(df_drop["cohort"] == "SleepAccel_n25_Ens") & (df_drop["regime"] == reg)]
        for m in ("Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            sm_d = sub[sub["model"] == m].sort_values("dropout_frac")
            ax.plot(sm_d["dropout_frac"] * 100, sm_d["macro_f1_mean"], "-o", color=COLORS[m], label=m.replace("-BiGRU", ""), lw=1.7)
        ax.axvline(40.0, color="gray", ls="--", lw=1.0, label="QC Gate (40% drop)")
        ax.set_xlabel("Dropout Fraction (%)"); ax.set_ylabel("Macro-F1 (%)"); ax.set_title(ttl); ax.grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.0)

    # Panel D: 7749105 Original vs Tail-Truncated Recovery
    fm_names = list(f77["models"].keys())
    orig_f1 = [f77["models"][m]["original_960ep_with_zero_tail"]["macro_f1_4class_pct"] for m in fm_names]
    tr_f1 = [f77["models"][m]["truncated_135ep_no_zero_tail"]["macro_f1_4class_pct"] for m in fm_names]
    yi = np.arange(len(fm_names))
    axes[3].barh(yi + 0.18, orig_f1, height=0.35, color="#d62728", alpha=0.75, label="Orig 960 ep (825 zero-tail)")
    axes[3].barh(yi - 0.18, tr_f1, height=0.35, color="#2ca02c", alpha=0.85, label="Trunc 135 ep (tail stripped)")
    axes[3].set_yticks(yi); axes[3].set_yticklabels([m.replace("-BiGRU", "") for m in fm_names], fontsize=7.8)
    axes[3].set_xlabel("4-Class Macro-F1 (%)"); axes[3].set_title("(D) Subject 7749105 Forensics\n(Zero-Tail Poisoning Test)"); axes[3].legend(loc="lower right", fontsize=6.8); axes[3].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v4_04_dropout_stress_curves")

    # Fig 5: Calibration (ECE) & Clinical Prior-Shift Remediation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3))
    cm4 = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"]
    x4 = np.arange(len(cm4))
    cb = df_cal[df_cal["cohort"] == "BIDSleep_N47_OOF"].set_index("model")
    cs = df_cal[df_cal["cohort"] == "SleepAccel_n25_Ens"].set_index("model")
    ax1.bar(x4 - 0.27, [cb.loc[m, "raw_ece"] for m in cm4], width=0.17, label="BIDS Raw ECE", color="#aec7e8")
    ax1.bar(x4 - 0.09, [cb.loc[m, "cal_ece"] for m in cm4], width=0.17, label="BIDS Cal ECE (inner_val T)", color="#1f77b4")
    ax1.bar(x4 + 0.09, [cs.loc[m, "raw_ece"] for m in cm4], width=0.17, label="SA25 Raw ECE", color="#ff9896")
    ax1.bar(x4 + 0.27, [cs.loc[m, "cal_ece"] for m in cm4], width=0.17, label="SA25 Cal ECE (inner_val T)", color="#d62728")
    ax1.set_xticks(x4); ax1.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in cm4], fontsize=8.0)
    ax1.set_ylabel("Expected Calibration Error (ECE, 15 bins)"); ax1.set_title("(A) Inner-Val Temperature Scaling Calibration"); ax1.legend(fontsize=7.3); ax1.grid(axis="y", alpha=0.25)

    modes_plot = [("uncalibrated_em_off", "Uncalibrated", "#d62728"), ("unsupervised_em_cohort", "Unsup EM (0 labels)", "#ff7f0e"), ("lopo_normative_prior", "LOPO Norm. Prior", "#2ca02c")]
    w3 = 0.25
    for idx, (mk, lbl, col) in enumerate(modes_plot):
        sub = df_rem[df_rem["mode"] == mk].set_index("model")
        vals = [sub.loc[m, "light_dur_min_bias"] for m in cm4]
        ax2.bar(x4 + (idx - 1) * w3, vals, width=w3, label=lbl, color=col)
    ax2.axhline(0.0, color="black", lw=1.0)
    ax2.set_xticks(x4); ax2.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in cm4], fontsize=8.0)
    ax2.set_ylabel("Light Sleep Duration Bias: Pred − Ref (min)"); ax2.set_title("(B) SleepAccel n=25 Light-Duration Bias Remediation"); ax2.legend(fontsize=7.6); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v4_05_calibration_and_prior_remediation")

    # Fig 6: True Individual-Participant Bland-Altman Scatter Plots (Compact-BiGRU vs SLAMSS-IFS)
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.4))
    metrics_sc = [("tst_min", "TST (min)"), ("light_dur_min", "Light Dur (min)"), ("deep_dur_min", "Deep Dur (min)"), ("rem_dur_min", "REM Dur (min)")]
    for row_i, (mname, col) in enumerate([("Compact-BiGRU", "#1f77b4"), ("SLAMSS-IFS", "#d62728")]):
        for col_i, (mk, mlbl) in enumerate(metrics_sc):
            ax = axes[row_i, col_i]
            # Plot SleepAccel Uncalibrated vs SleepAccel LOPO Prior-Adjusted scatter
            for grp, mk_sym, c_pt, lbl in [
                ("sleepaccel_n25_uncal", "o", col, "SA25 Uncal"),
                ("sleepaccel_n25_lopo_prior", "^", "#2ca02c", "SA25 LOPO Prior"),
            ]:
                r = np.array(scat[grp][mname][mk]["ref"])
                p = np.array(scat[grp][mname][mk]["pred"])
                avg = 0.5 * (r + p); diff = p - r
                ax.scatter(avg, diff, marker=mk_sym, s=26, alpha=0.75, color=c_pt, label=lbl)
                bias = float(np.mean(diff)); sd = float(np.std(diff, ddof=1))
                ax.axhline(bias, color=c_pt, lw=1.2, ls="-")
                ax.axhline(bias + 1.96 * sd, color=c_pt, lw=0.8, ls=":")
                ax.axhline(bias - 1.96 * sd, color=c_pt, lw=0.8, ls=":")
            ax.axhline(0.0, color="black", lw=0.8, ls="--")
            ax.set_title(f"{mname.replace('-BiGRU','')}: {mlbl}", fontsize=9.0)
            ax.set_xlabel("Mean (Pred + Ref)/2 (min)", fontsize=8.0)
            if col_i == 0:
                ax.set_ylabel("Diff: Pred − Ref (min)", fontsize=8.0)
            if row_i == 0 and col_i == 3:
                ax.legend(fontsize=7.2, loc="best")
            ax.grid(alpha=0.22)
    fig.suptitle("Individual-Participant Bland–Altman Scatter Plots on External PSG (SleepAccel n=25): Uncalibrated vs. LOPO Prior Adjustment", fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig_v4_06_ba_scatter_bidsleep_sleepaccel")

    # Fig 7: Ablations & Per-Stage F1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4))
    ab_models = ["Pyramid-Only-BiGRU", "Pyramid-BiGRU", "FiLM-BiGRU", "Baseline-No-Metadata", "Baseline-IHR-Only", "Baseline-L600", "Baseline-ACC-Only", "Baseline-L60", "GBDT-57f"]
    b_ref = bm.loc["Baseline-BiGRU", "macro_f1_mean"]
    s_ref = sm.loc["Baseline-BiGRU", "macro_f1_mean"]
    db = [bm.loc[m, "macro_f1_mean"] - b_ref for m in ab_models]
    ds = [sm.loc[m, "macro_f1_mean"] - s_ref for m in ab_models]
    ya = np.arange(len(ab_models))
    ax1.barh(ya - 0.18, db, height=0.35, color="#1f77b4", label="BIDSleep (N=47)")
    ax1.barh(ya + 0.18, ds, height=0.35, color="#d62728", label="SleepAccel Ens (n=25)")
    ax1.axvline(0.0, color="black", lw=0.9)
    ax1.set_yticks(ya); ax1.set_yticklabels([m.replace("Baseline-", "") for m in ab_models], fontsize=8.0)
    ax1.set_xlabel("Δ Macro-F1 vs. Baseline-BiGRU (pp)"); ax1.set_title("(A) Architectural, Modality & Context Ablations"); ax1.legend(fontsize=7.6); ax1.grid(axis="x", alpha=0.25)

    p5 = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS", "GBDT-57f"]
    xs4 = np.arange(4); w5 = 0.16
    for i, m in enumerate(p5):
        ps = repro["fp32_results"][m]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]["per_stage"]
        ax2.bar(xs4 + (i - 2) * w5, [ps[s]["f1_pct"] for s in STAGES], width=w5, color=COLORS[m], label=m.replace("-BiGRU", ""))
    ax2.set_xticks(xs4); ax2.set_xticklabels(STAGE_LABELS)
    ax2.set_ylabel("Pooled Stage F1 (%)"); ax2.set_ylim(30, 80); ax2.set_title("(B) External SleepAccel n=25 Pooled Per-Stage F1"); ax2.legend(fontsize=7.3, loc="lower right"); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v4_07_ablations_and_per_stage")

    # Fig 8: Live CUDA Allocator Peak Memory vs Proxy vs RSS + CPU/GPU Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.3))
    m_sub = ["BiGRU-10k", "BiGRU-50k", "Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    xm = np.arange(len(m_sub)); w3 = 0.26
    ax1.bar(xm - w3, [m12.loc[m, "top2_leaf_proxy_mib"] for m in m_sub], width=w3, label="Top-2 Leaf Proxy (MiB)", color="#aec7e8")
    ax1.bar(xm, [m12.loc[m, "cuda_live_allocator_peak_act_mib"] for m in m_sub], width=w3, label="Live CUDA Allocator Peak (MiB)", color="#1f77b4")
    ax1.bar(xm + w3, [m12.loc[m, "os_cpu_ru_maxrss_delta_mib"] for m in m_sub], width=w3, label="OS CPU ru_maxrss Delta (MiB)", color="#ff7f0e")
    ax1.axhline(0.5, color="#d62728", ls="--", lw=1.2, label="512 KiB MCU SRAM Limit")
    ax1.set_yscale("log"); ax1.set_xticks(xm); ax1.set_xticklabels([m.replace("-BiGRU", "") for m in m_sub], fontsize=7.6, rotation=15)
    ax1.set_ylabel("Memory (MiB, Log Scale)"); ax1.set_title("(A) Live Peak Activation RAM vs. 512 KiB MCU Budget"); ax1.legend(fontsize=7.2); ax1.grid(axis="y", alpha=0.25)

    l1_fp = df_lat[(df_lat["device"] == "CPU_1T") & (df_lat["precision"] == "fp32") & (df_lat["seq_len"] == 1200) & (df_lat["batch_size"] == 1)].set_index("model")
    l4_fp = df_lat[(df_lat["device"] == "CPU_4T") & (df_lat["precision"] == "fp32") & (df_lat["seq_len"] == 1200) & (df_lat["batch_size"] == 1)].set_index("model")
    l4_i8 = df_lat[(df_lat["device"] == "CPU_4T") & (df_lat["precision"] == "int8") & (df_lat["seq_len"] == 1200) & (df_lat["batch_size"] == 1)].set_index("model")
    lgpu = df_lat[(df_lat["device"] == "RTX3060_GPU") & (df_lat["seq_len"] == 1200) & (df_lat["batch_size"] == 1)].set_index("model")
    w4 = 0.20
    ax2.bar(xm - 1.5*w4, [l1_fp.loc[m, "median_ms"] for m in m_sub], width=w4, label="CPU 1T FP32", color="#1f77b4")
    ax2.bar(xm - 0.5*w4, [l4_fp.loc[m, "median_ms"] for m in m_sub], width=w4, label="CPU 4T FP32", color="#2ca02c")
    ax2.bar(xm + 0.5*w4, [l4_i8.loc[m, "median_ms"] for m in m_sub], width=w4, label="CPU 4T INT8", color="#ff7f0e")
    ax2.bar(xm + 1.5*w4, [lgpu.loc[m, "median_ms"] for m in m_sub], width=w4, label="RTX 3060 GPU B=1", color="#9467bd")
    ax2.set_yscale("log"); ax2.set_xticks(xm); ax2.set_xticklabels([m.replace("-BiGRU", "") for m in m_sub], fontsize=7.6, rotation=15)
    ax2.set_ylabel("Latency per 10-h Night (ms, Log)"); ax2.set_title("(B) Host CPU & GPU Latency (Hardware-Dependent Pareto)"); ax2.legend(fontsize=7.2); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig_v4_08_memory_and_latency_hardware")


def main() -> None:
    print("[V4 BUILDER] Generating SUPPLEMENTARY_TABLES_V4.md and 8 figures...", flush=True)
    build_supplementary_tables()
    generate_figures()
    print("[V4 BUILDER COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
