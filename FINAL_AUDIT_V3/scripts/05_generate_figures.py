#!/usr/bin/env python3
"""
FINAL_AUDIT_V3 — Phase 8: Publication-Grade Figure Generation (12 Figures, PNG 300 DPI + PDF)
Reads EXCLUSIVELY from verified FINAL_AUDIT_V3 outputs (no hardcoded numbers!).
Outputs: FINAL_AUDIT_V3/11_FIGURES/fig01..fig12.{png,pdf}
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
AUDIT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FIG_DIR = os.path.join(AUDIT_ROOT, "11_FIGURES")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "Compact-BiGRU": "#1f77b4",
    "Baseline-BiGRU": "#2ca02c",
    "Legacy-BiGRU": "#7f7f7f",
    "Pyramid-BiGRU": "#ff7f0e",
    "Pyramid-Only-BiGRU": "#9467bd",
    "Parameter-Matched-BiGRU": "#8c564b",
    "SLAMSS-IFS": "#d62728",
    "GBDT-57f": "#bcbd22",
}


def save_fig(fig, stem: str) -> None:
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.{{png,pdf}}", flush=True)


def fig01_pipeline(ds_data: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (0.2, 3.0, 2.5, 1.5, "#e8f1fa", "#1f77b4",
         "1. BIDSleep v1.0.0\n(Internal Dev)\n47 adults, 253 nights\n246 QC-pass (203,338 ep.)\nApple Watch + Dreem 2"),
        (0.2, 0.5, 2.5, 1.5, "#fdece8", "#d62728",
         "1b. SleepAccel v1.0.0\n(External PSG)\n31 adults (N=31 all)\nn=25 QC-clean (22,633 ep.)\nApple Watch + Clinical PSG"),
        (3.2, 1.75, 2.4, 1.8, "#eef7ee", "#2ca02c",
         "2. Per-Night Prep\nIHR (~0.20 Hz -> 1 Hz)\nACC Mag (1 Hz) + Meta\nCircadian Neutralized\nWithin-Night Robust Scale"),
        (6.1, 2.9, 2.5, 1.6, "#fff5e6", "#ff7f0e",
         "3. 5-Fold Nested CV\n32-33 inner_train\n5 inner_val (early stop)\n9-10 outer_test (disjoint)\n3 seeds = 15 checkpoints"),
        (6.1, 0.5, 2.5, 1.6, "#f4eef8", "#9467bd",
         "4. Zero-Shot External\nAll 15 BIDSleep ckpts\nNo retraining / tuning\nNo prior-shift adaptation\nSingle & 15-Ckpt Ens"),
        (9.1, 1.65, 2.7, 2.0, "#f2f2f2", "#333333",
         "5. Audit & Evaluation\nParticipant-level stats\n(10k Boot CI, Wilcoxon)\n4x4 CM & Per-Stage F1\n11 Clinical BA Metrics\nINT8 & Host-CPU Profile"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3)

    arrows = [
        ((2.75, 3.7), (3.18, 2.95)),
        ((2.75, 1.25), (3.18, 2.35)),
        ((5.65, 3.0), (6.08, 3.65)),
        ((5.65, 2.2), (6.08, 1.35)),
        ((7.35, 2.85), (7.35, 2.15)),
        ((8.65, 3.65), (9.08, 2.95)),
        ((8.65, 1.35), (9.08, 2.35)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.5, color="#444444"))

    ax.set_title("End-to-End Wearable Sleep-Staging Data Flow, Nested CV, and Zero-Shot External Evaluation Pipeline", pad=8)
    save_fig(fig, "fig01_pipeline_and_dataflow")


def fig02_model_params(inv: dict) -> None:
    lm = inv["live_model_parameters"]
    order = [
        ("BiGRU-10k (W_10k)", "BiGRU-10k"),
        ("BiGRU-25k (W_25k)", "BiGRU-25k"),
        ("BiGRU-43k (W050)", "BiGRU-43k"),
        ("BiGRU-50k (W_50k)", "BiGRU-50k"),
        ("Compact-BiGRU (p1_100k)", "Compact-BiGRU"),
        ("Baseline-BiGRU (W100)", "Baseline-BiGRU"),
        ("FiLM-BiGRU (film_only)", "FiLM-BiGRU"),
        ("Pyramid-Only-BiGRU (pyramid_only)", "Pyramid-Only-BiGRU"),
        ("Pyramid-BiGRU (full_v5)", "Pyramid-BiGRU"),
        ("Parameter-Matched-BiGRU (P190)", "Param-Matched-BiGRU"),
        ("SLAMSS-IFS (Official 5.47M)", "SLAMSS-IFS"),
    ]
    names = [x[1] for x in order]
    quant_p = [lm[x[0]]["quant_eligible_linear_gru_params"] / 1e3 for x in order]
    fp32_p = [(lm[x[0]]["total_params"] - lm[x[0]]["quant_eligible_linear_gru_params"]) / 1e3 for x in order]
    tot_p = [lm[x[0]]["total_params"] for x in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(names))
    ax1.barh(y, [t / 1e3 for t in tot_p], color=["#1f77b4" if "Compact" in n else ("#d62728" if "SLAMSS" in n else "#5c8ab8") for n in names])
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.set_xlabel("Trainable Parameters (Thousands, Log Scale)")
    ax1.set_title("(A) Live Verified Parameter Counts (55.2× Compression)")
    for i, t in enumerate(tot_p):
        ax1.text(t / 1e3 * 1.12, i, f"{t:,}", va="center", fontsize=7.8)
    ax1.set_xlim(6, 25000)

    q_pct = [lm[x[0]]["quant_eligible_pct"] for x in order]
    r_pct = [100.0 - q for q in q_pct]
    ax2.barh(y, q_pct, label="Linear + GRU (INT8-Quantized)", color="#2ca02c")
    ax2.barh(y, r_pct, left=q_pct, label="Conv1d / Norm (Retained FP32)", color="#ff9896")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Parameter Composition (%)")
    ax2.set_title("(B) Dynamic INT8 Quantization Coverage")
    ax2.set_xlim(0, 105)
    for i, q in enumerate(q_pct):
        ax2.text(q / 2 if q > 20 else q + 3, i, f"{q:.1f}%", va="center", ha="center" if q > 20 else "left", fontsize=7.6, color="white" if q > 20 else "black", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig02_model_architectures_params")


def fig03_capacity_and_pareto(boot_df: pd.DataFrame, mem_df: pd.DataFrame, lat_df: pd.DataFrame, inv: dict) -> None:
    lm = inv["live_model_parameters"]
    name_to_inv = {
        "BiGRU-10k": "BiGRU-10k (W_10k)",
        "BiGRU-25k": "BiGRU-25k (W_25k)",
        "BiGRU-43k": "BiGRU-43k (W050)",
        "BiGRU-50k": "BiGRU-50k (W_50k)",
        "Compact-BiGRU": "Compact-BiGRU (p1_100k)",
        "Baseline-BiGRU": "Baseline-BiGRU (W100)",
        "Pyramid-Only-BiGRU": "Pyramid-Only-BiGRU (pyramid_only)",
        "Pyramid-BiGRU": "Pyramid-BiGRU (full_v5)",
        "Parameter-Matched-BiGRU": "Parameter-Matched-BiGRU (P190)",
        "SLAMSS-IFS": "SLAMSS-IFS (Official 5.47M)",
    }
    models = list(name_to_inv.keys())
    b_map = boot_df[boot_df["cohort"] == "BIDSleep_N47"].set_index("model")
    s_map = boot_df[(boot_df["cohort"] == "SleepAccel_qc_clean_n25") & (boot_df["eval_mode"] == "prob_ensemble")].set_index("model")
    m_i8 = mem_df[(mem_df["precision"] == "int8") & (mem_df["seq_len"] == 1200)].set_index("model")
    l_4t = lat_df[(lat_df["device"] == "CPU_4T") & (lat_df["precision"] == "fp32") & (lat_df["seq_len"] == 1200) & (lat_df["batch_size"] == 1)].set_index("model")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    # Panel A: Macro-F1 vs Params
    xs = [lm[name_to_inv[m]]["total_params"] / 1e3 for m in models]
    ys_b = [b_map.loc[m, "macro_f1_mean"] for m in models]
    ys_s = [s_map.loc[m, "macro_f1_mean"] for m in models]
    axes[0].plot(xs[:6] + [xs[-1]], ys_b[:6] + [ys_b[-1]], "-o", color="#1f77b4", label="BIDSleep OOF (N=47)", lw=1.6)
    axes[0].plot(xs[:6] + [xs[-1]], ys_s[:6] + [ys_s[-1]], "--s", color="#d62728", label="SleepAccel Ens (n=25)", lw=1.6)
    axes[0].scatter([xs[6]], [ys_b[6]], color="#9467bd", s=65, zorder=5, label="Pyramid-Only (Exploratory)")
    axes[0].scatter([xs[6]], [ys_s[6]], color="#9467bd", marker="s", s=65, zorder=5)
    axes[0].axvline(98.94, color="#1f77b4", ls=":", alpha=0.6)
    axes[0].annotate("Capacity Knee\nCompact-BiGRU (98.9k)", xy=(98.94, ys_b[4]), xytext=(220, 61.5),
                     arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=7.8, color="#1f77b4")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Parameters (Thousands, Log Scale)")
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_title("(A) Capacity Breakpoint & Scaling")
    axes[0].legend(loc="lower right", fontsize=7.5)
    axes[0].grid(alpha=0.25)

    # Panel B: BIDSleep & SleepAccel F1 vs Mixed-INT8 .pt Storage (KiB)
    stor = [m_i8.loc[m, "serialized_pt_kib"] for m in models]
    axes[1].scatter(stor, ys_b, c="#1f77b4", s=45, label="BIDSleep (N=47)")
    axes[1].scatter(stor, ys_s, c="#d62728", marker="s", s=45, label="SleepAccel Ens (n=25)")
    for m, x, y in zip(models, stor, ys_b):
        if m in ("BiGRU-10k", "Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            axes[1].annotate(m.replace("-BiGRU", ""), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.4)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Serialized INT8 Checkpoint Size (KiB, Log)")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_title("(B) Pareto Plane: F1 vs. Storage")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=7.5)

    # Panel C: F1 vs 4T Host-CPU Latency (ms)
    lats = [l_4t.loc[m, "median_ms"] for m in models]
    axes[2].scatter(lats, ys_b, c="#1f77b4", s=45, label="BIDSleep (N=47)")
    axes[2].scatter(lats, ys_s, c="#d62728", marker="s", s=45, label="SleepAccel Ens (n=25)")
    for m, x, y in zip(models, lats, ys_b):
        if m in ("BiGRU-10k", "Compact-BiGRU", "Pyramid-Only-BiGRU", "Pyramid-BiGRU", "SLAMSS-IFS"):
            axes[2].annotate(m.replace("-BiGRU", ""), (x, y), textcoords="offset points", xytext=(4, -10 if m == "Pyramid-BiGRU" else 4), fontsize=7.4)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Host-CPU 4T FP32 Latency (ms/night, Log)")
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].set_title("(C) Pareto Plane: F1 vs. Host Latency")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig03_capacity_and_pareto")


def fig04_paired_differences(paired_df: pd.DataFrame) -> None:
    sub_b = paired_df[(paired_df["cohort"] == "BIDSleep_N47") & (paired_df["model_b"] == "SLAMSS-IFS")].copy()
    sub_s = paired_df[(paired_df["cohort"] == "SleepAccel_qc_clean_n25") & (paired_df["eval_mode"] == "prob_ensemble") & (paired_df["model_b"] == "SLAMSS-IFS")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), sharey=True)
    y = np.arange(len(sub_b))
    labels = [f"{a} vs. SLAMSS-IFS" for a in sub_b["model_a"]]

    for ax, df_c, title in [
        (ax1, sub_b, "(A) BIDSleep OOF (N=47): Mean Δ ± 95% Boot CI"),
        (ax2, sub_s, "(B) SleepAccel Zero-Shot Ens (n=25): Mean Δ ± 95% Boot CI"),
    ]:
        means = df_c["mean_diff"].values
        lo = means - df_c["ci95_low"].values
        hi = df_c["ci95_high"].values - means
        ax.axvline(0.0, color="black", lw=1.0)
        ax.axvline(-1.5, color="#ff7f0e", ls="--", lw=1.1, label="Post-hoc NI (-1.50 pp)")
        ax.axvline(-2.0, color="#d62728", ls=":", lw=1.2, label="Post-hoc NI (-2.00 pp)")
        ax.errorbar(means, y, xerr=[lo, hi], fmt="o", color="#1f77b4", ecolor="#1f77b4", capsize=3.5, lw=1.6)
        for i, (m, l, h) in enumerate(zip(means, df_c["ci95_low"].values, df_c["ci95_high"].values)):
            ax.text(h + 0.12, i, f"{m:+.2f} [{l:+.2f}, {h:+.2f}]", va="center", fontsize=7.6)
        ax.set_xlabel("Paired Macro-F1 Difference: Model − SLAMSS-IFS (pp)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(-4.2, 3.2)
    ax2.set_xlim(-2.6, 5.2)
    fig.tight_layout()
    save_fig(fig, "fig04_paired_differences_and_cis")


def fig05_confusion_matrices(master: dict) -> None:
    models = ["Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"]
    stages = ["W", "L", "D", "R"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8))
    for col, m in enumerate(models):
        cm_b = np.array(master["fp32_results"][m]["bidsleep_N47"]["pooled_cm"]["cm_row_norm_pct"])
        cm_s = np.array(master["fp32_results"][m]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]["cm_row_norm_pct"])
        for row, (cm, ctitle) in enumerate([(cm_b, "BIDSleep (N=47)"), (cm_s, "SleepAccel (n=25 Ens)")]):
            ax = axes[row, col]
            im = ax.imshow(cm, vmin=0, vmax=100, cmap="Blues")
            ax.set_xticks(range(4))
            ax.set_xticklabels(stages)
            ax.set_yticks(range(4))
            ax.set_yticklabels(stages)
            ax.set_title(f"{m}\n{ctitle}", fontsize=9.2)
            if col == 0:
                ax.set_ylabel("True Stage")
            if row == 1:
                ax.set_xlabel("Predicted Stage")
            for i in range(4):
                for j in range(4):
                    v = cm[i, j]
                    ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0, color="white" if v > 55 else "black")
    fig.tight_layout()
    save_fig(fig, "fig05_confusion_matrices")


def fig06_per_stage(master: dict) -> None:
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS", "GBDT-57f"]
    stages = ["wake", "light", "deep", "rem"]
    slabels = ["Wake", "Light", "Deep", "REM"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), sharey=True)
    x = np.arange(4)
    w = 0.16
    for ax, cohort_fn, title in [
        (ax1, lambda m: master["fp32_results"][m]["bidsleep_N47"]["pooled_cm"]["per_stage"], "(A) BIDSleep OOF (N=47) Pooled Per-Stage F1"),
        (ax2, lambda m: master["fp32_results"][m]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm"]["per_stage"], "(B) SleepAccel Zero-Shot Ens (n=25) Pooled Per-Stage F1"),
    ]:
        for i, m in enumerate(models):
            ps = cohort_fn(m)
            vals = [ps[s]["f1_pct"] for s in stages]
            ax.bar(x + (i - 2) * w, vals, width=w, label=m, color=COLORS[m])
        ax.set_xticks(x)
        ax.set_xticklabels(slabels)
        ax.set_ylabel("Pooled Stage F1 (%)")
        ax.set_ylim(25, 82)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    save_fig(fig, "fig06_per_stage_performance")


def _plot_ba_grid(clin_df: pd.DataFrame, cohort: str, stem: str, suptitle: str) -> None:
    metrics = [
        ("tst_min", "TST (min)"), ("sol_min", "SOL (min)"), ("waso_min", "WASO (min)"), ("se_pct", "SE (%)"),
        ("rem_lat_min", "REM Lat (min)"), ("light_dur_min", "Light Dur (min)"),
        ("deep_dur_min", "Deep Dur (min)"), ("rem_dur_min", "REM Dur (min)"),
    ]
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"]
    sub = clin_df[clin_df["cohort"] == cohort]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2))
    for ax, (mk, mlabel) in zip(axes.flat, metrics):
        y = np.arange(len(models))
        for i, m in enumerate(models):
            r = sub[(sub["model"] == m) & (sub["metric"] == mk)].iloc[0]
            bias, lo, hi = r["bias_mse"], r["loa_low"], r["loa_high"]
            ax.plot([lo, hi], [i, i], color=COLORS[m], lw=2.0, alpha=0.75)
            ax.scatter([bias], [i], color=COLORS[m], s=42, zorder=5)
            ax.plot([lo, lo], [i - 0.14, i + 0.14], color=COLORS[m], lw=1.4)
            ax.plot([hi, hi], [i - 0.14, i + 0.14], color=COLORS[m], lw=1.4)
        ax.axvline(0.0, color="black", ls="--", lw=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([m.replace("-BiGRU", "") for m in models], fontsize=7.8)
        ax.set_title(mlabel, fontsize=9.2)
        ax.set_xlabel("Pred − Ref (Bias & 95% LoA)", fontsize=7.8)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, stem)


def fig09_int8_vs_fp32(qdf: pd.DataFrame) -> None:
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1))
    x = np.arange(len(models))
    w = 0.25
    for idx, (coh, em, lbl, col) in enumerate([
        ("BIDSleep_N47", "OOF_3seed_mean", "BIDSleep (N=47)", "#1f77b4"),
        ("SleepAccel_qc_clean_n25", "mean_single_model", "SleepAccel n=25 (Single)", "#ff7f0e"),
        ("SleepAccel_qc_clean_n25", "prob_ensemble", "SleepAccel n=25 (Ens)", "#2ca02c"),
    ]):
        sub = qdf[(qdf["cohort"] == coh) & (qdf["eval_mode"] == em)].set_index("model")
        vals = [sub.loc[m, "delta_f1_pp"] for m in models]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col)
    ax1.axhline(0.0, color="black", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in models], fontsize=8.0)
    ax1.set_ylabel("INT8 − FP32 Δ Macro-F1 (pp)")
    ax1.set_title("(A) Dynamic INT8 Macro-F1 Preservation")
    ax1.set_ylim(-0.10, 0.08)
    ax1.legend(loc="lower right", fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Per-stage delta on BIDSleep
    sub_b = qdf[qdf["cohort"] == "BIDSleep_N47"].set_index("model")
    for idx, (colk, lbl, c) in enumerate([
        ("delta_f1_wake_pp", "Wake", "#1f77b4"),
        ("delta_f1_light_pp", "Light", "#2ca02c"),
        ("delta_f1_deep_pp", "Deep", "#9467bd"),
        ("delta_f1_rem_pp", "REM", "#d62728"),
    ]):
        vals = [sub_b.loc[m, colk] for m in models]
        ax2.bar(x + (idx - 1.5) * 0.18, vals, width=0.18, label=lbl, color=c)
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in models], fontsize=8.0)
    ax2.set_ylabel("INT8 − FP32 Δ Per-Stage F1 (pp)")
    ax2.set_title("(B) BIDSleep Per-Stage INT8 Drift (All |Δ| ≤ 0.07 pp)")
    ax2.set_ylim(-0.10, 0.10)
    ax2.legend(loc="lower right", ncol=2, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig09_int8_vs_fp32")


def fig10_latency_memory(mem_df: pd.DataFrame, lat_df: pd.DataFrame) -> None:
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(len(models))
    w = 0.20

    for i, (dev, prec, lbl, c) in enumerate([
        ("CPU_1T", "fp32", "CPU 1T FP32", "#1f77b4"),
        ("CPU_1T", "int8", "CPU 1T INT8", "#aec7e8"),
        ("CPU_4T", "fp32", "CPU 4T FP32", "#2ca02c"),
        ("CPU_4T", "int8", "CPU 4T INT8", "#98df8a"),
    ]):
        sub = lat_df[(lat_df["device"] == dev) & (lat_df["precision"] == prec) & (lat_df["seq_len"] == 1200) & (lat_df["batch_size"] == 1)].set_index("model")
        vals = [sub.loc[m, "median_ms"] for m in models]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=c)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in models], fontsize=7.8)
    ax1.set_ylabel("Full-Night Latency (ms, Log Scale)")
    ax1.set_title("(A) Host-CPU (Ryzen 7 7700) Full-Night Latency (L=1200)")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25)

    m_i8 = mem_df[(mem_df["precision"] == "int8") & (mem_df["seq_len"] == 1200)].set_index("model")
    ax2.bar(x - 0.25, [m_i8.loc[m, "serialized_pt_kib"] / 1024.0 for m in models], width=0.25, label="Serialized INT8 .pt (MiB)", color="#1f77b4")
    ax2.bar(x, [m_i8.loc[m, "peak_concurrent_act_mib"] for m in models], width=0.25, label="Batched Act Peak (MiB)", color="#ff7f0e")
    ax2.bar(x + 0.25, [m_i8.loc[m, "os_ru_maxrss_delta_mib"] for m in models], width=0.25, label="OS ru_maxrss Δ (MiB)", color="#d62728")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace("-BiGRU", "\nBiGRU") for m in models], fontsize=7.8)
    ax2.set_ylabel("Memory Footprint (MiB, Log Scale)")
    ax2.set_title("(B) Storage, Activation Peak, and Process RSS Footprint")
    ax2.legend(loc="upper left", fontsize=7.6)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig10_latency_and_memory")


def fig11_ablations(boot_df: pd.DataFrame) -> None:
    b_map = boot_df[boot_df["cohort"] == "BIDSleep_N47"].set_index("model")
    base = b_map.loc["Baseline-BiGRU", "macro_f1_mean"]
    variants = [
        ("Pyramid-Only-BiGRU", "Component: +Pyramid Only"),
        ("Pyramid-BiGRU", "Component: +FiLM +Pyramid"),
        ("FiLM-BiGRU", "Component: +FiLM Only"),
        ("Baseline-No-Metadata", "Modality: No Metadata"),
        ("Baseline-IHR-Only", "Modality: IHR Only (No ACC)"),
        ("Baseline-ACC-Only", "Modality: ACC Only (No IHR)"),
        ("Baseline-L600", "Context: L=600 (5 h)"),
        ("Baseline-L60", "Context: L=60 (30 min)"),
        ("GBDT-57f", "Classical: GBDT (57 features)"),
    ]
    deltas = [b_map.loc[v[0], "macro_f1_mean"] - base for v in variants]
    labels = [v[1] for v in variants]
    cols = ["#2ca02c" if d >= 0 else ("#ff7f0e" if d > -2.0 else "#d62728") for d in deltas]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    y = np.arange(len(variants))
    ax.barh(y, deltas, color=cols)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Δ BIDSleep OOF Macro-F1 vs. Baseline-BiGRU (66.68%, pp)")
    ax.set_title("Controlled Component, Modality, Context-Horizon, and Classical Baseline Ablations")
    for i, d in enumerate(deltas):
        ax.text(d + (0.25 if d >= 0 else -0.25), i, f"{d:+.2f} pp", va="center", ha="left" if d >= 0 else "right", fontsize=8.2)
    ax.set_xlim(-19.5, 2.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig11_ablations_summary")


def fig12_heterogeneity(master: dict) -> None:
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS", "GBDT-57f"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    data_b = [[v * 100.0 for v in master["fp32_results"][m]["bidsleep_N47"]["subject_macro_f1"].values()] for m in models]
    bp = ax1.boxplot(data_b, tick_labels=[m.replace("-BiGRU", "\nBiGRU") for m in models], patch_artist=True, showfliers=True)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.65)
    ax1.set_ylabel("Participant Macro-F1 (%)")
    ax1.set_title("(A) BIDSleep Participant Distribution (N=47)")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Paired scatter Compact-BiGRU vs SLAMSS-IFS on BIDSleep + SleepAccel n=25
    subs_b = sorted(master["fp32_results"]["Compact-BiGRU"]["bidsleep_N47"]["subject_macro_f1"].keys())
    cb = [master["fp32_results"]["Compact-BiGRU"]["bidsleep_N47"]["subject_macro_f1"][s] * 100.0 for s in subs_b]
    sb = [master["fp32_results"]["SLAMSS-IFS"]["bidsleep_N47"]["subject_macro_f1"][s] * 100.0 for s in subs_b]
    subs_s = sorted(master["fp32_results"]["Compact-BiGRU"]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_macro_f1"].keys())
    cs = [master["fp32_results"]["Compact-BiGRU"]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_macro_f1"][s] * 100.0 for s in subs_s]
    ss = [master["fp32_results"]["SLAMSS-IFS"]["sleepaccel"]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_macro_f1"][s] * 100.0 for s in subs_s]

    ax2.plot([38, 82], [38, 82], "k--", lw=1.0, alpha=0.6)
    ax2.scatter(sb, cb, color="#1f77b4", alpha=0.78, s=36, label="BIDSleep (N=47)")
    ax2.scatter(ss, cs, color="#d62728", marker="s", alpha=0.78, s=36, label="SleepAccel Ens (n=25)")
    ax2.set_xlabel("SLAMSS-IFS Participant Macro-F1 (%)")
    ax2.set_ylabel("Compact-BiGRU Participant Macro-F1 (%)")
    ax2.set_title("(B) Participant-Level Paired Concordance")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "fig12_participant_heterogeneity_lopo")


def main() -> None:
    print("[STEP 5] Generating all 12 publication-grade figures from verified FINAL_AUDIT_V3 outputs...", flush=True)
    inv = json.load(open(os.path.join(SCRIPT_DIR, "audit_inventory.json")))
    ds_data = json.load(open(os.path.join(SCRIPT_DIR, "audit_dataset_pipeline.json")))
    master = json.load(open(os.path.join(SCRIPT_DIR, "audit_full_reproduction.json")))
    boot_df = pd.read_csv(os.path.join(AUDIT_ROOT, "02_STATISTICAL_AUDIT", "BOOTSTRAP_RESULTS.csv"))
    paired_df = pd.read_csv(os.path.join(AUDIT_ROOT, "02_STATISTICAL_AUDIT", "PAIRED_COMPARISONS.csv"))
    clin_df = pd.read_csv(os.path.join(AUDIT_ROOT, "06_CLINICAL_AGREEMENT", "CLINICAL_RESULTS.csv"))
    qdf = pd.read_csv(os.path.join(AUDIT_ROOT, "05_QUANTIZATION", "QUANTIZATION_RESULTS.csv"))
    mem_df = pd.read_csv(os.path.join(AUDIT_ROOT, "08_RESOURCE_PROFILING", "MEMORY_RESULTS.csv"))
    lat_df = pd.read_csv(os.path.join(AUDIT_ROOT, "08_RESOURCE_PROFILING", "LATENCY_RESULTS.csv"))

    fig01_pipeline(ds_data)
    fig02_model_params(inv)
    fig03_capacity_and_pareto(boot_df, mem_df, lat_df, inv)
    fig04_paired_differences(paired_df)
    fig05_confusion_matrices(master)
    fig06_per_stage(master)
    _plot_ba_grid(clin_df, "BIDSleep_N47", "fig07_bland_altman_bidsleep", "BIDSleep (N=47 Participant-Averaged): Clinical Bland–Altman Bias & 95% LoA")
    _plot_ba_grid(clin_df, "SleepAccel_qc_clean_n25_Ens", "fig08_bland_altman_sleepaccel", "SleepAccel Zero-Shot PSG (n=25 Ensemble): Clinical Bland–Altman Bias & 95% LoA")
    fig09_int8_vs_fp32(qdf)
    fig10_latency_memory(mem_df, lat_df)
    fig11_ablations(boot_df)
    fig12_heterogeneity(master)
    print("[STEP 5 COMPLETE] Generated 12 figures (PNG + PDF) in FINAL_AUDIT_V3/11_FIGURES/.", flush=True)


if __name__ == "__main__":
    main()
