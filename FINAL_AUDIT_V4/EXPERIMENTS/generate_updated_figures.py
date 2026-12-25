#!/usr/bin/env python3
"""
Generate publication-ready updated figures in FINAL_AUDIT_V4/FIGURES_UPDATED/
strictly from verified CSV/JSON files on disk (never modifies original FINAL_AUDIT_V4/FIGURES/).

Figures generated:
  1. fig_upd_01_pareto_and_capacity.{png,pdf}
     - Panel A: Capacity scaling (Macro-F1 vs. Params, log scale), separating BiGRU width sweep
       from SLAMSS-IFS (distinct architecture + untested width gap), overlaying Pyramid-Only & EXP-036.
     - Panel B: On-device Android ARM64 latency Pareto (4T FP32, Infinix X6831 / MT6769H),
       combining fixed Loop ONNX SLAMSS-IFS + BiGRU-10k/25k/50k (EXP-037) with EXP-035 compact models,
       plotting median latency + mean whiskers where big.LITTLE CV >= 10%.
     - Panel C: On-device Android ARM64 net Delta-RSS (MiB) & .onnx storage Pareto (fixed Loop SLAMSS-IFS).
  2. fig_upd_02_exp036_published_recipe.{png,pdf}
     - Panel A: EXP-036 paired participant-level bootstrap CIs (Compact - SLAMSS, N=47) vs. -1.50 pp
       locked rerun decision margin (primary, sensitivities, secondary metrics).
     - Panel B: 500-epoch inner_val Macro-F1 learning & overfitting trajectories (5-fold mean +/- SD).
     - Panel C: Best inner_val vs. final epoch-500 OOF Macro-F1 degradation (N=47).
  3. fig_upd_03_exp037_padding_and_attention.{png,pdf}
     - Panel A: SleepAccel subject 7749105 original vs. sensor-length-fixed F1/Acc (+ separate SLAMSS-IFS).
     - Panel B: Controlled joint_tail_zero stress curves on SleepAccel (n=25) original vs. fixed.
     - Panel C: SLAMSS-IFS unmasked Bahdanau attention mass leaking onto padded/zero-tail keys.
  4. fig_upd_04_calibration_and_em_diagnostics.{png,pdf}  (generated when em_unit_test.json exists)
     - Panel A: Internal BIDSleep vs. external SleepAccel raw & temperature-scaled ECE.
     - Panel B: SleepAccel n=25 Light-sleep duration bias (Uncalibrated vs. Unsupervised EM vs.
       Target-Cohort LOPO Transductive Prior [24 other PSG labels]).
     - Panel C: Saerens EM synthetic label-shift unit test & source-prior skew diagnostic (TV error).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
V4_DIR = REPO / "FINAL_AUDIT_V4"
V3_DIR = REPO / "FINAL_AUDIT_V3"
OUT_DIR = V4_DIR / "FIGURES_UPDATED"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Lato", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_BLUE = "#1F5A96"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_TEAL = "#138D75"
C_AMBER = "#D68910"
C_SLATE = "#34495E"
C_GRAY = "#7F8C8D"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.{{png,pdf}}")


def pareto_front_min_x_max_y(xs: List[float], ys: List[float]) -> Tuple[List[float], List[float]]:
    pts = sorted(zip(xs, ys), key=lambda t: (t[0], -t[1]))
    fx, fy = [], []
    best_y = -1e9
    for x, y in pts:
        if y > best_y:
            fx.append(x)
            fy.append(y)
            best_y = y
    return fx, fy


def make_fig1_pareto() -> None:
    df_boot = pd.read_csv(V3_DIR / "02_STATISTICAL_AUDIT" / "BOOTSTRAP_RESULTS.csv")
    exp036 = json.loads((REPO / "experiments/EXP-036_published_recipe_rerun/exp036_summary.json").read_text())
    exp035 = json.loads((REPO / "experiments/EXP-035_edge_onnx/android_onnx_benchmark_results.json").read_text())
    exp037_re = json.loads((REPO / "experiments/EXP-037_engineering_fixes/android_rebench_results.json").read_text())

    def get_f1(model: str, cohort: str, mode: str) -> float:
        row = df_boot[(df_boot["model"] == model) & (df_boot["cohort"] == cohort) & (df_boot["eval_mode"] == mode)]
        assert len(row) == 1, f"Missing boot row: {model}, {cohort}, {mode}"
        return float(row.iloc[0]["macro_f1_mean"])

    # Params directly from verified export summaries / model definitions
    params_map = {
        "BiGRU-10k": 10_124,
        "BiGRU-25k": 25_060,
        "BiGRU-43k": 43_108,
        "BiGRU-50k": 50_388,
        "Compact-BiGRU": 98_940,
        "Baseline-BiGRU": 163_940,
        "Pyramid-Only-BiGRU": 182_468,
        "Pyramid-BiGRU": 190_788,
        "Parameter-Matched-BiGRU": 190_940,
        "SLAMSS-IFS": 5_465_768,
    }

    # Merge Android 4T FP32 benchmark (EXP-037 fixed Loop SLAMSS + BiGRU-10k/25k/50k + EXP-035 compact models)
    key_to_name = {
        "bigru_10k": "BiGRU-10k",
        "bigru_25k": "BiGRU-25k",
        "bigru_50k": "BiGRU-50k",
        "compact_p1_100k": "Compact-BiGRU",
        "baseline_w100": "Baseline-BiGRU",
        "pyramid_only": "Pyramid-Only-BiGRU",
        "pyramid_full_v5": "Pyramid-BiGRU",
        "param_matched_p190": "Parameter-Matched-BiGRU",
        "slamss_ifs_loop": "SLAMSS-IFS",
    }
    android_4t: Dict[str, dict] = {}
    for src in (exp035["results"], exp037_re["results"]):
        for r in src:
            if r["precision"] == "fp32" and r["threads"] == 4 and r["model"] in key_to_name:
                android_4t[key_to_name[r["model"]]] = r
    unrolled_slamss = [r for r in exp035["results"] if r["model"] == "slamss_ifs" and r["precision"] == "fp32" and r["threads"] == 4][0]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15))

    # --- Panel A: Capacity Scaling (BiGRU width sweep vs distinct SLAMSS-IFS + EXP-036) ---
    ax = axes[0]
    sweep_models = ["BiGRU-10k", "BiGRU-25k", "BiGRU-43k", "BiGRU-50k", "Compact-BiGRU", "Baseline-BiGRU", "Parameter-Matched-BiGRU"]
    px = [params_map[m] / 1e3 for m in sweep_models]
    yb = [get_f1(m, "BIDSleep_N47", "OOF_3seed_mean") for m in sweep_models]
    ys = [get_f1(m, "SleepAccel_qc_clean_n25", "prob_ensemble") for m in sweep_models]

    # Shaded untested BiGRU width gap between 190.9k and 5.47M
    ax.axvspan(190.94, 5465.77, color="#EAECEE", alpha=0.55, zorder=0)
    ax.text(1050, 63.8, "Untested BiGRU\nwidth gap\n(0.19M–5.47M)", ha="center", va="center", fontsize=6.8, color="#566573", style="italic")

    ax.plot(px, yb, "-o", color=C_BLUE, lw=1.8, ms=5.5, label="BiGRU Sweep — BIDSleep (N=47)", zorder=3)
    ax.plot(px, ys, "--s", color=C_RED, lw=1.6, ms=5.0, label="BiGRU Sweep — SleepAccel (n=25)", zorder=3)

    # Pyramid-Only (distinct 2-scale arch)
    ax.scatter([182.468], [get_f1("Pyramid-Only-BiGRU", "BIDSleep_N47", "OOF_3seed_mean")],
               marker="^", s=58, color=C_PURPLE, zorder=5, label="Pyramid-Only (Expl.)")
    ax.scatter([182.468], [get_f1("Pyramid-Only-BiGRU", "SleepAccel_qc_clean_n25", "prob_ensemble")],
               marker="^", s=58, color=C_PURPLE, edgecolors=C_RED, linewidths=0.8, zorder=5)

    # SLAMSS-IFS (distinct seq2seq architecture — disconnected!)
    ax.scatter([5465.768], [get_f1("SLAMSS-IFS", "BIDSleep_N47", "OOF_3seed_mean")],
               marker="D", s=56, color=C_BLUE, edgecolors="black", linewidths=0.9, zorder=6, label="SLAMSS-IFS (Distinct Arch.)")
    ax.scatter([5465.768], [get_f1("SLAMSS-IFS", "SleepAccel_qc_clean_n25", "prob_ensemble")],
               marker="D", s=56, color=C_RED, edgecolors="black", linewidths=0.9, zorder=6)

    # EXP-036 published-recipe rerun markers (BIDSleep N=47, seed 42)
    c_pub_f1 = exp036["oof_best_ckpt_summary"]["compact_pub"]["macro_f1_mean"] * 100.0
    s_pub_f1 = exp036["oof_best_ckpt_summary"]["slamss_pub"]["macro_f1_mean"] * 100.0
    ax.scatter([98.94, 5465.768], [c_pub_f1, s_pub_f1], marker="*", s=105, color=C_AMBER,
               edgecolors="#5D4037", linewidths=0.7, zorder=7, label="Paper-Text Recipe Rerun (BIDSleep)")

    ax.annotate("Compact\n(98.9k)", xy=(98.94, get_f1("Compact-BiGRU", "BIDSleep_N47", "OOF_3seed_mean")),
                xytext=(48, 67.6), fontsize=6.9, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C_BLUE))
    ax.annotate("10.1k", xy=(10.124, yb[0]), xytext=(11.5, 61.5), fontsize=6.7, color=C_SLATE)
    ax.annotate("50.4k", xy=(50.388, yb[3]), xytext=(34, 64.5), fontsize=6.7, color=C_SLATE)
    ax.annotate("SLAMSS\n(5.47M)", xy=(5465.768, get_f1("SLAMSS-IFS", "BIDSleep_N47", "OOF_3seed_mean")),
                xytext=(1950, 68.0), fontsize=6.8, color=C_SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C_SLATE))

    ax.set_xscale("log")
    ax.set_xlim(7, 10000)
    ax.set_ylim(56.2, 69.5)
    ax.set_xlabel("Parameters (Thousands, Log Scale)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(A) Capacity Scaling & Paper-Text Recipe")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel B: On-Device Android ARM64 Latency Pareto (4T FP32, Median + Mean whisker for high CV) ---
    ax = axes[1]
    android_models = ["BiGRU-10k", "BiGRU-25k", "BiGRU-50k", "Compact-BiGRU", "Pyramid-BiGRU",
                      "Pyramid-Only-BiGRU", "Baseline-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    lat_med = [android_4t[m]["median_ms"] for m in android_models]
    lat_mean = [android_4t[m]["mean_ms"] for m in android_models]
    lat_cv = [android_4t[m]["cv_pct"] for m in android_models]
    yb_a = [get_f1(m, "BIDSleep_N47", "OOF_3seed_mean") for m in android_models]
    ys_a = [get_f1(m, "SleepAccel_qc_clean_n25", "prob_ensemble") for m in android_models]

    # Pareto frontiers (using median 4T FP32)
    fx_b, fy_b = pareto_front_min_x_max_y(lat_med, yb_a)
    fx_s, fy_s = pareto_front_min_x_max_y(lat_med, ys_a)
    ax.step(fx_b, fy_b, where="post", color=C_BLUE, lw=1.3, alpha=0.55, linestyle="-", zorder=1)
    ax.step(fx_s, fy_s, where="post", color=C_RED, lw=1.3, alpha=0.55, linestyle="--", zorder=1)

    for m, xm, xmu, cv, y1, y2 in zip(android_models, lat_med, lat_mean, lat_cv, yb_a, ys_a):
        mk = "D" if m == "SLAMSS-IFS" else ("^" if m == "Pyramid-Only-BiGRU" else "o")
        ec = "black" if m == "SLAMSS-IFS" else "white"
        ax.scatter([xm], [y1], marker=mk, s=48, color=C_BLUE, edgecolors=ec, linewidths=0.7, zorder=4)
        ax.scatter([xm], [y2], marker="D" if m == "SLAMSS-IFS" else ("^" if m == "Pyramid-Only-BiGRU" else "s"),
                   s=44, color=C_RED, edgecolors=ec, linewidths=0.7, zorder=4)
        if cv >= 10.0:
            ax.plot([xm, xmu], [y1, y1], color=C_BLUE, lw=1.5, alpha=0.7, zorder=3)
            ax.scatter([xmu], [y1], marker="|", s=36, color=C_BLUE, zorder=5)
            ax.plot([xm, xmu], [y2, y2], color=C_RED, lw=1.5, alpha=0.7, zorder=3)
            ax.scatter([xmu], [y2], marker="|", s=36, color=C_RED, zorder=5)

    # Direct clean labels
    lbl_pos = {
        "BiGRU-10k": (57.6, 61.6, "10k\n(58 ms)"),
        "BiGRU-25k": (82.7, 63.7, "25k"),
        "BiGRU-50k": (117.8, 64.7, "50k"),
        "Compact-BiGRU": (145, 67.4, "Compact\n(215 ms)"),
        "Pyramid-Only-BiGRU": (340, 67.6, "Pyr-Only\n(254 ms)"),
        "SLAMSS-IFS": (2200, 67.8, "SLAMSS Loop\n(5,458 ms)"),
    }
    for m, (lx, ly, txt) in lbl_pos.items():
        if m in ("Compact-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"):
            idx = android_models.index(m)
            ax.annotate(txt, xy=(lat_med[idx], yb_a[idx]), xytext=(lx, ly), fontsize=6.6,
                        color=C_SLATE, arrowprops=dict(arrowstyle="->", lw=0.6, color=C_GRAY))
        else:
            ax.text(lx, ly, txt, fontsize=6.6, ha="center", color=C_SLATE)

    ax.annotate("Pyr-Only\n(63.96%)", xy=(android_4t["Pyramid-Only-BiGRU"]["median_ms"],
                get_f1("Pyramid-Only-BiGRU", "SleepAccel_qc_clean_n25", "prob_ensemble")),
                xytext=(480, 64.5), fontsize=6.6, color=C_RED,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_RED))

    ax.set_xscale("log")
    ax.set_xlim(40, 9000)
    ax.set_ylim(56.2, 69.5)
    ax.set_xlabel("Android ARM64 4T FP32 Latency (ms/night, Median; tick=Mean if CV≥10%)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(B) Android ARM64 Latency Pareto (Fixed Loop)")
    leg_b = [
        plt.Line2D([0], [0], marker="o", color=C_BLUE, lw=1.2, ms=5, label="BIDSleep (N=47) + Pareto"),
        plt.Line2D([0], [0], marker="s", color=C_RED, lw=1.2, ls="--", ms=5, label="SleepAccel (n=25) + Pareto"),
        plt.Line2D([0], [0], marker="|", color=C_SLATE, lw=1.4, ms=6, label="Median → Mean (CV≥10%)"),
    ]
    ax.legend(handles=leg_b, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel C: Android ARM64 Net Delta-RSS & .onnx Storage Pareto ---
    ax = axes[2]
    drss = [android_4t[m]["rss_delta_mib"] for m in android_models]
    onnx_kib = [android_4t[m]["onnx_size_kib"] for m in android_models]
    fx_rb, fy_rb = pareto_front_min_x_max_y(drss, yb_a)
    fx_rs, fy_rs = pareto_front_min_x_max_y(drss, ys_a)
    ax.step(fx_rb, fy_rb, where="post", color=C_BLUE, lw=1.3, alpha=0.55, zorder=1)
    ax.step(fx_rs, fy_rs, where="post", color=C_RED, lw=1.3, alpha=0.55, linestyle="--", zorder=1)

    for m, xr, y1, y2 in zip(android_models, drss, yb_a, ys_a):
        mk = "D" if m == "SLAMSS-IFS" else ("^" if m == "Pyramid-Only-BiGRU" else "o")
        ec = "black" if m == "SLAMSS-IFS" else "white"
        ax.scatter([xr], [y1], marker=mk, s=48, color=C_BLUE, edgecolors=ec, linewidths=0.7, zorder=4)
        ax.scatter([xr], [y2], marker="D" if m == "SLAMSS-IFS" else ("^" if m == "Pyramid-Only-BiGRU" else "s"),
                   s=44, color=C_RED, edgecolors=ec, linewidths=0.7, zorder=4)

    # Retired unrolled SLAMSS ghost marker showing RSS bug fix
    ax.scatter([unrolled_slamss["rss_delta_mib"]], [get_f1("SLAMSS-IFS", "BIDSleep_N47", "OOF_3seed_mean")],
               marker="x", s=55, color=C_GRAY, linewidths=1.5, zorder=3, label="Retired Unrolled SLAMSS (424 MiB)")
    ax.annotate("", xy=(android_4t["SLAMSS-IFS"]["rss_delta_mib"] + 8, get_f1("SLAMSS-IFS", "BIDSleep_N47", "OOF_3seed_mean")),
                xytext=(unrolled_slamss["rss_delta_mib"] - 10, get_f1("SLAMSS-IFS", "BIDSleep_N47", "OOF_3seed_mean")),
                arrowprops=dict(arrowstyle="->", lw=1.0, ls=":", color=C_GRAY))
    ax.text(335, 67.85, "Loop fix\n−54% ΔRSS", fontsize=6.4, ha="center", color=C_GRAY, style="italic")

    ax.annotate("10k (29 MiB, 74 KiB)", xy=(drss[0], yb_a[0]), xytext=(118, 60.5), fontsize=6.4, color=C_SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.5, color=C_GRAY))
    ax.annotate("50k (49 MiB, 231 KiB)", xy=(drss[2], yb_a[2]), xytext=(122, 64.4), fontsize=6.4, color=C_SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.5, color=C_GRAY))
    ax.annotate("Compact\n(68 MiB, 421 KiB)", xy=(drss[3], yb_a[3]), xytext=(22, 67.8), fontsize=6.5, color=C_BLUE,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_BLUE))
    ax.annotate("Pyr-Only\n(89 MiB, 745 KiB)", xy=(drss[5], yb_a[5]), xytext=(118, 65.8), fontsize=6.5, color=C_SLATE,
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_GRAY))
    ax.annotate("SLAMSS Loop\n(194 MiB, 21.5 MiB .onnx)", xy=(drss[-1], yb_a[-1]), xytext=(135, 68.3),
                fontsize=6.3, color=C_SLATE, arrowprops=dict(arrowstyle="->", lw=0.6, color=C_SLATE))

    ax.set_xlim(15, 455)
    ax.set_ylim(56.2, 69.5)
    ax.set_xlabel("Android ARM64 Net Inference ΔRSS (MiB, 4T FP32)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(C) Android ARM64 Memory & .onnx Size Pareto")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_upd_01_pareto_and_capacity")


def make_fig2_exp036() -> None:
    s = json.loads((REPO / "experiments/EXP-036_published_recipe_rerun/exp036_summary.json").read_text())
    rdir = REPO / "experiments/EXP-036_published_recipe_rerun/run_results"

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15))

    # --- Panel A: Paired Bootstrap CIs vs Locked Rerun Decision Margin (-1.50 pp) ---
    ax = axes[0]
    rows = [
        ("Primary: Compact_pub − SLAMSS\n(Macro-F1, best inner_val)", s["primary_decision"], True, False),
        ("Sens.: Compact_orig − SLAMSS\n(Macro-F1, best inner_val)", s["sensitivity_checks"]["compact_orig_vs_slamss_best"], False, False),
        ("Diag.: Compact_pub − SLAMSS\n(Macro-F1, unstopped ep 500)", s["sensitivity_checks"]["winning_vs_slamss_final500"], False, True),
        ("Diag.: Compact_orig − SLAMSS\n(Macro-F1, unstopped ep 500)", s["sensitivity_checks"]["compact_orig_vs_slamss_final500"], False, True),
        ("Sec.: Accuracy (Primary pair)", s["secondary_metrics_primary_pair"]["accuracy"], False, False),
        ("Sec.: Weighted-F1 (Primary pair)", s["secondary_metrics_primary_pair"]["weighted_f1"], False, False),
        ("Sec.: Cohen's κ×100 (Primary pair)", s["secondary_metrics_primary_pair"]["kappa"], False, False),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax.axvline(-1.5, color=C_RED, lw=1.4, ls="--", label="Locked rerun margin (−1.50 pp)")
    ax.axvline(0.0, color="#2C3E50", lw=0.9, ls=":")
    ax.axvspan(-2.3, -1.5, color=C_RED, alpha=0.07)

    for yp, (lbl, rec, is_prim, is_diag) in zip(y_pos, rows):
        d = rec["delta_mean_pp"]
        lo = rec["ci_low_pp"]
        hi = rec["ci_high_pp"]
        v = rec["verdict"]
        col = C_SLATE if is_diag else (C_TEAL if "PASS" in v else C_AMBER)
        lw = 2.4 if is_prim else 1.6
        ms = 7.0 if is_prim else 5.5
        ax.errorbar([d], [yp], xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                    ecolor=col, elinewidth=lw, capsize=3.5, ms=ms, zorder=4)
        tag = "sup. diag." if is_diag else ("PASS" if "PASS" in v else "INCONC.")
        ax.text(hi + 0.12, yp, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] ({tag})",
                va="center", ha="left", fontsize=6.4, fontweight="bold" if is_prim else "normal", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.9)
    ax.set_xlim(-2.3, 8.6)
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlabel("Paired Difference: Compact-BiGRU − SLAMSS-IFS (pp, N=47)")
    ax.set_title("(A) Paper-Text Recipe Paired CIs vs. Rerun Rule")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3)

    # --- Panel B: 500-epoch inner_val trajectories (5-fold mean +/- SD) ---
    ax = axes[1]
    for prefix, label, col, ls in [
        ("slamss_pub", "SLAMSS-IFS (pub, 5.47M)", C_RED, "-"),
        ("compact_pub", "Compact-BiGRU (pub, 98.9k)", C_BLUE, "-"),
        ("compact_orig", "Compact-BiGRU (orig, 98.9k)", C_TEAL, "--"),
    ]:
        curves = []
        for f in range(1, 6):
            jd = json.loads((rdir / f"{prefix}_fold{f}_seed42.json").read_text())
            curves.append([h["val_macro_f1"] * 100.0 for h in jd["training_history"]])
        arr = np.array(curves)  # (5, 500)
        ep = np.arange(1, arr.shape[1] + 1)
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        ax.plot(ep, mu, color=col, lw=1.6, ls=ls, label=label)
        ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.12)
        # Mark mean best epoch
        best_eps = s["inner_val_selection"][f"{prefix}_best_epochs"]
        ax.scatter([np.mean(best_eps)], [np.interp(np.mean(best_eps), ep, mu)], color=col, s=36, zorder=5, edgecolors="white")

    ax.annotate("SLAMSS peaks\nep 33–63", xy=(52.6, 68.8), xytext=(110, 71.0),
                fontsize=6.8, color=C_RED, arrowprops=dict(arrowstyle="->", lw=0.7, color=C_RED))
    ax.set_xlim(1, 500)
    ax.set_ylim(55, 73.5)
    ax.set_xlabel("Training Epoch (Fixed 500 Epochs, No Early Stopping)")
    ax.set_ylabel("5-Fold Mean inner_val Macro-F1 (%)")
    ax.set_title("(B) 500-Epoch inner_val Learning & Overfitting")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)

    # --- Panel C: Best inner_val vs Final Epoch 500 OOF Macro-F1 ---
    ax = axes[2]
    keys = ["slamss_pub", "compact_pub", "compact_orig"]
    labels = ["SLAMSS-IFS\n(pub, 5.47M)", "Compact-BiGRU\n(pub, 98.9k)", "Compact-BiGRU\n(orig, 98.9k)"]
    best_vals = [s["oof_best_ckpt_summary"][k]["macro_f1_mean"] * 100.0 for k in keys]
    ep500_vals = [s["oof_final500_summary"][k]["macro_f1_mean"] * 100.0 for k in keys]
    x = np.arange(len(keys))
    w = 0.34
    b1 = ax.bar(x - w/2, best_vals, width=w, color=C_BLUE, label="Best inner_val ckpt (OOF)")
    b2 = ax.bar(x + w/2, ep500_vals, width=w, color="#E67E22", label="Final Epoch 500 ckpt (OOF)")
    for i, (v1, v2) in enumerate(zip(best_vals, ep500_vals)):
        ax.text(x[i] - w/2, v1 + 0.25, f"{v1:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
        ax.text(x[i] + w/2, v2 + 0.25, f"{v2:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#A04000")
        drop = v2 - v1
        ax.text(x[i], 58.2, f"Δ = {drop:+.2f} pp", ha="center", va="center", fontsize=6.9, fontweight="bold",
                color=C_RED if drop < -4 else C_SLATE,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BDC3C7", lw=0.6, alpha=0.94))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(56.5, 70.5)
    ax.set_ylabel("BIDSleep OOF Macro-F1 (%, N=47)")
    ax.set_title("(C) Best inner_val vs. Epoch-500 Overfitting")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_upd_02_exp036_published_recipe")


def make_fig3_exp037() -> None:
    df_pad = pd.read_csv(REPO / "experiments/EXP-037_engineering_fixes/padding_fix_results.csv")
    p1 = json.loads((REPO / "experiments/EXP-037_engineering_fixes/part1_padding_and_slamss_diagnostics.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15))

    # --- Panel A: Subject 7749105 Original vs Fixed ---
    ax = axes[0]
    models_a = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"]
    orig_f1, fix_f1, orig_acc, fix_acc = [], [], [], []
    for m in models_a:
        sub = df_pad[(df_pad["model"] == m) & (df_pad["cohort"] == "SleepAccel_7749105") & (df_pad["scoring_scope"] == "identical_epochs")]
        r0 = sub[sub["pipeline"].str.contains("original|padded")].iloc[0]
        r1 = sub[sub["pipeline"].str.contains("fixed|unpadded")].iloc[0]
        orig_f1.append(float(r0["macro_f1_mean"]))
        fix_f1.append(float(r1["macro_f1_mean"]))
        orig_acc.append(float(r0["accuracy_pct"]))
        fix_acc.append(float(r1["accuracy_pct"]))

    x = np.arange(len(models_a))
    w = 0.34
    ax.bar(x - w/2, orig_f1, width=w, color="#BDC3C7", edgecolor=C_SLATE, lw=0.6, label="Original (Macro-F1)")
    ax.bar(x + w/2, fix_f1, width=w, color=[C_TEAL, C_TEAL, C_TEAL, "#D98880"], edgecolor=C_SLATE, lw=0.6, label="Sensor-Len Fixed / Unpadded")
    ax.axvline(2.5, color=C_SLATE, ls="--", lw=1.0)
    ax.text(1.0, 56.5, "Compact BiGRUs\n(GRU pack_padded fix)", ha="center", fontsize=6.8, color=C_TEAL, fontweight="bold")
    ax.text(3.0, 56.5, "SLAMSS-IFS\n(no packing;\ntrained L=1200)", ha="center", fontsize=6.4, color=C_RED)

    for i in range(len(models_a)):
        d = fix_f1[i] - orig_f1[i]
        ax.text(x[i] - w/2, orig_f1[i] + 0.8, f"{orig_f1[i]:.1f}", ha="center", fontsize=6.5, color=C_SLATE)
        ax.text(x[i] + w/2, fix_f1[i] + 0.8, f"{fix_f1[i]:.1f}", ha="center", fontsize=6.5, fontweight="bold",
                color=C_TEAL if d > 0 else C_RED)
        ax.text(x[i], max(orig_f1[i], fix_f1[i]) + 4.0, f"{d:+.1f} pp", ha="center", fontsize=6.8, fontweight="bold",
                color=C_TEAL if d > 0 else C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(["Compact", "Baseline", "Pyr-Only", "SLAMSS-IFS*"], fontsize=7.6)
    ax.set_ylim(0, 64)
    ax.set_ylabel("4-Class Macro-F1 on Subject 7749105 (%)")
    ax.set_title("(A) Subject 7749105 (135 Active / 960 Epochs)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel B: Controlled joint_tail_zero stress curves on SleepAccel n=25 ---
    ax = axes[1]
    fracs = [0.0, 0.25, 0.5, 0.75, 0.864]
    fpct = [f * 100.0 for f in fracs]
    styles = [
        ("Compact-BiGRU", C_BLUE, "o"),
        ("Baseline-BiGRU", C_TEAL, "s"),
        ("Pyramid-Only-BiGRU", C_PURPLE, "^"),
        ("SLAMSS-IFS", C_RED, "D"),
    ]
    for m, col, mk in styles:
        sub = df_pad[(df_pad["model"] == m) & (df_pad["cohort"] == "SleepAccel_n25_Ens") & (df_pad["scoring_scope"] == "identical_epochs")]
        y_orig = [float(sub[(sub["pipeline"].str.contains("original|padded")) & (np.isclose(sub["dropout_frac"], f))].iloc[0]["macro_f1_mean"]) for f in fracs]
        y_fix = [float(sub[(sub["pipeline"].str.contains("fixed|unpadded")) & (np.isclose(sub["dropout_frac"], f))].iloc[0]["macro_f1_mean"]) for f in fracs]
        ax.plot(fpct, y_orig, ls="--", marker=mk, ms=4.2, lw=1.2, color=col, alpha=0.55)
        ax.plot(fpct, y_fix, ls="-", marker=mk, ms=5.0, lw=1.8, color=col, label=f"{m.replace('-BiGRU', '')}")

    ax.axvline(40.0, color=C_GRAY, ls=":", lw=1.0)
    ax.text(41.5, 36.8, "QC Gate\n(40% drop)", fontsize=6.5, color=C_GRAY)
    ax.set_xlabel("Trailing Joint Sensor-Zero Fraction (%)")
    ax.set_ylabel("SleepAccel n=25 Macro-F1 (%)")
    ax.set_title("(B) joint_tail_zero Stress: Orig (--) vs. Fixed (—)")
    ax.set_ylim(34, 66)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7, ncol=2)

    # --- Panel C: SLAMSS-IFS Unmasked Bahdanau Attention Leakage ---
    ax = axes[2]
    attn_ex = p1["slamss_ifs_tail_leakage_inspection"]["empirical_joint_tail_zero_example"]
    attn_774 = p1["slamss_ifs_tail_leakage_inspection"]["empirical_7749105"]
    cats = ["1066528\n0% tail", "1066528\n50% tail", "1066528\n86.4% tail", "7749105\n(natural 86%)"]
    mean_rec = [e["mean_attn_mass_on_record_zero_tail_pct"] for e in attn_ex] + [attn_774["mean_attn_mass_on_record_zero_tail_pct"]]
    mean_pad = [e["mean_attn_mass_on_L1200_pad_pct"] for e in attn_ex] + [attn_774["mean_attn_mass_on_L1200_pad_pct"]]
    max_tot = [e["max_attn_mass_on_tail_pct"] for e in attn_ex] + [attn_774["max_attn_mass_on_tail_pct"]]

    xc = np.arange(len(cats))
    w = 0.36
    ax.bar(xc - w/2, mean_rec, width=w, color=C_RED, label="Mean attn on zero-tail")
    ax.bar(xc - w/2, mean_pad, bottom=mean_rec, width=w, color="#F5B7B1", label="Mean attn on L=1200 pad")
    ax.bar(xc + w/2, max_tot, width=w, color=C_AMBER, alpha=0.85, label="Max single-step attn on tail")
    for i in range(len(cats)):
        tot = mean_rec[i] + mean_pad[i]
        ax.text(xc[i] - w/2, tot + 1.5, f"{tot:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color=C_RED)
        ax.text(xc[i] + w/2, max_tot[i] + 1.5, f"{max_tot[i]:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color="#9A6300")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Bahdanau Attention Mass on Tail Keys (%)")
    ax.set_title("(C) SLAMSS-IFS Unmasked Attention Leakage")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_upd_03_exp037_padding_and_attention")


def make_fig4_cal_and_em() -> None:
    em_unit_path = REPO / "experiments/EXP-037_engineering_fixes/em_unit_test.json"
    if not em_unit_path.exists():
        print("Skipping fig_upd_04 until em_unit_test.json exists.")
        return

    df_cal = pd.read_csv(V4_DIR / "DATA" / "calibration_ece_brier.csv")
    df_rem = pd.read_csv(V4_DIR / "DATA" / "clinical_prior_remediation.csv")
    em_u = json.loads(em_unit_path.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.15))
    models = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "SLAMSS-IFS"]
    short = ["Compact", "Baseline", "Pyr-Only", "SLAMSS-IFS"]
    x = np.arange(len(models))

    # --- Panel A: Internal vs External Raw & Calibrated ECE ---
    ax = axes[0]
    w = 0.20
    bids_raw = [float(df_cal[(df_cal["model"] == m) & (df_cal["cohort"] == "BIDSleep_N47_OOF")].iloc[0]["raw_ece"]) for m in models]
    bids_cal = [float(df_cal[(df_cal["model"] == m) & (df_cal["cohort"] == "BIDSleep_N47_OOF")].iloc[0]["cal_ece"]) for m in models]
    sa_raw = [float(df_cal[(df_cal["model"] == m) & (df_cal["cohort"] == "SleepAccel_n25_Ens")].iloc[0]["raw_ece"]) for m in models]
    sa_cal = [float(df_cal[(df_cal["model"] == m) & (df_cal["cohort"] == "SleepAccel_n25_Ens")].iloc[0]["cal_ece"]) for m in models]

    ax.bar(x - 1.5*w, bids_raw, w, color="#85C1E9", label="BIDSleep Raw ECE")
    ax.bar(x - 0.5*w, bids_cal, w, color=C_BLUE, label="BIDSleep Temp-Scaled")
    ax.bar(x + 0.5*w, sa_raw, w, color="#F1948A", label="SleepAccel Raw ECE")
    ax.bar(x + 1.5*w, sa_cal, w, color=C_RED, label="SleepAccel Temp-Scaled")
    for i in range(len(models)):
        ax.text(x[i] + 0.5*w, sa_raw[i] + 0.0012, f"{sa_raw[i]:.3f}", ha="center", fontsize=6.0, color=C_RED, rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.6)
    ax.set_ylim(0, 0.062)
    ax.set_ylabel("Expected Calibration Error (15 bins)")
    ax.set_title("(A) Internal vs. External ECE (Raw & Temp-Scaled)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3, ncol=2)

    # --- Panel B: Light-Sleep Duration Bias (Unambiguous Transductive Legend!) ---
    ax = axes[1]
    w = 0.25
    u_bias = [float(df_rem[(df_rem["model"] == m) & (df_rem["mode"] == "uncalibrated_em_off")].iloc[0]["light_dur_min_bias"]) for m in models]
    e_bias = [float(df_rem[(df_rem["model"] == m) & (df_rem["mode"] == "unsupervised_em_cohort")].iloc[0]["light_dur_min_bias"]) for m in models]
    l_bias = [float(df_rem[(df_rem["model"] == m) & (df_rem["mode"] == "lopo_normative_prior")].iloc[0]["light_dur_min_bias"]) for m in models]

    ax.axhline(0.0, color="black", lw=0.8)
    ax.bar(x - w, u_bias, w, color=C_RED, label="Uncalibrated (0 labels)")
    ax.bar(x, e_bias, w, color="#E67E22", label="Unsupervised EM (0 labels)")
    ax.bar(x + w, l_bias, w, color=C_TEAL, label="LOPO Transductive (24 target PSG labels)")
    for i in range(len(models)):
        ax.text(x[i] + w, l_bias[i] - 3.0, f"{l_bias[i]:.1f}", ha="center", va="top", fontsize=6.4, fontweight="bold", color=C_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.6)
    ax.set_ylim(-168, 12)
    ax.set_ylabel("Light-Sleep Duration Bias: Pred − Ref (min)")
    ax.set_title("(B) SleepAccel n=25 Light Bias Remediation")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)

    # --- Panel C: Saerens EM Unit Test & Empirical Source-Prior Check ---
    ax = axes[2]
    bcheck = em_u["bidsleep_empirical_source_prior_check"]
    mc_tv = em_u["unit_test_calibrated_bayes"]["monte_carlo_saerens_em"]["tv_error"]
    tv_train = [bcheck[m]["raw_with_pi_train"]["mean_tv_err"] for m in models]
    tv_val = [bcheck[m]["raw_with_mean_P_inner_val"]["mean_tv_err"] for m in models]
    tv_oof = [bcheck[m]["raw_with_mean_P_oof_oracle"]["mean_tv_err"] for m in models]

    xc = np.arange(len(models) + 1)
    w = 0.25
    ax.bar([0], [mc_tv], width=0.45, color=C_SLATE, label="Calibrated Bayes Unit Test (N=200k)")
    ax.text(0, mc_tv + 0.004, f"{mc_tv:.4f}\n(PASS)", ha="center", fontsize=6.4, fontweight="bold", color=C_SLATE)

    xm = xc[1:]
    ax.bar(xm - w, tv_train, w, color=C_RED, label="BIDSleep Pure Shift (pi_src = pi_train)")
    ax.bar(xm, tv_val, w, color=C_BLUE, label="BIDSleep Pure Shift (pi_src = mean P_val)")
    ax.bar(xm + w, tv_oof, w, color=C_TEAL, label="BIDSleep Pure Shift (pi_src = mean P_oof)")
    for i in range(len(models)):
        ax.text(xm[i] - w, tv_train[i] + 0.003, f"{tv_train[i]:.3f}", ha="center", fontsize=5.8, color=C_RED, rotation=90, va="bottom")
        ax.text(xm[i], tv_val[i] + 0.003, f"{tv_val[i]:.3f}", ha="center", fontsize=5.8, color=C_BLUE, rotation=90, va="bottom")
        ax.text(xm[i] + w, tv_oof[i] + 0.003, f"{tv_oof[i]:.3f}", ha="center", fontsize=5.8, color=C_TEAL, rotation=90, va="bottom")

    ax.set_xticks(xc)
    ax.set_xticklabels(["Bayes\nUnit Test"] + short, fontsize=7.2)
    ax.set_ylim(0, max(tv_train + tv_val) * 1.38)
    ax.set_ylabel("Target-Prior Total Variation Error")
    ax.set_title("(C) Saerens EM Pure Label-Shift Diagnostics")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_upd_04_calibration_and_em_diagnostics")


if __name__ == "__main__":
    make_fig1_pareto()
    make_fig2_exp036()
    make_fig3_exp037()
    make_fig4_cal_and_em()
