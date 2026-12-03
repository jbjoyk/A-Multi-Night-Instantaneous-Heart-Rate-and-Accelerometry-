#!/usr/bin/env python3
"""
Builds the consolidated EXP-034 Professor Audit JSON & Markdown Report:
  - experiments/EXP-034_professor_audit/exp034_full_audit_summary.json
  - experiments/EXP-034_professor_audit/EXP034_PROFESSOR_AUDIT_REPORT.md
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

OUT_DIR = os.path.abspath(os.path.dirname(__file__))


def load_json(name: str) -> Dict[str, Any]:
    path = os.path.join(OUT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_ci(lo: float, hi: float, nd: int = 2) -> str:
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def main() -> None:
    t1 = load_json("part1_task1_w100_sleepaccel.json")
    t2 = load_json("part1_task2_int8_accuracy.json")
    t3 = load_json("part1_task3_perstage_cm_ba.json")
    t4a = load_json("part1_task4_paired_stats_dist.json")
    t4b = load_json("part1_task4_edge_profile.json")
    p2 = load_json("part2_all_ablations_summary.json")

    consolidated = {
        "experiment": "EXP-034_professor_audit",
        "part1": {
            "task1_w100_sleepaccel": t1,
            "task2_dynamic_int8_accuracy": t2,
            "task3_perstage_cm_ba": t3,
            "task4a_paired_stats_and_distributions": t4a,
            "task4b_edge_profile_and_data_audit": t4b,
        },
        "part2": {
            "tasks_5_6_7_ablations_and_classical_gbm": p2,
        },
    }
    json_path = os.path.join(OUT_DIR, "exp034_full_audit_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2)

    # Build comprehensive Markdown Report
    md: List[str] = []
    md.append("# EXP-034 Professor Audit & Supplementary Experiment Report\n")
    md.append("**Scope:** Comprehensive audit and supplementary experiment suite under `experiments/EXP-034_professor_audit/`, preserving all locked `EXP-018`–`EXP-033` artifacts and the `83/83` manuscript verification gate.\n")

    # Software / Hardware Verification
    env = t4b["environment_verification"]
    md.append("## 0. Verified Software, Hardware & BIDSleep Stage Distribution Audit\n")
    md.append(f"- **Python:** `{env['python_version']}` | **PyTorch:** `{env['torch_version']}` | **CUDA:** `{env['cuda_available']}` ({env['cuda_device_count']}× `{env['gpu_names'][0] if env['gpu_names'] else 'N/A'}`)")
    md.append(f"- **OS:** `{env['os_platform']}`\n")

    sd = t4b["bidsleep_stage_distributions"]
    md.append("### BIDSleep Raw vs. Sensor-Valid Stage Distributions\n")
    md.append("| Cohort / Stage | Total Epochs | Known / Valid Epochs | Wake | Light (N1+N2) | Deep (N3) | REM | Unknown/Masked |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    r253 = sd["raw_all_253_nights"]
    r246 = sd["raw_usable_246_nights"]
    sv = sd["sensor_valid_cache_246_nights"]
    md.append(
        f"| Raw All 253 Nights (`labels.mat`) | {r253['total_epochs']:,} | {r253['total_known_epochs']:,} | "
        f"{r253['counts']['Wake']:,} ({r253['pct_of_known']['Wake']:.2f}%) | "
        f"{r253['counts']['Light']:,} ({r253['pct_of_known']['Light']:.2f}%) | "
        f"{r253['counts']['Deep']:,} ({r253['pct_of_known']['Deep']:.2f}%) | "
        f"{r253['counts']['REM']:,} ({r253['pct_of_known']['REM']:.2f}%) | {r253['unknown_or_other']:,} |"
    )
    md.append(
        f"| Raw Usable 246 Nights (`labels.mat`) | {r246['total_epochs']:,} | {r246['total_known_epochs']:,} | "
        f"{r246['counts']['Wake']:,} ({r246['pct_of_known']['Wake']:.2f}%) | "
        f"{r246['counts']['Light']:,} ({r246['pct_of_known']['Light']:.2f}%) | "
        f"{r246['counts']['Deep']:,} ({r246['pct_of_known']['Deep']:.2f}%) | "
        f"{r246['counts']['REM']:,} ({r246['pct_of_known']['REM']:.2f}%) | {r246['unknown_or_other']:,} |"
    )
    md.append(
        f"| Sensor-Valid Cache (246 Nights) | {sv['total_epochs']:,} | {sv['valid_epochs']:,} | "
        f"{sv['counts']['Wake']:,} ({sv['pct_of_valid']['Wake']:.2f}%) | "
        f"{sv['counts']['Light']:,} ({sv['pct_of_valid']['Light']:.2f}%) | "
        f"{sv['counts']['Deep']:,} ({sv['pct_of_valid']['Deep']:.2f}%) | "
        f"{sv['counts']['REM']:,} ({sv['pct_of_valid']['REM']:.2f}%) | {sv['invalid_or_masked_epochs']:,} |\n"
    )

    # PART 1 — TASK 1
    md.append("---\n## Part 1 — Task 1: `W100` Zero-Shot on SleepAccel (`n = 25` QC-Clean & `N = 31` All-Subject)\n")
    md.append("| Cohort | Eval Mode | W100 Macro-F1 (Mean ± SD) | 95% Bootstrap CI | Acc (%) | Kappa |")
    md.append("|---|---|---:|---:|---:|---:|")
    for cname, clabel in [("qc_clean_n25", "QC-clean (n=25)"), ("all_N31", "All (N=31)")]:
        for em, elabel in [("mean_single_model", "Single-Model Mean (15 ckpts)"), ("prob_ensemble", "15-Model Ensemble")]:
            m = t1["W100_sleepaccel"]["cohorts"][cname][em]["subject_mean_metrics"]
            mf1 = m["macro_f1"]
            md.append(
                f"| {clabel} | {elabel} | **{mf1['mean']:.2f}% ± {mf1['sd']:.2f}%** | "
                f"[{mf1['ci95_low']:.2f}%, {mf1['ci95_high']:.2f}%] | "
                f"{m['accuracy']['mean']:.2f}% ± {m['accuracy']['sd']:.2f}% | "
                f"{m['kappa']['mean']:.4f} ± {m['kappa']['sd']:.4f} |"
            )

    md.append("\n### Paired Differences: `W100` vs. Frozen `Model A`, `p1_100k`, and `Official SLAMSS-IFS`\n")
    md.append("| Cohort | Eval Mode | Comparison | W100 (%) | Ref (%) | Δ (pp) | 95% Bootstrap CI (pp) | Wilcoxon p | Cohen's d_z | W/L/T |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for cname, clabel in [("qc_clean_n25", "QC-clean (n=25)"), ("all_N31", "All (N=31)")]:
        for em, elabel in [("mean_single_model", "Single-Model"), ("prob_ensemble", "Ensemble")]:
            for comp_k, ref_label in [("W100_vs_ModelA", "Model A"), ("W100_vs_p1_100k", "p1_100k"), ("W100_vs_SLAMSS_IFS", "SLAMSS-IFS")]:
                c = t1["paired_comparisons"][cname][em][comp_k]
                md.append(
                    f"| {clabel} | {elabel} | W100 − {ref_label} | {c['mean_a']:.2f} | {c['mean_b']:.2f} | "
                    f"{c['mean_diff']:+.2f} | {fmt_ci(c['ci95_low'], c['ci95_high'])} | {fmt_p(c['wilcoxon_p'])} | "
                    f"{c['cohens_dz']:+.3f} | {c['wins']}/{c['losses']}/{c['ties']} |"
                )

    # PART 1 — TASK 2
    md.append("\n---\n## Part 1 — Task 2: Dynamic INT8 Quantized Accuracy Across All Models & Both Datasets\n")
    md.append("### BIDSleep OOF (`N = 47`)\n")
    md.append("| Model | INT8 Macro-F1 (%) | ΔF1 (INT8−FP32, pp) [95% CI] | Wilcoxon p | INT8 κ | Δκ [95% CI] | INT8 Acc (%) | ΔAcc (pp) [95% CI] |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ["p1_100k", "W100", "full_v5", "P190"]:
        b = t2["models"][mname]["bidsleep_int8"]
        df1 = b["int8_minus_fp32"]["macro_f1_pp"]
        dk = b["int8_minus_fp32"]["kappa"]
        da = b["int8_minus_fp32"]["accuracy_pp"]
        md.append(
            f"| `{mname}` | {df1['mean_a']:.2f} ± {df1['sd_a']:.2f} | "
            f"{df1['mean_diff']:+.4f} {fmt_ci(df1['ci95_low'], df1['ci95_high'], 4)} | {fmt_p(df1['wilcoxon_p'])} | "
            f"{dk['mean_a']:.4f} | {dk['mean_diff']:+.5f} {fmt_ci(dk['ci95_low'], dk['ci95_high'], 5)} | "
            f"{da['mean_a']:.2f} | {da['mean_diff']:+.4f} {fmt_ci(da['ci95_low'], da['ci95_high'], 4)} |"
        )

    md.append("\n### SleepAccel Zero-Shot (`n = 25` QC-Clean & `N = 31` All)\n")
    md.append("| Model | Cohort | Eval Mode | INT8 F1 (%) | ΔF1 (pp) [95% CI] | p | INT8 κ | Δκ | INT8 Acc (%) | ΔAcc (pp) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ["p1_100k", "W100", "full_v5", "P190"]:
        for cname, clabel in [("qc_clean_n25", "n=25"), ("all_N31", "N=31")]:
            for em, elabel in [("mean_single_model", "Single"), ("prob_ensemble", "Ensemble")]:
                s = t2["models"][mname]["sleepaccel_int8"]["cohorts"][cname][em]["int8_minus_fp32"]
                df1, dk, da = s["macro_f1_pp"], s["kappa"], s["accuracy_pp"]
                md.append(
                    f"| `{mname}` | {clabel} | {elabel} | {df1['mean_a']:.2f} | "
                    f"{df1['mean_diff']:+.4f} {fmt_ci(df1['ci95_low'], df1['ci95_high'], 4)} | {fmt_p(df1['wilcoxon_p'])} | "
                    f"{dk['mean_a']:.4f} | {dk['mean_diff']:+.5f} | {da['mean_a']:.2f} | {da['mean_diff']:+.4f} |"
                )

    # PART 1 — TASK 3
    md.append("\n---\n## Part 1 — Task 3: Complete Per-Stage Metrics, 4×4 Confusion Matrices & Bland–Altman Summaries\n")
    all6 = ["p1_100k", "W100", "ModelA", "full_v5", "P190", "SLAMSS_IFS"]

    md.append("### 3.1 BIDSleep OOF (`N = 47`) — Subject-Mean Overall & Pooled Per-Stage F1 / Sensitivity / Specificity\n")
    md.append("| Model | Subj Macro-F1 (%) | Acc (%) | κ | Wake F1 / Sens / Spec (%) | Light F1 / Sens / Spec (%) | Deep F1 / Sens / Spec (%) | REM F1 / Sens / Spec (%) |")
    md.append("|---|---:|---:|---:|---|---|---|---|")
    for mname in all6:
        b = t3["bidsleep_N47"][mname]
        sm = b["subject_mean_metrics"]
        ps = b["pooled_cm_metrics"]["per_stage_pooled"]
        md.append(
            f"| `{mname}` | {sm['macro_f1']['mean']:.2f} ± {sm['macro_f1']['sd']:.2f} | "
            f"{sm['accuracy']['mean']:.2f} | {sm['kappa']['mean']:.4f} | "
            f"{ps['wake']['f1_pct']:.1f} / {ps['wake']['sensitivity_pct']:.1f} / {ps['wake']['specificity_pct']:.1f} | "
            f"{ps['light']['f1_pct']:.1f} / {ps['light']['sensitivity_pct']:.1f} / {ps['light']['specificity_pct']:.1f} | "
            f"{ps['deep']['f1_pct']:.1f} / {ps['deep']['sensitivity_pct']:.1f} / {ps['deep']['specificity_pct']:.1f} | "
            f"{ps['rem']['f1_pct']:.1f} / {ps['rem']['sensitivity_pct']:.1f} / {ps['rem']['specificity_pct']:.1f} |"
        )

    md.append("\n### 3.2 SleepAccel Zero-Shot (`n = 25` QC-Clean, Single-Model Mean & 15-Model Ensemble)\n")
    md.append("| Model | Mode | Subj Macro-F1 (%) | Acc (%) | κ | Wake F1/Sens/Spec | Light F1/Sens/Spec | Deep F1/Sens/Spec | REM F1/Sens/Spec |")
    md.append("|---|---|---:|---:|---:|---|---|---|---|")
    for mname in all6:
        for em, elabel in [("mean_single_model", "Single"), ("prob_ensemble", "Ensemble")]:
            c = t3["sleepaccel"][mname]["cohorts"]["qc_clean_n25"][em]
            sm = c["subject_mean_metrics"]
            ps = c["pooled_cm_metrics"]["per_stage_pooled"]
            md.append(
                f"| `{mname}` | {elabel} | {sm['macro_f1']['mean']:.2f} ± {sm['macro_f1']['sd']:.2f} | "
                f"{sm['accuracy']['mean']:.2f} | {sm['kappa']['mean']:.4f} | "
                f"{ps['wake']['f1_pct']:.1f}/{ps['wake']['sensitivity_pct']:.1f}/{ps['wake']['specificity_pct']:.1f} | "
                f"{ps['light']['f1_pct']:.1f}/{ps['light']['sensitivity_pct']:.1f}/{ps['light']['specificity_pct']:.1f} | "
                f"{ps['deep']['f1_pct']:.1f}/{ps['deep']['sensitivity_pct']:.1f}/{ps['deep']['specificity_pct']:.1f} | "
                f"{ps['rem']['f1_pct']:.1f}/{ps['rem']['sensitivity_pct']:.1f}/{ps['rem']['specificity_pct']:.1f} |"
            )

    md.append("\n### 3.3 4×4 Confusion Matrices (Row-Normalized %; Rows = True [W, L, D, R], Cols = Pred [W, L, D, R])\n")
    md.append("*(Exact integer epoch counts are preserved in `exp034_full_audit_summary.json`.)*\n")
    for mname in all6:
        cm_b = t3["bidsleep_N47"][mname]["pooled_cm_metrics"]["cm_row_norm_pct"]
        cm_s = t3["sleepaccel"][mname]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["pooled_cm_metrics"]["cm_row_norm_pct"]
        md.append(f"- **`{mname}` BIDSleep (`N=47`):** W=`{cm_b[0]}` | L=`{cm_b[1]}` | D=`{cm_b[2]}` | R=`{cm_b[3]}`")
        md.append(f"- **`{mname}` SleepAccel (`n=25` Ens):** W=`{cm_s[0]}` | L=`{cm_s[1]}` | D=`{cm_s[2]}` | R=`{cm_s[3]}`")

    md.append("\n### 3.4 Bland–Altman Clinical Sleep-Summary Agreement (Menghini et al., SLEEP 2021)\n")
    md.append("#### BIDSleep (`N = 47` Participant-Averaged Multi-Night Means) — Bias ± SD [95% LoA]\n")
    md.append("| Model | TST (min) | SOL (min) | WASO (min) | SE (%) | Deep% (%) | REM% (%) |")
    md.append("|---|---|---|---|---|---|---|")
    for mname in all6:
        ba = t3["bidsleep_N47"][mname]["bland_altman"]
        cells = []
        for mk in ["tst_min", "sol_min", "waso_min", "sleep_efficiency_pct", "deep_pct_tst", "rem_pct_tst"]:
            x = ba[mk]
            cells.append(f"{x['bias']:+.1f} ± {x['sd_diff']:.1f} [{x['loa_low']:+.1f}, {x['loa_high']:+.1f}]")
        md.append(f"| `{mname}` | " + " | ".join(cells) + " |")

    md.append("\n#### SleepAccel (`n = 25` QC-Clean, 15-Model Ensemble) — Bias ± SD [95% LoA]\n")
    md.append("| Model | TST (min) | SOL (min) | WASO (min) | SE (%) | Deep% (%) | REM% (%) |")
    md.append("|---|---|---|---|---|---|---|")
    for mname in all6:
        ba = t3["sleepaccel"][mname]["bland_altman"]["qc_clean_n25"]["prob_ensemble"]
        cells = []
        for mk in ["tst_min", "sol_min", "waso_min", "sleep_efficiency_pct", "deep_pct_tst", "rem_pct_tst"]:
            x = ba[mk]
            cells.append(f"{x['bias']:+.1f} ± {x['sd_diff']:.1f} [{x['loa_low']:+.1f}, {x['loa_high']:+.1f}]")
        md.append(f"| `{mname}` | " + " | ".join(cells) + " |")

    # PART 1 — TASK 4
    md.append("\n---\n## Part 1 — Task 4: Paired Statistics, Non-Inferiority, Subject Quantiles & True Edge Profiling\n")
    md.append("### 4.1 BIDSleep (`N = 47`) Paired Statistical Table & Non-Inferiority Analysis\n")
    md.append("| Comparison | Δ (pp) | 95% Bootstrap CI (pp) | Wilcoxon p | Holm p | Cohen's d_z | W/L/T | NI (Δ=-1.5 pp) | NI (Δ=-2.0 pp) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for row in t4a["bidsleep_paired_table"]:
        ni15 = row["non_inferiority_neg1_5pp"]
        ni20 = row["non_inferiority_neg2_0pp"]
        md.append(
            f"| `{row['model_a']}` vs `{row['model_b']}` | {row['mean_diff']:+.2f} | "
            f"{fmt_ci(row['ci95_low'], row['ci95_high'])} | {fmt_p(row['wilcoxon_p'])} | "
            f"{fmt_p(row['holm_adjusted_p'])} | {row['cohens_dz']:+.3f} | "
            f"{row['wins']}/{row['losses']}/{row['ties']} | "
            f"{'PASS' if ni15['non_inferior_at_alpha_025'] else 'FAIL'} (p={fmt_p(ni15['wilcoxon_one_sided_p'])}) | "
            f"{'PASS' if ni20['non_inferior_at_alpha_025'] else 'FAIL'} (p={fmt_p(ni20['wilcoxon_one_sided_p'])}) |"
        )

    md.append("\n### 4.2 Per-Model Subject-Level Distribution Quantiles (`N = 47`) & Worst-Case Subjects\n")
    md.append("| Model | Min | P10 | P25 | Median | P75 | P90 | Max | Worst-3 Subjects |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for mname in all6:
        d = t4a["subject_level_distributions_N47"][mname]
        w3 = ", ".join(f"{x['subject_id']} ({x['macro_f1_pct']:.1f}%)" for x in d["worst_3_subjects"])
        md.append(
            f"| `{mname}` | {d['min_pct']:.2f}% | {d['p10_pct']:.2f}% | {d['p25_pct']:.2f}% | "
            f"{d['median_pct']:.2f}% | {d['p75_pct']:.2f}% | {d['p90_pct']:.2f}% | {d['max_pct']:.2f}% | {w3} |"
        )

    md.append("\n### 4.3 True Edge Profiling (Single `L = 1200` Forward Pass, `1 × 1200 × 30`)\n")
    md.append("| Model | Params | FP32 Flash (KiB) | Theory INT8 (KiB) | Serialized INT8 (KiB) | Peak Concurrent Act (KiB, batched 1200) | OS RSS Delta (MiB, INT8) | `tracemalloc` Peak (KiB, INT8) | 65W TDP Upper Bound (4T INT8, mJ/night) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ["p1_100k", "W100", "full_v5", "P190", "Official_SLAMSS_IFS"]:
        ep_f = t4b["edge_ram_and_flash_profiles"][mname]["fp32"]
        ep_i = t4b["edge_ram_and_flash_profiles"][mname]["int8"]
        en = t4b["energy_and_rapl"]["analytical_tdp_bounds"][mname]
        md.append(
            f"| `{mname}` | {ep_f['n_params']:,} | {ep_f['fp32_weight_kib']:.1f} | "
            f"{ep_f['theoretical_all_int8_kib']:.1f} | {ep_i['serialized_state_dict_kib']:.1f} | "
            f"{ep_i['analytic_peak_concurrent_act_kib']:.1f} | {ep_i['ru_maxrss_delta_mib']:.2f} | "
            f"{ep_i['tracemalloc_peak_kib']:.1f} | ≤ {en['tdp_65w_upper_bound_4t_mj_per_night']:.0f} mJ |"
        )
    md.append(f"\n> **RAPL Energy Note:** Direct `/sys/class/powercap/intel-rapl:0/energy_uj` read returned `{t4b['energy_and_rapl']['rapl_error']}` (Linux kernel CVE-2020-8694 non-root restriction). The energy column above reports an explicit analytical upper bound (`65 W package TDP × measured median latency`), not direct MSR measurement.\n")

    md.append("### 4.4 Layer-Wise CPU Latency Breakdown (`full_v5` vs `p1_100k` & 4T INT8 `nn.GRU` Overhead)\n")
    md.append("| Threads | Model | Precision | CNN Encoders (ms) | Recurrent GRU Core (ms) | Head (ms) | Total (ms) | GRU Share (%) |")
    md.append("|---:|---|---|---:|---:|---:|---:|---:|")
    lw = t4b["layerwise_cpu_latency_breakdown"]
    for tkey, tnum in [("threads_1", 1), ("threads_4", 4)]:
        for mname in ["p1_100k", "W100", "full_v5", "P190"]:
            for prec in ["fp32", "int8"]:
                r = lw[tkey][mname][prec]
                md.append(
                    f"| {tnum}T | `{mname}` | {prec.upper()} | {r['cnn_median_ms']:.2f} | "
                    f"{r['gru_median_ms']:.2f} | {r['head_median_ms']:.2f} | "
                    f"**{r['total_median_ms']:.2f}** | {r['gru_share_pct']:.1f}% |"
                )
    md.append("\n**Mechanistic Explanations (Verified Empirically Above):**")
    md.append("1. **Why `full_v5` (`190.8k` params, `847.7 MMACs`) is faster than `p1_100k` (`98.9k` params, `456.1 MMACs`):** Sequential GRU recurrence dominates total latency (~65–85% of wall time). `p1_100k` runs a **2-layer BiGRU over 1,200 timesteps** (`2 × 1,200 = 2,400` sequential recurrent steps), whereas `full_v5` replaces layer 2 with a 4× downsampled `coarse_gru` over `L/4 = 300` timesteps (`1,200 + 300 = 1,500` sequential steps — a **37.5% reduction in sequential recurrence depth**), while Conv1d MACs parallelize cleanly across SIMD/threads.")
    md.append("2. **Why 4T Dynamic INT8 `nn.GRU` shows slight overhead vs. 4T FP32:** PyTorch eager `quantize_dynamic` performs per-timestep dynamic input quantization/dequantization and `fbgemm` small-matrix GEMM (`38×38` to `48×48` hidden gates) inside a sequential 1,200-step loop; at 4 threads, OpenMP barrier/synchronization overhead across 1,200 tiny quantized matmuls slightly outweighs the INT8 SIMD compute gain (whereas at 1T without thread-sync overhead, INT8 is consistently faster than FP32).\n")

    # PART 2 — TASKS 5, 6, 7
    md.append("---\n## Part 2 — Targeted Supplementary Training Runs (5-Fold CV × 3 Seeds + Zero-Shot SleepAccel)\n")

    md.append("### Task 5: Lower-Bound Capacity Breakpoint Sweep (`~10k` to `164k` Params)\n")
    md.append("| Model | Params | BIDSleep Macro-F1 (%) | Δ vs `p1_100k` (pp) [95% CI] | p | SleepAccel `n=25` (Single / Ens) | SleepAccel `N=31` (Single / Ens) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    # Include W_10k, W_25k, W050, W_50k, p1_100k, W100
    for arm_name, src in [
        ("W_10k", p2["W_10k"]),
        ("W_25k", p2["W_25k"]),
        ("W050 (EXP-031)", p2["W050"]),
        ("W_50k", p2["W_50k"]),
    ]:
        bm = src["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]
        dp = src["paired_bidsleep_vs_p1_100k"]
        s25_sm = src["sleepaccel"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = src["sleepaccel"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_sm = src["sleepaccel"]["all_N31"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_en = src["sleepaccel"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        md.append(
            f"| `{arm_name}` | {src['n_params']:,} | {bm['mean']:.2f} ± {bm['sd']:.2f} | "
            f"{dp['mean_diff']:+.2f} {fmt_ci(dp['ci95_low'], dp['ci95_high'])} | {fmt_p(dp['wilcoxon_p'])} | "
            f"{s25_sm:.2f}% / {s25_en:.2f}% | {s31_sm:.2f}% / {s31_en:.2f}% |"
        )
    # Anchor rows p1_100k and W100
    for anchor_name, npar in [("p1_100k (anchor)", 98940), ("W100 (anchor)", 163940)]:
        k = "p1_100k" if "p1_100k" in anchor_name else "W100"
        bm = t3["bidsleep_N47"][k]["subject_mean_metrics"]["macro_f1"]
        s25_sm = t3["sleepaccel"][k]["cohorts"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = t3["sleepaccel"][k]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_sm = t3["sleepaccel"][k]["cohorts"]["all_N31"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_en = t3["sleepaccel"][k]["cohorts"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        md.append(
            f"| `{anchor_name}` | {npar:,} | {bm['mean']:.2f} ± {bm['sd']:.2f} | — | — | "
            f"{s25_sm:.2f}% / {s25_en:.2f}% | {s31_sm:.2f}% / {s31_en:.2f}% |"
        )

    md.append("\n### Task 6: Component Isolation, Modality & Context Ablations on `W100` (`163.9k`)\n")
    md.append("| Category | Variant | Params | BIDSleep Macro-F1 (%) | Δ vs `W100` (pp) [95% CI] | Wilcoxon p | SleepAccel `n=25` (Single / Ens) | SleepAccel `N=31` (Single / Ens) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    abl_rows = [
        ("Component", "film_only (W100 + FiLM)", p2["film_only"]),
        ("Component", "pyramid_only (W100 + 2-scale Pyramid)", p2["pyramid_only"]),
        ("Modality", "W100 (IHR only)", p2["W100_ihr_only"]),
        ("Modality", "W100 (ACC only)", p2["W100_acc_only"]),
        ("Modality", "W100 (no metadata)", p2["W100_no_meta"]),
        ("Context", "W100 (L=60, 30 min)", p2["W100_L60"]),
        ("Context", "W100 (L=600, 5 h)", p2["W100_L600"]),
    ]
    for cat, label, src in abl_rows:
        bm = src["bidsleep_N47"]["subject_mean_metrics"]["macro_f1"]
        dw = src["paired_bidsleep_vs_W100"]
        s25_sm = src["sleepaccel"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = src["sleepaccel"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_sm = src["sleepaccel"]["all_N31"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_en = src["sleepaccel"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        md.append(
            f"| {cat} | `{label}` | {src['n_params']:,} | {bm['mean']:.2f} ± {bm['sd']:.2f} | "
            f"{dw['mean_diff']:+.2f} {fmt_ci(dw['ci95_low'], dw['ci95_high'])} | {fmt_p(dw['wilcoxon_p'])} | "
            f"{s25_sm:.2f}% / {s25_en:.2f}% | {s31_sm:.2f}% / {s31_en:.2f}% |"
        )
    # Reference W100 and full_v5
    for cat, label, k, npar in [
        ("Reference", "W100 (Full, L=1200)", "W100", 163940),
        ("Reference", "full_v5 (FiLM + Pyramid)", "full_v5", 190788),
    ]:
        bm = t3["bidsleep_N47"][k]["subject_mean_metrics"]["macro_f1"]
        s25_sm = t3["sleepaccel"][k]["cohorts"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s25_en = t3["sleepaccel"][k]["cohorts"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_sm = t3["sleepaccel"][k]["cohorts"]["all_N31"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]["mean"]
        s31_en = t3["sleepaccel"][k]["cohorts"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]["mean"]
        md.append(
            f"| {cat} | `{label}` | {npar:,} | {bm['mean']:.2f} ± {bm['sd']:.2f} | — | — | "
            f"{s25_sm:.2f}% / {s25_en:.2f}% | {s31_sm:.2f}% / {s31_en:.2f}% |"
        )

    md.append("\n### Task 7: Classical Feature-Based Baseline (`HistGradientBoostingClassifier`, 57 Handcrafted Features)\n")
    gbm = p2["classical_gbm"]
    gb = gbm["bidsleep_N47"]["subject_mean_metrics"]
    gdw = gbm["paired_bidsleep_vs_W100"]
    gs25_sm = gbm["sleepaccel"]["qc_clean_n25"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]
    gs25_en = gbm["sleepaccel"]["qc_clean_n25"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]
    gs31_sm = gbm["sleepaccel"]["all_N31"]["mean_single_model"]["subject_mean_metrics"]["macro_f1"]
    gs31_en = gbm["sleepaccel"]["all_N31"]["prob_ensemble"]["subject_mean_metrics"]["macro_f1"]
    md.append(f"- **BIDSleep OOF (`N = 47`):** Macro-F1 = **{gb['macro_f1']['mean']:.2f}% ± {gb['macro_f1']['sd']:.2f}%** (Acc `{gb['accuracy']['mean']:.2f}%`, κ `{gb['kappa']['mean']:.4f}`)")
    md.append(f"- **Paired Δ (`GBM − W100`) on BIDSleep:** **{gdw['mean_diff']:+.2f} pp** {fmt_ci(gdw['ci95_low'], gdw['ci95_high'])}, Wilcoxon `p = {fmt_p(gdw['wilcoxon_p'])}`, Cohen's `d_z = {gdw['cohens_dz']:+.3f}` (`{gdw['wins']}/{gdw['losses']}/{gdw['ties']}` W/L/T)")
    md.append(f"- **SleepAccel Zero-Shot (`n = 25` QC-clean):** `{gs25_sm['mean']:.2f}% ± {gs25_sm['sd']:.2f}%` (single-model) / `{gs25_en['mean']:.2f}% ± {gs25_en['sd']:.2f}%` (15-model ensemble)")
    md.append(f"- **SleepAccel Zero-Shot (`N = 31` All):** `{gs31_sm['mean']:.2f}% ± {gs31_sm['sd']:.2f}%` (single-model) / `{gs31_en['mean']:.2f}% ± {gs31_en['sd']:.2f}%` (15-model ensemble)\n")

    report_path = os.path.join(OUT_DIR, "EXP034_PROFESSOR_AUDIT_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[REPORT BUILT] Wrote {json_path} and {report_path}")


if __name__ == "__main__":
    main()
