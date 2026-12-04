# EXP-034 Evaluation-Only Reconciliation & Missing Outputs Audit

**Provenance:** Generated strictly from existing checkpoints and verified JSONs (`reconciliation_metrics.json`, `exp034_full_audit_summary.json`) with **zero model retraining** and **zero modifications** to locked `EXP-018`–`EXP-033` artifacts, `paper_orchestra_out/manuscript_jbhi.tex`, or `docs/verification/*`.

---
## 1. Reconciliation of the 4 Exact Discrepancies

### 1.1 Non-Inferiority Verdict vs. 95% CI (`W100 vs. SLAMSS-IFS` at `Δ = -1.50 pp`)

**Root Cause of Apparent Contradiction in `EXP034_PROFESSOR_AUDIT_REPORT.md` Section 4.1:**
- In `run_part1_eval.py`, `non_inferiority_at_alpha_025` previously required **both** (a) the two-sided 95% participant-level bootstrap CI lower bound on the **mean difference** (`-1.44 pp`) to exceed `-1.50 pp` (which **PASSED**), **and** (b) a one-sided **Wilcoxon signed-rank test** on the pseudo-median (`p = 0.0330`) to be `< 0.025` (which **FAILED** at `α = 0.025`, though it passes at `α = 0.05`).
- Mixing a mean-difference bootstrap CI with a rank-based pseudo-median test caused `W100 vs. SLAMSS-IFS` (`95% CI [-1.44, +0.09]`) to display `FAIL (p = 0.0330)` even though its 95% CI lower bound lay strictly above `-1.50 pp`.

**Standardized Post-Hoc / Exploratory Non-Inferiority Rule:**
- We standardize on **one-sided `α = 0.025` via the two-sided 95% participant-level bootstrap CI on the paired mean difference (`10,000` resamples, `seed = 42`)** — matching the primary mean-difference estimand used throughout the manuscript — with `NI_MARGIN = -1.50 pp` and `-2.00 pp` explicitly labeled as **post-hoc / exploratory pragmatic engineering margins** (justified as `< 1.5–2.0 pp` Macro-F1 trade-off for a `33×–55×` parameter reduction). Sensitivity p-values from one-sided bootstrap, one-sided paired t-test, and one-sided Wilcoxon signed-rank are reported alongside for complete transparency:

| Comparison | Mean Δ (pp) | 95% Boot CI (pp) | Margin Δ | Boot 1s p | t-test 1s p | Wilcoxon 1s p | **Standardized NI (α=0.025, Boot CI)** | Wilcoxon (α=0.025 / 0.05) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `p1_100k_vs_SLAMSS_IFS` | -0.69 | [-1.57, +0.15] | -1.50 pp | 0.0351 | 0.0377 | 0.0338 | **FAIL** | FAIL / PASS |
| `p1_100k_vs_SLAMSS_IFS` | -0.69 | [-1.57, +0.15] | -2.00 pp | 0.0021 | 0.0025 | 0.0014 | **PASS** | PASS / PASS |
| `W100_vs_SLAMSS_IFS` | -0.69 | [-1.44, +0.09] | -1.50 pp | 0.0175 | 0.0226 | 0.0330 | **PASS** | FAIL / PASS |
| `W100_vs_SLAMSS_IFS` | -0.69 | [-1.44, +0.09] | -2.00 pp | 0.0005 | 0.0009 | 0.0009 | **PASS** | PASS / PASS |
| `W100_vs_ModelA` | +1.89 | [+1.23, +2.56] | -1.50 pp | 0.00e+00 | 2.20e-13 | 4.55e-12 | **PASS** | PASS / PASS |
| `W100_vs_ModelA` | +1.89 | [+1.23, +2.56] | -2.00 pp | 0.00e+00 | 2.33e-15 | 2.34e-13 | **PASS** | PASS / PASS |
| `full_v5_vs_P190` | +0.14 | [-0.34, +0.61] | -1.50 pp | 0.00e+00 | 1.23e-08 | 7.65e-09 | **PASS** | PASS / PASS |
| `full_v5_vs_P190` | +0.14 | [-0.34, +0.61] | -2.00 pp | 0.00e+00 | 1.18e-11 | 3.63e-10 | **PASS** | PASS / PASS |

> **Resolution:** Under the standardized `α = 0.025` bootstrap-CI rule, **`W100 vs. SLAMSS-IFS` PASSES** non-inferiority at both `Δ = -1.50 pp` (`ci95_low = -1.44 > -1.50`, `p_boot = 0.0175`) and `Δ = -2.00 pp` (`p_boot = 0.0005`), whereas **`p1_100k vs. SLAMSS-IFS` FAILS** at `-1.50 pp` (`ci95_low = -1.57 < -1.50`, `p_boot = 0.0351`) and **PASSES** at `-2.00 pp` (`p_boot = 0.0021`). Note that under rank-based Wilcoxon at `α = 0.025`, `W100` is borderline (`p = 0.0330`, PASS at `α = 0.05`).

### 1.2 Serialized INT8 Flash Size (`182.00–375.16 KiB` vs. `210.0–404.0 KiB`)

**Root Cause:** `EXP-030`/`EXP-031` (`profile_single_arm_cpu` in `analyze_exp031_confirmatory.py`) reported **raw in-memory mixed-precision weight bytes** (`quantizable_Linear_GRU × 1 B + fp32_Conv_Norm × 4 B`), whereas `EXP-034` Section 4.3 reported the **`torch.save()` serialized `.pt` archive size**, which adds **`+28.0 to +31.8 KiB`** of ZIP container directory headers, Python pickle bytecode, per-tensor INT8 scale/zero-point metadata, and `fbgemm` packed-weight descriptors. This exact `+28.8 KiB` archive overhead pushed `P190` from **`375.16 KiB`** (strictly `< 400 KiB` under `EXP-031` Section 9 raw weight gate) to **`404.0 KiB`** on disk:

| Model | Total Params | Quantized (`Linear`+`GRU`) | FP32 (`Conv1d`+Norm) | Theory All-INT8 (KiB) | **Raw Mixed-INT8 Payload (KiB)** | **`torch.save()` Serialized `.pt` (KiB)** | Zip/Metadata Overhead (KiB) | `< 400 KiB` Raw / `.pt` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `p1_100k` | 98,940 | 69,796 | 29,144 | 96.62 | **182.00** | **210.01** | +28.01 | YES / YES |
| `W100` | 163,940 | 112,804 | 51,136 | 160.10 | **309.91** | **339.20** | +29.29 | YES / YES |
| `full_v5` | 190,788 | 131,332 | 59,456 | 186.32 | **360.50** | **392.31** | +31.80 | YES / YES |
| `P190` | 190,940 | 126,532 | 64,408 | 186.46 | **375.16** | **404.01** | +28.85 | YES / NO |
| `Official_SLAMSS_IFS` | 5,465,768 | 474,504 | 4,991,264 | 5337.66 | **19960.51** | **20005.65** | +45.15 | NO / NO |

### 1.3 `full_v5` SleepAccel (`61.18%/62.78%` vs. `61.78%/63.51%`) & BIDSleep `± SD` Shifts

- **`full_v5` SleepAccel (`n = 25` QC-clean, `em_off`):** The locked authoritative `experiments/EXP-029/full_v5_sleepaccel_summary.json` is **`61.7754%` (`61.78%`) single-model / `63.5126%` (`63.51%`) ensemble** (`em_on`: `59.73% / 61.30%`). `EXP-034` reproduced `61.78% / 63.51%` identically. The `61.18% / 62.78%` values in `report (1).pdf` Table 2 do not exist in any locked repository artifact and were stale/unverified draft numbers.
- **BIDSleep `± SD` shifts (`p1_100k ± 7.12%` vs. `± 7.57%`; `SLAMSS-IFS ± 6.91%` vs. `± 6.73%`):** Verified directly against locked CSVs (`experiments/EXP-030/p1_100k_subject_metrics.csv` and `experiments/EXP-021/slamss_ifs_matched_subject_metrics.csv`):
  - `p1_100k` (`N = 47` seed-averaged): `66.67% ± 7.57%` (`ddof=1`; `± 7.49%` `ddof=0`). `± 7.12%` in `report (1).pdf` matches neither `ddof=1`, `ddof=0`, nor pooled 141-row SD (it appears to have been copied/confused with `W100`'s `± 7.11%`).
  - `SLAMSS-IFS`: `N = 47` seed-averaged SD is **`± 6.73%`** (`ddof=1`; `± 6.65%` `ddof=0`), while pooled 141 subject-seed rows SD is `± 6.87%` (`ddof=1`; `± 6.84%` `ddof=0`). Neither is `± 6.91%`, confirming `report (1).pdf` Table 2 contained stale draft SDs.

### 1.4 CPU Latency Shift & Warm-Boosted Layer-Wise Breakdown (Including `Official_SLAMSS_IFS`)

**Root Cause of Section 4.4 Shift:** `EXP-031` (`interleaved_cpu_latency.json`) used 30 warmup + 200 interleaved round-robin end-to-end passes with boosted CPU clocks (`p1_100k` 1T FP32 `50.03 ms`, `W100` `57.36 ms`, `SLAMSS-IFS` `3,735.91 ms`). `EXP-034` Section 4.4 ran only 10 cold warmup passes under Linux `powersave` governor with 4 per-layer `perf_counter()` splits, leaving Ryzen 7 7700 clocks unboosted during `W100` (`79.15 ms`).

Re-measuring with explicit 1.5 s CPU frequency-boost warmup + 30 warmup + 100 timed passes reconciles every model within ~2–6% of `EXP-031` AND adds **`Official_SLAMSS_IFS`** (`cnn` encoder + `s2s` Seq2Seq GRU decoder):

| Threads | Model | Precision | E2E Median (ms) | CNN Encoder (ms) | Recurrent Core (ms) | Head (ms) | Recurrent Share (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1T | `p1_100k` | FP32 | **47.01** | 13.78 | 32.59 | 0.26 | 69.9% |
| 1T | `p1_100k` | INT8 | **46.01** | 14.48 | 30.97 | 0.41 | 67.5% |
| 1T | `W100` | FP32 | **55.75** | 20.52 | 34.71 | 0.38 | 62.4% |
| 1T | `W100` | INT8 | **51.74** | 20.28 | 31.19 | 0.38 | 60.1% |
| 1T | `full_v5` | FP32 | **46.84** | 22.68 | 22.95 | 0.32 | 49.9% |
| 1T | `full_v5` | INT8 | **44.54** | 22.79 | 20.29 | 0.29 | 46.8% |
| 1T | `P190` | FP32 | **63.40** | 27.41 | 35.48 | 0.38 | 56.1% |
| 1T | `P190` | INT8 | **59.46** | 27.50 | 31.70 | 0.40 | 53.2% |
| 1T | `Official_SLAMSS_IFS` | FP32 | **3698.31** | 1831.44 | 1865.49 | 0.00 | 50.5% |
| 1T | `Official_SLAMSS_IFS` | INT8 | **3287.86** | 1654.43 | 1631.60 | 0.00 | 49.7% |
| 4T | `p1_100k` | FP32 | **38.39** | 4.82 | 33.15 | 0.17 | 86.9% |
| 4T | `p1_100k` | INT8 | **40.90** | 5.26 | 35.42 | 0.28 | 86.5% |
| 4T | `W100` | FP32 | **41.84** | 7.19 | 34.27 | 0.29 | 82.1% |
| 4T | `W100` | INT8 | **42.33** | 6.87 | 35.19 | 0.27 | 83.1% |
| 4T | `full_v5` | FP32 | **32.08** | 8.40 | 21.99 | 0.22 | 71.8% |
| 4T | `full_v5` | INT8 | **33.71** | 8.52 | 23.59 | 0.19 | 73.0% |
| 4T | `P190` | FP32 | **44.73** | 9.71 | 34.27 | 0.29 | 77.4% |
| 4T | `P190` | INT8 | **45.32** | 9.52 | 35.58 | 0.24 | 78.5% |
| 4T | `Official_SLAMSS_IFS` | FP32 | **3230.76** | 1730.82 | 1520.84 | 0.00 | 46.8% |
| 4T | `Official_SLAMSS_IFS` | INT8 | **3397.77** | 1830.18 | 1561.91 | 0.00 | 46.0% |

---
## 2. Missing Outputs from Advisor Review

### 2.1 SleepAccel QC-Clean (`n = 25`) with Participant-Level 95% Bootstrap CIs (All 6 Models)

| Model | Mode | Macro-F1 (Mean ± SD) | **95% Bootstrap CI** | Acc (%) [95% CI] | κ [95% CI] |
|---|---|---:|---:|---:|---:|
| `p1_100k` | Single | 60.88% ± 8.38% | [57.57%, 64.04%] | 65.98% [63.75%, 68.36%] | 0.4819 [0.4458, 0.5187] |
| `p1_100k` | Ensemble | 62.51% ± 8.75% | [59.06%, 65.81%] | 67.52% [65.24%, 69.97%] | 0.5027 [0.4663, 0.5407] |
| `W100` | Single | 61.23% ± 8.10% | [58.07%, 64.28%] | 66.65% [64.56%, 68.83%] | 0.4879 [0.4537, 0.5226] |
| `W100` | Ensemble | 62.93% ± 8.53% | [59.59%, 66.15%] | 67.94% [65.76%, 70.22%] | 0.5048 [0.4699, 0.5411] |
| `ModelA` | Single | 60.51% ± 8.26% | [57.22%, 63.63%] | 65.54% [63.41%, 67.82%] | 0.4792 [0.4444, 0.5149] |
| `ModelA` | Ensemble | 62.94% ± 9.07% | [59.36%, 66.34%] | 68.04% [65.77%, 70.48%] | 0.5122 [0.4756, 0.5503] |
| `full_v5` | Single | 61.78% ± 8.64% | [58.35%, 65.04%] | 67.68% [65.46%, 69.91%] | 0.4987 [0.4620, 0.5350] |
| `full_v5` | Ensemble | 63.51% ± 9.17% | [59.94%, 67.00%] | 69.30% [66.87%, 71.76%] | 0.5205 [0.4806, 0.5605] |
| `P190` | Single | 61.52% ± 8.18% | [58.28%, 64.57%] | 66.97% [64.63%, 69.33%] | 0.4942 [0.4585, 0.5304] |
| `P190` | Ensemble | 63.42% ± 8.56% | [60.08%, 66.62%] | 68.65% [66.16%, 71.16%] | 0.5170 [0.4785, 0.5559] |
| `SLAMSS_IFS` | Single | 61.08% ± 7.64% | [57.98%, 63.92%] | 67.27% [65.09%, 69.36%] | 0.4919 [0.4594, 0.5224] |
| `SLAMSS_IFS` | Ensemble | 62.79% ± 7.99% | [59.58%, 65.80%] | 69.23% [66.95%, 71.36%] | 0.5202 [0.4871, 0.5519] |

### 2.2 Complete SleepAccel All-Subject (`N = 31`) FP32 Table (All 6 Models)

| Model | Mode | Macro-F1 ± SD [95% CI] | Acc (%) | κ | Wake F1/Sens/Spec | Light F1/Sens/Spec | Deep F1/Sens/Spec | REM F1/Sens/Spec |
|---|---|---:|---:|---:|---|---|---|---|
| `p1_100k` | Single | 61.10 ± 11.07 [57.02, 64.79] | 65.82 | 0.4915 | 59.6/50.4/98.2 | 68.2/57.9/84.4 | 60.1/79.6/87.6 | 69.5/87.6/81.7 |
| `p1_100k` | Ensemble | 62.51 ± 12.00 [58.01, 66.44] | 67.13 | 0.5105 | 61.8/51.9/98.5 | 69.6/59.4/85.3 | 61.8/81.4/88.1 | 70.7/88.8/82.3 |
| `W100` | Single | 61.58 ± 10.48 [57.76, 65.15] | 66.71 | 0.4988 | 59.3/50.0/98.2 | 68.9/58.9/84.2 | 62.1/78.2/89.3 | 69.4/89.0/80.8 |
| `W100` | Ensemble | 63.43 ± 10.60 [59.61, 67.09] | 68.29 | 0.5192 | 62.2/51.8/98.6 | 70.1/60.2/84.9 | 63.9/80.1/89.7 | 70.3/90.0/81.3 |
| `ModelA` | Single | 60.65 ± 9.82 [57.11, 63.95] | 65.48 | 0.4864 | 58.7/49.9/98.1 | 67.3/56.7/84.5 | 60.1/83.6/86.3 | 69.3/85.8/82.5 |
| `ModelA` | Ensemble | 62.94 ± 10.10 [59.30, 66.31] | 67.96 | 0.5181 | 61.3/51.8/98.4 | 69.8/59.6/85.6 | 62.7/86.0/87.2 | 71.3/87.3/83.8 |
| `full_v5` | Single | 62.30 ± 10.66 [58.39, 65.87] | 67.85 | 0.5107 | 58.3/48.1/98.4 | 70.7/61.9/82.7 | 61.7/79.2/88.7 | 70.6/86.4/83.5 |
| `full_v5` | Ensemble | 64.21 ± 10.84 [60.31, 67.86] | 69.72 | 0.5354 | 60.2/49.6/98.6 | 72.3/63.9/83.4 | 64.0/81.2/89.5 | 72.0/87.5/84.3 |
| `P190` | Single | 61.77 ± 10.85 [57.79, 65.41] | 67.07 | 0.5044 | 59.2/52.4/97.7 | 69.6/59.9/84.1 | 62.2/78.4/89.3 | 69.6/87.3/82.0 |
| `P190` | Ensemble | 63.94 ± 11.70 [59.58, 67.83] | 68.93 | 0.5310 | 61.8/53.8/98.1 | 71.3/61.7/85.1 | 64.2/80.5/89.8 | 71.3/89.2/82.7 |
| `SLAMSS_IFS` | Single | 61.82 ± 9.00 [58.58, 64.87] | 68.16 | 0.5092 | 55.7/45.8/98.2 | 71.1/62.9/81.6 | 62.0/81.9/88.1 | 69.5/82.0/84.7 |
| `SLAMSS_IFS` | Ensemble | 63.60 ± 8.87 [60.44, 66.64] | 70.17 | 0.5377 | 57.4/46.4/98.6 | 72.9/64.6/83.3 | 62.6/83.3/88.0 | 72.5/85.1/85.9 |

### 2.3 Extended Bland–Altman Metrics: REM Latency & Stage Durations in Minutes (Menghini et al., SLEEP 2021)

Publication-ready Bland–Altman figures (`PNG` 300 DPI + `SVG`) are saved in `experiments/EXP-034_professor_audit/figures/` (`fig_ba_bidsleep_core6`, `fig_ba_sleepaccel_core6`, `fig_ba_bidsleep_remlat_durations`, `fig_ba_sleepaccel_remlat_durations`).

#### BIDSleep (`N = 47` Participant-Averaged Multi-Night Means) — Bias ± SD [95% LoA] (min)

| Model | REM Latency (min) | Wake (min) | Light (min) | Deep (min) | REM (min) |
|---|---|---|---|---|---|
| `p1_100k` | +2.4 ± 26.1 [-48.8, +53.6] | -6.5 ± 14.8 [-35.4, +22.5] | +1.1 ± 28.8 [-55.3, +57.6] | -0.8 ± 25.0 [-49.7, +48.2] | +6.1 ± 32.0 [-56.7, +68.9] |
| `W100` | +1.2 ± 23.2 [-44.3, +46.6] | -6.6 ± 15.1 [-36.1, +23.0] | +3.1 ± 29.6 [-54.9, +61.1] | -2.1 ± 23.0 [-47.2, +43.0] | +5.6 ± 31.1 [-55.3, +66.5] |
| `ModelA` | +15.6 ± 27.4 [-38.0, +69.3] | -2.6 ± 19.2 [-40.1, +35.0] | -0.0 ± 29.5 [-57.8, +57.7] | +10.5 ± 27.5 [-43.4, +64.4] | -7.9 ± 30.7 [-68.1, +52.3] |
| `full_v5` | -0.3 ± 21.2 [-41.8, +41.3] | -8.7 ± 14.3 [-36.8, +19.4] | +10.7 ± 29.2 [-46.6, +68.0] | -4.9 ± 23.5 [-50.9, +41.1] | +2.9 ± 27.2 [-50.5, +56.3] |
| `P190` | +2.7 ± 23.6 [-43.5, +48.9] | -4.8 ± 15.0 [-34.1, +24.6] | +4.6 ± 28.3 [-50.9, +60.1] | -3.4 ± 23.0 [-48.6, +41.7] | +3.6 ± 30.3 [-55.7, +62.9] |
| `SLAMSS_IFS` | +7.1 ± 29.8 [-51.3, +65.4] | -9.7 ± 14.5 [-38.0, +18.7] | +15.7 ± 34.9 [-52.7, +84.2] | +0.9 ± 22.1 [-42.4, +44.2] | -7.0 ± 28.0 [-61.8, +47.8] |

#### SleepAccel (`n = 25` QC-Clean, 15-Model Ensemble) — Bias ± SD [95% LoA] (min)

| Model | REM Latency (min) | Wake (min) | Light (min) | Deep (min) | REM (min) |
|---|---|---|---|---|---|
| `p1_100k` | -12.8 ± 53.1 [-116.9, +91.3] | -12.7 ± 16.6 [-45.1, +19.8] | -76.7 ± 34.9 [-145.2, -8.2] | +38.4 ± 27.3 [-15.1, +92.0] | +50.9 ± 32.4 [-12.6, +114.5] |
| `W100` | -17.9 ± 44.5 [-105.2, +69.4] | -13.1 ± 17.3 [-47.0, +20.8] | -73.6 ± 34.6 [-141.5, -5.8] | +30.4 ± 26.8 [-22.0, +82.8] | +56.3 ± 34.6 [-11.5, +124.2] |
| `ModelA` | -9.2 ± 49.7 [-106.6, +88.1] | -12.2 ± 18.1 [-47.6, +23.2] | -77.2 ± 39.1 [-153.9, -0.5] | +44.4 ± 27.7 [-10.0, +98.8] | +45.0 ± 38.5 [-30.4, +120.4] |
| `full_v5` | -17.2 ± 56.8 [-128.5, +94.1] | -14.2 ± 18.0 [-49.4, +21.1] | -62.1 ± 38.0 [-136.5, +12.3] | +33.6 ± 25.9 [-17.3, +84.4] | +42.7 ± 35.0 [-26.0, +111.4] |
| `P190` | -22.4 ± 51.1 [-122.6, +77.8] | -10.1 ± 18.1 [-45.6, +25.3] | -71.9 ± 37.7 [-145.9, +2.1] | +31.1 ± 28.2 [-24.1, +86.4] | +50.9 ± 36.4 [-20.4, +122.2] |
| `SLAMSS_IFS` | -19.6 ± 56.7 [-130.7, +91.6] | -15.7 ± 18.1 [-51.3, +19.8] | -58.5 ± 42.0 [-140.8, +23.8] | +39.4 ± 27.3 [-14.0, +92.8] | +34.8 ± 39.1 [-41.8, +111.4] |

### 2.4 BIDSleep Variance Decomposition (Subject vs. Fold vs. Seed SD)

| Model | Mean Macro-F1 (%) | **Subject-Level SD (`N=47`, pp)** | **Fold-Level SD (`5` folds, pp)** | **Seed-Level SD (`3` seeds, pp)** | Within-Subject Seed SD (pp) | Pooled 141-Row SD (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `p1_100k` | 66.67 | **7.57** | **3.89** | **0.18** | 1.60 | 7.66 |
| `W100` | 66.68 | **7.11** | **3.32** | **0.29** | 1.56 | 7.21 |
| `ModelA` | 64.79 | **7.45** | **3.79** | **0.65** | 2.58 | 7.82 |
| `full_v5` | 66.74 | **6.81** | **3.28** | **0.32** | 1.50 | 6.91 |
| `P190` | 66.60 | **6.85** | **3.43** | **0.27** | 1.52 | 6.97 |
| `SLAMSS_IFS` | 67.37 | **6.73** | **2.91** | **0.50** | 1.56 | 6.87 |

> **Key Insight:** Optimization seed variance is negligible (`0.18–0.65 pp`), fold-level variance is moderate (`2.91–3.89 pp`), and between-subject physiological heterogeneity (`6.73–7.57 pp`) dominates total variance.

### 2.5 Table 1 Stage-Swap Audit (`12.8% Wake / 24.1% REM`)

- **Participant-averaged raw `labels.mat` (all 253 nights, `N = 47`):** Wake **`10.97%`** (±4.70%), Light **`44.51%`** (±5.84%), Deep **`18.55%`** (±5.43%), REM **`25.97%`** (±5.19%).
- **Participant-averaged raw `labels.mat` (usable 246 nights, `N = 47`):** Wake **`10.96%`**, Light **`44.39%`**, Deep **`18.63%`**, REM **`26.02%`**.
- **Verdict:** CONFIRMED COPY/TRANSCRIPTION ERROR (+2.0 pp Wake / -2.0 pp REM swap relative to sensor-valid cache 10.83%/44.20%/18.91%/26.06%; already guarded by EF-03 HARD_FAIL in docs/verification/claim_registry.yaml).

### 2.6 `SleepAccel n = 25` QC-Clean Exclusion Rule Provenance

- **Pre-registration Spec:** `docs/designs/exp027_exp028_sleepaccel_external_validation.md` locked at git commit `c4947de9502de1d413674daa8d3dc580ec107821` on **`2026-11-22 23:14:01 +0600`**.
- **Inference Execution Commit:** `bfdfae4386d69412372a54e238e6ccaf68fb29ca` on **`2026-11-23 00:49:00 +0600`** (**95 minutes after** QC rule lock, strictly predating model predictions).
- **Objective Pre-Inference Rule:** `n_epochs >= 600 (>= 5 hours) AND usable_frac >= 0.60 (identical to BIDSleep QC thresholds, applied strictly prior to inference)` (`25/31` passed, `6` excluded):
  - Subject `3509524`: short recording (417 < 600 epochs)
  - Subject `4018081`: short recording (510 < 600 epochs)
  - Subject `46343`: short recording (567 < 600 epochs)
  - Subject `5132496`: short recording (465 < 600 epochs)
  - Subject `759667`: short recording (475 < 600 epochs)
  - Subject `7749105`: low usable signal (12.4% < 60%; motion cov 13.6%)


### 2.7 Full 5-Model FP32 vs. Dynamic INT8 Comparison (`p1_100k`, `W100`, `full_v5`, `P190`, `SLAMSS-IFS`)

All five architectures were evaluated across all 15 checkpoints (`5 folds × 3 seeds: 42, 123, 2024`) under PyTorch Dynamic INT8 (`torch.ao.quantization.quantize_dynamic(..., {nn.Linear, nn.GRU}, dtype=torch.qint8)`, `fbgemm` backend; `run_part1_eval.py` for compact models, `run_slamss_int8_eval.py` for `Official SLAMSS-IFS` with `0.00e+00` FP32 parity gate). Deltas are paired subject-level `INT8 − FP32` with 10,000-resample participant bootstrap 95% CIs (`seed=42`) and two-sided Wilcoxon `p`.

| Model | BIDSleep FP32 F1 | BIDSleep INT8 F1 | BIDSleep $\Delta$F1 (pp) [95% CI] ($p$) | BIDSleep $\Delta$Acc (pp) | BIDSleep $\Delta\kappa$ | SA $n=25$ Single $\Delta$F1 (pp) ($p$) | SA $n=25$ Ens $\Delta$F1 (pp) ($p$) | SA $N=31$ Single $\Delta$F1 (pp) ($p$) | SA $N=31$ Ens $\Delta$F1 (pp) ($p$) |
|---|---:|---:|---|---:|---:|---|---|---|---|
| `p1_100k` | 66.67% | 66.66% | -0.0110 [-0.0478, +0.0246] (p=0.6787) | -0.0150 | -0.00014 | -0.0341 (p=0.0588) | -0.0102 (p=0.9176) | -0.0235 (p=0.2094) | -0.0283 (p=0.4997) |
| `W100` | 66.68% | 66.68% | +0.0027 [-0.0312, +0.0359] (p=0.8298) | +0.0033 | +0.00002 | -0.0699 (p=0.0010) | -0.0330 (p=0.3341) | -0.0623 (p=0.0006) | -0.0149 (p=0.5755) |
| `full_v5` | 66.74% | 66.73% | -0.0118 [-0.0471, +0.0228] (p=0.8958) | -0.0100 | -0.00018 | +0.0219 (p=0.1730) | +0.0486 (p=0.0352) | +0.0171 (p=0.3570) | +0.0514 (p=0.0400) |
| `P190` | 66.60% | 66.62% | +0.0232 [+0.0008, +0.0467] (p=0.0817) | +0.0091 | +0.00033 | -0.0514 (p=0.0004) | -0.0195 (p=0.4204) | -0.0569 (p=0.0003) | -0.0539 (p=0.0830) |
| `SLAMSS_IFS` | 67.37% | 67.39% | +0.0177 [-0.0065, +0.0425] (p=0.1070) | +0.0152 | -0.00009 | +0.0266 (p=0.0851) | +0.0323 (p=0.4654) | +0.0425 (p=0.0167) | +0.0003 (p=0.8476) |

> **Note:** For `Official SLAMSS-IFS`, Dynamic INT8 also preserves SleepAccel Cohen's $\kappa$ within $|\Delta\kappa| \le 0.0007$ (`n=25` Single/Ens: `+0.00033` / `+0.00054`, `p = 0.1409` / `0.2735`; `N=31` Single/Ens: `+0.00069` / `+0.00004`, `p = 0.0187` / `0.7366`). However, because `quantize_dynamic` leaves `91.3%` (`4.99M` `Conv1d`/Norm parameters) in FP32, `SLAMSS-IFS` compresses by only `-6.5%` (`21,350.66 KiB` FP32 → `19,960.51 KiB` mixed FP32/INT8).
