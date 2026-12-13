# Model Capacity Breakpoint Analysis

**Audit Scope:** Independent reproduction of the architectural width sweep from `10,124` to `5,465,768` parameters (`540×` range) across `BIDSleep` (`N = 47`, 5-fold CV × 3 seeds) and external `SleepAccel` (`n = 25` QC-clean and `N = 31` all-subject, 15-model probability ensemble).  
**Primary Sources:** [`audit_inventory.json`](../scripts/audit_inventory.json), [`BOOTSTRAP_RESULTS.csv`](../02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv), [`MEMORY_RESULTS.csv`](../08_RESOURCE_PROFILING/MEMORY_RESULTS.csv), [`LATENCY_RESULTS.csv`](../08_RESOURCE_PROFILING/LATENCY_RESULTS.csv), [`audit_full_reproduction.json`](../scripts/audit_full_reproduction.json).

---

## 1. Capacity Scaling Table (All Width Variants + SLAMSS-IFS Reference)

All compact neural models share the identical `EXP-031-A1` training recipe (`120` max epochs, patience `20`, cosine annealing, `GATE_tau`, `L = 1200` full-night input) and identical `5`-fold participant-disjoint splits (`SHA-256: 36d840207e93`, seeds `42, 123, 2024`).

| Model | Code ID | Params | FP32 `.pt` (KiB) | INT8 `.pt` (KiB) | Peak Act RAM `L=1200` (MiB) | CPU 4T FP32 (ms) | BIDSleep Macro-F1 (%) [95% CI] | BIDSleep Acc / $\kappa$ | BIDSleep Per-Stage F1 (W / L / D / R) | SleepAccel $n=25$ Ens (%) [95% CI] | SleepAccel $n=25$ Acc / $\kappa$ | SleepAccel $N=31$ Ens (%) | Training Cost (Best Epoch / Wall Time) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **BiGRU-10k** | `W_10k` | 10,124 | 59.04 | 45.76 | 2.20 | 35.17 | 62.75 ± 7.76 [60.49, 64.84] | 64.18% / 0.4730 | 61.4 / 65.2 / 65.7 / 58.7 | 57.26 ± 8.97 [53.75, 60.68] | 63.30% / 0.4370 | 57.66 | 15 runs; mean best ep 93.1 (wall-clock unlogged) |
| **BiGRU-25k** | `W_25k` | 25,060 | 116.98 | 72.70 | 3.30 | 33.95 | 64.89 ± 7.60 [62.63, 66.94] | 66.07% / 0.5018 | 63.1 / 66.5 / 66.6 / 63.4 | 60.73 ± 8.68 [57.27, 63.95] | 66.34% / 0.4831 | 60.83 | 15 runs; mean best ep 94.3 (wall-clock unlogged) |
| **BiGRU-43k** | `W050` | 43,108 | 188.35 | 108.07 | 4.39 | 35.31 | 65.61 ± 7.48 [63.36, 67.63] | 66.80% / 0.5137 | 63.7 / 67.2 / 67.5 / 64.0 | 61.11 ± 9.11 [57.50, 64.47] | 66.51% / 0.4874 | 61.49 | 15 runs (`EXP-031`, best ep/wall-clock unlogged) |
| **BiGRU-50k** | `W_50k` | 50,388 | 216.85 | 115.32 | 4.39 | 35.61 | 65.84 ± 7.67 [63.54, 67.89] | 67.04% / 0.5158 | 64.1 / 67.5 / 67.4 / 64.3 | 61.22 ± 9.39 [57.50, 64.76] | 66.38% / 0.4859 | 61.39 | 15 runs; mean best ep 87.1 (wall-clock unlogged) |
| **Compact-BiGRU** | `p1_100k` | 98,940 | 406.29 | 210.01 | 6.59 | 45.36 | 66.67 ± 7.57 [64.41, 68.73] | 67.89% / 0.5303 | 64.2 / 68.0 / 67.8 / 66.6 | 62.51 ± 8.75 [59.06, 65.81] | 67.52% / 0.5027 | 62.51 | 15 runs (`EXP-031`, best ep/wall-clock unlogged) |
| **Baseline-BiGRU** | `W100` | 163,940 | 660.60 | 339.20 | 8.79 | 41.65 | 66.68 ± 7.11 [64.53, 68.63] | 67.97% / 0.5309 | 63.7 / 68.3 / 68.1 / 66.7 | 62.93 ± 8.53 [59.59, 66.15] | 67.94% / 0.5048 | 63.43 | 15 runs; mean best ep 81.5 (wall-clock unlogged) |
| **Parameter-Matched-BiGRU** | `P190` | 190,940 | 765.29 | 404.01 | 9.89 | 43.57 | 66.60 ± 6.85 [64.53, 68.47] | 67.92% / 0.5293 | 64.1 / 68.2 / 67.5 / 66.5 | 63.42 ± 8.56 [60.08, 66.62] | 68.65% / 0.5170 | 63.94 | 15 runs (`EXP-031`, best ep/wall-clock unlogged) |
| **SLAMSS-IFS** | `Official` | 5,465,768 | 21,375.12 | 20,005.65 | 35.16 | 3,133.50 | 67.37 ± 6.73 [65.36, 69.19] | 68.75% / 0.5378 | 64.3 / 69.4 / 70.3 / 65.5 | 62.79 ± 7.99 [59.58, 65.80] | 69.23% / 0.5202 | 63.60 | 15 runs; mean best ep 33.9; **9,223.8 s/run (38.4 h total)** |

*(Note: Training wall-clock timestamps were only recorded in JSON metadata for `SLAMSS-IFS` (`2,306.0 min` = `38.4 h` across 15 runs on RTX 3060); compact model runs did not persist wall-clock duration fields in their checkpoints or run logs, so unlogged wall-clock times are explicitly reported as unlogged rather than estimated.)*

---

## 2. Empirical Capacity Knee & Stage-Specific Failure Mode

1. **Steep Degradation Below ~99k Parameters:**
   - Moving from `98,940` (`Compact-BiGRU`) down to `50,388` (`BiGRU-50k`) drops BIDSleep Macro-F1 by **`-0.83 pp`** (`66.67% → 65.84%`) and SleepAccel `n=25` Ensemble by **`-1.29 pp`** (`62.51% → 61.22%`).
   - Dropping further to `25,060` (`BiGRU-25k`) loses **`-1.78 pp`** internally (`64.89%`) and **`-1.78 pp`** externally (`60.73%`).
   - At `10,124` (`BiGRU-10k`), internal performance collapses by **`-3.92 pp`** (`62.75%`) and external performance by **`-5.25 pp`** (`57.26%`).
2. **Flat Plateau Above ~99k Parameters on BIDSleep (`98.9k` to `190.9k`):**
   - Increasing width from `98,940` (`Compact-BiGRU`, `66.67%`) to `163,940` (`Baseline-BiGRU`, `66.68%`) or `190,940` (`Parameter-Matched-BiGRU`, `66.60%`) produces zero internal Macro-F1 gain (`+0.01 pp` and `-0.07 pp`).
   - Scaling `55.2×` to `SLAMSS-IFS` (`5,465,768` parameters) adds only `+0.70 pp` on BIDSleep (`67.37%`), driven almost entirely by Deep sleep (`70.3%` vs. `67.8%`, `+2.5 pp`) and Light sleep (`69.4%` vs. `68.0%`, `+1.4 pp`), while actually trailing `Compact-BiGRU` on REM (`65.5%` vs. `66.6%`).
3. **Why Smaller Models Break First (REM & Deep Bottleneck):**
   - Between `Compact-BiGRU` (`98.9k`) and `BiGRU-10k` (`10.1k`), **REM F1 collapses by `-7.9 pp`** on BIDSleep (`66.6% → 58.7%`) and **`-5.0 pp`** on SleepAccel (`70.2% → 65.2%`), while Wake loses `-2.8 pp` (BIDSleep) / `-7.8 pp` (SleepAccel) and Deep loses `-2.1 pp` / `-5.6 pp`.
   - Distinguishing REM from Light sleep from cardiac-only autonomic variability (`0.2 Hz` IHR) requires sufficient recurrent state dimension (`h ≥ 48`) to track ultradian 90-minute cycles and phasic heart-rate irregularity.
4. **Nuance on External Sensitivity (`N = 31` vs. `n = 25`):**
   - While BIDSleep saturates at `~99k` parameters, external `SleepAccel` (`n=25` and especially `N=31`) continues to show a modest monotonic upward drift from `98.9k` (`62.51% / 62.51%`) → `163.9k` (`62.93% / 63.43%`) → `190.9k` (`63.42% / 63.94%`). On the extreme low-coverage dropout recording (`7749105`, `12.4%` usable signal), `Compact-BiGRU` (`98.9k`) suffers a larger drop (`-28.89 pp` vs. `SLAMSS-IFS`) than `Baseline-BiGRU` (`-14.75 pp`). Thus, `98.9k` is the **empirical internal capacity knee**, not an absolute external optimum.

See visualization in [`fig03_capacity_and_pareto.png`](../11_FIGURES/fig03_capacity_and_pareto.png).
