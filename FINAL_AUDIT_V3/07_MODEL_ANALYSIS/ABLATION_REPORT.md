# Architectural, Modality, and Context Ablation Report

**Audit Scope:** Independent reproduction of all architectural component (`FiLM`, `Pyramid`, `Parameter-Matched`), input modality (`IHR-Only`, `ACC-Only`, `No-Metadata`), context-length (`L = 60`, `L = 600`, `L = 1200`), and classical feature-based (`GBDT-57f`) ablations anchored to `Baseline-BiGRU` (`163,940` parameters, `L = 1200`, multimodal IHR+ACC+metadata).  
**Primary Sources:** [`BOOTSTRAP_RESULTS.csv`](../02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv), [`PAIRED_COMPARISONS.csv`](../02_STATISTICAL_AUDIT/PAIRED_COMPARISONS.csv), [`MEMORY_RESULTS.csv`](../08_RESOURCE_PROFILING/MEMORY_RESULTS.csv), [`LATENCY_RESULTS.csv`](../08_RESOURCE_PROFILING/LATENCY_RESULTS.csv), [`audit_full_reproduction.json`](../scripts/audit_full_reproduction.json).

---

## 1. Complete Ablation Results Table

All neural ablations were trained across the exact same `5` participant-disjoint folds × `3` seeds (`15` checkpoints each) under the `EXP-031-A1` recipe. Deltas ($\Delta$) are computed relative to `Baseline-BiGRU` (`W100`).

| Ablation Group | Model | Params | BIDSleep Macro-F1 (%) [95% CI] | $\Delta$ BIDS (pp) | BIDS Acc / $\kappa$ | BIDS Per-Stage F1 (W / L / D / R) | SleepAccel $n=25$ Ens (%) [95% CI] | $\Delta$ SA25 (pp) | SA25 Acc / $\kappa$ | SleepAccel $N=31$ Ens (%) | Training / Inference Cost |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| **Reference** | **Baseline-BiGRU** (`W100`) | 163,940 | 66.68 ± 7.11 [64.53, 68.63] | 0.00 | 67.97% / 0.5309 | 63.7 / 68.3 / 68.1 / 66.7 | 62.93 ± 8.53 [59.59, 66.15] | 0.00 | 67.94% / 0.5048 | 63.43 | Mean best ep 81.5; CPU 4T 41.65 ms |
| **Component** | **FiLM-BiGRU** (`film_only`) | 172,260 | 66.67 ± 7.02 [64.56, 68.60] | -0.01 | 67.98% / 0.5318 | 63.8 / 68.0 / 68.1 / 66.8 | 62.97 ± 8.79 [59.46, 66.23] | +0.04 | 67.84% / 0.5086 | 63.38 | 15 runs (`EXP-034`, wall time unlogged) |
| **Component** | **Pyramid-Only-BiGRU** (`pyramid_only`) | 182,468 | **66.92 ± 7.05** [64.82, 68.87] | **+0.24** | **68.47% / 0.5336** | 64.0 / 69.1 / 67.5 / 67.0 | **63.96 ± 8.81** [60.49, 67.29] | **+1.03** | **69.98% / 0.5281** | **64.55** | 15 runs; **CPU 4T 29.91 ms** (-28.2%) |
| **Component** | **Pyramid-BiGRU** (`full_v5`, Pyr+FiLM) | 190,788 | 66.74 ± 6.81 [64.69, 68.61] | +0.06 | 68.17% / 0.5295 | 64.4 / 68.7 / 67.7 / 66.2 | 63.51 ± 9.17 [59.94, 67.00] | +0.58 | 69.30% / 0.5205 | 64.21 | 15 runs; CPU 4T 31.02 ms (-25.5%) |
| **Control** | **Parameter-Matched-BiGRU** (`P190`) | 190,940 | 66.60 ± 6.85 [64.53, 68.47] | -0.08 | 67.92% / 0.5293 | 64.1 / 68.2 / 67.5 / 66.5 | 63.42 ± 8.56 [60.08, 66.62] | +0.49 | 68.65% / 0.5170 | 63.94 | 15 runs; CPU 4T 43.57 ms (+4.6%) |
| **Modality** | **Baseline-No-Metadata** | 163,940 | 66.64 ± 7.04 [64.50, 68.54] | -0.04 | 67.80% / 0.5291 | 63.9 / 67.9 / 68.2 / 66.5 | 62.92 ± 8.91 [59.38, 66.22] | -0.01 | 67.86% / 0.5068 | 63.41 | Mean best ep 82.6; same arch as W100 |
| **Modality** | **Baseline-IHR-Only** | 163,940 | 65.25 ± 7.49 [63.03, 67.34] | -1.43 | 67.52% / 0.5231 | **58.4** / 69.0 / 68.0 / 65.6 | 60.29 ± 8.17 [56.99, 63.25] | -2.64 | 67.16% / 0.4904 | 60.74 | Mean best ep 86.5; ACC zero-masked |
| **Modality** | **Baseline-ACC-Only** | 163,940 | 58.54 ± 6.23 [56.74, 60.30] | **-8.14** | 58.34% / 0.3914 | 63.7 / 59.5 / 62.2 / **48.8** | 50.07 ± 11.09 [45.83, 54.35] | **-12.86** | 55.16% / 0.2882 | 51.00 | Mean best ep 61.2; IHR zero-masked |
| **Context** | **Baseline-L600** (5 h) | 163,940 | 63.49 ± 7.78 [61.14, 65.65] | -3.19 | 65.67% / 0.4901 | 59.7 / 66.9 / 61.9 / 65.4 | 60.24 ± 9.03 [56.72, 63.74] | -2.69 | 67.01% / 0.4870 | 59.67 | Mean best ep 63.9; 2 windows/night |
| **Context** | **Baseline-L60** (30 min) | 163,940 | 58.22 ± 7.65 [55.94, 60.35] | **-8.46** | 60.72% / 0.4185 | 57.4 / 62.6 / **52.0** / 60.9 | 57.07 ± 11.08 [52.72, 61.36] | **-5.86** | 64.79% / 0.4435 | 56.01 | Mean best ep 74.2; 20 windows/night |
| **Classical** | **GBDT-57f** (Handcrafted) | N/A | 50.08 ± 5.35 [48.57, 51.58] | **-16.60** | 50.97% / 0.3145 | 51.1 / 49.7 / 47.2 / 52.3 | 46.20 ± 10.32 [41.99, 49.94] | **-16.73** | 50.82% / 0.2986 | 46.49 | 15 CPU fits (~11 s total in audit) |

---

## 2. Key Scientific Findings from Decoupled Ablations

### 2.1 Architectural Component Isolation (`FiLM` vs. `2-Scale Pyramid`)
1. **FiLM Conditioning Adds Zero Gain and Slightly Harms Pyramid Generalization:**
   - Adding FiLM alone (`FiLM-BiGRU`, `+8,320` params) changes Macro-F1 by **`-0.01 pp`** on BIDSleep (`66.67%` vs. `66.68%`) and **`+0.04 pp`** on SleepAccel `n=25` Ensemble (`62.97%` vs. `62.93%`).
   - Adding FiLM on top of the 2-scale pyramid (`Pyramid-BiGRU` vs. `Pyramid-Only-BiGRU`) **reduces** Macro-F1 by `-0.18 pp` on BIDSleep (`66.74%` vs. `66.92%`) and `-0.45 pp` on SleepAccel (`63.51%` vs. `63.96%`).
   - Therefore, FiLM is strictly removable overhead.
2. **2-Scale Temporal Pyramid (`Pyramid-Only-BiGRU`) Is a Real Exploratory Winner (Especially Externally and on CPU Speed):**
   - `Pyramid-Only-BiGRU` (`182,468` params) beats `Baseline-BiGRU` by `+0.24 pp [-0.20, +0.70]` on BIDSleep (non-significant internally) and by **`+1.03 pp [+0.14, +1.92]`** ($d_z = +0.446$) on SleepAccel `n=25` Ensemble (and `+1.10 pp [+0.30, +1.94]` on single-model SleepAccel).
   - It simultaneously cuts host-CPU 4T latency by **`-28.2%`** (`41.65 ms → 29.91 ms`) because the coarse branch operates at $L/4 = 300$ steps with narrower recurrent hidden states.
   - **Caveat:** Because `Pyramid-Only-BiGRU` was trained *post-hoc* during `EXP-034` after examining `EXP-031` results, its external advantage (`63.96%`, beating `SLAMSS-IFS` `62.79%` by `+1.17 pp [-0.61, +2.89]`) must be labeled an **exploratory discovery requiring prospective confirmation** on a fresh cohort.

### 2.2 Input Modality Contributions (Complementary Autonomic vs. Motion Signals)
- **Demographics / Metadata Are Uninformative (`No-Metadata`):** Removing age/sex/BMI/recording metadata produces `-0.04 pp` on BIDSleep and `-0.01 pp` on SleepAccel—completely redundant with the physiological time series.
- **IHR Carries REM & Deep Discrimination (`ACC-Only` Collapses):** Removing IHR (`Baseline-ACC-Only`) destroys REM F1 (**`-17.9 pp`** on BIDSleep, `66.7% → 48.8%`; **`-31.6 pp`** on SleepAccel, `69.8% → 38.2%`), dropping overall Macro-F1 by `-8.14 pp` internally and `-12.86 pp` externally. Notably, Wake F1 is **unchanged** (`63.7%` vs. `63.7%`) because gross motor activity dominates Wake detection.
- **Accelerometry Carries Wake Detection (`IHR-Only` Loses Wake):** Removing accelerometry (`Baseline-IHR-Only`) leaves Light (`69.0%`) and Deep (`68.0%`) intact on BIDSleep, but drops **Wake F1 by `-5.3 pp`** internally (`63.7% → 58.4%`) and **`-7.9 pp`** externally (`56.8% → 48.9%`), causing `-1.43 pp` (BIDSleep) and `-2.64 pp` (SleepAccel) Macro-F1 loss.

### 2.3 Context-Length Dependency (Macro-Architecture Drives Performance)
- Restricting the bidirectional temporal window from full-night (`L = 1200`, `10 h`) to half-night (`L = 600`, `5 h`) costs **`-3.19 pp`** internally and **`-2.69 pp`** externally.
- Restricting to `30 min` (`L = 60`, comparable to classical rolling-window feature horizons) costs **`-8.46 pp`** internally (`Deep` collapses `-16.1 pp`, `68.1% → 52.0%`) and **`-5.86 pp`** externally (`Deep` `-10.8 pp`).
- This confirms that **long-range ultradian context** (not large per-epoch parameter counts) is the dominant driver of wearable cardiorespiratory sleep staging—directly explaining why `GBDT-57f` (with only 5-min/15-min rolling windows) trails even `BiGRU-10k` by `-12.67 pp` on BIDSleep and `-11.06 pp` on SleepAccel.
- **Deployment Implication:** Because full-night bidirectional context (`L = 1200`) is worth `+8.46 pp` over 30-min windows, these models are strictly **offline morning-after batch architectures**, not causal real-time epoch-by-epoch sleep stagers.

See visualization in [`fig11_ablations_summary.png`](../11_FIGURES/fig11_ablations_summary.png).
