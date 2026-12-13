# Multi-Axis Pareto Frontier Analysis

**Audit Rule:** Pareto dominance is evaluated strictly on **separate, explicitly labeled two-dimensional axes** computed on identical participant cohorts (`BIDSleep N = 47` and `SleepAccel n = 25` QC-clean Ensemble). Incomparable quantities (e.g., parameter count, storage KiB, latency ms) are **never** combined into a composite efficiency index.  
**Primary Sources:** [`BOOTSTRAP_RESULTS.csv`](../02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv), [`MEMORY_RESULTS.csv`](../08_RESOURCE_PROFILING/MEMORY_RESULTS.csv), [`LATENCY_RESULTS.csv`](../08_RESOURCE_PROFILING/LATENCY_RESULTS.csv).

---

## 1. Master Multi-Axis Metrics Table (10 Profiled Neural Models)

All storage and latency measurements correspond to a **single model checkpoint (`1×`)** on full-night input (`1 × 1200 × 30`). External `SleepAccel` `prob_ensemble` scores use `15` checkpoints (`15×` storage and sequential inference cost).

| Model | Params | INT8 `.pt` (KiB) | Peak Act RAM (MiB) | CPU 4T FP32 (ms) | CPU 1T INT8 (ms) | RTX 3060 `B=1` (ms) | BIDSleep F1 (%) | SleepAccel $n=25$ Single (%) | SleepAccel $n=25$ Ens (%) | SleepAccel $N=31$ Ens (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BiGRU-10k** | 10,124 | 45.76 | 2.20 | 35.17 | 36.23 | 2.04 | 62.75 | 56.28 | 57.26 | 57.66 |
| **BiGRU-25k** | 25,060 | 72.70 | 3.30 | 33.95 | 35.28 | 2.24 | 64.89 | 59.25 | 60.73 | 60.83 |
| **BiGRU-43k** | 43,108 | 108.07 | 4.39 | 35.31 | 37.18 | 2.43 | 65.61 | 59.77 | 61.11 | 61.49 |
| **BiGRU-50k** | 50,388 | 115.32 | 4.39 | 35.61 | 37.37 | 2.42 | 65.84 | 59.78 | 61.22 | 61.39 |
| **Compact-BiGRU** | 98,940 | 210.01 | 6.59 | 45.36 | 56.02 | 3.29 | 66.67 | 60.88 | 62.51 | 62.51 |
| **Baseline-BiGRU** | 163,940 | 339.20 | 8.79 | 41.65 | 49.23 | 3.65 | 66.68 | 61.23 | 62.93 | 63.43 |
| **Pyramid-Only-BiGRU** | 182,468 | 359.19 | 8.79 | **29.91** | 39.99 | 15.14 | 66.92 | **62.32** | **63.96** | **64.55** |
| **Pyramid-BiGRU** | 190,788 | 392.31 | 8.79 | 31.02 | 42.64 | 15.48 | 66.74 | 61.78 | 63.51 | 64.21 |
| **Parameter-Matched-BiGRU** | 190,940 | 404.01 | 9.89 | 43.57 | 56.05 | 4.39 | 66.60 | 61.52 | 63.42 | 63.94 |
| **SLAMSS-IFS** | 5,465,768 | 20,005.65 | 35.16 | 3,133.50 | 3,140.66 | 498.45 | **67.37** | 61.08 | 62.79 | 63.60 |

---

## 2. Pareto Frontier Membership by Axis Pair

A model $A$ strictly dominates $B$ on axis pair `(Macro-F1, Cost)` if $\text{F1}(A) \ge \text{F1}(B)$ and $\text{Cost}(A) \le \text{Cost}(B)$ with at least one strict inequality.

### Axis 1: Macro-F1 vs. Parameter Count
- **BIDSleep (`N = 47`) Pareto-Optimal Set (8 models):** `BiGRU-10k` (10.1k, 62.75%) → `BiGRU-25k` (25.1k, 64.89%) → `BiGRU-43k` (43.1k, 65.61%) → `BiGRU-50k` (50.4k, 65.84%) → `Compact-BiGRU` (98.9k, 66.67%) → `Baseline-BiGRU` (163.9k, 66.68%, marginal +0.01 pp) → `Pyramid-Only-BiGRU` (182.5k, 66.92%) → `SLAMSS-IFS` (5.47M, 67.37%).
  - **Strictly Dominated:** `Pyramid-BiGRU` (`190.8k, 66.74%`) and `Parameter-Matched-BiGRU` (`190.9k, 66.60%`) are both strictly dominated by `Pyramid-Only-BiGRU` (`182.5k, 66.92%`).
- **SleepAccel (`n = 25`, Single & Ensemble) Pareto-Optimal Set (7 models):** `BiGRU-10k` → `BiGRU-25k` → `BiGRU-43k` → `BiGRU-50k` → `Compact-BiGRU` → `Baseline-BiGRU` → `Pyramid-Only-BiGRU` (`182.5k, 62.32% Single / 63.96% Ens`).
  - **Strictly Dominated Externally:** `Pyramid-BiGRU`, `Parameter-Matched-BiGRU`, and **`SLAMSS-IFS`** (`5.47M, 61.08% Single / 62.79% Ens`) are all strictly dominated by `Pyramid-Only-BiGRU` (`182.5k`) and (for `SLAMSS-IFS`) even by `Baseline-BiGRU` (`163.9k, 61.23% / 62.93%`).

### Axis 2: Macro-F1 vs. Serialized INT8 Model Storage (`.pt` KiB)
- Because serialized INT8 `.pt` size increases monotonically with parameter count across the 10 models (`45.76 KiB` → `20,005.65 KiB`), Pareto membership on `(Macro-F1, INT8 Storage)` is identical to Axis 1:
  - **Internal Frontier:** `BiGRU-10k` (45.8 KiB) → `BiGRU-25k` (72.7 KiB) → `BiGRU-43k` (108.1 KiB) → `BiGRU-50k` (115.3 KiB) → `Compact-BiGRU` (210.0 KiB) → `Baseline-BiGRU` (339.2 KiB) → `Pyramid-Only-BiGRU` (359.2 KiB) → `SLAMSS-IFS` (20,005.7 KiB).
  - **External Frontier:** Terminates at `Pyramid-Only-BiGRU` (`359.2 KiB` single / `5.26 MiB` for 15-ckpt ensemble).

### Axis 3: Macro-F1 vs. Host-CPU 4T FP32 Latency (`ms/night`, `B = 1, L = 1200`)
- **BIDSleep (`N = 47`) Pareto-Optimal Set (ONLY 2 models!):**
  1. **`Pyramid-Only-BiGRU`** (`29.91 ms`, `66.92%`) — **strictly dominates ALL 8 other compact models** (`BiGRU-10k` through `Parameter-Matched-BiGRU`, which take `31.02–45.36 ms` and score `62.75%–66.74%`).
  2. **`SLAMSS-IFS`** (`3,133.50 ms`, `67.37%`) — `+0.45 pp` higher at `104.8×` slower CPU latency.
- **SleepAccel (`n = 25`, Single & Ensemble) Pareto-Optimal Set (ONLY 1 model!):**
  1. **`Pyramid-Only-BiGRU`** (`29.91 ms`, `62.32% Single / 63.96% Ens`) — **strictly dominates every single other model on CPU 4T latency vs. external Macro-F1**!
- **Critical Hardware Contrarian Finding (GPU vs. CPU):** On `RTX 3060 GPU` (`B = 1, L = 1200`), the latency ranking **reverses**: `Compact-BiGRU` (`3.29 ms`) and `Baseline-BiGRU` (`3.65 ms`) are `4.6×` faster than `Pyramid-Only-BiGRU` (`15.14 ms`) due to kernel-launch overhead of the 2-scale branch. Thus, Pareto optimality on latency is **hardware-dependent**.

---

## 3. Clear Model Superlatives (No Ambiguity)

| Criterion | Winning Model | Verified Value | Caveat / Scope |
| :--- | :--- | :--- | :--- |
| **Smallest Model** | `BiGRU-10k` | `10,124` params (`45.76 KiB` INT8 `.pt`, `2.20 MiB` peak act RAM) | Severe accuracy drop (`-3.92 pp` BIDSleep, `-5.25 pp` SleepAccel vs. `Compact-BiGRU`). |
| **Best Internal (BIDSleep `N = 47`)** | `SLAMSS-IFS` | `67.37% ± 6.73%` (`κ = 0.5378`) | `5.47M` params, `3.13 s` CPU 4T, `38.4 h` training; only `+0.45 pp` over `Pyramid-Only-BiGRU` (`p_wil = 0.30`). |
| **Best Compact Internal** | `Pyramid-Only-BiGRU` | `66.92% ± 7.05%` (`κ = 0.5336`) | Exploratory post-hoc ablation (`182,468` params). |
| **Best External (SleepAccel `n = 25` & `N = 31`)** | `Pyramid-Only-BiGRU` | `62.32%` Single / `63.96%` Ens (`n=25`); `64.55%` Ens (`N=31`) | Exploratory (`EXP-034`); beats `Baseline-BiGRU` (`+1.03 pp [+0.14, +1.92]`) and `SLAMSS-IFS` (`+1.17 pp [-0.61, +2.89]`, n.s.). |
| **Fastest Host-CPU 4T (`L = 1200`)** | `Pyramid-Only-BiGRU` | `29.91 ms/night` FP32 (`30.23 ms` INT8) | Faster than `BiGRU-10k` (`35.17 ms`) due to $L/4$ coarse downsampling reducing serial GRU steps. |
| **Fastest Host-CPU 1T (`L = 1200`)** | `BiGRU-25k` | `35.28 ms` INT8 / `37.36 ms` FP32 | `Pyramid-Only-BiGRU` is `39.99 ms` INT8 / `42.87 ms` FP32. |
| **Fastest GPU (`RTX 3060`, `B = 1`)** | `BiGRU-10k` (`Compact-BiGRU` high-F1) | `2.04 ms` (`Compact-BiGRU` `3.29 ms`) | `Pyramid-Only-BiGRU` is `15.14 ms` at `B = 1` (`2.32 ms/night` at `B = 16`). |
| **Most Favorable Size/Performance Knee** | `Compact-BiGRU` (storage-strict) / `Pyramid-Only-BiGRU` (overall) | `98.9k` (`210.0 KiB` INT8, `66.67%` BIDS, `62.51%` SA25) vs. `182.5k` (`359.2 KiB` INT8, `66.92%` BIDS, `63.96%` SA25, `29.91 ms`) | `Compact-BiGRU` minimizes Flash/RAM at the internal knee (`55.2×` smaller than `SLAMSS-IFS`), while `Pyramid-Only-BiGRU` dominates on external F1 and CPU speed (`30.0×` smaller than `SLAMSS-IFS`). |

See visualization in [`fig03_capacity_and_pareto.png`](../11_FIGURES/fig03_capacity_and_pareto.png).
