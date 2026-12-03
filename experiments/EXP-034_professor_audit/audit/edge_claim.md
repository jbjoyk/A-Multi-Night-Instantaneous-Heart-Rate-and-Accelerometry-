# Edge Deployment Claim Governance & Pareto Boundary Specification

## 1. Memory Accounting Rules (Explicitly Discarding `tracemalloc`)

- **`tracemalloc` is explicitly discarded** as an activation-RAM metric: Python's `tracemalloc` tracks only Python-level heap allocations (`6–152 KiB`) and is blind to PyTorch's C++ ATen/CPU tensor allocator.
- **Authoritative Activation RAM & Host Process Memory (`L = 1200`, `1 × 1200 × 30`):**
  - **Batched full-night concurrent activation tensor peak** (when all `1,200` 30-s epochs are pushed through the 1D CNN simultaneously as `(1200, C, 30)`): **`6.59 MiB` (`6,750 KiB`)** for `p1_100k`, **`8.79 MiB` (`9,000 KiB`)** for `W100` and `full_v5`, **`9.89 MiB` (`10,125 KiB`)** for `P190`, and **`35.16 MiB` (`36,000 KiB`)** for `Official_SLAMSS_IFS`.
  - **Note on Sequential Epoch Encoding (Companion-Phone / Smartwatch SoC):** Because the 1D CNN encoders operate independently per 30-s epoch, encoding epochs sequentially reduces CNN activation scratchpad by `1,200×` (`~5.6–8.4 KiB`/epoch), leaving only the `(1200, d_temp)` bidirectional GRU sequence buffer (`~450 KiB` FP32 for `W100`, `~356 KiB` for `p1_100k`). However, because `temporal_gru` is **bidirectional**, full-night buffering is required; therefore, **strict bare-metal 512 KB SRAM MCU deployment is NOT claimed** — the validated deployment target is a **smartwatch application processor (SoC) or paired smartphone**.
  - **OS High-Water RSS Delta (`ru_maxrss` delta in isolated fresh subprocess, INT8):** `30.02 MiB` (`p1_100k`), `35.92 MiB` (`W100`), `33.70 MiB` (`full_v5`), `34.77 MiB` (`P190`), vs. `131.52 MiB` (`Official_SLAMSS_IFS`).

| Model | Params | Raw Mixed-INT8 Flash (KiB) | Serialized `.pt` Flash (KiB) | Batched Concurrent Act Peak (MiB) | OS `ru_maxrss` Delta INT8 (MiB) | 1T / 4T Host CPU INT8 Latency (ms) | 65W TDP Upper Bound (4T, mJ/night) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p1_100k` | 98,940 | 182.00 | 210.01 | 6.59 | 30.02 | 46.01 / 40.90 | ≤ 2666 |
| `W100` | 163,940 | 309.91 | 339.20 | 8.79 | 35.92 | 51.74 / 42.33 | ≤ 2820 |
| `full_v5` | 190,788 | 360.50 | 392.31 | 8.79 | 33.70 | 44.54 / 33.71 | ≤ 2049 |
| `P190` | 190,940 | 375.16 | 404.01 | 9.89 | 34.77 | 59.46 / 45.32 | ≤ 3020 |
| `Official_SLAMSS_IFS` | 5,465,768 | 19960.51 | 20005.65 | 35.16 | 131.52 | 3287.86 / 3397.77 | ≤ 207124 |

## 2. Host-CPU Latency & Energy Qualification

- All CPU latencies (`33.7–46.6 ms`/night at 4T INT8 vs. `3,397.8 ms`/night for `Official_SLAMSS_IFS`) were measured on a desktop **AMD Ryzen 7 7700 8-Core x86_64 host CPU** (`PyTorch 2.14.1+cu130`). They represent **controlled host-CPU relative speedup benchmarks (`73×–101×` faster than `Official_SLAMSS_IFS`)**, NOT bare-metal Cortex-M MCU or mobile ARM SoC wall-clock timings.
- Direct `/sys/class/powercap/intel-rapl:0/energy_uj` MSR reading is blocked without root (`PermissionError`, Linux CVE-2020-8694). The energy figures (`≤ 2,049–3,020 mJ/night` vs. `≤ 207,124 mJ/night` for `SLAMSS-IFS`) are explicitly qualified as **host-CPU 65 W TDP analytical upper bounds**, not empirical on-device battery measurements.

## 3. Formal Pareto Non-Dominance Definition

- **Axes:** Primary Pareto frontier is defined strictly on two axes evaluated on identical `N = 47` BIDSleep out-of-fold subjects: **(1) Maximize `BIDSleep OOF Macro-F1 (%)`** and **(2) Minimize `Parameter Count` (equivalently Raw Mixed-INT8 Flash KiB)**.
- **Formal Non-Dominance Criterion:** Model $M_1$ dominates $M_2$ iff $\text{Params}(M_1) \le \text{Params}(M_2)$ and $\text{F1}(M_1) \ge \text{F1}(M_2)$ with at least one strict inequality. Across the evaluated plain CNN-BiGRU + baseline set (`W_10k`, `W_25k`, `W050`, `W_50k`, `p1_100k`, `W100`, `P190`, `full_v5`, `SLAMSS-IFS`):
  - **Strictly Pareto-optimal plain models:** `W_10k` (`10.1k`, `62.75%`), `W_25k` (`25.1k`, `64.89%`), `W050` (`43.1k`, `65.61%`), `W_50k` (`50.4k`, `65.84%`), `p1_100k` (`98.9k`, `66.67%`), `W100` (`163.9k`, `66.68%`), and `SLAMSS-IFS` (`5.47M`, `67.37%`).
  - **`P190` (`190.9k`, `66.60%`) is strictly dominated** by both `p1_100k` and `W100` on BIDSleep (`N = 47`), and **`full_v5` (`190.8k`, `66.74%`) is strictly dominated** by `pyramid_only` (`182.5k`, `66.92%`).
  - **`p1_100k` (`98,940` params, `182.00 KiB` raw / `210.0 KiB` `.pt`, `66.67%` BIDSleep)** sits at the empirical capacity elbow (saturation knee): doubling parameters below `98.9k` loses `-0.83` to `-3.92 pp`, while expanding `55.2×` above `98.9k` to `SLAMSS-IFS` (`5.47M`) adds only `+0.69 pp` (`p_Holm = 0.2996`).

