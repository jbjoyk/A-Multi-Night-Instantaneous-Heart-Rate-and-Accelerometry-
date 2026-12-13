# Computational Efficiency and Host-Hardware Resource Profiling Report

**Audit Verdict:** All storage, peak activation memory, OS process RSS, and inference latency measurements were independently reproduced on the verified workstation hardware (`AMD Ryzen 7 7700`, `2× NVIDIA GeForce RTX 3060 12 GiB`, `30.48 GiB RAM`). **These are desktop/host measurements, NOT edge-device validation.** No smartwatch, smartphone ARM64 SoC, or bare-metal microcontroller (MCU) hardware was available or benchmarked. Furthermore, peak activation RAM (`2.20–35.16 MiB` for full-night `L = 1200`) **explicitly disqualifies bare-metal 512 KiB SRAM MCUs** under full-night bidirectional inference.

**Primary Sources:** [`audit_inventory.json`](../scripts/audit_inventory.json), [`audit_resource_profiling.json`](../scripts/audit_resource_profiling.json), [`MEMORY_RESULTS.csv`](./MEMORY_RESULTS.csv), [`LATENCY_RESULTS.csv`](./LATENCY_RESULTS.csv).

---

## 1. Verified Host Hardware & Runtime Environment

| Component | Verified Specification (Live System Probe) |
| :--- | :--- |
| **CPU** | `AMD Ryzen 7 7700 8-Core Processor` (x86_64, 16 logical threads) |
| **System RAM** | `30.48 GiB` (`32.73 GB`) |
| **GPUs** | `2 × NVIDIA GeForce RTX 3060` (`12,288 MiB` VRAM each), Driver `595.112.07`, CUDA `13.0` |
| **OS / Kernel** | Linux `6.8.0-107-generic` (x86_64) |
| **Python / PyTorch** | `Python 3.14.7`, `PyTorch 2.14.1+cu130` (CPU quantized backend: `fbgemm`) |

---

## 2. Model Storage & Peak Memory Audit (Isolated Subprocess Profiling)

Every row in [`MEMORY_RESULTS.csv`](./MEMORY_RESULTS.csv) was measured in a **fresh spawned Python subprocess** (`multiprocessing.get_context("spawn")`) to prevent RSS carryover across models. We separate:
1. **Raw FP32 weight payload** (`n_params × 4 / 1024 KiB`).
2. **In-memory quantized weight payload** (sum of FP32 tensor bytes + packed `fbgemm` INT8 linear/GRU weights).
3. **Serialized `.pt` archive size** (`torch.save(state_dict)` on disk, which adds `~19–140 KiB` of Python/ZIP metadata and quantization scale/zero-point overhead).
4. **Peak concurrent tensor activation RAM** (sum of concurrent live `forward()` input/output tensors during `1 × L × 30`, independent of Python interpreter overhead).
5. **OS `ru_maxrss` delta** (actual Linux RSS growth from pre-load to post-inference inside the PyTorch runtime, baseline interpreter RSS `~623 MiB`).

| Model | Params | FP32 Raw (KiB) | FP32 `.pt` (KiB) | INT8 In-Mem (KiB) | INT8 `.pt` (KiB) | INT8 `.pt` Reduction | Peak Act RAM `L=1` (KiB) | Peak Act RAM `L=1200` (MiB) | OS RSS Delta `L=1200` FP32 / INT8 (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BiGRU-10k** | 10,124 | 39.55 | 59.04 | 14.88 | 45.76 | -22.5% | 1.84 | 2.20 | 12.48 / 16.48 |
| **BiGRU-25k** | 25,060 | 97.89 | 116.98 | 31.84 | 72.70 | -37.9% | 2.76 | 3.30 | 15.75 / 18.58 |
| **BiGRU-43k** | 43,108 | 168.39 | 188.35 | 55.03 | 108.07 | -42.6% | 3.79 | 4.39 | 20.70 / 24.73 |
| **BiGRU-50k** | 50,388 | 196.83 | 216.85 | 55.34 | 115.32 | -46.8% | 3.79 | 4.39 | 20.31 / 22.69 |
| **Compact-BiGRU** | 98,940 | 386.48 | 406.29 | 120.56 | 210.01 | -48.3% | 5.63 | **6.59** | 27.10 / 28.24 |
| **Baseline-BiGRU** | 163,940 | 640.39 | 660.60 | 210.91 | 339.20 | -48.7% | 7.48 | **8.79** | 35.74 / 34.64 |
| **Pyramid-Only-BiGRU** | 182,468 | 712.77 | 733.85 | 223.28 | 359.19 | -51.1% | 7.48 | **8.79** | 34.57 / 33.94 |
| **Pyramid-BiGRU** | 190,788 | 745.27 | 766.97 | 237.78 | 392.31 | -48.9% | 7.48 | **8.79** | 34.85 / 33.54 |
| **Parameter-Matched-BiGRU** | 190,940 | 745.86 | 765.29 | 264.12 | 404.01 | -47.2% | 8.40 | **9.89** | 36.66 / 32.80 |
| **SLAMSS-IFS** | 5,465,768 | 21,350.66 | 21,375.12 | 19,528.68 | 20,005.65 | **-6.4%** | 31.54 | **35.16** | 172.27 / 155.41 |

### Critical Memory Feasibility Findings
1. **Why 512 KiB MCU Claims Are Invalid:** Even though `Compact-BiGRU`'s INT8 weights (`120.56 KiB` in-mem / `210.01 KiB` `.pt`) fit inside a `512 KiB` Flash budget, its **full-night (`L = 1200`) concurrent activation buffers require `6.59 MiB`** (pure tensor RAM, before runtime arena overhead)—exceeding a `512 KiB` SRAM MCU by **`13×`**. Bare-metal MCU deployment is **not feasible** without rewriting the architecture into a causal streaming or bounded-window model (which §7 ablation `L=60` shows costs `-8.46 pp`).
2. **Realistic Deployment Tier:** The compact models' footprint (`0.21–0.39 MiB` INT8 Flash, `6.6–9.9 MiB` activation RAM) targets **companion smartphones or application-processor smartwatches** (e.g., Wear OS / watchOS / Linux-class ARM Cortex-A SoCs with `512 MiB–2 GiB` RAM), NOT Cortex-M microcontrollers. Even a `15`-model ensemble (`Compact-BiGRU`: `3.08 MiB` `.pt`; `Pyramid-Only-BiGRU`: `5.26 MiB` `.pt`) fits comfortably on smartphone/watch flash, whereas `15 × SLAMSS-IFS` requires **`293.05 MiB` INT8 (`313.11 MiB` FP32)**.
3. **Why `tracemalloc` Was Discarded:** Python's `tracemalloc` tracks only Python heap allocations and is blind to C++/ATen tensor buffers; this audit uses PyTorch forward-hook tensor byte accounting plus OS `ru_maxrss` deltas.

---

## 3. Host CPU & GPU Latency Audit (Single-Epoch, Full-Night, Batch Scaling, FP32 vs. INT8)

All latency numbers are medians across timed forward passes after warmup (`LATENCY_RESULTS.csv`).

| Model | CPU 1T `L=1` FP32 (ms) | CPU 1T `L=1200` FP32 (ms) | CPU 1T `L=1200` INT8 (ms) | CPU 4T `L=1200` FP32 (ms) | CPU 4T `L=1200` INT8 (ms) | CPU 4T `B=4` (ms/night) | RTX 3060 `B=1` (ms) | RTX 3060 `B=16` (ms/night) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BiGRU-10k** | 0.360 | 38.53 | 36.23 (-6.0%) | 35.17 | 37.33 (+6.2%) | 13.94 | 2.04 | 0.52 |
| **BiGRU-25k** | 0.365 | 37.36 | 35.28 (-5.6%) | 33.95 | 36.18 (+6.6%) | 16.50 | 2.24 | 0.66 |
| **BiGRU-43k** | 0.369 | 39.78 | 37.18 (-6.5%) | 35.31 | 36.89 (+4.5%) | 21.33 | 2.43 | 0.79 |
| **BiGRU-50k** | 0.377 | 39.97 | 37.37 (-6.5%) | 35.61 | 37.14 (+4.3%) | 22.65 | 2.42 | 0.80 |
| **Compact-BiGRU** | 0.394 | 59.28 | 56.02 (-5.5%) | 45.36 | 46.98 (+3.6%) | 24.78 | 3.29 | 1.33 |
| **Baseline-BiGRU** | 0.423 | 53.57 | 49.23 (-8.1%) | 41.65 | 41.92 (+0.6%) | 35.12 | 3.65 | 1.61 |
| **Pyramid-Only-BiGRU** | 0.596 | **42.87** | **39.99** (-6.7%) | **29.91** | **30.23** (+1.0%) | 29.04 | 15.14 | 2.32 |
| **Pyramid-BiGRU** | 0.631 | 45.64 | 42.64 (-6.6%) | 31.02 | 31.21 (+0.6%) | 30.61 | 15.48 | 2.66 |
| **Parameter-Matched-BiGRU** | 0.444 | 60.58 | 56.05 (-7.5%) | 43.57 | 43.67 (+0.2%) | 32.41 | 4.39 | 2.24 |
| **SLAMSS-IFS** | — | 3,604.78 | 3,140.66 (-12.9%) | 3,133.50 | 3,165.95 (+1.0%) | — | 498.45 | 48.06 |

### Mechanical Explanation of the 3 Latency Anomalies
1. **Why `Pyramid-Only-BiGRU` (`182.5k`) and `Pyramid-BiGRU` (`190.8k`) Are Faster Than `Compact-BiGRU` (`98.9k`) on CPU (`29.91 ms` vs. `45.36 ms` at 4T):**
   - On CPU (`B = 1`), wall-clock time is dominated by **serial timestep recurrence** across `L = 1200` BiGRU steps (which cannot be parallelized across time), not total MACs.
   - `Compact-BiGRU` runs a **2-layer BiGRU** over all `1200` steps (`2 × 2 × 1200 = 4800` serial matrix-vector steps). `Pyramid-Only-BiGRU` splits temporal modeling into a 1-layer fine BiGRU (`L = 1200`, `2400` steps) plus a 1-layer coarse BiGRU at `4×` downsampling (`L/4 = 300`, `600` steps), cutting serial GRU steps by `37.5%` (`3000` vs. `4800`).
   - Conversely, on `RTX 3060 GPU` at `B = 1`, `Compact-BiGRU` (`3.29 ms`) beats `Pyramid-Only-BiGRU` (`15.14 ms`) by `4.6×` because cuDNN fuses a single stacked 2-layer BiGRU cleanly whereas the pyramid incurs extra multi-branch Conv1d/interpolation kernel-launch overhead.
2. **Why Dynamic INT8 Is Consistently Slower Than FP32 at 4 CPU Threads (`+0.2%` to `+6.6%`):**
   - PyTorch `fbgemm` dynamic quantization quantizes FP32 activations on the fly at **every single GRU timestep** (`1200` times per direction). For tiny hidden dimensions (`h = 32–96`), the per-step quantization/dequantization and OpenMP thread-barrier synchronization overhead at 4 threads exceeds the tiny SIMD GEMV savings. Dynamic INT8 therefore acts as a **storage-compression tool (`-48%` to `-51%` `.pt` size)**, NOT a latency accelerator.
3. **Why Full-Night Latency Speedup (`69×` to `105×` vs. `SLAMSS-IFS`) Is a Secondary Selling Point:**
   - Because all models run **once per morning** over a completed 10-hour night, even `SLAMSS-IFS` takes only `3.13 s` on a desktop CPU (`~47 s` for a 15-model ensemble, vs. `0.45–0.68 s` for compact 15-model ensembles). On a wearable or companion app, **Flash footprint, activation RAM, and actual battery energy** matter far more than saving 3 seconds once per day.

See visualization in [`fig10_latency_and_memory.png`](../11_FIGURES/fig10_latency_and_memory.png).
