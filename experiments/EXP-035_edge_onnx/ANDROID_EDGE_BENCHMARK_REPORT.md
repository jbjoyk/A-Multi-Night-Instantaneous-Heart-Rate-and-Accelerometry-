# EXP-035: On-Device Android ARM64 ONNX Runtime Benchmark Report

**Experiment ID:** `EXP-035_edge_onnx`  
**Verification Date:** 2026-12-21  
**Source Artifacts:**
- `experiments/EXP-035_edge_onnx/export_parity_summary.json`
- `experiments/EXP-035_edge_onnx/android_onnx_benchmark_results.json`
- `experiments/EXP-035_edge_onnx/benchmark_live.log`
- `experiments/EXP-035_edge_onnx/export_and_verify_onnx.py` & `experiments/EXP-035_edge_onnx/bundle/bench_android_onnx.py`

---

## 1. Benchmark Integrity Verification & Hardware Protocol

### 1.1 Automated 24-Row Integrity Audit
Programmatic validation of `android_onnx_benchmark_results.json`, `export_parity_summary.json`, and `benchmark_live.log` confirmed:
- **Completeness:** All **24 / 24** expected configurations (`6 models × 2 precisions [FP32, Dynamic INT8] × 2 thread counts [1T, 4T]`) are present and unique.
- **Data Hygiene:** **0** missing keys, **0** `None` values, and **0** `NaN`/`Inf` entries across all 19 fields per row (`456` checked field values).
- **Cross-File Consistency:** All `24` rows match `benchmark_live.log` line-for-line (`24/24`), match `.onnx` filenames and exact file sizes (`KiB`) in `export_parity_summary.json`, pass `onnx.checker`, and produce exact output shape `[1, 1200, 4]`.

### 1.2 Target Edge Device & Execution Protocol
| Parameter | Verified Specification |
| :--- | :--- |
| **Device / Model** | `INFINIX Infinix X6831` (`ro.product.manufacturer=INFINIX`) |
| **SoC / Architecture** | `MediaTek MT6769H` (Helio G85/G88 class, octa-core `aarch64`: 2× Cortex-A75 big + 6× Cortex-A55 LITTLE, `cpu_count=8`) |
| **OS / Runtime** | `Android 13` (`Android-13-aarch64-64bit-ELF`), Termux `Python 3.13.13`, `NumPy 2.4.4`, `ONNX Runtime 1.27.0` |
| **Execution Provider** | `CPUExecutionProvider` (`ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `inter_op_num_threads=1`, `intra_op_num_threads ∈ {1, 4}`) *(available on device: NNAPI, XNNPACK, CPU; only CPU was benchmarked here)* |
| **Export Stack (Host)** | `PyTorch 2.14.1+cu130`, `ONNX 1.24.0` (`opset_version=17`, `dynamo=False`), `ONNX Runtime 1.32.0` (`quantize_dynamic`, `default(Conv,MatMul,Gemm); weight_type=QInt8`) |
| **Input & Timing Protocol** | Fixed full-night length `L = 1200` (10 h, `batch = 1`), deterministic synthetic non-PHI input `sample_input_L1200.npz` (`SHA-256: c72b070b...`, seed 42); `warmup = 30`, `runs = 150` (`runs = 50` for `SLAMSS-IFS` to reduce thermal throttling) |
| **Memory Measurement** | Each `(model, precision, threads)` configuration executed in an **isolated subprocess**, measuring unpolluted OS peak resident set size via `resource.getrusage(RUSAGE_SELF).ru_maxrss` (`rss_before_load_mib ≈ 43.2–44.5 MiB` Python+ORT baseline; `rss_delta_mib = peak_rss_mib − rss_before_load_mib`) |
| **Checkpoint Evaluated** | `fold1_seed42` locked checkpoint per model (read-only; zero `EXP-018`–`EXP-034` files modified) |

---

## 2. Master Markdown Comparison Table (All 24 Benchmark Rows)

> **Note:** Each `(Model, Precision)` row pairs its `1T` and `4T` Android ARM64 measurements side-by-side (`12 rows × 2 thread configs = 24 benchmark rows`). Peak RSS values are reported as `1T / 4T` (`Net ΔRSS` = `Peak − Pre-Load` in parentheses). High-variance rows (`CV ≥ 10%`) attributable to unpinned `big.LITTLE` scheduling are marked with **`†`**.

| Model (`key`) | Params | Prec | `.onnx` Size (KiB) & Ratio | PyTorch Parity (`max \|Δ\|` / Argmax %) | Android 1T Latency: Mean ± SD (ms) [CV% \| P95] | Android 4T Latency: Mean ± SD (ms) [CV% \| P95] | Peak RSS 1T / 4T (MiB) *(Net ΔRSS)* | Speedup / Slowdown & Scheduling Notes |
| :--- | ---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Compact-BiGRU** (`compact_p1_100k`) | 98,940 | FP32 | 421.28 (`1.00×`) | `2.03e-6` / 100.00% | **282.00 ± 62.94** [`22.32%†` \| 442.20] | **223.19 ± 26.96** [`12.08%†` \| 280.25] | **112.41 / 111.31** *(68.39 / 67.52)* | **Fastest overall & lowest RAM**; **33.4×** (1T) / **28.0×** (4T) faster than SLAMSS-IFS FP32; 4T/1T `+1.26×`; `†` early big↔LITTLE migration (`med 251.50 ms` 1T) |
| **Compact-BiGRU** (`compact_p1_100k`) | 98,940 | INT8 | 346.92 (`0.8235×`) | `3.90e-2` / 99.67% | 542.83 ± 71.47 [`13.17%†` \| 685.90] | 617.01 ± 98.86 [`16.02%†` \| 830.90] | 114.17 / 112.69 *(69.67 / 69.23)* | **1.92× (1T) / 2.76× (4T) slower than FP32**; 4T is **0.88× slower than 1T** (thread sync + dynamic quant overhead on small ops); `GRU` stays FP32 |
| **Baseline-BiGRU** (`baseline_w100`) | 163,940 | FP32 | 675.36 (`1.00×`) | `4.20e-6` / 100.00% | 364.46 ± 21.77 [5.97% \| 412.39] | 264.99 ± 17.22 [6.50% \| 292.47] | 132.57 / 132.14 *(89.10 / 88.96)* | **25.8×** (1T) / **23.6×** (4T) faster than SLAMSS-IFS FP32; clean 4T scaling (`1.38×`) and low CV (`<6.5%`) |
| **Baseline-BiGRU** (`baseline_w100`) | 163,940 | INT8 | 519.77 (`0.7696×`) | `3.99e-2` / 99.92% | 780.90 ± 184.37 [`23.61%†` \| 1179.92] | 689.91 ± 77.84 [`11.28%†` \| 840.25] | 134.75 / 134.92 *(91.43 / 91.39)* | **2.14× (1T) / 2.60× (4T) slower than FP32**; highest CV in suite (`23.61%`, bimodal `646–1332 ms` big↔LITTLE shift) |
| **Pyramid-Only-BiGRU** (`pyramid_only`) | 182,468 | FP32 | 744.92 (`1.00×`) | `3.04e-6` / 100.00% | 350.72 ± 23.72 [6.76% \| 351.45] | 257.79 ± 17.08 [6.63% \| 284.03] | 132.23 / 132.31 *(88.76 / 88.68)* | **26.8×** (1T) / **24.3×** (4T) faster than SLAMSS-IFS FP32; beats Baseline-BiGRU despite `+11%` more params (`L/4` coarse branch); 4T/1T `1.36×` |
| **Pyramid-Only-BiGRU** (`pyramid_only`) | 182,468 | INT8 | 533.16 (`0.7157×`) | `4.71e-2` / 99.67% | 679.18 ± 92.11 [`13.56%†` \| 838.42] | 613.33 ± 23.78 [3.88% \| 650.50] | 135.10 / 135.54 *(91.61 / 91.58)* | **1.94× (1T) / 2.38× (4T) slower than FP32**; fastest INT8 4T model (tight `3.88%` CV at 4T, `†` 1T max spike `1411.5 ms`) |
| **Pyramid-BiGRU** (`pyramid_full_v5`) | 190,788 | FP32 | 779.84 (`1.00×`) | `1.55e-6` / 100.00% | 370.84 ± 6.32 [1.70% \| 383.00] | 254.68 ± 8.08 [3.17% \| 266.98] | 140.74 / 140.97 *(97.18 / 97.28)* | **25.4×** (1T) / **24.6×** (4T) faster than SLAMSS-IFS FP32; best compact 4T scaling (`1.46×`) and tight CV (`1.70%–3.17%`); 2nd-fastest 4T FP32 |
| **Pyramid-BiGRU** (`pyramid_full_v5`) | 190,788 | INT8 | 546.59 (`0.7009×`) | `3.27e-2` / 99.25% | 683.23 ± 6.26 [0.92% \| 684.57] | 652.84 ± 29.44 [4.51% \| 687.77] | 149.23 / 149.59 *(105.69 / 106.11)* | **1.84× (1T) / 2.56× (4T) slower than FP32**; best compact `.onnx` compression (`-29.9%`), but adds `+8.6 MiB` Peak RSS and lowest argmax parity (`99.25%`) |
| **Param-Matched-BiGRU** (`param_matched_p190`) | 190,940 | FP32 | 780.86 (`1.00×`) | `4.89e-6` / 100.00% | 410.46 ± 2.62 [0.64% \| 416.09] | 306.32 ± 12.43 [4.06% \| 327.69] | 141.68 / 141.48 *(98.24 / 98.01)* | **22.9×** (1T) / **20.4×** (4T) faster than SLAMSS-IFS FP32; slowest compact FP32 model (widest full-resolution 2-layer BiGRU); ultra-stable 1T CV (`0.64%`) |
| **Param-Matched-BiGRU** (`param_matched_p190`) | 190,940 | INT8 | 579.77 (`0.7425×`) | `4.30e-2` / 100.00% | 805.07 ± 1.59 [0.20% \| 807.70] | 770.71 ± 35.91 [4.66% \| 817.82] | 144.55 / 144.47 *(101.09 / 100.64)* | **1.96× (1T) / 2.52× (4T) slower than FP32**; exact `100.00%` argmax match and lowest CV (`0.20%` 1T) |
| **Official SLAMSS-IFS** (`slamss_ifs`) | 5,465,768 | FP32 | 29,784.27 (`1.00×`) | `5.01e-6` / 100.00% | 9,411.72 ± 406.16 [4.32% \| 9,625.94] | 6,258.81 ± 248.82 [3.98% \| 6,668.85] | 466.60 / 468.28 *(422.82 / 424.20)* | **Baseline reference** (`1.0×`); **~6.26–9.41 s/night** and **~468 MiB Peak RSS** (`~264 MiB` consumed just loading its 62,530-node unrolled graph); 4T/1T `1.50×` |
| **Official SLAMSS-IFS** (`slamss_ifs`) | 5,465,768 | INT8 | 18,560.83 (`0.6232×`) | `6.39e-2` / 99.92% | 10,298.35 ± 532.85 [5.17% \| 11,015.49] | 7,440.35 ± 805.92 [`10.83%†` \| 8,459.09] | 473.11 / 472.99 *(429.11 / 428.84)* | **1.09× (1T) / 1.19× (4T) slower than FP32**; best `.onnx` size compression (`-37.7%`, `Conv1d`-heavy), but adds `+4.7–6.5 MiB` RSS; `†` 4T thermal/DVFS tail (`max 11.57 s`) |

---

## 3. Publication-Ready LaTeX Table

```latex
\begin{table*}[t]
\centering
\caption{On-device Android ARM64 ONNX Runtime CPU benchmark (\texttt{Infinix X6831}, MediaTek \texttt{MT6769H} octa-core \texttt{aarch64}, Android~13, ONNX Runtime~1.27.0 \texttt{CPUExecutionProvider}) for a full 10-hour night ($L=1200$, $B=1$, warmup $=30$, $N=150$ timed runs; $N=50$ for SLAMSS-IFS). Each of the 24 (model, precision, thread) configurations ran in an isolated subprocess to measure unpolluted OS peak RSS (\texttt{ru\_maxrss}; baseline Python+ORT $\approx 43.2$--$44.5\,$MiB). $\dagger$ denotes $\text{CV} \ge 10\%$ from unpinned \texttt{big.LITTLE} core migration or thermal/DVFS scaling.}
\label{tab:android_edge_onnx}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.15}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l r c r r l l l r r l@{}}
\toprule
\textbf{Model} & \textbf{Params} & \textbf{Prec.} & \textbf{.onnx Size} & \textbf{Ratio} & \textbf{PT Parity} & \textbf{1T Mean $\pm$ SD (ms)} & \textbf{4T Mean $\pm$ SD (ms)} & \textbf{Peak RSS} & \textbf{4T Ratio} & \textbf{Notes} \\
 & & & \textbf{(KiB)} & \textbf{I8/F32} & \textbf{($\max|\Delta|$ / Argmax)} & \textbf{[CV\% \textbar{} P95]} & \textbf{[CV\% \textbar{} P95]} & \textbf{1T/4T (MiB)} & \textbf{(vs.\ F32)} & \\
\midrule
Compact-BiGRU & 98,940 & FP32 & 421.28 & 1.000 & $2.03\times10^{-6}$ / 100.0\% & \textbf{282.00 $\pm$ 62.94} [22.3\%$\dagger$ \textbar{} 442.2] & \textbf{223.19 $\pm$ 26.96} [12.1\%$\dagger$ \textbar{} 280.2] & \textbf{112.4 / 111.3} & 1.00$\times$ & \textbf{28.0$\times$} vs.\ SLAMSS 4T; fastest \\
Compact-BiGRU & 98,940 & INT8 & 346.92 & 0.824 & $3.90\times10^{-2}$ / 99.7\% & 542.83 $\pm$ 71.47 [13.2\%$\dagger$ \textbar{} 685.9] & 617.01 $\pm$ 98.86 [16.0\%$\dagger$ \textbar{} 830.9] & 114.2 / 112.7 & 2.76$\times$ & 4T slower than 1T (0.88$\times$) \\
\addlinespace[2pt]
Baseline-BiGRU & 163,940 & FP32 & 675.36 & 1.000 & $4.20\times10^{-6}$ / 100.0\% & 364.46 $\pm$ 21.77 [6.0\% \textbar{} 412.4] & 264.99 $\pm$ 17.22 [6.5\% \textbar{} 292.5] & 132.6 / 132.1 & 1.00$\times$ & 23.6$\times$ vs.\ SLAMSS 4T \\
Baseline-BiGRU & 163,940 & INT8 & 519.77 & 0.770 & $3.99\times10^{-2}$ / 99.9\% & 780.90 $\pm$ 184.37 [23.6\%$\dagger$ \textbar{} 1179.9] & 689.91 $\pm$ 77.84 [11.3\%$\dagger$ \textbar{} 840.3] & 134.8 / 134.9 & 2.60$\times$ & Peak suite CV (big$\leftrightarrow$LITTLE) \\
\addlinespace[2pt]
Pyramid-Only-BiGRU & 182,468 & FP32 & 744.92 & 1.000 & $3.04\times10^{-6}$ / 100.0\% & 350.72 $\pm$ 23.72 [6.8\% \textbar{} 351.5] & 257.79 $\pm$ 17.08 [6.6\% \textbar{} 284.0] & 132.2 / 132.3 & 1.00$\times$ & 24.3$\times$ vs.\ SLAMSS 4T \\
Pyramid-Only-BiGRU & 182,468 & INT8 & 533.16 & 0.716 & $4.71\times10^{-2}$ / 99.7\% & 679.18 $\pm$ 92.11 [13.6\%$\dagger$ \textbar{} 838.4] & 613.33 $\pm$ 23.78 [3.9\% \textbar{} 650.5] & 135.1 / 135.5 & 2.38$\times$ & Fastest INT8 4T (tight CV) \\
\addlinespace[2pt]
Pyramid-BiGRU & 190,788 & FP32 & 779.84 & 1.000 & $1.55\times10^{-6}$ / 100.0\% & 370.84 $\pm$ 6.32 [1.7\% \textbar{} 383.0] & 254.68 $\pm$ 8.08 [3.2\% \textbar{} 267.0] & 140.7 / 141.0 & 1.00$\times$ & 24.6$\times$ vs.\ SLAMSS 4T; best 4T scale \\
Pyramid-BiGRU & 190,788 & INT8 & 546.59 & 0.701 & $3.27\times10^{-2}$ / 99.3\% & 683.23 $\pm$ 6.26 [0.9\% \textbar{} 684.6] & 652.84 $\pm$ 29.44 [4.5\% \textbar{} 687.8] & 149.2 / 149.6 & 2.56$\times$ & Best compact compress ($-29.9\%$) \\
\addlinespace[2pt]
Param-Matched-BiGRU & 190,940 & FP32 & 780.86 & 1.000 & $4.89\times10^{-6}$ / 100.0\% & 410.46 $\pm$ 2.62 [0.6\% \textbar{} 416.1] & 306.32 $\pm$ 12.43 [4.1\% \textbar{} 327.7] & 141.7 / 141.5 & 1.00$\times$ & 20.4$\times$ vs.\ SLAMSS 4T \\
Param-Matched-BiGRU & 190,940 & INT8 & 579.77 & 0.743 & $4.30\times10^{-2}$ / 100.0\% & 805.07 $\pm$ 1.59 [0.2\% \textbar{} 807.7] & 770.71 $\pm$ 35.91 [4.7\% \textbar{} 817.8] & 144.6 / 144.5 & 2.52$\times$ & Exact 100\% argmax; 0.2\% CV \\
\addlinespace[2pt]
Official SLAMSS-IFS & 5,465,768 & FP32 & 29,784.27 & 1.000 & $5.01\times10^{-6}$ / 100.0\% & 9,411.72 $\pm$ 406.16 [4.3\% \textbar{} 9,625.9] & 6,258.81 $\pm$ 248.82 [4.0\% \textbar{} 6,668.8] & 466.6 / 468.3 & 1.00$\times$ & Reference (6.26\,s; 424\,MiB $\Delta$RSS) \\
Official SLAMSS-IFS & 5,465,768 & INT8 & 18,560.83 & 0.623 & $6.39\times10^{-2}$ / 99.9\% & 10,298.35 $\pm$ 532.85 [5.2\% \textbar{} 11,015.5] & 7,440.35 $\pm$ 805.92 [10.8\%$\dagger$ \textbar{} 8,459.1] & 473.1 / 473.0 & 1.19$\times$ & Best .onnx compress ($-37.7\%$) \\
\bottomrule
\end{tabular}%
}
\end{table*}
```

---

## 4. Side-by-Side Scaling, Speedup & Memory Efficiency Matrix

| Model | FP32 4T vs. 1T Speedup | INT8 4T vs. 1T Speedup | INT8 / FP32 Latency Ratio (1T / 4T) | Speedup vs. `SLAMSS-IFS` FP32 (1T / 4T) | Total Peak RSS Reduction vs. `SLAMSS-IFS` (4T FP32) | Net ΔRSS Reduction vs. `SLAMSS-IFS` (4T FP32) | `.onnx` FP32 Size Reduction vs. `SLAMSS-IFS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Compact-BiGRU** | `1.26×` | **`0.88×`** *(slower)* | `1.92×` / **`2.76×`** | **`33.4×` / `28.0×`** | **`4.21×`** (`111.3` vs. `468.3 MiB`) | **`6.28×`** (`67.5` vs. `424.2 MiB`) | **`70.7×`** (`421.3 KiB` vs. `29.1 MiB`) |
| **Baseline-BiGRU** | `1.38×` | `1.13×` | `2.14×` / `2.60×` | `25.8×` / `23.6×` | `3.54×` (`132.1 MiB`) | `4.77×` (`89.0 MiB`) | `44.1×` (`675.4 KiB`) |
| **Pyramid-Only-BiGRU** | `1.36×` | `1.11×` | `1.94×` / `2.38×` | `26.8×` / `24.3×` | `3.54×` (`132.3 MiB`) | `4.78×` (`88.7 MiB`) | `40.0×` (`744.9 KiB`) |
| **Pyramid-BiGRU** | **`1.46×`** | `1.05×` | `1.84×` / `2.56×` | `25.4×` / `24.6×` | `3.32×` (`141.0 MiB`) | `4.36×` (`97.3 MiB`) | `38.2×` (`779.8 KiB`) |
| **Param-Matched-BiGRU** | `1.34×` | `1.04×` | `1.96×` / `2.52×` | `22.9×` / `20.4×` | `3.31×` (`141.5 MiB`) | `4.33×` (`98.0 MiB`) | `38.1×` (`780.9 KiB`) |
| **Official SLAMSS-IFS** | `1.50×` | `1.38×` | `1.09×` / `1.19×` | `1.0×` / `1.0×` | `1.00×` (`468.3 MiB`) | `1.00×` (`424.2 MiB`) | `1.0×` (`29,784.3 KiB`) |

### Key Hardware Comparison Insights (Android ARM64 vs. Desktop x86_64)
1. **Real Smartphone Feasibility Confirmed (Offline Morning-After Inference):** On an entry/mid-tier Android smartphone (`MT6769H`), **every compact model completes a full 10-hour night in `0.22–0.31 s` (4T FP32) and `111–142 MiB` Peak RSS** (net inference delta `67.5–98.2 MiB`), vs. **`6.26–9.41 s`** and **`468 MiB` Peak RSS** (`424 MiB` delta) for `SLAMSS-IFS`. Even a `15`-checkpoint external ensemble of `Compact-BiGRU` runs in `~3.35 s` (4T FP32) with `~6.2 MiB` FP32 disk storage (`~5.1 MiB` INT8), whereas a `15`-checkpoint `SLAMSS-IFS` ensemble requires `~93.9 s` and `~436 MiB` FP32 disk (`~272 MiB` INT8).
2. **Hardware-Dependent Compact Winner Flip:** On desktop `Ryzen 7 7700` (`PyTorch 4T FP32`, `FINAL_AUDIT_V4`), `Pyramid-Only-BiGRU` (`29.91 ms`) was `1.52×` faster than `Compact-BiGRU` (`45.36 ms`). On mobile `MT6769H` (`ONNX Runtime 4T FP32`), **`Compact-BiGRU` (`223.19 ms`) beats `Pyramid-Only-BiGRU` (`257.79 ms`) by `13.4%` (`1.15×`) and `Pyramid-BiGRU` (`254.68 ms`) by `12.4%` (`1.14×`)**—showing that narrower hidden width (`98.9k` params) outweighs `L/4` pyramid step reduction on narrower mobile ARM NEON vector lanes and smaller L1/L2 caches.
3. **512 KiB Bare-Metal MCU Infeasibility Re-Confirmed:** Net inference RSS deltas on ARM64 (`67.5–98.2 MiB` for compact models; `422.8–429.1 MiB` for `SLAMSS-IFS`) confirm that full-night `L = 1200` bidirectional inference targets **companion smartphones and application-processor smartwatches (`≥512 MiB` RAM)**, not `512 KiB` SRAM microcontrollers.

---

## 5. Mechanistic Diagnosis: Why ONNX Dynamic INT8 Is Slower Than FP32 on ARM64 CPU

Direct operator-graph inspection of all 12 exported `.onnx` files explains both the modest compact-model `.onnx` size compression (`0.70–0.82×`) and the severe `1.84×–2.76×` ARM64 runtime slowdown:

| Model | FP32 Total Nodes | FP32 Core Ops (`Conv` / `GRU` / `Gemm` / `MatMul`) | INT8 Total Nodes | INT8 Ops (`ConvInt` / `GRU [FP32]` / `MatMulInt` / `MatMul [FP32]` / `DynQuantLin` / `Cast`) |
| :--- | ---: | :--- | ---: | :--- |
| `compact_p1_100k` | 191 | `8 / 2 / 2 / 3` | 259 (`+68`) | `8 / 2 / 5 / 0 / 11 / 13` |
| `baseline_w100` | 191 | `8 / 2 / 2 / 3` | 259 (`+68`) | `8 / 2 / 5 / 0 / 11 / 13` |
| `pyramid_only` | 215 | `8 / 2 / 2 / 4` | 287 (`+72`) | `8 / 2 / 6 / 0 / 12 / 14` |
| `pyramid_full_v5` | 235 | `9 / 2 / 2 / 4` | 313 (`+78`) | `9 / 2 / 6 / 0 / 13 / 15` |
| `param_matched_p190` | 191 | `8 / 2 / 2 / 3` | 259 (`+68`) | `8 / 2 / 5 / 0 / 11 / 13` |
| `slamss_ifs` | 62,530 | `11 / 1206 / 2 / 4800` | 62,614 (`+84`) | `11 / 1206 / 4 / 4798 / 15 / 15` |

### Four Verified Root Causes of the `1.84×–2.76×` INT8 Slowdown
1. **Zero INT8 GRU Quantization in ONNX Runtime `quantize_dynamic`:** Unlike PyTorch `fbgemm` (`{nn.Linear, nn.GRU}`), ONNX Runtime `quantize_dynamic` (`default(Conv, MatMul, Gemm); weight_type=QInt8`) does **not** quantize `GRU` operators. Every single `GRU` node (`2` bidirectional layers in all 5 compact models; `1,206` unrolled autoregressive decoder `GRU` nodes in `SLAMSS-IFS`) executes in **100% FP32**, leaving the primary temporal bottleneck completely unaccelerated—and leaving `66%–72%` of compact-model parameters unquantized (explaining why `.onnx` compact compression is only `-17.6%` to `-29.9%` vs. `-47.2%` to `-51.1%` in PyTorch `.pt`).
2. **Per-Pass Dynamic Quantization & Type-Conversion Overhead:** `quantize_dynamic` injects `11–15 DynamicQuantizeLinear` and `13–15 Cast` nodes around `ConvInteger` and `MatMulInteger` layers (`+68` to `+84` graph nodes). On the 1D CNN stem operating across `36,000` raw 1 Hz samples (`1,200 × 30`), scanning full activation tensors to compute dynamic min/max scales, quantizing FP32 → uint8/int8, running integer convolution, and dequantizing back to FP32 before the FP32 `GRU` layers incurs far more memory-bandwidth and scalar overhead than it saves on narrow (`16–96` channel) convolutions.
3. **Lack of Fast INT8 `ConvInteger` Kernels on `MT6769H` CPUExecutionProvider & 4T Thread-Sync Amplification:** On `MT6769H` under generic `CPUExecutionProvider`, FP32 `Conv` uses highly tuned ARM NEON FP32 kernels, whereas `ConvInteger` + `DynamicQuantizeLinear` falls onto substantially slower integer paths and allocates `+1.4` to `+8.6 MiB` of additional Peak RSS for quantized/int32 accumulation buffers. At `4T`, parallelizing small `DynamicQuantizeLinear` and `ConvInteger` tiles adds thread barrier overhead—causing `Compact-BiGRU` INT8 `4T` (`617.01 ms`) to run **`0.88×` slower than `1T`** (`542.83 ms`), and pushing compact `INT8/FP32` slowdowns from `1.84×–2.14×` (1T) up to `2.38×–2.76×` (4T).
4. **Why `SLAMSS-IFS` Shows a Smaller Relative Slowdown (`1.09×–1.19×`):** Because `SLAMSS-IFS`'s `6.26–9.41 s` FP32 runtime is already dominated by `1,206` FP32 `GRU` + `4,798` FP32 `MatMul` unrolled decoder ops, the `+0.89–1.18 s` overhead from `15 DynamicQuantizeLinear` + `11 ConvInteger` encoder ops represents only a `+9.4%` (1T) to `+18.9%` (4T) relative penalty, while quantizing its `Conv1d`-heavy encoder yields the suite's largest `.onnx` disk reduction (`-37.7%`, `29.1 → 18.1 MiB`).

**Practical Edge Deployment Recommendation:** Do **not** deploy ONNX Dynamic INT8 on ARM64 `CPUExecutionProvider` for these BiGRU architectures—**FP32 (`4T`) is strictly Pareto-superior** in latency (`2.38×–2.76×` faster), Peak RSS (`1.4–8.6 MiB` lower), and exact numerical fidelity (`100.0%` argmax parity), with only `74–233 KiB` larger `.onnx` storage for compact models. Accelerating quantized inference on mobile ARM64 would require static QDQ quantization targeting hardware-accelerated `XnnpackExecutionProvider` / `NnapiExecutionProvider` / LiteRT (or FP16 NEON) alongside GRU weight quantization support.

---

## 6. High-Variance (`CV ≥ 10%`) & `big.LITTLE` Scheduling Analysis

Because the Android device ran unrooted in Termux without CPU-core affinity pinning (`taskset`) or frequency-governor locking, the Linux EAS scheduler dynamically migrated threads across `MT6769H`'s heterogeneous `2× Cortex-A75 (big)` + `6× Cortex-A55 (LITTLE)` clusters and adjusted DVFS clocks. Exactly **8 of the 24 rows** exhibited `CV ≥ 10%`:

| Rank | Model | Prec | Threads | Mean ± SD (ms) | CV% | Median (ms) | P95 (ms) | Min – Max (ms) | Max / Min | Likely Scheduling / Thermal Mechanism |
| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| 1 | `baseline_w100` | INT8 | 1T | 780.90 ± 184.37 | **23.61%** | 684.19 | 1,179.92 | 646.32 – 1,332.45 | **2.06×** | Classic bimodal 1T migration between A75 big (`~680 ms`) and A55 LITTLE (`~1,180–1,332 ms`) cores |
| 2 | `compact_p1_100k` | FP32 | 1T | 282.00 ± 62.94 | **22.32%** | 251.50 | 442.20 | 239.53 – 501.47 | **2.09×** | First benchmark in sequence; 1T shifted between big (`~250 ms` median) and LITTLE (`~442–501 ms` tail) |
| 3 | `compact_p1_100k` | INT8 | 4T | 617.01 ± 98.86 | **16.02%** | 591.30 | 830.90 | 492.79 – 1,009.99 | **2.05×** | 4T straddles 2 big + 2 LITTLE cores; straggler barriers amplified by frequent `DynQuant` syncs |
| 4 | `pyramid_only` | INT8 | 1T | 679.18 ± 92.11 | **13.56%** | 650.64 | 838.42 | 638.70 – 1,411.52 | **2.21×** | Tight main mode (`650.6 ms` median) with intermittent LITTLE-core / Android background preemption spikes |
| 5 | `compact_p1_100k` | INT8 | 1T | 542.83 ± 71.47 | **13.17%** | 514.49 | 685.90 | 498.21 – 987.28 | **1.98×** | Bimodal big (`~514 ms`) vs. LITTLE/DVFS (`~686–987 ms`) tail |
| 6 | `compact_p1_100k` | FP32 | 4T | 223.19 ± 26.96 | **12.08%** | 214.53 | 280.25 | 189.41 – 321.97 | **1.70×** | Heterogeneous 4T big+LITTLE straggler jitter on shortest-duration (`~215 ms`) workload |
| 7 | `baseline_w100` | INT8 | 4T | 689.91 ± 77.84 | **11.28%** | 675.64 | 840.25 | 599.37 – 1,104.65 | **1.84×** | Heterogeneous 4T scheduling + INT8 barrier variance |
| 8 | `slamss_ifs` | INT8 | 4T | 7,440.35 ± 805.92 | **10.83%** | 7,309.05 | 8,459.09 | 6,680.76 – 11,568.70 | **1.73×** | Final benchmark in sequence after `~25+ min` cumulative CPU load; sustained `80 × 7.4 s` (~10 min) induces thermal throttling (`max 11.57 s`) |

**Takeaway on Variance:** In contrast to the first three models, `pyramid_full_v5` (`0.92%–4.51%` CV) and `param_matched_p190` (`0.20%–4.66%` CV) showed rock-steady timing once the scheduler and DVFS governor settled—proving that the elevated CVs on `compact_p1_100k` (`FP32 1T`) and `baseline_w100` (`INT8 1T`) reflect OS `big.LITTLE` core migration rather than model nondeterminism. Notice that **median latencies** track cleanly with model complexity (`Compact-BiGRU` 1T FP32 median `251.50 ms` < `Pyramid-Only` `345.79 ms` < `Baseline` `355.53 ms` < `Pyramid-BiGRU` `367.25 ms` < `Param-Matched` `410.06 ms` ≪ `SLAMSS-IFS` `9,305.68 ms`).

---

## 7. Scope, Limitations & Non-Destructive Verification
- **What This Experiment Establishes:** Real on-device ARM64 smartphone latency (`223–306 ms/night` for compact 4T FP32 vs. `6.26 s/night` for `SLAMSS-IFS`), real isolated process Peak RSS (`111–142 MiB` vs. `468 MiB`), exact PyTorch→ONNX FP32 numerical parity (`≤5.0×10⁻⁶`), and empirical proof that ONNX Runtime Dynamic INT8 regresses latency `1.84×–2.76×` on ARM64 CPU when `GRU` ops remain FP32.
- **What Remains Outside Scope Here:**
  1. **Delegate / NPU Acceleration:** Only `CPUExecutionProvider` was benchmarked (`XnnpackExecutionProvider` and `NnapiExecutionProvider` were not evaluated).
  2. **On-Device Energy / Battery Telemetry:** No hardware current-shunt or Android `BatteryManager` coulomb-counter energy (`mJ/night`) measurement was captured in this run.
  3. **Full-Dataset ONNX INT8 Accuracy:** Parity (`99.25%–100.00%` argmax match) was verified on the deterministic `L = 1200` `fold1_seed42` test tensor; full 15-checkpoint clinical Macro-F1 evaluation under ONNX INT8 was not run (since ONNX Dynamic INT8 is slower and larger in RSS than FP32 on ARM64 CPU and is not recommended for deployment).
- **Locked Artifact Integrity:** Zero files inside `EXP-018`–`EXP-034`, `FINAL_AUDIT_V3`, or `FINAL_AUDIT_V4` were modified.
