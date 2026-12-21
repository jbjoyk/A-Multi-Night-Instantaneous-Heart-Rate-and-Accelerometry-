# FINAL RESEARCH REPORT: Parameter Scaling, Temporal Context, Cross-Cohort Generalization, Sensor-Dropout Dynamics, and Clinical Calibration in Compact Cardiorespiratory Sleep Staging

## 1. Executive Research Summary

This report synthesizes the complete experimental record, independent checkpoint reproduction, statistical verification, and five newly executed follow-up experiments (`FINAL_AUDIT_V4` Experiments A–D plus `EXP-035` on-device Android ARM64 ONNX benchmarking) investigating four-class sleep staging (Wake, Light [N1+N2], Deep [N3], REM) from wrist-worn instantaneous heart rate (IHR) and accelerometry.

### Headline Research Takeaway (For Advisor Evaluation)
1. **What Is Genuinely Strong and Confirmed:** Across a `540×` parameter sweep (`10.1k` to `5.47M` parameters), wearable cardiorespiratory sleep staging exhibits a sharp empirical internal **capacity knee at `~99k` parameters** (`Compact-BiGRU`, `98,940` params: `66.67%` BIDSleep OOF Macro-F1; `62.51%` SleepAccel `n=25` Ensemble), above which scaling `55.2×` to `5.47M`-parameter `SLAMSS-IFS` (`67.37%` BIDSleep; `62.79%` SleepAccel `n=25` Ensemble) yields only a small, statistically non-significant difference (`Compact − SLAMSS = -0.69 pp [-1.57, +0.15]`, Wilcoxon $p = 0.1498$, Holm $p = 0.4495$ on BIDSleep; `-0.28 pp [-1.79, +1.20]`, $p = 0.6150$ on SleepAccel `n=25`). In sharp contrast, **full-night bidirectional temporal context (`10 h` vs. `30 min`: `+8.46 pp`)** and **IHR+ACC multimodality (`+8.14 pp` over ACC-only)** dominate over parameter count, and all neural models decisively beat a 57-feature classical gradient-boosted baseline (`GBDT-57f`, `50.08%` BIDSleep / `46.20%` SleepAccel).
2. **What New V4 Experiments Resolved:**
   - **Experiment A (Missing `Pyramid-Only-BiGRU` INT8 Closed):** All `6` primary neural models—now including `Pyramid-Only-BiGRU` (`182,468` params)—are verified under PyTorch `fbgemm` Dynamic INT8 (`|ΔMacro-F1| ≤ 0.023 pp` on BIDSleep, `≤ 0.070 pp` on SleepAccel single-model, `≤ 0.049 pp` on SleepAccel ensemble; `-47.2%` to `-51.1%` `.pt` storage reduction for compact models vs. only `-6.4%` for `SLAMSS-IFS`).
   - **Experiment B (Sensor-Dropout Forensics & Controlled Stress Curves):** Dissecting SleepAccel excluded subject `7749105` (`13.6%` motion coverage, `79.7%` HR coverage, `12.4%` joint usable) proved that `Compact-BiGRU`'s `-28.89 pp` collapse (`21.43%` vs. `SLAMSS-IFS` `50.32%`) was caused by **backward-GRU zero-tail poisoning** through `825` consecutive zero-filled tail epochs (stripping the zero tail immediately jumped `Compact-BiGRU` accuracy from `25.21% → 58.82%` and Macro-F1 from `21.43% → 39.54%`). Crucially, controlled synthetic tail-dropout curves across `N = 47` and `n = 25` overturned the `n = 1` impression from `7749105`: on typical nights containing REM, `SLAMSS-IFS` actually collapses *more* (`36.26%` BIDS / `35.71%` SA25 at `86.4%` tail dropout) than `Compact-BiGRU` (`42.77% / 39.02%`) and `Pyramid-Only-BiGRU` (`45.77% / 47.52%`)! Conversely, under mid-night single-modality zero-fill, `SLAMSS-IFS` retains higher resilience at `100%` ACC or IHR loss, while **IHR dropout is `3×–4×` more damaging than ACC dropout** across all architectures.
   - **Experiment C (Inner-Val Probability Calibration & Prior-Shift Clinical Remediation):**
     - *Inner-val temperature scaling* (fitted strictly on BIDSleep `inner_val`, evaluated on disjoint `outer_test` and frozen `SleepAccel`) improves probability calibration (`SLAMSS-IFS` is noticeably more overconfident, `T = 1.241`, than compact models `T = 1.048–1.078`), but cannot fix clinical stage-duration bias.
     - **Important Negative Result:** *Unsupervised Saerens et al. (2002) EM prior-shift adaptation* (zero SleepAccel PSG labels) **catastrophically fails** under Dreem 2 → PSG transfer (collapsing `Compact-BiGRU` Macro-F1 `62.51% → 54.80%` and doubling Light bias `-76.7 → -152.3 min`) because conditional/concept shift violates EM's pure label-shift assumption.
     - **Exploratory / Transductive Diagnostic Result:** *Target-cohort label-informed, leave-one-participant-out (LOPO) transductive prior adjustment* (`lopo_normative_prior` in `clinical_prior_remediation.csv` — excludes the held-out participant's own PSG labels, but estimates the target class prior from the PSG labels of the other `24` SleepAccel participants; avoids direct test-participant label leakage, yet is **NOT** zero-label deployment and **NOT** an independent zero-label external evaluation) removes `69%–88%` of uncalibrated Light-sleep bias (`Compact-BiGRU`: `-76.7 → -23.9 min`, MAE `76.7 → 37.9 min`; `Pyramid-Only-BiGRU`: `-57.4 → -8.5 min`; `SLAMSS-IFS`: `-58.5 → -7.1 min`) while boosting Macro-F1 (`+0.70` to `+1.66 pp`), Accuracy (`+3.20` to `+4.47 pp`), and $\kappa$ (`+0.015` to `+0.039`) across all four models. Residual MAEs (`33.8–38.5 min`) and increased TST bias (`+18.3` to `+21.2 min`) confirm clinical-grade single-night agreement is still not achieved. **Independent zero-label prior adaptation remains unresolved** (an independent published-reference fixed prior from Ohayon et al., 2004 was audited and left unrun due to R&K vs. AASM scoring and TST vs. TIB denominator incompatibility; see Section 7.2).
   - **Experiment D (Repeated-Measures Bland–Altman 2007 & Live Allocator Memory Profiling):**
     - Computing Bland & Altman (2007) single-night repeated-measures LoAs across all `246` BIDSleep nights for all `8` primary models proved that participant-averaging (`N = 47`) shrinks single-night LoAs by **`23.6%–47.1%`** (`Compact-BiGRU` TST: `[-22.5, +35.4]` participant-averaged vs. **`[-40.3, +53.2] min`** single-night).
     - Measuring **live PyTorch CUDA allocator peak memory** (`L = 1200`, FP32, `B = 1`) alongside isolated host-CPU OS `ru_maxrss` deltas (`27.1–172.3 MiB`) and top-2 leaf-output proxies (`6.59–35.16 MiB`) revealed GPU allocation peaks of **`38.30 MiB`** (`Compact-BiGRU`), **`24.94 MiB`** (`Pyramid-Only-BiGRU`), and **`278.61 MiB`** (`SLAMSS-IFS`) — across all memory domains, full-night `L = 1200` inference decisively rules out `512 KiB` SRAM MCUs (see Section 8 for exact GPU vs. CPU domain differences, including `BiGRU-10k`'s first-pass CUDA retention).
   - **Experiment E (`EXP-035` On-Device Android ARM64 ONNX Benchmark — Real Smartphone Profiling Closed):** Exporting all `6` primary neural models (`FP32` + `Dynamic INT8`, opset 17; FP32 parity `≤ 5.01×10⁻⁶`, `100%` argmax match) and benchmarking all `24` isolated subprocess configs (`6 models × {FP32, INT8} × {1T, 4T}`, `L = 1200`) on an `Infinix X6831` smartphone (`MediaTek MT6769H` octa-core `aarch64`, Android 13, `ONNX Runtime 1.27.0` `CPUExecutionProvider`) proved that **`Compact-BiGRU` (`421.3 KiB` FP32 `.onnx`) runs a full 10-hour night in `223.19 ± 26.96 ms` (4T FP32; P95 `280.25 ms`) and `111.31 MiB` Peak RSS (`67.52 MiB` net ΔRSS)** — **`28.0×` faster (4T) / `33.4×` faster (1T)** and **`4.21×` lower Peak RSS (`6.28×` lower ΔRSS)** than `SLAMSS-IFS` (`6,258.81 ms` 4T / `9,411.72 ms` 1T, `468.28 MiB` Peak RSS, `29,784.3 KiB` `.onnx`). Crucially, **ONNX Dynamic INT8 regresses ARM64 CPU latency by `1.84×–2.76×` on compact models** because `GRU` ops remain FP32 while dynamic activation quantization adds runtime overhead, making **FP32 (`4T`) strictly Pareto-superior on ARM64 `CPUExecutionProvider`**.
3. **What Remains Unproven / Blocked:** Confirmatory non-inferiority (no prospectively preregistered margin; `n = 25` external sample is underpowered), external training-recipe transfer (empirically refuted: `+1.89 pp` internal gain becomes `-0.01 pp` externally), **independent zero-label prior adaptation for PSG clinical agreement**, mobile accelerator-delegate profiling (`NNAPI`/`XNNPACK`), and physical energy/battery consumption (Linux RAPL / `perf` blocked by `CVE-2020-8694` / `perf_event_paranoid`; Android coulomb-counter energy unmeasured).

---

## 2. Verified Environment, Datasets, and Experimental Protocol

### 2.1 Verified Software & Host Hardware Environment
Audited live via `FINAL_AUDIT_V3/scripts/01_inventory_and_env.py`:
- **OS / Kernel:** `Ubuntu 24.04.1 LTS`, **`Linux 7.0.0-44-generic`** (`x86_64`)
- **CPU / RAM:** `AMD Ryzen 7 7700 8-Core Processor` (`16` logical threads), `30.48 GiB` usable RAM
- **GPUs:** `2 × NVIDIA GeForce RTX 3060` (`12,288 MiB` VRAM each), Driver `595.112.07`, CUDA `13.0`
- **Python / ML Stack (`.venv/bin/python`, `uv`-managed):** `Python 3.14.7`, `PyTorch 2.14.1+cu130` (`fbgemm` CPU quantization backend), `ONNX 1.24.0`, `ONNX Runtime 1.32.0`, `NumPy 2.5.3`, `SciPy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.0.6`, `matplotlib 3.11.2`. Note: root `requirements.txt` is unpinned; exact pinned freeze is recorded in `experiments/EXP-034_professor_audit/report/environment_lock.txt`.
- **On-Device Edge Smartphone (`EXP-035`):** `INFINIX Infinix X6831` (`MediaTek MT6769H` octa-core `aarch64`, `2× Cortex-A75 + 6× Cortex-A55`, `cpu_count = 8`), `Android 13` (`Android-13-aarch64-64bit-ELF`), Termux `Python 3.13.13`, `ONNX Runtime 1.27.0` (`CPUExecutionProvider`), `NumPy 2.4.4`.

### 2.2 Verified Dataset Provenance & Ground-Truth Modalities
1. **Internal Development Cohort — `BIDSleep v1.0.0`** (PhysioNet DOI `10.13026/rees-1092`; confirmed `v1.0.0` on disk, correcting prior `v1.0.1` references):
   - **Cohort:** `47` adults, `253` raw overnight recordings (`3–7` raw nights/participant). After excluding `7` recordings failing `< 60%` usable sensor coverage, **`246` usable nights** remain (`2–7` usable nights/participant: distribution `{2:1, 3:4, 4:9, 5:10, 6:15, 7:8}`, median `5.0`, mean `5.23`) containing **`203,338` unique valid 30-s epochs** (`610,014 = 203,338 × 3 seeds` seed-pooled evaluation observations; repeated seeds are NOT independent dataset epochs).
   - **Reference Labels:** Expert-reviewed dry-electrode **Dreem 2 EEG headband** (`expert_label` in `labels.mat`: `0=Wake, {1,2}=Light, 3=Deep, 4=REM, 5=Unknown → -100`).
   - **Signals & Preprocessing:** Native PPG IHR median sampling interval is `5.00 s` (`0.2000 Hz` = `6.0` independent samples per 30-s epoch), linearly interpolated to `1 Hz` (`30` samples/epoch); triaxial accelerometry is converted to **1-channel Euclidean magnitude** ($\sqrt{x^2+y^2+z^2}$) at `1 Hz`. Both channels undergo **within-night robust median/IQR scaling** `(x - median) / max(IQR, floor)` clipped to `[-10, +10]` (zero cross-subject leakage). Recording-level metadata is `x_meta = [freq, 0, 0, hr_mean, hr_std]` with circadian clock/time channels zeroed (NOT demographic age/sex/BMI).
   - **Verified Stage Distribution:** Pooled valid cache (`246` nights): **`10.83%` Wake, `44.20%` Light, `18.91%` Deep, `26.06%` REM** (raw 253-night participant-averaged: `10.97% / 44.51% / 18.55% / 25.97%`).

2. **External Out-of-Distribution Cohort — `SleepAccel v1.0.0`** (PhysioNet DOI `10.13026/hmhs-py35`; Walch et al., *SLEEP* 2019):
   - **Verified 1:1:1 Cohort Structure:** Direct audit of `data/external/sleepaccel_v1.0.0/` confirmed exactly `31` HR files, `31` motion files, and `31` label files with `31` unique IDs: **`N = 31` participants = `31` single-night in-lab PSG recordings**. Native HR median sampling interval is `5.00 s` (`0.2000 Hz`, range `5.0–7.0 s`).
   - **Prospective QC Rule Provenance:** `n_epochs >= 600` ($\ge 5.0$ h) AND `usable_frac >= 0.60`, locked in Git commit `c4947de` (`2026-11-22 23:14:01 +0600`), **`95` minutes before** first external inference (`bfdfae4`, `2026-11-23 00:49:00 +0600`).
   - **Primary QC-Clean Cohort (`n = 25`):** `22,633` valid 30-s epochs (`8.24%` Wake, `57.74%` Light, `11.08%` Deep, `22.94%` REM; participant `1455390` has `0` reference Deep epochs).
   - **Excluded Sensitivity Stratum (`n = 6`; total `N = 31`, `25,138` valid epochs):** `5` short recordings (`3509524`: 417 ep / 100.0% usable; `4018081`: 510 ep / 97.3%; `46343`: 567 ep / 97.7%; `5132496`: 465 ep / 100.0%; `759667`: 475 ep / 95.6%) plus `1` severe sensor-dropout night (`7749105`: 960 ep, **`13.6%` accelerometry coverage vs. `79.7%` HR coverage → `12.4%` joint usable**).
   - **Cross-Cohort Shift:** In-lab PSG (`SleepAccel`) has **`+13.5 pp` more Light sleep** (`57.7%` vs. `44.2%`) and **`-7.8 pp` less Deep sleep** (`11.1%` vs. `18.9%`) than home Dreem 2 (`BIDSleep`).

### 2.3 Splits, Training Recipe & Audit-Verified Discrepancies
- **5-Fold Participant-Disjoint Nested CV (`review_package/fold_manifests.csv`, SHA-256 `36d840207e937081655438a9aa4170a682cfb90e9bac3fb63c8ec0d9b15adfcf`):** Strictly zero subject or night overlap across `inner_train` (32–33 subjects), `inner_val` (5 subjects, early stopping), and `outer_test` (9–10 subjects; all 47 subjects tested once). `3` seeds (`42, 123, 2024`) × `5` folds = `15` checkpoints per neural model.
- **Verified Unified Training Recipe (`EXP-029/030/031/034` source code):** `Adam(lr=1e-4, weight_decay=0.0)`, batch size `4` nights, **`max_epochs = 100`, `min_epochs = 40`, `patience = 25`**, `grad_clip = 1.0`, FP32 `CE + 0.01 × RCCLoss` outside AMP autocast, **no cosine scheduler** (`Legacy-BiGRU` uses earlier fixed `3,200`-step Adam).
- **Verified Model Chronology:** `Pyramid-Only-BiGRU` (`pyramid_only`) checkpoints were originally trained on **`2026-11-24 02:13` in `EXP-029`** (prior to `EXP-030`/`EXP-031`) and evaluated externally on `SleepAccel` during `EXP-034`.
- **Protocol Deviations Disclosed:** (i) `SLAMSS-IFS` (`5,465,768` params) faithfully matches the official `BIDSLabUMass/SLAMSS-IFS` repository code (`GRU` + `cnn3`, NOT Song et al.'s paper text describing ~666k BiLSTM), adapted to our circadian-neutralized 5-fold CV with `teacher_forcing_ratio = 0.0`; (ii) `GBDT-57f` fits `HistGradientBoostingClassifier` on `inner_train + inner_val` with random 15% epoch early stopping (outer test strictly disjoint; favors GBDT yet it trails by `> 16 pp`).

---

## 3. Primary Benchmark, Capacity Breakpoint, Ablations & Multi-Axis Pareto Analysis

### 3.1 Verified FP32 Primary & Capacity Scaling Results (`BOOTSTRAP_RESULTS.csv`)

| Model | Live Params | BIDSleep (`N=47`, OOF) Macro-F1 (%) [95% CI] | BIDS Acc / $\kappa$ | SleepAccel `n=25` Single (%) [95% CI] | SleepAccel `n=25` Ens (%) [95% CI] | SA25 Ens Acc / $\kappa$ | SleepAccel `N=31` Ens (%) [95% CI] |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **BiGRU-10k** | 10,124 | 62.75 ± 7.76 [60.49, 64.84] | 64.18% / 0.473 | 56.28 ± 8.76 [52.86, 59.66] | 57.26 ± 8.97 [53.75, 60.68] | 63.30% / 0.437 | 57.66 ± 10.98 [53.75, 61.36] |
| **BiGRU-25k** | 25,060 | 64.89 ± 7.60 [62.63, 66.94] | 66.07% / 0.502 | 59.25 ± 8.72 [55.78, 62.50] | 60.73 ± 8.68 [57.27, 63.95] | 66.34% / 0.483 | 60.83 ± 11.21 [56.71, 64.57] |
| **BiGRU-43k** | 43,108 | 65.61 ± 7.48 [63.36, 67.63] | 66.80% / 0.514 | 59.77 ± 8.67 [56.33, 63.06] | 61.11 ± 9.11 [57.50, 64.47] | 66.51% / 0.487 | 61.49 ± 11.71 [57.20, 65.46] |
| **BiGRU-50k** | 50,388 | 65.84 ± 7.67 [63.54, 67.89] | 67.04% / 0.516 | 59.78 ± 8.79 [56.30, 63.08] | 61.22 ± 9.39 [57.50, 64.76] | 66.38% / 0.486 | 61.39 ± 11.58 [57.22, 65.30] |
| **Compact-BiGRU** | **98,940** | **66.67 ± 7.57** [64.41, 68.73] | 67.89% / 0.530 | 60.88 ± 8.38 [57.57, 64.04] | 62.51 ± 8.75 [59.06, 65.81] | 67.52% / 0.503 | 62.51 ± 12.00 [58.01, 66.44] |
| **Legacy-BiGRU** | 163,940 | 64.79 ± 7.45 [62.59, 66.83] | 66.18% / 0.508 | 60.51 ± 8.26 [57.22, 63.63] | 62.94 ± 9.07 [59.36, 66.34] | 68.04% / 0.512 | 62.94 ± 10.10 [59.30, 66.31] |
| **Baseline-BiGRU** | 163,940 | 66.68 ± 7.11 [64.53, 68.63] | 67.97% / 0.531 | 61.23 ± 8.10 [58.07, 64.28] | 62.93 ± 8.53 [59.59, 66.15] | 67.94% / 0.505 | 63.43 ± 10.60 [59.61, 67.09] |
| **Pyramid-Only-BiGRU** *(Expl.)* | **182,468** | 66.92 ± 7.05 [64.82, 68.87] | 68.47% / 0.534 | **62.32 ± 8.49** [58.96, 65.55] | **63.96 ± 8.81** [60.49, 67.29] | **69.98% / 0.528** | **64.55 ± 10.67** [60.64, 68.15] |
| **Pyramid-BiGRU** | 190,788 | 66.74 ± 6.81 [64.69, 68.61] | 68.17% / 0.530 | 61.78 ± 8.64 [58.35, 65.04] | 63.51 ± 9.17 [59.94, 67.00] | 69.30% / 0.521 | 64.21 ± 10.84 [60.31, 67.86] |
| **Parameter-Matched-BiGRU** | 190,940 | 66.60 ± 6.85 [64.53, 68.47] | 67.92% / 0.529 | 61.52 ± 8.18 [58.28, 64.57] | 63.42 ± 8.56 [60.08, 66.62] | 68.65% / 0.517 | 63.94 ± 11.70 [59.58, 67.83] |
| **SLAMSS-IFS** | **5,465,768** | **67.37 ± 6.73** [65.36, 69.19] | **68.75% / 0.538** | 61.08 ± 7.64 [57.98, 63.92] | 62.79 ± 7.99 [59.58, 65.80] | 69.23% / 0.520 | 63.60 ± 8.87 [60.44, 66.64] |
| **GBDT-57f** | Classical | 50.08 ± 5.35 [48.57, 51.58] | 50.97% / 0.314 | 45.67 ± 9.55 [41.77, 49.14] | 46.20 ± 10.32 [41.99, 49.94] | 50.82% / 0.299 | 46.49 ± 11.38 [42.40, 50.27] |

*Full pooled per-stage Precision/Recall/Specificity/F1 and $4\times 4$ confusion matrices appear in `Tables S1–S2` of [`SUPPLEMENTARY_TABLES_V4.md`](../TABLES/SUPPLEMENTARY_TABLES_V4.md).*

![Figure 1: Capacity breakpoint sweep (`10.1k` to `5.47M` parameters) and multi-axis Pareto planes (Macro-F1 vs. INT8 serialized storage and host-CPU 4T latency).](../FIGURES/fig_v4_01_capacity_and_pareto.png)

### 3.2 Decoupled Ablation Findings (Anchored to `Baseline-BiGRU`, `66.68%` BIDS / `62.93%` SA25 Ens)
- **Temporal Context (`L = 1200` vs. `600` vs. `60`):** Restricting window length to `5 h` (`L = 600`) drops **`-3.19 pp`** internally (`63.49%`) and **`-2.69 pp`** externally (`60.24%`); restricting to `30 min` (`L = 60`) drops **`-8.46 pp`** internally (`58.22%`, Deep `-16.1 pp`) and **`-5.86 pp`** externally (`57.07%`).
- **Modality Contributions:** Removing IHR (`ACC-Only`) collapses Macro-F1 by **`-8.14 pp`** internally (`58.54%`, REM `-17.9 pp`) and **`-12.86 pp`** externally (`50.07%`, REM `-31.6 pp`), leaving Wake unchanged. Removing accelerometry (`IHR-Only`) costs `-1.43 pp` internally (`65.25%`) and `-2.64 pp` externally (`60.29%`), primarily in Wake (`-5.3` / `-7.9 pp`). Removing recording-level metadata (`x_meta`) has **zero effect** (`-0.04 pp` BIDS / `-0.01 pp` SA25).
- **Architectural Decoupling (`FiLM` vs. `2-Scale Pyramid`):** `FiLM-BiGRU` (`172.3k`) adds **`-0.01 pp`** internally (`66.67%`) and **`+0.04 pp`** externally (`62.97%`), and adding FiLM on top of the pyramid (`Pyramid-BiGRU` vs. `Pyramid-Only-BiGRU`) degrades both BIDSleep (`-0.18 pp`) and SleepAccel (`-0.45 pp`). Conversely, `Pyramid-Only-BiGRU` (`182.5k`) improves external `n = 25` Ensemble by **`+1.03 pp [+0.14, +1.92]`** ($d_z = +0.446$) over `Baseline-BiGRU` while cutting 4T host-CPU latency by `-28.2%` (`29.91 ms`).

![Figure 7: Decoupled architectural, modality, and context ablations relative to `Baseline-BiGRU`, paired with external SleepAccel (`n = 25`) pooled per-stage F1.](../FIGURES/fig_v4_07_ablations_and_per_stage.png)

### 3.3 Multi-Axis Pareto Analysis (Hardware-Dependent)
- **Macro-F1 vs. Params & INT8 `.pt` Storage:** `Compact-BiGRU` (`98.9k`, `210.0 KiB`) sits at the internal capacity knee; `Pyramid-Only-BiGRU` (`182.5k`, `359.2 KiB`) strictly dominates `Pyramid-BiGRU`, `Parameter-Matched-BiGRU`, and externally dominates `SLAMSS-IFS` (`20,006 KiB`).
- **Macro-F1 vs. Host-CPU 4T Latency:** **`Pyramid-Only-BiGRU` (`29.91 ms`) strictly dominates EVERY other compact model** (even `BiGRU-10k` at `35.17 ms`) because its $L/4$ coarse branch reduces serial recurrent steps by `37.5%`.
- **Hardware Reversal on GPU (`RTX 3060 B = 1`):** `Compact-BiGRU` (`3.29 ms`) is **`4.6×` faster** than `Pyramid-Only-BiGRU` (`15.14 ms`) due to cuDNN multi-branch kernel overhead.
- **On-Device Smartphone ARM64 Ranking (`Infinix X6831 / MT6769H`, ONNX `4T FP32`, `EXP-035`):** Unlike desktop x86_64 where `Pyramid-Only-BiGRU` led, **`Compact-BiGRU` (`223.19 ms`, `111.31 MiB` Peak RSS)** is the fastest and lowest-memory model overall on ARM64, beating `Pyramid-BiGRU` (`254.68 ms`), `Pyramid-Only-BiGRU` (`257.79 ms`), `Baseline-BiGRU` (`264.99 ms`), `Parameter-Matched-BiGRU` (`306.32 ms`), and `SLAMSS-IFS` (`6,258.81 ms`, `28.0×` slower).

---

## 4. Reconciled Statistical Audit (Exact `PAIRED_COMPARISONS.csv` + Repeated-Night Clustering)

All inferential statistics use the **participant** as the sole independent unit (`N = 47` on BIDSleep, concatenating usable nights per `(participant, seed)` and averaging across `3` seeds; `n = 25` and `N = 31` on SleepAccel, `1` night per participant), with consistent **`Model A − Model B`** sign direction everywhere ([`fig_v4_02_paired_stats_and_cluster_ci.png`](../FIGURES/fig_v4_02_paired_stats_and_cluster_ci.png); full 55-row table in `Table S5`).

| Cohort (Mode) | Comparison (`Model A − Model B`) | Mean $\Delta$ (pp) | 95% Boot CI (pp) | Wilc. $p$ (2s) | Holm $p$ (`m=8` / `m=4`) | Cohen's $d_z$ | W/L/T | LOPO Max Shift | Post-Hoc NI `-1.50` / `-2.00` ($p_{\text{boot}}$) |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: | :--- | ---: | :--- |
| **BIDSleep (`N=47`)** | `Compact-BiGRU` − `SLAMSS-IFS` | **-0.69** (`-0.6948`) | [-1.57, +0.15] | **0.1498** | **0.4495** / 0.2996 | -0.229 | 17/30/0 | 0.17 | 0.0351 (Fail) / 0.0021 (Pass*) |
| **BIDSleep (`N=47`)** | `Baseline-BiGRU` − `SLAMSS-IFS` | **-0.69** (`-0.6895`) | [-1.44, +0.09] | **0.0478** | **0.2388** / 0.1433 | -0.255 | 15/32/0 | 0.17 | 0.0175* / 0.0005* (Wilc `-1.50`: 0.0330 Fail) |
| **BIDSleep (`N=47`)** | `Pyramid-BiGRU` − `SLAMSS-IFS` | **-0.63** | [-1.36, +0.16] | **0.0242** | **0.1455** / — | -0.235 | 18/29/0 | 0.19 | 0.0099* / 0.0001* |
| **BIDSleep (`N=47`)** | `Pyramid-Only-BiGRU` − `SLAMSS-IFS` | **-0.44** | [-1.30, +0.46] | **0.2005** | **0.4495** / — | -0.145 | 17/30/0 | 0.20 | 0.0076* / 0.0001* |
| **BIDSleep (`N=47`)** | `Baseline-BiGRU` − `Legacy-BiGRU` | **+1.89** | [+1.23, +2.56] | $2.12\times 10^{-6}$ | $1.59\times 10^{-5}$ / $8.48\times 10^{-6}$ | +0.811 | 36/11/0 | 0.11 | Internal recipe superiority confirmed |
| **BIDSleep (`N=47`)** | `Compact-BiGRU` − `GBDT-57f` | **+16.59** | [+15.03, +18.16] | $2.84\times 10^{-14}$ | — | +3.011 | 46/1/0 | 0.37 | Overwhelming neural superiority |
| **SleepAccel `n=25` (Ens)** | `Compact-BiGRU` − `SLAMSS-IFS` | **-0.28** | [-1.79, +1.20] | **0.6150** | 1.0000 | -0.072 | 9/16/0 | 0.32 | 0.0537 (Fail) / 0.0109 (Pass*) |
| **SleepAccel `n=25` (Ens)** | `Pyramid-Only-BiGRU` − `SLAMSS-IFS` | **+1.17** | [-0.61, +2.89] | **0.1730** | 1.0000 | +0.257 | 15/10/0 | 0.49 | 0.0018* / 0.0002* (Exploratory) |
| **SleepAccel `n=25` (Ens)** | `Baseline-BiGRU` − `Legacy-BiGRU` | **-0.01** | [-1.03, +1.03] | **0.8949** | 1.0000 | -0.003 | 11/14/0 | 0.22 | **Null external recipe transfer** |
| **SleepAccel `N=31` (Ens)** | `Compact-BiGRU` − `SLAMSS-IFS` | **-1.09** | [-3.59, +0.94] | **0.5294** | 1.0000 | -0.167 | 12/19/0 | **0.93** | 0.3371 (Fail) / 0.2113 (Fail) |

*Asterisks denote strictly post-hoc exploratory margin checks (neither `-1.50` nor `-2.00 pp` was prospectively prespecified). Confirmatory non-inferiority and TOST equivalence are NOT established.*

### Repeated-Night Clustering Sensitivity Check (`BIDSleep`, `246` Nights / `47` Participants)
- Participant-concatenated Macro-F1 (primary): `Compact − SLAMSS = -0.69 pp [-1.57, +0.15]`, $p = 0.1498$.
- Mean-of-nights Macro-F1 per participant (`N = 47`): `Compact = 65.41%`, `SLAMSS = 66.16%`, `diff = -0.75 pp [-1.58, +0.04]`, $p = 0.1142$.
- **Two-stage cluster bootstrap** (resampling participants, then resampling nights within participants): **`95% CI [-1.75, +0.25] pp`** (`+0.28 pp` wider than single-stage participant bootstrap, confirming `-1.50 pp` non-inferiority fails under cluster resampling too).

Subject-level variance is high (inter-subject SD ~7.5 pp); the worst-performing subjects across all models consistently include Bidslab47 (40.7–48.9% Macro-F1) and Bidslab15 (42.6–44.6%).

![Figure 2: Participant-level paired Macro-F1 differences (`Model − SLAMSS-IFS`) with 95% bootstrap CIs across BIDSleep (`N = 47`, overlaying two-stage cluster bootstrap CI) and SleepAccel (`n = 25` QC-clean and `N = 31` sensitivity).](../FIGURES/fig_v4_02_paired_stats_and_cluster_ci.png)

---

## 5. Experiment A: Complete 6-Model Dynamic INT8 Quantization Audit

Evaluating all `15` `Pyramid-Only-BiGRU` checkpoints (`01_pyramid_only_int8.py`, `45.2 s`) closed the final INT8 gap (`6 × LinearPackedParams` + `4 × GRU PackedParameter` verified live; `71.98%` of weights quantized; INT8 Macro-F1 `66.90%` BIDSleep `N=47`, `62.27%` Single / `63.92%` Ensemble SleepAccel `n=25`). Complete 6-model summary (`DATA/int8_all_6_models.csv`, `Table S3`):

| Model | Quant-Eligible (%) | INT8 `.pt` Size (KiB) & Reduction | BIDSleep (`N=47`) $\Delta$F1 (pp) [95% CI] ($p$) | SA `n=25` Single $\Delta$F1 (pp) ($p$) | SA `n=25` Ens $\Delta$F1 (pp) ($p$) | Max $|\Delta\kappa|$ |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: |
| **Compact-BiGRU** | 70.54% | `210.01` (**-48.3%**) | `-0.011 [-0.048, +0.025]` (`0.6787`) | `-0.034` (`0.0588`) | `-0.010` (`0.9176`) | `0.00044` |
| **Baseline-BiGRU** | 68.81% | `339.20` (**-48.7%**) | `+0.003 [-0.031, +0.036]` (`0.8298`) | **`-0.070`** (`0.0010`) | `-0.033` (`0.3341`) | **`0.00111`** |
| **Pyramid-Only-BiGRU** *(NEW)* | **71.98%** | `359.19` (**-51.1%**) | **`-0.022 [-0.057, +0.012]`** (`0.3204`) | **`-0.047`** (`0.0219`) | **`-0.033`** (`0.2172`) | `0.00064` |
| **Pyramid-BiGRU** | 68.84% | `392.31` (**-48.9%**) | `-0.012 [-0.047, +0.023]` (`0.8958`) | `+0.022` (`0.1730`) | `+0.049` (`0.0352`) | `0.00103` |
| **Parameter-Matched-BiGRU** | 66.27% | `404.01` (**-47.2%**) | `+0.023 [+0.001, +0.047]` (`0.0817`) | `-0.051` (`0.0004`) | `-0.020` (`0.4204`) | `0.00076` |
| **SLAMSS-IFS** | **8.68%** | `20,005.65` (**-6.4%**) | `+0.018 [-0.006, +0.043]` (`0.1070`) | `+0.027` (`0.0851`) | `+0.032` (`0.4654`) | `0.00054` |

**Audit Verdict:** Dynamic INT8 is numerically near-lossless across all `6` models (`|ΔF1| ≤ 0.023 pp` BIDSleep, `≤ 0.070 pp` SleepAccel single, `≤ 0.049 pp` SleepAccel ensemble, per-stage `|ΔF1| ≤ 0.12 pp`), while cutting compact `.pt` storage in half (`47%–51%`) vs. negligible `-6.4%` compression for `SLAMSS-IFS` (`91.32%` `Conv1d`/Norm weights remain FP32). Note: `torch.ao.quantization.quantize_dynamic` is deprecated in PyTorch `2.14.1+cu130` (migrate to `torchao`/ONNX/LiteRT for production), and `fbgemm` dynamic INT8 is **`0.2%–6.6%` slower** than FP32 at 4 CPU threads due to per-timestep dynamic input quantization.

![Figure 3: Complete 6-model Dynamic INT8 quantization accuracy drift (`INT8 − FP32`) and serialized `.pt` storage compression.](../FIGURES/fig_v4_03_int8_6models.png)

---

## 6. Experiment B: Sensor-Dropout Forensics (`7749105`) & Synthetic Stress Curves

### 6.1 Forensic Proof of Backward-GRU Zero-Tail Poisoning on `7749105`
On excluded SleepAccel subject `7749105`, raw accelerometry stopped at epoch `135` (`13.6%` motion coverage vs. `79.7%` HR coverage). Joint-usability preprocessing zero-filled epochs `135..959` (`825` epochs) in BOTH channels and masked their labels (`y = -100`), leaving `119` valid epochs (`True [W, L, D, R] = [38, 68, 13, 0]` — **zero true REM**). Because `LogitStitchingSlidingWindowPredictor` passed `seq_len = 960` to `pack_padded_sequence`, the compact BiGRUs ran their backward recurrent pass through `6.9` hours of flatline zeros into the first `67.5` minutes, collapsing Light sleep into hallucinated REM. Simply truncating `7749105` to its `135` active epochs immediately recovered accuracy by `+11` to `+34 pp` (`Table S7a`, [`fig_v4_04_dropout_stress_curves.png`](../FIGURES/fig_v4_04_dropout_stress_curves.png)):

| Model | Orig `960` ep (With `825` Zero Tail): F1 / Acc | Orig Pred `[W, L, D, R]` | Trunc `135` ep (Zero Tail Stripped): F1 / Acc | Trunc Pred `[W, L, D, R]` | Recovery $\Delta$F1 / $\Delta$Acc |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Compact-BiGRU** | `21.43%` / `25.21%` | `[32, 1, 0, 86]` | **`39.54%` / `58.82%`** | `[37, 40, 0, 42]` | **`+18.11` / `+33.61 pp`** |
| **Parameter-Matched-BiGRU** | `26.75%` / `33.61%` | `[36, 10, 0, 73]` | **`41.64%` / `65.55%`** | `[43, 42, 0, 34]` | **`+14.89` / `+31.94 pp`** |
| **Baseline-BiGRU** | `35.57%` / `47.06%` | `[34, 24, 0, 61]` | **`41.38%` / `62.18%`** | `[35, 44, 0, 40]` | **`+5.81` / `+15.12 pp`** |
| **Pyramid-Only-BiGRU** | `38.30%` / `48.74%` | `[38, 26, 1, 54]` | **`45.02%` / `65.55%`** | `[38, 46, 1, 34]` | **`+6.72` / `+16.81 pp`** |
| **SLAMSS-IFS** | `50.32%` / `68.91%` | `[41, 36, 42, 0]` | `50.32%` / `68.91%` | `[41, 36, 42, 0]` | `0.00 / 0.00 pp` *(fixed 1200 pad)* |

### 6.2 Controlled Synthetic Dropout Stress Curves Across `N = 47` BIDSleep & `n = 25` SleepAccel
Controlled stress testing (`DATA/dropout_stress_results.csv`, [`fig_v4_04_dropout_stress_curves.png`](../FIGURES/fig_v4_04_dropout_stress_curves.png)) overturned naive extrapolation from `7749105`:

| Dropout Regime & Cohort | Severity | `Compact-BiGRU` | `Baseline-BiGRU` | `Pyramid-Only-BiGRU` | `SLAMSS-IFS` | Mechanistic Insight |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`joint_tail_zero`** (BIDSleep `N=47`) | `50% / 75% / 86.4%` | `62.99 / 56.53 / 42.77` | `63.43 / 57.34 / 45.00` | **`63.45 / 57.72 / 45.77`** | `62.24 / 53.46 / 36.26` | **Compact models BEAT `SLAMSS-IFS` by `+6.5` to `+9.5 pp` at `86.4%` tail dropout!** |
| **`joint_tail_zero`** (SleepAccel `n=25`) | `50% / 75% / 86.4%` | `56.67 / 46.21 / 39.02` | `59.21 / 49.14 / 44.06` | **`59.62 / 50.02 / 47.52`** | `58.50 / 47.78 / 35.71` | `SLAMSS-IFS` collapses to `0.0%` REM F1 at `86.4%`; only looked strong on `7749105` because `7749105` had `0` true REM! |
| **`accel_mid_zero`** (SleepAccel `n=25`) | `50% / 75% / 100%` | `57.35 / 56.48 / 51.66` | `58.49 / 57.48 / 52.77` | `59.43 / 58.00 / 53.71` | **`59.47 / 58.69 / 55.39`** | Moderate drop (`-3` to `-5 pp` at 50%); `SLAMSS-IFS` retains `+3.7 pp` advantage at 100% ACC loss. |
| **`ihr_mid_zero`** (SleepAccel `n=25`) | `25% / 50% / 100%` | `49.49 / 41.37 / 31.64` | `49.84 / 42.34 / 31.59` | `51.26 / 46.06 / 37.41` | **`49.50 / 42.82 / 43.40`** | **IHR dropout is `3×–4×` worse than ACC dropout** (`-12` to `-13 pp` at just 25% loss). |

**Operational Conclusion:** All architectures degrade severely above `40%–50%` joint signal dropout, empirically validating the prospective **`≥ 60%` usable coverage QC gate**, AND showing that stripping zero-filled tail segments prior to BiGRU inference is a simple, mandatory engineering safeguard.

![Figure 4: Controlled synthetic sensor-dropout stress curves (`joint_tail_zero`, `accel_mid_zero`, `ihr_mid_zero`) on SleepAccel (`n = 25`) and subject `7749105` zero-tail truncation recovery forensics.](../FIGURES/fig_v4_04_dropout_stress_curves.png)

---

## 7. Experiment C & D: Probability Calibration, Transductive Prior-Shift Remediation & BA-2007 LoA Shrinkage

### 7.1 Inner-Val Temperature Scaling (`ECE`, `Brier`, `NLL` — Zero Outer-Test Leakage)
Fitted strictly on `5 inner_val` subjects per fold (`DATA/calibration_ece_brier.csv`):
- **`SLAMSS-IFS`** is the most overconfident model internally (`mean T = 1.241`, BIDSleep raw ECE `0.0502 → 0.0165`, NLL `0.7881 → 0.7699`; SleepAccel ECE `0.0414 → 0.0379`).
- **Compact models** are naturally better calibrated (`Compact-BiGRU` `T = 1.049`, BIDSleep ECE `0.0309 → 0.0212`; `Pyramid-Only-BiGRU` `T = 1.048`, achieving the best external uncalibrated ECE **`0.0206`** and NLL **`0.7021`** on SleepAccel `n = 25`).

### 7.2 SleepAccel `n = 25` Clinical Prior-Shift Remediation (Unsupervised vs. Target-Cohort LOPO Transductive)
Full table in `DATA/clinical_prior_remediation.csv` & `Table S6b`; calibration/prior-shift summary in Figure 5 and individual-participant Bland–Altman scatter plots in Figure 6:

| Model | Operating Mode | Macro-F1 (%) | Acc (%) | $\kappa$ | ECE | TST Bias (min) | Light Bias / MAE (min) | Deep Bias (min) | REM Bias (min) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **Compact-BiGRU** | `uncalibrated_em_off` | 62.51 | 67.52 | 0.5027 | 0.0471 | +12.7 | `-76.7` / `76.7` | +38.4 | +50.9 |
| **Compact-BiGRU** | `unsupervised_em_cohort` *(0 labels)* | **54.80** | **56.35** | **0.3912** | **0.1688** | +15.6 | **`-152.3` / `152.3`** | +57.6 | +110.3 |
| **Compact-BiGRU** | `lopo_normative_prior` *(target-cohort LOPO transductive; other 24 PSG labels)* | **64.17** | **71.99** | **0.5356** | **0.0320** | +18.3 | **`-23.9` / `37.9`** | **+11.8** | **+30.4** |
| **Pyramid-Only-BiGRU** | `uncalibrated_em_off` | 63.96 | 69.98 | 0.5281 | 0.0206 | +15.4 | `-57.4` / `61.4` | +34.8 | +38.0 |
| **Pyramid-Only-BiGRU** | `unsupervised_em_cohort` *(0 labels)* | **59.96** | **64.66** | **0.4707** | **0.0738** | +21.3 | **`-94.5` / `94.5`** | +44.8 | +71.0 |
| **Pyramid-Only-BiGRU** | `lopo_normative_prior` *(target-cohort LOPO transductive; other 24 PSG labels)* | **65.28** | **74.06** | **0.5585** | 0.0280 | +20.3 | **`-8.5` / `33.8`** | **+9.6** | **+19.2** |
| **SLAMSS-IFS** | `uncalibrated_em_off` *(25-subj AMP batch; see note)* | 62.80 | 69.24 | 0.5203 | 0.0414 | +15.7 | `-58.5` / `61.2` | +39.4 | +34.8 |
| **SLAMSS-IFS** | `unsupervised_em_cohort` *(0 labels)* | **58.65** | **64.00** | **0.4663** | **0.0926** | +21.8 | **`-97.3` / `97.3`** | +50.3 | +68.9 |
| **SLAMSS-IFS** | `lopo_normative_prior` *(target-cohort LOPO transductive; other 24 PSG labels)* | **63.50** | **72.44** | **0.5356** | **0.0147** | +21.2 | **`-7.1` / `38.5`** | **+13.6** | **+14.6** |

> **Reconciliation Note (`SLAMSS-IFS` `62.79%` in Table 3.1 vs. `62.80%` in Section 7.2):** Direct script audit and a live `fold1_seed42` GPU probe confirmed this `+0.015 pp` difference is a legitimate mixed-precision batch-grouping effect rather than a rounding error or different subset: Table 3.1 (`FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv`: **`62.7853%` [`62.79%`]**, Acc `69.23%`, $\kappa = 0.5202$) comes from `03_reproduce_models_stats_clinical_quant.py` running `predict_nights_batched(..., batch_size=16, use_amp=True)` over all `31` SleepAccel recordings (accumulating in `float32`) before subsetting `n = 25`; Section 7.2 (`DATA/clinical_prior_remediation.csv`: **`62.80%`**, Acc `69.24%`, $\kappa = 0.5203$) comes from `03_calibration_and_clinical_remediation.py` running `batch_size=16, use_amp=True` over only the `25` QC-clean recordings (accumulating in `float64`). Under GPU FP16 AMP (`use_amp=True`), changing batch-padded sequence companions shifts single-epoch probabilities by up to `1.15e-3` (vs. `1.16e-4` in pure FP32), flipping a small number of boundary `argmax` epochs across the 15-checkpoint ensemble. Both values are retained faithfully for their respective evaluation pipelines.

![Figure 5: Inner-validation probability calibration (`ECE`/`NLL`) and SleepAccel (`n = 25`) clinical prior-shift remediation comparing uncalibrated inference, unsupervised Saerens EM, and target-cohort label-informed LOPO transductive prior adjustment (labeled `LOPO Norm. Prior` in the frozen figure legend; uses PSG labels from the other `24` SleepAccel participants, NOT zero-label deployment).](../FIGURES/fig_v4_05_calibration_and_prior_remediation.png)

![Figure 6: Individual-participant Bland–Altman scatter plots on external PSG (`SleepAccel n = 25`) for `Compact-BiGRU` (top row) and `SLAMSS-IFS` (bottom row) comparing uncalibrated inference against target-cohort label-informed LOPO transductive prior adjustment (labeled `SA25 LOPO Prior` in the frozen figure legend) across TST, Light, Deep, and REM durations.](../FIGURES/fig_v4_06_ba_scatter_bidsleep_sleepaccel.png)

**Key Insights:**
1. **Unsupervised Saerens EM Fails Under Cross-Device Conditional Shift:** Both cohort-wide and per-night EM (zero SleepAccel labels) diverge in the wrong direction (`Compact-BiGRU` `-7.7` to `-12.2 pp` F1 loss; `Light` bias doubles to `-152.3 min`), demonstrating that unsupervised label-shift adaptation fails when Dreem 2 → PSG conditional/concept shift is present.
2. **Target-Cohort Label-Informed LOPO Transductive Prior Adjustment (Exploratory/Transductive — NOT Zero-Label Deployment):** The `lopo_normative_prior` row in `clinical_prior_remediation.csv` excludes the held-out participant's own PSG labels when estimating the 4-class target prior, **but uses the PSG labels from the other `24` SleepAccel participants**. Thus, while it avoids direct test-participant label leakage, it is **NOT zero-label deployment** and **NOT an independent zero-label external evaluation**; its gains must be classified strictly as **transductive/exploratory**. Mechanistically, this 4-number Bayes prior shift eliminates `69%–88%` of uncalibrated Light-sleep bias and lifts Accuracy by `+3.20–4.47 pp` across all models, confirming that cross-cohort label-prior shift is the *primary* driver of the ~1-hour Light deficit. However, residual stage MAEs (`33.8–38.5 min`) and increased TST bias (`+18.3` to `+21.2 min`, caused by shifting Wake epochs toward Light) prove that **clinical-grade single-night agreement is still NOT achieved**.
3. **Independent Published-Reference Fixed Prior Audit (Ohayon et al., 2004 — Left Unrun; Zero-Label Prior Adaptation Unresolved):** We audited whether Ohayon et al. (2004, *SLEEP* 27(7):1255–1273, DOI `10.1093/sleep/27.7.1255`) can supply a genuinely independent fixed 4-class `[Wake, Light, Deep, REM]` prior without using any SleepAccel labels, and concluded **no defensible mapping exists** for four verified reasons: *(i)* Ohayon et al. (2004) meta-analyzed 1960–2003 studies scored under **Rechtschaffen & Kales (R&K, 1968)**—not AASM (2007)—so labeling it an "AASM" prior would be invalid; *(ii)* the meta-analysis reports continuous lifespan regression trends (ages 5–102) whose values vary substantially with age and participant-screening strictness (unscreened vs. rigorously screened healthy sleepers) without a single universal adult vector; *(iii)* sleep-stage percentages (Stage 1, Stage 2, SWS, REM) are expressed as proportions of **Total Sleep Time (TST) / Sleep Period Time (SPT)**, whereas Wake is split across Sleep Onset Latency (SOL, minutes), Wake After Sleep Onset (WASO, minutes), and Sleep Efficiency (`TST / TIB`), leaving no direct normalization onto SleepAccel's 4-class `[0, 30T)` epoch-grid denominator without arbitrary assumptions about recording-window padding and pre-sleep/post-wake cropping; and *(iv)* raw per-epoch SleepAccel probability arrays are not persisted in the locked repository artifacts. Rather than fabricating arbitrary percentages, the published-reference fixed-prior comparison is intentionally **left unrun**, and **independent zero-label prior adaptation remains an unresolved research problem**.

### 7.3 Complete BIDSleep Bland–Altman (2007) Repeated-Measures Single-Night LoAs (`246` Nights / `47` Subjects)
Across all `8` primary models (`DATA/clinical_ba2007_bidsleep_all8.csv`, `Table S4d`), participant-averaging (`N = 47`) shrinks true single-night BIDSleep LoAs by **`23.6%–47.1%`**:
- **`Compact-BiGRU`:** `TST` `[-22.5, +35.4]` (part-avg) vs. **`[-40.3, +53.2] min`** (BA-2007 single-night, `38.1%` shrinkage); `WASO` `[-25.7, +10.6]` vs. **`[-41.9, +26.8] min`** (`47.1%`); `REM Dur` `[-56.7, +68.9]` vs. **`[-80.4, +92.9] min`** (`27.6%`).
- **`Pyramid-Only-BiGRU`:** `TST` **`[-35.0, +52.5] min`**; `Light` **`[-66.9, +93.1] min`**; `Deep` **`[-66.6, +54.0] min`**; `REM` **`[-75.2, +78.4] min`**.
- **`SLAMSS-IFS`:** `TST` **`[-34.2, +53.4] min`**; `Light` **`[-79.0, +109.9] min`**; `Deep` **`[-57.1, +57.5] min`**; `REM` **`[-89.2, +77.1] min`**.
- Additionally, `SOL` and `REM latency` exhibit severe Shapiro–Wilk non-normality ($p < 0.01$), and SleepAccel `REM latency` / `WASO` show significant proportional bias ($p < 0.05$), requiring non-parametric 2.5th–97.5th percentile LoAs (included in `Table S4`).

---

## 8. Live Allocator Memory, Host Latency, On-Device Android ARM64 Benchmark & Energy Telemetry

### 8.1 Host Profiling (`AMD Ryzen 7 7700` CPU & `NVIDIA RTX 3060` GPU)
From `DATA/allocator_memory_profile.csv` (`L = 1200`, FP32, `B = 1`), `LATENCY_RESULTS.csv`, and `Table S8`:

| Model | Params | INT8 `.pt` (KiB) | Top-2 Proxy (MiB) | **Live CUDA Allocator Peak Act (MiB)** | OS CPU RSS Delta (MiB) | CPU 4T FP32 / INT8 (ms) | RTX 3060 `B=1` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **BiGRU-10k** | 10,124 | 45.76 | 2.20 | 42.66 *(1st pass; 34.53 steady)* | 12.48 | 35.17 / 37.33 | 2.04 |
| **Compact-BiGRU** | 98,940 | **210.01** | 6.59 | **38.30** | 27.10 | 45.36 / 46.98 *(rerun: 38.3 / 40.5)* | **3.29** |
| **Baseline-BiGRU** | 163,940 | 339.20 | 8.79 | 40.07 | 35.74 | 41.65 / 41.92 | 3.65 |
| **Pyramid-Only-BiGRU** | 182,468 | 359.19 | 8.79 | **24.94** | 34.57 | **29.91 / 30.23** *(rerun: 30.4 / 30.9)* | 15.14 |
| **Parameter-Matched-BiGRU** | 190,940 | 404.01 | 9.89 | 40.57 | 36.66 | 43.57 / 43.67 | 4.39 |
| **SLAMSS-IFS** | 5,465,768 | 20,005.65 | 35.16 | **278.61** | 172.27 | 3,133.50 / 3,165.95 | 498.45 |

![Figure 8: Memory domain comparison (`L = 1200` top-2 leaf proxy, live CUDA allocator peak, and isolated OS CPU `ru_maxrss` delta vs. 512 KiB MCU SRAM limit) and host CPU/GPU latency profiles.](../FIGURES/fig_v4_08_memory_and_latency_hardware.png)

- **Explanation of `BiGRU-10k` Memory Measurements (`42.66 MiB` CUDA vs. `12.48 MiB` OS CPU RSS Delta):**
  1. *Non-comparable memory domains and scopes:* `cuda_live_allocator_peak_act_mib` measures **GPU device memory** (`torch.cuda.max_memory_allocated() - base_alloc`) sequentially inside one shared Python process (`04_ba2007_and_allocator_memory.py`), whereas `os_cpu_ru_maxrss_delta_mib` measures **Linux host-CPU resident-set-size growth** (`resource.getrusage`) inside an isolated CPU subprocess (`04_resource_profiling.py`). The two columns quantify distinct hardware memory domains and runtime scopes and are **not directly comparable**.
  2. *Verified first-pass CUDA retention on `BiGRU-10k`:* In `04_ba2007_and_allocator_memory.py`, `BiGRU-10k (L = 1200)` was the **very first forward pass executed** after initializing CUDA. Direct re-probing verified that Run 1 started at `base = 0.35 MiB`, peaked at `43.01 MiB` (`delta = 42.66 MiB`), and **persistently retained `8.27 MiB`** of PyTorch CUDA backend state after the forward pass (`retained_after = 8.27 MiB`). On Run 2 of `BiGRU-10k` (and for all subsequent models `BiGRU-25k`–`SLAMSS-IFS`), that `8.27 MiB` sat inside `base_alloc` (`8.62 MiB`), yielding a steady-state transient CUDA peak delta of **`34.53 MiB`** — strictly monotonic with model width (`34.53 < 35.08 < 36.95 < 36.99 < 38.30 < 40.07 < 40.57 MiB`).
  3. *Verified `seq_len = 1` GPU baseline floor:* In `allocator_memory_profile.csv`, `seq_len = 1` passes (whose top-2 leaf outputs are only `0.0018–0.0082 MiB`) still allocate a fixed `~32.0–32.4 MiB` GPU floor for all 2-layer stacked BiGRU models (`~16.2 MiB` for 1-layer-per-branch pyramid models). On host CPU (`os_cpu_ru_maxrss_delta_mib`), isolated process RSS scales cleanly with model width (`12.48 → 36.66 MiB`, and `172.27 MiB` for `SLAMSS-IFS`).

### 8.2 On-Device Android ARM64 ONNX Runtime Benchmark (`EXP-035`: `Infinix X6831` / `MT6769H`, Android 13)
To replace host-CPU extrapolation with real edge-hardware profiling, all `6` primary neural models (`fold1_seed42`, `L = 1200`, `B = 1`) were exported to FP32 ONNX (`opset 17`, PyTorch parity `max |Δ| ≤ 5.01×10⁻⁶`, `100.0%` argmax match) and ONNX Runtime Dynamic INT8 (`quantize_dynamic`, `default(Conv, MatMul, Gemm); weight_type=QInt8`, argmax match `99.25%–100.0%`) and benchmarked across all `24` `(model, precision, threads)` configurations in isolated subprocesses on an `Infinix X6831` smartphone (`MediaTek MT6769H` octa-core `aarch64`, `2× Cortex-A75 + 6× Cortex-A55`, Android 13, `ONNX Runtime 1.27.0` `CPUExecutionProvider`; `warmup = 30`, `runs = 150` [`50` for `SLAMSS-IFS`]; full audit in `experiments/EXP-035_edge_onnx/ANDROID_EDGE_BENCHMARK_REPORT.md`; `†` marks `CV ≥ 10%` from unpinned `big.LITTLE` core migration):

| Model | Prec | `.onnx` (KiB) & Ratio | PT Parity ($\max\lvert\Delta\rvert$ / Argmax) | Android 1T Mean ± SD (ms) [CV% \| P95] | Android 4T Mean ± SD (ms) [CV% \| P95] | Peak RSS 1T / 4T (MiB) *(ΔRSS)* | 4T vs. FP32 / Speedup Notes |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Compact-BiGRU** | FP32 | **421.28** (`1.00×`) | `2.03e-6` / 100.0% | **282.00 ± 62.94** [`22.3%†` \| 442.2] | **223.19 ± 26.96** [`12.1%†` \| 280.2] | **112.4 / 111.3** *(68.4 / 67.5)* | **Fastest & lowest RAM**; **28.0×** (4T) / **33.4×** (1T) vs. SLAMSS |
| **Compact-BiGRU** | INT8 | 346.92 (`0.824×`) | `3.90e-2` / 99.7% | 542.83 ± 71.47 [`13.2%†` \| 685.9] | 617.01 ± 98.86 [`16.0%†` \| 830.9] | 114.2 / 112.7 *(69.7 / 69.2)* | **2.76× slower** than 4T FP32; 4T slower than 1T (`0.88×`) |
| **Baseline-BiGRU** | FP32 | 675.36 (`1.00×`) | `4.20e-6` / 100.0% | 364.46 ± 21.77 [6.0% \| 412.4] | 264.99 ± 17.22 [6.5% \| 292.5] | 132.6 / 132.1 *(89.1 / 89.0)* | **23.6×** (4T) / **25.8×** (1T) vs. SLAMSS; 4T/1T `1.38×` |
| **Baseline-BiGRU** | INT8 | 519.77 (`0.770×`) | `3.99e-2` / 99.9% | 780.90 ± 184.37 [`23.6%†` \| 1179.9] | 689.91 ± 77.84 [`11.3%†` \| 840.3] | 134.8 / 134.9 *(91.4 / 91.4)* | **2.60× slower** than 4T FP32; peak suite CV (`big↔LITTLE`) |
| **Pyramid-Only-BiGRU** | FP32 | 744.92 (`1.00×`) | `3.04e-6` / 100.0% | 350.72 ± 23.72 [6.8% \| 351.5] | 257.79 ± 17.08 [6.6% \| 284.0] | 132.2 / 132.3 *(88.8 / 88.7)* | **24.3×** (4T) / **26.8×** (1T) vs. SLAMSS; beats Baseline |
| **Pyramid-Only-BiGRU** | INT8 | 533.16 (`0.716×`) | `4.71e-2` / 99.7% | 679.18 ± 92.11 [`13.6%†` \| 838.4] | 613.33 ± 23.78 [3.9% \| 650.5] | 135.1 / 135.5 *(91.6 / 91.6)* | **2.38× slower** than 4T FP32; fastest INT8 4T |
| **Pyramid-BiGRU** | FP32 | 779.84 (`1.00×`) | `1.55e-6` / 100.0% | 370.84 ± 6.32 [1.7% \| 383.0] | 254.68 ± 8.08 [3.2% \| 267.0] | 140.7 / 141.0 *(97.2 / 97.3)* | **24.6×** (4T) / **25.4×** (1T) vs. SLAMSS; best 4T scale (`1.46×`) |
| **Pyramid-BiGRU** | INT8 | 546.59 (`0.701×`) | `3.27e-2` / 99.3% | 683.23 ± 6.26 [0.9% \| 684.6] | 652.84 ± 29.44 [4.5% \| 687.8] | 149.2 / 149.6 *(105.7 / 106.1)* | **2.56× slower** than 4T FP32; `+8.6 MiB` RSS overhead |
| **Param-Matched-BiGRU** | FP32 | 780.86 (`1.00×`) | `4.89e-6` / 100.0% | 410.46 ± 2.62 [0.6% \| 416.1] | 306.32 ± 12.43 [4.1% \| 327.7] | 141.7 / 141.5 *(98.2 / 98.0)* | **20.4×** (4T) / **22.9×** (1T) vs. SLAMSS; tight `0.6%` 1T CV |
| **Param-Matched-BiGRU** | INT8 | 579.77 (`0.743×`) | `4.30e-2` / 100.0% | 805.07 ± 1.59 [0.2% \| 807.7] | 770.71 ± 35.91 [4.7% \| 817.8] | 144.6 / 144.5 *(101.1 / 100.6)* | **2.52× slower** than 4T FP32; exact `100%` argmax |
| **SLAMSS-IFS** | FP32 | 29,784.27 (`1.00×`) | `5.01e-6` / 100.0% | 9,411.72 ± 406.16 [4.3% \| 9,625.9] | 6,258.81 ± 248.82 [4.0% \| 6,668.8] | 466.6 / 468.3 *(422.8 / 424.2)* | **Reference (`1.0×`)**; `~6.26 s` & `~468 MiB` (`264 MiB` graph load) |
| **SLAMSS-IFS** | INT8 | 18,560.83 (`0.623×`) | `6.39e-2` / 99.9% | 10,298.35 ± 532.85 [5.2% \| 11,015.5] | 7,440.35 ± 805.92 [`10.8%†` \| 8,459.1] | 473.1 / 473.0 *(429.1 / 428.8)* | **1.19× slower** than 4T FP32; best `.onnx` compress (`-37.7%`) |

- **Why ONNX Dynamic INT8 Is `1.84×–2.76×` Slower on ARM64 CPU:** Graph inspection of all `12` `.onnx` models confirmed that ONNX Runtime `quantize_dynamic` leaves all **`GRU` nodes in FP32** (`2` in every compact model; `1,206` unrolled in `SLAMSS-IFS`) while expanding graphs by `+68` to `+84` nodes (`11–15 DynamicQuantizeLinear`, `13–15 Cast`, `8–11 ConvInteger`, `4–6 MatMulInteger`). Computing per-pass dynamic min/max scales across `36,000` raw 1 Hz CNN samples and running non-fused `ConvInteger` on `MT6769H` adds both heavy latency (`2.38×–2.76×` slower at 4T; `Compact-BiGRU` 4T INT8 runs `0.88×` slower than 1T due to thread-barrier overhead) and `+1.4–8.6 MiB` Peak RSS. Consequently, **FP32 (`4T`) is strictly Pareto-superior to ONNX Dynamic INT8 on ARM64 `CPUExecutionProvider`**.
- **Unpinned `big.LITTLE` Variance (`8/24` Rows `CV ≥ 10%`):** On unrooted Android (`2× Cortex-A75 + 6× Cortex-A55`), OS thread migration produced `max/min = 1.70×–2.21×` tails on early runs (`baseline_w100` INT8 1T `23.6%`, `compact_p1_100k` FP32 1T `22.3%`, median `251.5 ms` vs. `442.2 ms` P95) and sustained thermal throttling on the final `slamss_ifs` INT8 4T run (`10.8%`), whereas median latencies remained strictly ordered by model capacity (`251.5 < 345.8 < 355.5 < 367.3 < 410.1 ≪ 9,305.7 ms` at 1T FP32).
- **Deployment Tier Conclusion:** On-device ARM64 profiling directly confirms **companion smartphone and application-processor smartwatch (`≥512 MiB` RAM) feasibility** for compact models (`0.22–0.31 s/night`, `111–142 MiB` total Peak RSS / `67.5–98.2 MiB` net ΔRSS in 4T FP32; even a `15`-checkpoint `Compact-BiGRU` ensemble runs in `~3.35 s` and `~6.2 MiB` FP32 flash vs. `~93.9 s` and `~436 MiB` for `SLAMSS-IFS`). Across every host and mobile memory domain (`6.59–9.89 MiB` lower-bound proxy, `27.1–36.7 MiB` x86_64 RSS delta, `67.5–98.2 MiB` ARM64 RSS delta), full-night `L = 1200` inference decisively rules out `512 KiB` SRAM bare-metal MCUs.
- **Energy Telemetry:** **UNMEASURED.** Linux RAPL (`/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` → `PermissionError`, `CVE-2020-8694`) and `perf stat -e power/energy-pkg/` (`perf_event_paranoid`) are blocked on the workstation, and on-device Android current-shunt / `BatteryManager` energy (`mJ/night`) was not captured in `EXP-035`. All TDP-derived energy estimates remain permanently excluded.

---

## 9. Epistemic Classification of Findings (Confirmed vs. Exploratory vs. Negative vs. Unresolved)

### A. Confirmed Findings (Artifact-Verified, Statistically Defensible, Mechanistically Supported)
1. **Internal Capacity Knee at `~99k` Parameters:** Performance degrades sharply below `98.9k` (`-3.92 pp` at `10.1k`, REM `-7.9 pp`) and plateaus from `98.9k` to `190.9k`, with `55.2×`-larger `SLAMSS-IFS` adding only `+0.69 pp` internally (`Compact − SLAMSS = -0.69 pp [-1.57, +0.15]`, $p = 0.1498$).
2. **Temporal Context & Multimodality Dominate Scale:** Whole-night context (`+8.46 pp` vs. `30 min`) and IHR+ACC fusion (`+8.14 pp` vs. ACC-only) outweigh `55×` parameter scaling and explain the `>16 pp` margin over `GBDT-57f`.
3. **Near-Lossless Dynamic INT8 Across All 6 Models:** `|ΔF1| ≤ 0.023 pp` BIDSleep / `≤ 0.070 pp` SleepAccel with `47%–51%` `.pt` compression for compact models (vs. `-6.4%` for `SLAMSS-IFS`).
4. **Backward-GRU Zero-Tail Poisoning & Coverage-QC Necessity:** Stripping the `825`-epoch zero tail on `7749105` recovers `+18.1 pp` F1 / `+33.6 pp` Acc on `Compact-BiGRU`, while controlled stress tests across `N=47`/`n=25` prove ALL architectures (especially `SLAMSS-IFS` on typical nights) degrade sharply above `40%–50%` joint dropout and `25%` IHR dropout.
5. **Cross-Cohort Clinical Bias Under Uncalibrated Dreem 2 → PSG Transfer:** All uncalibrated models exhibit severe Light-sleep underestimation (`-55.6` to `-76.7 min`) and Deep/REM overestimation on SleepAccel (`n = 25`), aligning with the `+13.5 pp` Light prevalence shift between Dreem 2 (`44.2%`) and in-lab PSG (`57.7%`).
6. **Multi-Night Averaging Shrinks Clinical LoAs by `24%–47%`:** Verified via Bland–Altman (2007) across all `8` models on `246` BIDSleep nights.
7. **On-Device Android ARM64 Smartphone Feasibility (`EXP-035`):** Directly benchmarked across `24` isolated subprocess configs on `Infinix X6831` (`MT6769H`, Android 13, ONNX Runtime `1.27.0` `CPUExecutionProvider`): `Compact-BiGRU` (`421.3 KiB` FP32 `.onnx`) executes a full 10-hour night in **`223.19 ms` (4T) / `282.00 ms` (1T)** with **`111.31 MiB` Peak RSS (`67.52 MiB` ΔRSS)** — **`28.0×–33.4×` faster** and **`4.21×` lower Peak RSS (`6.28×` lower ΔRSS)** than `SLAMSS-IFS` (`6.26–9.41 s`, `468.28 MiB`).

### B. Exploratory / Transductive / Hypothesis-Generating Findings (NOT Confirmatory)
1. **`Pyramid-Only-BiGRU` Advantage:** Achieves highest external Macro-F1 (`63.96%` `n=25` / `64.55%` `N=31`; `65.28%` under transductive LOPO prior adjustment), fastest host-CPU 4T latency (`29.91 ms`), and lowest steady-state CUDA peak (`24.94 MiB`) among compact models—**but** because `18` candidate models were evaluated on `SleepAccel`, promoting it carries multi-model winner's-curse risk until prospectively confirmed on an untouched cohort.
2. **Target-Cohort Label-Informed LOPO Transductive Prior Adjustment (`lopo_normative_prior`):** Reduces Light-sleep bias by `69%–88%` (`-76.7 → -23.9 min` Compact; `-57.4 → -8.5 min` Pyramid-Only; `-58.5 → -7.1 min` SLAMSS-IFS) while improving Macro-F1/Accuracy/$\kappa$ without retraining. Classified strictly as **transductive/exploratory** because it uses PSG labels from the other `24` SleepAccel participants (not zero-label external deployment).
3. **Post-Hoc Non-Inferiority / TOST Margins (`-1.50` / `-2.00 pp`):** Neither margin was prospectively preregistered; `Compact-BiGRU` fails `-1.50 pp` everywhere and fails `-2.00 pp` on `N=31` (`[-3.59, +0.94]`), passing `-2.00 pp` only post-hoc on BIDSleep (`p_boot=0.0021`) and `n=25` (`p_boot=0.0109`).

### C. Confirmed Negative / Null Results (Equally Valuable Scientific Evidence)
1. **Training-Recipe Non-Transfer:** Unified early-stopped recipe gains `+1.89 pp` ($p = 2.12\times 10^{-6}$) on BIDSleep (`Baseline` vs. `Legacy`) but **`-0.01 pp [-1.03, +1.03]`** ($p = 0.8949$) externally on `SleepAccel n = 25` — directly demonstrating internal selection optimism.
2. **Zero Gain from FiLM Conditioning & Recording Metadata:** `FiLM-BiGRU` (`-0.01 pp` BIDS / `+0.04 pp` SA25) and `x_meta` (`-0.04 pp` / `-0.01 pp`) are strictly removable complexity.
3. **Unsupervised Saerens EM Failure Under Dreem 2 → PSG Transfer:** Diverges severely (`-4` to `-12 pp` F1; doubles Light bias) due to conditional/concept shift.
4. **Dynamic INT8 CPU Slowdown (Host & ARM64) & 512 KiB MCU Infeasibility:** PyTorch `fbgemm` dynamic INT8 slows desktop 4T CPU latency by `+0.2%–6.6%`, and ONNX Runtime Dynamic INT8 slows Android ARM64 CPU latency by **`1.84×–2.76×`** on compact models (`1.09×–1.19×` on `SLAMSS-IFS`) while adding `+1.4–8.6 MiB` RSS because `GRU` ops remain FP32; full-night memory footprints (`6.6–40.6 MiB` host; `67.5–98.2 MiB` ARM64 net ΔRSS) decisively disqualify `512 KiB` MCUs.

### D. Unresolved Questions & Hard Blockers
1. **Confirmatory Generalization on a Large Untouched PSG Cohort ($N \ge 100$):** Required to resolve `n = 25` power limits, `EXP-001`–`EXP-034` internal selection optimism, and `Pyramid-Only-BiGRU` winner's-curse risk (e.g., **MESA Sleep** or **DREAMT**).
2. **Independent Zero-Label Prior Adaptation for PSG Deployment:** Unsupervised Saerens EM failed, target-cohort LOPO prior adjustment requires target PSG labels (`24` other participants), and Ohayon et al. (2004) cannot yield a defensible fixed AASM four-class epoch prior without unsupported scoring/denominator assumptions. True zero-label cross-cohort clinical calibration remains unresolved.
3. **Physical Power/Energy Telemetry & Mobile Accelerator Delegates (`NNAPI`/`XNNPACK`):** Smartphone ARM64 CPU latency and isolated Peak RSS are now directly verified (`EXP-035`), but physical energy consumption (`mJ/night`, blocked on desktop RAPL and unmeasured on Android), mobile NPU/XNNPACK static-QDQ delegates, and smartwatch-class SoCs remain unmeasured.
4. **Training-Time Dropout Augmentation & Causal Streaming:** Untested whether random modality/tail dropout augmentation closes single-modality `100%` IHR/ACC gaps, or how much performance causal unidirectional models retain vs. offline `L = 1200`.
5. **Unlogged Compact Training Wall-Clock Times:** Recorded only for `SLAMSS-IFS` (`38.4 h` across 15 runs).

---

## 10. Candid Assessment of Scientific Contribution & Publication Potential (For Advisor Discussion)

| Dimension | Honest Assessment |
| :--- | :--- |
| **Scientific Integrity & Reproducibility** | **High within current artifacts.** All `255+` checkpoints, `6` INT8 models, `55` paired tests, `246`-night BA-2007 LoAs, dropout stress tests, calibration/prior-remediation outputs, and `24` on-device Android ARM64 ONNX benchmark runs (`EXP-035`) are **artifact-verified and numerically reproducible** (within documented GPU FP16 AMP batch variance of `0.015 pp` on `SLAMSS-IFS`). Specifically, our verification distinguishes four separate levels: *(i) artifact integrity verification* (automated checks in `VERIFICATION_LOG_V4.md` & `83/83` gate), *(ii) numerical reproducibility* (re-executing saved checkpoints to match reported tables), *(iii) statistical reproducibility* (recomputing CIs/tests from participant-level outputs), and *(iv) independent scientific replication* (which requires an untouched external cohort and is **not** established by an automated integrity gate). |
| **Strongest Defensible Contribution** | **Empirical scaling, mechanistic context/modality attribution, cross-cohort failure-mode analysis, and real ARM64 smartphone deployment profiling** of wrist cardiorespiratory sleep staging (capacity knee at `~99k`, temporal-context dominance, zero-tail BiGRU poisoning discovery, negative unsupervised EM result paired with exploratory target-cohort LOPO transductive prior diagnostics, `28.0×–33.4×` on-device ARM64 speedup over `SLAMSS-IFS`, and empirical proof that ONNX Dynamic INT8 regresses ARM64 CPU latency without INT8 GRU support). |
| **What Will NOT Survive Peer Review** | Framing the work as *"novel SOTA edge sleep staging"*, *"proven non-inferiority"*, *"512 KiB MCU deployment"*, *"zero-label clinical calibration"*, *"energy-validated wearable deployment"*, or *"clinical-grade wearable PSG agreement"*. |
| **Publication Potential & Recommended Next Decision** | **Strong potential if framed honestly around its actual discoveries**, with two strategic options for advisor sign-off before any paper drafting begins:<br>1. **Top-Tier Biomedical Journal (*IEEE JBHI* / *SLEEP* / *npj Digital Medicine*):** Requires adding **one large untouched external PSG dataset ($N \ge 100$, e.g., MESA or DREAMT)** evaluated once under a preregistered protocol + **physical on-device energy/battery telemetry** (closing Blockers D1–D3; smartphone ARM64 CPU latency & RAM are now verified via `EXP-035`) + resolving independent zero-label prior adaptation.<br>2. **Focused ML-for-Health / Biomedical Engineering Venue (*ML4H* / *CHIL* / *IEEE BHI* / *Physiological Measurement*):** Already close to submission-ready in scientific substance—now strengthened with real Android ARM64 smartphone benchmarks—if scoped explicitly as a **controlled scaling, cross-cohort failure-mode, calibration, and mobile-CPU deployment study** (making zero energy, zero-label prior-adaptation, or confirmatory non-inferiority claims). |
