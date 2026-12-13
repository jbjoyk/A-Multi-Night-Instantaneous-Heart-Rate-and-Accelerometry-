# Parameter Scaling, Temporal Context, and Cross-Cohort Generalization of Compact Bidirectional Recurrent Models for Four-Class Cardiorespiratory Sleep Staging

**Status:** Audited Revised Manuscript Draft (`FINAL_AUDIT_V3`) — Every metric, confidence interval, $p$-value, memory measurement, latency figure, and clinical agreement statistic is traceable to verified reproducible scripts in [`FINAL_AUDIT_V3/scripts/`](../scripts/).

---

## Abstract

Automated four-class sleep staging (Wake, Light, Deep, REM) from wrist-worn instantaneous heart rate (IHR) and triaxial accelerometry is commonly approached with multi-million-parameter deep neural architectures, yet the empirical relationship between parameter capacity, temporal context, cross-cohort generalization, and clinical sleep-summary agreement remains insufficiently characterized. We conduct a controlled scaling, ablation, quantization, and external-generalization study comparing compact convolutional–bidirectional GRU architectures (`10.1k–190.9k` parameters) against a `5.47M`-parameter multi-scale convolutional–recurrent baseline (`SLAMSS-IFS`) and a `57`-feature gradient-boosted decision tree (`GBDT-57f`) under a unified five-fold participant-disjoint cross-validation protocol (`3` random seeds) on the multi-night home `BIDSleep v1.0.0` cohort (`N = 47` participants, `246` usable nights, `203,338` unique valid 30-s epochs referenced to Dreem 2 EEG headband labels) with frozen out-of-distribution evaluation on the in-lab polysomnography (PSG) `SleepAccel v1.0.0` cohort (`n = 25` prospectively quality-controlled primary cohort; `N = 31` all-subject sensitivity cohort). On `BIDSleep`, performance increases sharply from `10.1k` (`62.75% ± 7.76%` participant-level Macro-F1) to an empirical capacity knee at `98.9k` parameters (`Compact-BiGRU`, `66.67% ± 7.57%`, $\kappa = 0.5303$) and plateaus thereafter (`Baseline-BiGRU`, `163.9k`, `66.68%`; `Pyramid-Only-BiGRU`, `182.5k`, `66.92%`), remaining `0.70` percentage points (`pp`) below `5.47M`-parameter `SLAMSS-IFS` (`67.37% ± 6.73%`; 95% bootstrap CI `[-1.57, +0.15] pp`, Wilcoxon $p = 0.088$, $d_z = -0.229$; confirmatory non-inferiority is not established because no margin was prospectively prespecified). Ablations demonstrate that full-night bidirectional temporal context (`10 h` vs. `30 min`, `+8.46 pp`) and IHR–accelerometry multimodality (`+8.14 pp` over accelerometry alone) dominate over parameter scale, while all neural models substantially outperform `GBDT-57f` (`50.08%`). On external `SleepAccel` (`n = 25`, 15-model probability ensemble), `Compact-BiGRU` achieves `62.51% [59.06, 65.81]` vs. `SLAMSS-IFS` `62.79% [59.58, 65.80]` (`-0.28 pp [-1.79, +1.20]`, $p = 0.653$), and an exploratory `182.5k` two-scale pyramid variant (`Pyramid-Only-BiGRU`) attains `63.96% [60.49, 67.29]` while reducing host-CPU latency to `29.9 ms/night` (`105×` faster than `SLAMSS-IFS`). However, external evaluation reveals two critical operational limitations: severe sensitivity to extreme sensor dropout in the `N = 31` sensitivity cohort (`-28.89 pp` on a `12.4%`-coverage recording, making pre-inference signal-coverage gating mandatory) and systematic uncalibrated Light-sleep duration underestimation (`-55.6` to `-77.2 min`) with wide Bland–Altman limits of agreement driven by label-prior shift between Dreem 2 (`44.2%` Light) and in-lab PSG (`57.7%` Light). Dynamic INT8 quantization halves compact-model serialized storage (`210.0 KiB` for `Compact-BiGRU`) with negligible accuracy drift (`|ΔMacro-F1| ≤ 0.07 pp`), though full-night activation memory (`6.59–9.89 MiB`) and unmeasured edge energy restrict deployment to smartphone or application-processor smartwatch tiers rather than sub-megabyte microcontrollers.

---

## 1. Introduction

Polysomnography (PSG) remains the clinical gold standard for sleep staging, but its cost, obtrusiveness, and single-night laboratory setting prevent scalable longitudinal home monitoring. Consumer wrist-worn devices measuring heart rate (via photoplethysmography, PPG) and triaxial accelerometry offer unobtrusive multi-night tracking, motivating deep sequence models that infer four-class sleep stages (Wake, Light [N1+N2], Deep [N3], REM) from cardiorespiratory and movement time series.

Recent wearable sleep-staging architectures frequently employ multi-million-parameter convolutional–recurrent or transformer backbones—for example, the `5.47M`-parameter multi-scale `SLAMSS-IFS` model—under the implicit assumption that large capacity is required to decode subtle autonomic sleep dynamics. However, wrist-worn PPG heart rate is typically sampled at low effective temporal resolution (e.g., `0.2 Hz` median in `BIDSleep`, providing only `~6` independent heart-rate updates per 30-second epoch), raising a fundamental scientific question: **does performance in wrist cardiorespiratory sleep staging scale with model parameter count, or is it fundamentally governed by long-range ultradian temporal context and multimodal signal fidelity?**

Answering this question rigorously requires moving beyond single-dataset aggregate benchmarks. Prior wearable sleep-staging evaluations frequently suffer from four methodological shortcomings: (1) reporting only aggregate Macro-F1 without participant-level paired inference, per-stage recall/specificity, or clinical sleep-summary agreement; (2) conflating internal cross-validation performance with out-of-distribution generalization across distinct reference modalities (home EEG headband vs. in-lab PSG); (3) overlooking how sequential model iteration induces internal selection optimism; and (4) extrapolating desktop compute speedups or weight-only byte counts to microcontroller "edge readiness" without accounting for activation RAM, bidirectional full-night buffering, or actual hardware energy telemetry.

In this study, we perform an end-to-end empirical investigation of parameter scaling (`10.1k` to `5.47M` parameters), architectural decoupling (`FiLM`, two-scale temporal pyramid, parameter-matched controls), modality and temporal-context ablations, dynamic INT8 quantization, clinical Bland–Altman agreement, and host-hardware profiling across two distinct cohorts (`BIDSleep v1.0.0` and `SleepAccel v1.0.0`). Rather than claiming a single universal winner, we delineate exactly what parameter compression preserves, where compact architectures fail (extreme sensor dropout and uncalibrated PSG stage-prior shifts), and what engineering boundaries govern real-world deployment.

---

## 2. Related Work

Wearable cardiorespiratory sleep staging spans classical feature-engineered models and end-to-end deep sequence networks. Walch et al. (*SLEEP*, 2019) introduced the `SleepAccel` Apple Watch + PSG benchmark (`N = 31`), demonstrating that heart-rate variability and motion features paired with neural/ensemble classifiers achieve moderate Wake/NREM/REM separation (`~72%` 3-class accuracy / `~65%` 4-class accuracy under in-domain cross-validation using circadian clock proxies). Because Walch et al. trained and cross-validated directly on `SleepAccel` with circadian time-of-night features, their reported accuracy is **not directly comparable** to our strictly frozen out-of-distribution transfer (`em_off`, circadian-neutralized, trained solely on `BIDSleep`).

In deep sequence modeling, multi-scale CNN–BiRNN and dilated temporal convolutional networks (e.g., Sridhar et al., 2020; Radha et al., 2019; `SLAMSS-IFS`) established that whole-night temporal context is essential for capturing ~90-minute ultradian NREM–REM cycles. However, cross-study literature comparisons are confounded by mismatched cohort demographics, 3-class vs. 4-class vs. 5-class label taxonomies, raw ECG vs. wrist PPG inputs, and reference modality differences (home EEG headbands vs. multi-channel in-lab PSG). Consequently, we evaluate all candidate architectures—compact CNN–BiGRU variants, a protocol-matched `SLAMSS-IFS` adaptation, and a `57`-feature `GBDT-57f` baseline—under identical data splits and preprocessing, treating external literature figures strictly as non-comparable context (detailed in [`LITERATURE_COMPARISON.md`](../09_LITERATURE_AND_BASELINES/LITERATURE_COMPARISON.md)).

For clinical agreement, Menghini et al. (*SLEEP*, 2021) standardized Bland–Altman reporting of sleep-summary metrics—Total Sleep Time (TST), Sleep Onset Latency (SOL), Wake After Sleep Onset (WASO), Sleep Efficiency (SE), REM latency, and stage durations—emphasizing that epoch-level classification scores frequently mask large systematic biases and wide limits of agreement (LoA) in derived sleep architecture.

---

## 3. Methods

### 3.1 Datasets and Ground-Truth Modalities

We evaluate on two publicly available datasets with distinct recording devices and reference standards (pipeline diagram in [`fig01_pipeline_and_dataflow.png`](../11_FIGURES/fig01_pipeline_and_dataflow.png)):

1. **Internal Development Cohort — `BIDSleep v1.0.0` (Home Multi-Night, Dreem 2 EEG Reference):** Contains `47` participants (`253` raw recordings). Ground-truth labels (`expert_label` in `labels.mat`, mapped `0=Wake, 1=Light [N1+N2], 2=Deep [N3], 3=REM`, with code `5=Unknown` masked out) derive from a dry-electrode **Dreem 2 EEG headband** rather than full in-lab PSG. Wrist PPG instantaneous heart rate has a median native sampling interval of `5.0 s` (`0.2000 Hz`, i.e., `~6` independent samples per 30-s epoch) and is linearly interpolated to `1 Hz` (`30` samples/epoch); triaxial accelerometry is resampled to `1 Hz` magnitude/axes. After excluding `7` corrupted/empty recordings during preprocessing, `246` usable nights (`203,338` unique valid 30-s epochs; `610,014` seed-pooled evaluation observations across `3` seeds) remain. Pooled valid stage distribution is `10.83%` Wake, `44.20%` Light, `18.91%` Deep, and `26.06%` REM (participant-averaged raw distribution: `10.97% / 44.51% / 18.55% / 25.97%`).
2. **External Out-of-Distribution Cohort — `SleepAccel v1.0.0` (In-Lab Single-Night, PSG Reference):** Contains `31` participants (`31` nights) recorded with an Apple Watch (PPG heart rate + triaxial accelerometry) and simultaneous **in-lab PSG** scored under AASM criteria. Following a quality-control rule committed prospectively prior to running model inference (git commit `c4947de`, 95 minutes before inference commit `bfdfae4`), `6` recordings failing duration (`< 600` epochs) or signal-coverage (`< 60%` usable) criteria are separated into a sensitivity stratum, yielding:
   - **Primary QC-Clean Cohort (`n = 25`):** `22,633` valid 30-s epochs (`8.24%` Wake, `57.74%` Light, `11.08%` Deep, `22.94%` REM). One participant (`1455390`) has `0` reference Deep epochs.
   - **Sensitivity All-Subject Cohort (`N = 31`):** `25,138` valid 30-s epochs (`8.32%` Wake, `57.21%` Light, `11.20%` Deep, `23.27%` REM), including severe sensor-dropout recordings down to `12.4%` usable coverage (`7749105`).

Notably, in-lab PSG (`SleepAccel`) exhibits a **`+13.5 pp` higher Light-sleep prevalence** (`57.7%` vs. `44.2%`) and **`-7.8 pp` lower Deep-sleep prevalence** (`11.1%` vs. `18.9%`) than home Dreem 2 (`BIDSleep`), representing a substantial cross-cohort prior and reference-modality shift.

### 3.2 Model Architectures

All neural architectures ingest full-night tensors (`1 × L × 30` per channel, default `L = 1200` 30-s epochs = `10 h`) with zero-padding and validity masks for shorter nights (architecture comparison in [`fig02_model_architectures_params.png`](../11_FIGURES/fig02_model_architectures_params.png)):

- **Compact CNN–BiGRU Scaling Family (`BiGRU-10k`, `BiGRU-25k`, `BiGRU-43k`, `BiGRU-50k`, `Compact-BiGRU`, `Baseline-BiGRU`, `Parameter-Matched-BiGRU`):** A lightweight 1D convolutional epoch encoder extracts per-epoch embeddings from 1 Hz IHR and accelerometry, followed by a 2-layer bidirectional GRU (`BiGRU`) over the full night sequence and a linear 4-class classification head. Exact instantiated parameter counts span `10,124` (`BiGRU-10k`), `25,060` (`BiGRU-25k`), `43,108` (`BiGRU-43k`), `50,388` (`BiGRU-50k`), `98,940` (`Compact-BiGRU`), `163,940` (`Baseline-BiGRU` and `Legacy-BiGRU`), and `190,940` (`Parameter-Matched-BiGRU`).
- **Architectural Decoupling Variants:** `FiLM-BiGRU` (`172,260` params) adds feature-wise linear modulation (FiLM) conditioning to `Baseline-BiGRU`; `Pyramid-Only-BiGRU` (`182,468` params) replaces the 2-layer stacked BiGRU with a two-scale temporal pyramid (1-layer fine BiGRU at `L = 1200` + 1-layer coarse BiGRU at `4×` downsampled `L/4 = 300`, upsampled and fused); `Pyramid-BiGRU` (`190,788` params) combines both Pyramid and FiLM.
- **Large Multi-Scale Reference (`SLAMSS-IFS`, `5,465,768` params):** Protocol-matched adaptation of the official `SLAMSS-IFS` multi-scale 1D convolutional + bidirectional recurrent architecture (`91.32%` `Conv1d`/Norm weights, `8.68%` `Linear`/GRU weights), run with `teacher_forcing_ratio = 0.0` and `neutralize_circadian = True` so it operates under identical non-circadian inputs.
- **Classical Baseline (`GBDT-57f`):** `HistGradientBoostingClassifier` trained on `57` handcrafted per-epoch and rolling-window (5-min / 15-min) IHR and accelerometry summary features.

### 3.3 Dynamic INT8 Quantization & Host Resource Profiling

Dynamic post-training quantization (`torch.ao.quantization.quantize_dynamic(..., {nn.Linear, nn.GRU}, dtype=torch.qint8)`, `fbgemm` backend) is applied to all `15` checkpoints of `Compact-BiGRU`, `Baseline-BiGRU`, `Pyramid-BiGRU`, `Parameter-Matched-BiGRU`, and `SLAMSS-IFS`. All `Conv1d` and normalization layers remain FP32. Memory profiling runs each model in an isolated spawned subprocess to record raw weight payload, in-memory quantized bytes, serialized `.pt` size, PyTorch forward-hook peak concurrent activation tensor RAM (`L = 1` and `L = 1200`), and OS `ru_maxrss` delta. Latency is timed on `AMD Ryzen 7 7700` (`CPU 1T`, `CPU 4T`, `B = 1` and `B = 4`, `FP32` vs. `INT8`) and `NVIDIA RTX 3060` (`B = 1` and `B = 16`). Linux RAPL and `perf` energy counters were explicitly probed and blocked by kernel security policy (`CVE-2020-8694` / `perf_event_paranoid`); consequently, energy is reported as **unmeasured** (no TDP-derived estimates).

---

## 4. Experimental Protocol

1. **Participant-Disjoint Splits & Leakage Control:** `BIDSleep` (`N = 47`) is partitioned into `5` strictly participant-disjoint outer folds (`SHA-256: 36d840207e93`; zero participant or night overlap across train/val/test). Within each outer fold, inner validation participants guide early stopping and checkpoint selection (`GATE_tau`). All per-night sensor standardization (`z`-scoring) uses only that night's own valid samples (zero cross-participant leakage). One protocol asymmetry was detected during audit: `GBDT-57f` fits on `inner_train + inner_val` with random 15% epoch early stopping while keeping the outer test fold strictly disjoint (a slight advantage favoring `GBDT-57f`, which nonetheless trails neural models by `> 16 pp`).
2. **Training Recipes & Seeds:** Every neural architecture is trained across `5 folds × 3 random seeds (42, 123, 2024) = 15` checkpoints. `Legacy-BiGRU` uses the earlier fixed-step schedule, whereas `Baseline-BiGRU`, `Compact-BiGRU`, capacity sweeps, and ablations use the unified `EXP-031-A1` recipe (`120` max epochs, patience `20`, cosine annealing).
3. **Frozen External Evaluation:** On `SleepAccel`, all `15` trained `BIDSleep` checkpoints are evaluated with zero fine-tuning, zero threshold recalibration, and `em_off` (no expectation-maximization prior adaptation). We report both **Single-Model Mean** (average of per-checkpoint participant Macro-F1 across the 15 models) and **15-Model Probability Ensemble** (soft probability averaging across all 15 checkpoints).
4. **Selection-Bias Disclosure:** Because project development iterated sequentially across experiments (`EXP-001`–`EXP-034`) while inspecting outer `BIDSleep` OOF results, internal `BIDSleep` scores for selected models (`Compact-BiGRU`, `Baseline-BiGRU`, `Pyramid-BiGRU`) carry **researcher-induced selection optimism**. `SleepAccel` was never used to tune weights or hyperparameters, making it the cleanest available out-of-distribution check for pre-existing models; however, `Pyramid-Only-BiGRU` was constructed post-hoc during `EXP-034` and must be treated as an **exploratory finding** requiring external replication.

---

## 5. Results

### 5.1 Primary Benchmark Across BIDSleep and SleepAccel

Table 1 summarizes verified FP32 performance across all primary models (`BOOTSTRAP_RESULTS.csv`; confusion matrices in [`fig05_confusion_matrices.png`](../11_FIGURES/fig05_confusion_matrices.png), per-stage bars in [`fig06_per_stage_performance.png`](../11_FIGURES/fig06_per_stage_performance.png)).

**Table 1. Primary Four-Class Sleep-Staging Performance (Participant-Level Mean ± SD [95% Bootstrap CI], Acc, $\kappa$).**

| Model | Params | BIDSleep (`N=47`, OOF) Macro-F1 (%) | BIDS Acc / $\kappa$ | SleepAccel `n=25` Single (%) | SleepAccel `n=25` Ens (%) | SA25 Ens Acc / $\kappa$ | SleepAccel `N=31` Ens (%) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Compact-BiGRU** | 98,940 | 66.67 ± 7.57 [64.41, 68.73] | 67.89% / 0.530 | 60.88 ± 8.38 [57.57, 64.04] | 62.51 ± 8.75 [59.06, 65.81] | 67.52% / 0.503 | 62.51 ± 12.00 [58.01, 66.44] |
| **Legacy-BiGRU** | 163,940 | 64.79 ± 7.45 [62.59, 66.83] | 66.18% / 0.508 | 60.51 ± 8.26 [57.22, 63.63] | 62.94 ± 9.07 [59.36, 66.34] | 68.04% / 0.512 | 62.94 ± 10.10 [59.30, 66.31] |
| **Baseline-BiGRU** | 163,940 | 66.68 ± 7.11 [64.53, 68.63] | 67.97% / 0.531 | 61.23 ± 8.10 [58.07, 64.28] | 62.93 ± 8.53 [59.59, 66.15] | 67.94% / 0.505 | 63.43 ± 10.60 [59.61, 67.09] |
| **Pyramid-Only-BiGRU** *(expl.)* | 182,468 | 66.92 ± 7.05 [64.82, 68.87] | 68.47% / 0.534 | **62.32 ± 8.49** [58.96, 65.55] | **63.96 ± 8.81** [60.49, 67.29] | **69.98% / 0.528** | **64.55 ± 10.67** [60.64, 68.15] |
| **Pyramid-BiGRU** | 190,788 | 66.74 ± 6.81 [64.69, 68.61] | 68.17% / 0.530 | 61.78 ± 8.64 [58.35, 65.04] | 63.51 ± 9.17 [59.94, 67.00] | 69.30% / 0.521 | 64.21 ± 10.84 [60.31, 67.86] |
| **Parameter-Matched-BiGRU** | 190,940 | 66.60 ± 6.85 [64.53, 68.47] | 67.92% / 0.529 | 61.52 ± 8.18 [58.28, 64.57] | 63.42 ± 8.56 [60.08, 66.62] | 68.65% / 0.517 | 63.94 ± 11.70 [59.58, 67.83] |
| **SLAMSS-IFS** | 5,465,768 | **67.37 ± 6.73** [65.36, 69.19] | **68.75% / 0.538** | 61.08 ± 7.64 [57.98, 63.92] | 62.79 ± 7.99 [59.58, 65.80] | 69.23% / 0.520 | 63.60 ± 8.87 [60.44, 66.64] |
| **GBDT-57f** | N/A | 50.08 ± 5.35 [48.57, 51.58] | 50.97% / 0.314 | 45.67 ± 9.55 [41.77, 49.14] | 46.20 ± 10.32 [41.99, 49.94] | 50.82% / 0.299 | 46.49 ± 11.38 [42.40, 50.27] |

Two findings stand out immediately:
1. **Training-Recipe Non-Transfer:** Although `Baseline-BiGRU` beats `Legacy-BiGRU` by `+1.89 pp [+1.23, +2.56]` ($p = 2.12\times 10^{-6}$) on `BIDSleep`, the two models perform identically externally on `SleepAccel n = 25` Ensemble (`62.93%` vs. `62.94%`, `-0.01 pp [-1.03, +1.03]`, $p = 0.895$).
2. **Severe Sensor-Dropout Vulnerability on `SleepAccel N = 31`:** Including the `6` low-quality recordings expands `Compact-BiGRU`'s participant SD from `8.75%` to `12.00%`. On excluded subject `7749105` (`12.4%` usable coverage), `Compact-BiGRU` collapses by **`-28.89 pp`** relative to `SLAMSS-IFS` (`Parameter-Matched-BiGRU`: `-23.57 pp`; `Baseline-BiGRU`: `-14.75 pp`), shifting the `N = 31` `Compact-BiGRU − SLAMSS-IFS` difference to `-1.09 pp [-3.59, +0.94]` (participant heterogeneity plotted in [`fig12_participant_heterogeneity_lopo.png`](../11_FIGURES/fig12_participant_heterogeneity_lopo.png)).

### 5.2 Capacity Breakpoint Sweep, Ablations, and Multi-Axis Pareto Frontier

Across the `540×` parameter sweep ([`fig03_capacity_and_pareto.png`](../11_FIGURES/fig03_capacity_and_pareto.png), [`CAPACITY_ANALYSIS.md`](../07_MODEL_ANALYSIS/CAPACITY_ANALYSIS.md)), BIDSleep Macro-F1 climbs steeply from `BiGRU-10k` (`62.75%`) → `BiGRU-25k` (`64.89%`) → `BiGRU-43k` (`65.61%`) → `BiGRU-50k` (`65.84%`) → `Compact-BiGRU` (`98.9k`, `66.67%`), with REM F1 suffering the steepest collapse below `99k` (`-7.9 pp` at `10k`). Above `99k`, internal accuracy plateaus.

Decoupled ablations anchored to `Baseline-BiGRU` (`66.68%` BIDSleep / `62.93%` SleepAccel `n=25` Ens; [`fig11_ablations_summary.png`](../11_FIGURES/fig11_ablations_summary.png), [`ABLATION_REPORT.md`](../07_MODEL_ANALYSIS/ABLATION_REPORT.md)) reveal:
- **Temporal Context Dominates:** Shortening window length from `10 h` (`L = 1200`) to `5 h` (`L = 600`) drops `-3.19 pp` internally / `-2.69 pp` externally; restricting to `30 min` (`L = 60`) drops **`-8.46 pp`** internally (`Deep` `-16.1 pp`) / **`-5.86 pp`** externally.
- **Complementary Modalities, Redundant Metadata:** Removing IHR (`ACC-Only`) collapses Macro-F1 by `-8.14 pp` internally / `-12.86 pp` externally (`REM` `-17.9` / `-31.6 pp`), while removing accelerometry (`IHR-Only`) costs `-1.43 pp` / `-2.64 pp` primarily in Wake (`-5.3` / `-7.9 pp`). Removing demographic metadata has zero effect (`-0.04` / `-0.01 pp`).
- **Pyramid Succeeds, FiLM Does Not:** `FiLM-BiGRU` adds `-0.01 pp` internally / `+0.04 pp` externally (`+8.3k` zero-gain params), and adding FiLM to the pyramid (`Pyramid-BiGRU` vs. `Pyramid-Only-BiGRU`) degrades both BIDSleep (`-0.18 pp`) and SleepAccel (`-0.45 pp`). Conversely, `Pyramid-Only-BiGRU` (`182.5k`) improves external `n = 25` Ensemble by `+1.03 pp [+0.14, +1.92]` over `Baseline-BiGRU` while cutting 4T CPU latency by `-28.2%` (`29.91 ms`).

On explicitly separated Pareto axes ([`PARETO_ANALYSIS.md`](../07_MODEL_ANALYSIS/PARETO_ANALYSIS.md)): `Compact-BiGRU` sits at the empirical internal storage/parameter knee (`98.9k`, `210.0 KiB` INT8), whereas `Pyramid-Only-BiGRU` (`182.5k`, `359.2 KiB` INT8, `29.91 ms` CPU 4T) strictly dominates all other compact models on host-CPU latency and dominates even `SLAMSS-IFS` on external `SleepAccel` Macro-F1 vs. parameter count, storage, and CPU latency (though `Compact-BiGRU` is `4.6×` faster than `Pyramid-Only-BiGRU` on RTX 3060 GPU at `B = 1`).

### 5.3 Dynamic INT8 Quantization & Host Resource Profiling

Dynamic INT8 quantization ([`fig09_int8_vs_fp32.png`](../11_FIGURES/fig09_int8_vs_fp32.png), [`INT8_AUDIT.md`](../05_QUANTIZATION/INT8_AUDIT.md)) compresses compact-model `.pt` archives by **`47.2%–51.1%`** (`Compact-BiGRU`: `406.3 → 210.0 KiB`; `Pyramid-Only-BiGRU`: `733.9 → 359.2 KiB`), whereas `SLAMSS-IFS` compresses by only **`-6.4%`** (`21,375 → 20,006 KiB`) because `91.32%` of its parameters reside in unquantized `Conv1d`/Norm layers. Across all `5` audited models and both cohorts, INT8 accuracy drift is negligible: `|ΔMacro-F1| ≤ 0.032 pp` on BIDSleep, `≤ 0.070 pp` on SleepAccel single-model (`|Δκ| ≤ 0.0011`), and `≤ 0.12 pp` on any individual sleep stage (`SLAMSS-IFS` drift: `-0.006 pp` BIDSleep, `-0.029 pp` SleepAccel `n=25` Ens).

Host resource profiling ([`fig10_latency_and_memory.png`](../11_FIGURES/fig10_latency_and_memory.png), [`HARDWARE_REPORT.md`](../08_RESOURCE_PROFILING/HARDWARE_REPORT.md)) establishes three critical deployment constraints:
1. **Peak Activation RAM Disqualifies 512 KiB MCUs:** Full-night (`L = 1200`) concurrent activation tensors require **`6.59 MiB`** (`Compact-BiGRU`), **`8.79 MiB`** (`Baseline-BiGRU` / `Pyramid-Only-BiGRU`), and **`35.16 MiB`** (`SLAMSS-IFS`), with OS RSS deltas of `27–37 MiB` (`155–172 MiB` for `SLAMSS-IFS`). Bare-metal MCU deployment is infeasible without causal architectural redesign.
2. **INT8 Slows 4-Thread CPU Inference:** Across every model, `fbgemm` dynamic INT8 is `5.5%–12.9%` faster at 1 thread but **`0.2%–6.6%` slower at 4 threads** (`Compact-BiGRU`: `45.36 → 46.98 ms`) due to per-timestep dynamic activation quantization and OpenMP synchronization over narrow GRU widths.
3. **Host-CPU Latency vs. Real-World Cadence:** While compact models run `69×–105×` faster than `SLAMSS-IFS` (`29.9–45.4 ms` vs. `3,133.5 ms` at 4T FP32), morning-after full-night batch inference executes once per 24 hours, making storage (`0.21–0.36 MiB` single; `3.08–5.26 MiB` for 15-model ensemble vs. `293 MiB` for `15× SLAMSS-IFS`), activation RAM, and (currently unmeasured) edge battery energy the primary operational constraints.

### 5.4 Clinical Sleep-Summary Agreement (Bland–Altman Analysis)

Following Menghini et al. (*SLEEP*, 2021), Bland–Altman agreement across `11` sleep-summary metrics ([`fig07_bland_altman_bidsleep.png`](../11_FIGURES/fig07_bland_altman_bidsleep.png), [`fig08_bland_altman_sleepaccel.png`](../11_FIGURES/fig08_bland_altman_sleepaccel.png), [`CLINICAL_METRICS.md`](../06_CLINICAL_AGREEMENT/CLINICAL_METRICS.md)) demonstrates a sharp disconnect between epoch-level Macro-F1 and clinical agreement:
- **BIDSleep (`N = 47`, Dreem 2 Reference):** Mean biases are modest for `Compact-BiGRU` (`TST +11.6 min`, `SE +2.1%`, `WASO -6.6 min`, `Light +6.6 min`, `Deep +2.0 min`, `REM +3.0 min`), yet 95% LoAs remain clinically wide (`TST [-53.3, +76.6] min`, `Deep [-60.7, +64.8] min`, `REM [-56.7, +68.9] min`), and `SOL` / `REM latency` exhibit significant non-normality (Shapiro–Wilk $p < 0.001$).
- **SleepAccel (`n = 25`, In-Lab PSG Reference):** Every uncalibrated neural model—including `5.47M` `SLAMSS-IFS`—severely **underestimates Light sleep (`-55.6` to `-77.2 min`)** and **overestimates Deep (`+24.7` to `+39.4 min`) and REM (`+16.5` to `+34.7 min`)** (`Compact-BiGRU`: `Light -70.6 min`, `Deep +32.5 min`, `REM +32.6 min`; `SLAMSS-IFS`: `Light -55.6 min`, `Deep +26.4 min`, `REM +31.4 min`), alongside wide `TST` LoAs (`[-60, +88] min`) and significant proportional bias in `REM latency` and `WASO` ($p < 0.05$). This bias is directly explained by the `+13.5 pp` Light-stage prior shift between Dreem 2 training labels and in-lab PSG labels.

---

## 6. Statistical Analysis

All inferential statistics use the **participant** as the independent statistical unit (`N = 47` on `BIDSleep` after averaging 3 seeds per participant; `n = 25` and `N = 31` on `SleepAccel`), paired two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction across the primary model-comparison family, `10,000`-resample participant-level percentile bootstrap 95% CIs (`seed = 42`), Cohen's $d_z$, and leave-one-participant-out (LOPO) sensitivity checks ([`fig04_paired_differences_and_cis.png`](../11_FIGURES/fig04_paired_differences_and_cis.png), [`STATISTICAL_REPORT.md`](../02_STATISTICAL_AUDIT/STATISTICAL_REPORT.md), [`NON_INFERIORITY_ASSESSMENT.md`](../02_STATISTICAL_AUDIT/NON_INFERIORITY_ASSESSMENT.md)).

**Table 2. Key Paired Participant-Level Comparisons (`Model A − Model B`, Macro-F1 in pp).**

| Cohort (Mode) | Model A vs. Model B | Mean $\Delta$ (pp) | 95% Boot CI | Wilc. $p$ (2s) | Holm $p$ | Cohen's $d_z$ | W/L/T | LOPO Max Shift | Exploratory Post-Hoc NI `-1.50` / `-2.00` ($p_{\text{boot}}$) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| **BIDSleep (`N=47`)** | `Compact-BiGRU` vs. `SLAMSS-IFS` | -0.70 | [-1.57, +0.15] | 0.0875 | 0.2625 | -0.229 | 17/30/0 | 0.14 | 0.0351 (Fail) / 0.0021 (Pass*) |
| **BIDSleep (`N=47`)** | `Baseline-BiGRU` vs. `SLAMSS-IFS` | -0.69 | [-1.44, +0.09] | 0.0543 | 0.2172 | -0.255 | 17/30/0 | 0.14 | 0.0175* / 0.0007* (Wilc `-1.50` fails: 0.0330) |
| **BIDSleep (`N=47`)** | `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS` | -0.44 | [-1.30, +0.46] | 0.2966 | 0.5932 | -0.145 | 21/26/0 | 0.14 | 0.0091* / 0.0005* |
| **BIDSleep (`N=47`)** | `Baseline-BiGRU` vs. `Legacy-BiGRU` | +1.89 | [+1.23, +2.56] | $2.1\times 10^{-6}$ | $1.5\times 10^{-5}$ | +0.811 | 40/7/0 | 0.12 | Superiority confirmed internally |
| **SleepAccel `n=25` (Ens)** | `Compact-BiGRU` vs. `SLAMSS-IFS` | -0.28 | [-1.79, +1.20] | 0.6526 | 1.0000 | -0.072 | 11/14/0 | 0.30 | 0.0537 (Fail) / 0.0109 (Pass*) |
| **SleepAccel `n=25` (Ens)** | `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS` | +1.17 | [-0.61, +2.89] | 0.1912 | 1.0000 | +0.257 | 16/9/0 | 0.42 | 0.0024* / 0.0008* (Exploratory) |
| **SleepAccel `n=25` (Ens)** | `Baseline-BiGRU` vs. `Legacy-BiGRU` | -0.01 | [-1.03, +1.03] | 0.8949 | 1.0000 | -0.003 | 12/13/0 | 0.20 | Null external recipe transfer |
| **SleepAccel `N=31` (Ens)** | `Compact-BiGRU` vs. `SLAMSS-IFS` | -1.09 | [-3.59, +0.94] | 0.4332 | 1.0000 | -0.167 | 14/17/0 | **0.93** | 0.3698 (Fail) / 0.2371 (Fail) |

*Asterisks denote strictly post-hoc exploratory checks; no margin was prospectively preregistered.*

**Critical Statistical Assessment (Non-Inferiority & Equivalence):**  
1. Neither `Δ = -1.50 pp` nor `Δ = -2.00 pp` was prespecified prior to inspecting experimental outputs. Therefore, **confirmatory non-inferiority and TOST equivalence are NOT established** by this dataset.
2. Absence of statistical significance in a superiority test (`Compact-BiGRU` vs. `SLAMSS-IFS`: $p = 0.088$ on BIDSleep, $p = 0.653$ on SleepAccel `n=25`) does not prove equivalence; the 95% CI on `SleepAccel n = 25` (`[-1.79, +1.20] pp`) remains wide due to small external sample size, and LOPO analysis on `N = 31` reveals that a single dropout participant (`7749105`) shifts the mean difference by `0.93 pp`.

---

## 7. Discussion

This study reframes the design tradeoffs of wrist cardiorespiratory sleep staging around three structural insights:

1. **Temporal Context, Not Over-Parameterization, Drives Staging Accuracy:** A `55×` parameter expansion from `Compact-BiGRU` (`98.9k`) to `SLAMSS-IFS` (`5.47M`) yields at most `+0.70 pp` on BIDSleep (`-0.28 pp` to `+1.17 pp` on QC-clean SleepAccel), whereas truncating full-night temporal context to `30 min` costs `-8.46 pp` and removing IHR costs `-8.14 pp`. Given `0.2 Hz` PPG heart-rate sampling (~6 real updates per 30-s epoch), ultra-deep convolutional encoders rapidly hit an information ceiling, while capturing macro-scale ultradian cycles across the entire night remains decisive.
2. **Multi-Scale Temporal Pyramids Outperform Feature Modulation Without Extra Cost:** Decoupling `Pyramid-BiGRU` revealed that FiLM conditioning contributes zero performance gain, whereas the `4×` coarse–fine temporal pyramid (`Pyramid-Only-BiGRU`, `182.5k`) simultaneously achieves the highest external Macro-F1 (`63.96%` `n=25` / `64.55%` `N=31`) and the fastest host-CPU latency (`29.91 ms`) by cutting serial recurrent timesteps by `37.5%`. Although exploratory, this architectural motif merits prospective testing on larger PSG cohorts.
3. **Why Operational Safeguards Matter More Than Benchmark Leaderboards:** Two real-world failure modes dominate practical usability. First, compact models degrade sharply on extreme PPG dropout (`-28.89 pp` on `12.4%` coverage), demonstrating that automated pre-inference signal-coverage gating ($\ge 60\%$ valid epochs) is mandatory in deployment. Second, uncalibrated transfer from home Dreem 2 EEG labels (`44.2%` Light) to clinical PSG (`57.7%` Light) induces `~1 hour` of Light-sleep underestimation across **all** models regardless of parameter scale (`98.9k` to `5.47M`), proving that target-domain prior calibration—not larger networks—is required for clinical sleep-architecture reporting.

---

## 8. Limitations

1. **No Prospective Non-Inferiority Trial & Small External Cohort:** `SleepAccel` (`n = 25` QC-clean) lacks power to establish tight equivalence bounds, and all non-inferiority margins evaluated here are post-hoc.
2. **Researcher Selection Bias on `BIDSleep` & Post-Hoc Status of `Pyramid-Only-BiGRU`:** Sequential iteration over `EXP-001`–`EXP-034` introduces development optimism on `BIDSleep` (evidenced by the `+1.89 pp` recipe gain disappearing externally), and `Pyramid-Only-BiGRU` was trained after reviewing prior `EXP-031` results.
3. **Dreem 2 EEG vs. PSG Reference Mismatch:** Training exclusively on dry-electrode home EEG headband labels introduces systematic label-prior bias when transferred uncalibrated to in-lab PSG.
4. **No Real Edge Hardware or Energy Measurements:** Latency and RAM were measured exclusively on an x86_64 desktop workstation (`AMD Ryzen 7 7700`); ARM64 smartphone/watch profiling was not performed, and CPU/wearable energy telemetry was blocked (`CVE-2020-8694` RAPL restriction).
5. **Offline Bidirectional Architecture & Activation Memory:** Full-night bidirectional inference (`L = 1200`) requires `6.59–9.89 MiB` of activation RAM (disqualifying `512 KiB` MCUs) and cannot operate in real-time epoch-by-epoch streaming mode.
6. **Unlogged Compact Training Wall-Clock Times & Minor GBDT Split Asymmetry:** Training duration was logged only for `SLAMSS-IFS` (`38.4 h`), and `GBDT-57f` used `inner_train + inner_val` with random epoch early stopping (disjoint outer test preserved).

---

## 9. Conclusion

Compact convolutional–bidirectional GRU models (`~99k–182k` parameters) capture nearly all of the cardiorespiratory sleep-staging performance of a `5.47M`-parameter multi-scale network (`SLAMSS-IFS`) while compressing serialized INT8 storage by `55×–95×` (`210–359 KiB` vs. `20.0 MiB`) and accelerating host-CPU inference by `69×–105×` (`29.9–45.4 ms/night`). Full-night temporal context and IHR–accelerometry multimodality—not millions of parameters—govern classification accuracy. However, confirmatory non-inferiority, clinical sleep-summary agreement under PSG transfer, dropout resilience without coverage QC, and real ARM edge-hardware energy validation remain open prerequisites for clinical translation and must be addressed through prospective multi-center PSG validation, post-hoc prior calibration, and physical on-device profiling.
