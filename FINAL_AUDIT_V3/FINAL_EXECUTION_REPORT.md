# FINAL EXECUTION REPORT — `FINAL_AUDIT_V3`

**Audit Date:** 2026-12-13  
**Scope:** End-to-end independent scientific, statistical, methodological, implementation, hardware, and reproducibility audit of the cardiorespiratory sleep-staging research project.  
**Preservation Verification:** Zero modifications to original datasets, locked `EXP-018`–`EXP-033` artifacts, `paper_orchestra_out/manuscript_jbhi.tex`, `docs/verification/*`, or original `requirements.txt`. `scripts/verify_manuscript_numbers.py` confirmed **`83/83 PASS`**.

---

## 1. What Was Discovered in the Existing Project

- **Workspace Inventory (`00_PROJECT_INVENTORY/PROJECT_INVENTORY.md`):** `237` Python scripts, `6` notebooks, `735` `.pt` checkpoints, `549` markdown documents, `229` CSVs, and `1,119` JSONs on `Python 3.14.7`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `AMD Ryzen 7 7700`, `2× NVIDIA RTX 3060 (12 GiB)`, and `30.48 GiB RAM`.
- **Datasets (`01_PIPELINE_AUDIT/PIPELINE_AUDIT.md`):**
  - `BIDSleep v1.0.0` (on-disk PhysioNet directory is `v1.0.0`, not `v1.0.1`): `47` participants, `253` raw nights (`246` usable, `7` excluded), `203,338` unique valid 30-s epochs (`610,014` seed-pooled observations across `3` seeds), `expert_label` encoding (`0=W, 1=N1, 2=N2, 3=N3, 4=REM, 5=Unknown`), native HR median `0.2000 Hz` (`6.0` updates per 30-s epoch), pooled distribution `10.83% W / 44.20% L / 18.91% D / 26.06% R`.
  - `SleepAccel v1.0.0`: `31` in-lab PSG nights (`25,138` valid epochs); `n = 25` QC-clean primary cohort (`22,633` valid epochs, `8.24% W / 57.74% L / 11.08% D / 22.94% R`, `1455390` zero-Deep); `6` excluded low-coverage/short nights (down to `12.4%` usable coverage on `7749105`). Git history confirms the QC rule (`c4947de`) predated external inference (`bfdfae4`) by `95` minutes.
- **Live Instantiated Architectures:** Independently verified parameter counts for all `12` neural architectures (`BiGRU-10k` `10,124` up to `SLAMSS-IFS` `5,465,768`, of which `91.32%` are unquantized `Conv1d`/Norm weights).

---

## 2. What Was Independently Reproduced

Executed `6` standalone audit scripts under `FINAL_AUDIT_V3/scripts/`:
1. **All 18 Models in FP32 (`255` neural checkpoints on `cuda:0` + `15` refit `GBDT-57f` folds):** Bit-for-bit reproduction of all primary locked numbers: `Compact-BiGRU` (`66.67%` BIDSleep / `60.88%` Single / `62.51%` Ens `SleepAccel n=25`), `Legacy-BiGRU` (`64.79% / 60.51% / 62.94%`), `Baseline-BiGRU` (`66.68% / 61.23% / 62.93%`), `Pyramid-BiGRU` (`66.74% / 61.78% / 63.51%`), `Pyramid-Only-BiGRU` (`66.92% / 62.32% / 63.96%`), `Parameter-Matched-BiGRU` (`66.60% / 61.52% / 63.42%`), `SLAMSS-IFS` (`67.37% / 61.08% / 62.79%`), `GBDT-57f` (`50.08% / 45.67% / 46.20%`), plus all capacity (`10k/25k/43k/50k`) and ablation (`FiLM`, `IHR-Only`, `ACC-Only`, `No-Metadata`, `L=60`, `L=600`) models.
2. **Paired Statistics & Bootstrap CIs (`55` comparisons, `90` bootstrap rows):** Recomputed participant-level Wilcoxon tests, Holm corrections, `10,000`-resample bootstrap CIs, Cohen's $d_z$, LOPO sensitivity, and post-hoc NI/TOST checks.
3. **Dynamic INT8 Quantization (`60` compact checkpoints live on CPU + `SLAMSS-IFS` operator verification & 15-ckpt harmonization):** Confirmed `47.2%–51.1%` `.pt` compression for compact models (`-6.4%` for `SLAMSS-IFS`) with `|ΔMacro-F1| ≤ 0.070 pp` (`|Δκ| ≤ 0.0011`) and `|ΔF1| ≤ 0.12 pp` per stage.
4. **Clinical Agreement (`264` rows):** Recomputed all `11` Menghini et al. (2021) metrics with MAE, bias 95% CI, parametric & non-parametric 95% LoAs, Shapiro–Wilk normality tests, and proportional-bias regressions.
5. **Isolated Subprocess Memory, Latency & Energy Probes:** Measured `30` isolated memory rows (`L=1` & `L=1200`), `78` CPU (`1T/4T`, `FP32/INT8`, `B=1/4`) and RTX 3060 (`B=1/16`) latency rows, and live RAPL/`perf`/`nvidia-smi` telemetry probes.

---

## 3. Errors and Scientific Weaknesses Found

1. **Dataset Version Mismatch:** Prior reports cited `BIDSleep v1.0.1`; the actual on-disk PhysioNet corpus is `v1.0.0`.
2. **Post-Hoc Non-Inferiority Margin:** Neither `-1.50 pp` nor `-2.00 pp` was prospectively preregistered; `Compact-BiGRU` fails `-1.50 pp` on both cohorts and fails `-2.00 pp` on `SleepAccel N = 31` (`[-3.59, +0.94]`).
3. **Training-Recipe Non-Transfer & Selection Optimism:** `Baseline-BiGRU` beats `Legacy-BiGRU` by `+1.89 pp` ($p = 2.1\times 10^{-6}$) on `BIDSleep`, but gives `-0.01 pp [-1.03, +1.03]` ($p = 0.895$) externally on `SleepAccel n = 25`, confirming internal selection optimism from iterating across `EXP-001`–`EXP-034`.
4. **Severe Sensor-Dropout Failure Mode (`N = 31`):** On excluded recording `7749105` (`12.4%` coverage), `Compact-BiGRU` trails `SLAMSS-IFS` by **`-28.89 pp`** (LOPO max shift `0.93 pp`).
5. **Severe Uncalibrated Clinical Bias on PSG:** Every neural model underestimates Light sleep by `-55.6` to `-77.2 min` and overestimates Deep/REM by `+30.4` to `+56.3 min` on `SleepAccel` due to Dreem 2 (`44.2%`) vs. PSG (`57.7%`) label-prior shift, with non-normal `SOL`/`REM latency` and proportional bias.
6. **MCU Infeasibility & 4T INT8 Slowdown:** Full-night (`L = 1200`) concurrent activation RAM is `6.59–9.89 MiB` (`13×–20×` above a `512 KiB` SRAM MCU), dynamic INT8 slows 4T CPU inference by `+0.2%–6.6%` across all models, and PyTorch `torch.ao.quantization.quantize_dynamic` emits deprecation warnings in `2.14.1+cu130`.
7. **Unmeasured Energy & Unpinned Dependencies:** Linux RAPL and `perf` energy counters are blocked by kernel security policy (`CVE-2020-8694`); `requirements.txt` lacks pinned versions; compact-model training wall-clock durations were never logged.
8. **Minor GBDT Inner-CV Protocol Asymmetry:** `GBDT-57f` fit on `inner_train + inner_val` with random 15% epoch early stopping (disjoint outer test preserved; favors GBDT yet it still trails by `> 16 pp`).

---

## 4. What Was Corrected

- Re-anchored all analyses to raw source datasets and live checkpoints under a formal source-of-truth hierarchy (`00_PROJECT_INVENTORY/SOURCE_OF_TRUTH.md`).
- Fixed dataset version (`v1.0.0`), clarified `203,338` unique epochs vs. `610,014` seed-pooled observations, and reconciled all participant-averaged vs. pooled stage distributions.
- Replaced TDP-derived energy bounds with an honest blocked-telemetry report (`08_RESOURCE_PROFILING/ENERGY_MEASUREMENT_STATUS.md`).
- Replaced unverified MCU claims with isolated subprocess tensor-RAM and OS-RSS bounds (`08_RESOURCE_PROFILING/HARDWARE_REPORT.md`).
- Added missing non-parametric LoAs, Shapiro–Wilk normality tests, proportional bias tests, LOPO influence checks, per-stage INT8 deltas, and multi-axis Pareto frontiers.
- Scrubbed all internal git-branch jargon and rewrote the manuscript with strictly calibrated scientific claims (`13_MANUSCRIPT/REVISED_MANUSCRIPT.md`).

---

## 5. Which Experiments Were Rerun

- Full FP32 inference across all `17` neural architectures (`255` checkpoints) on `BIDSleep N = 47` and `SleepAccel n = 25` / `N = 31`.
- Complete `15`-fold `GBDT-57f` classical baseline refit and evaluation.
- Full Dynamic INT8 CPU evaluation across all `60` checkpoints of the `4` primary compact models + live quantized operator audit on `SLAMSS-IFS`.
- Complete isolated-subprocess memory profiling (`30` configs), CPU `1T/4T` `FP32/INT8` `B=1/4` + `RTX 3060` `B=1/16` latency profiling (`78` configs), and live energy telemetry probes.
- Programmatic generation of all `12` publication figures (`.png` + `.pdf`) and complete supplementary tables.

---

## 6. Which Results Changed and Why

- **All locked FP32 and INT8 primary metrics reproduced identically** (zero silent alterations).
- **Host CPU latency shifted slightly** (`Compact-BiGRU` 4T FP32 `45.36 ms`, `Pyramid-Only-BiGRU` `29.91 ms`, `SLAMSS-IFS` `3,133.50 ms`) because `04_resource_profiling.py` enforced clean isolated `OMP_NUM_THREADS`/`MKL_NUM_THREADS` execution without background contention and added `B=4` CPU and `B=1/16` GPU benchmarks—exposing the **hardware-dependent GPU vs. CPU Pareto reversal** (`Compact-BiGRU` `3.29 ms` vs. `Pyramid-Only-BiGRU` `15.14 ms` on RTX 3060 `B=1`).
- **Clinical agreement expanded** to include non-parametric LoAs, normality tests, and proportional bias across all `8` primary models (`264` rows), exposing severe normality and proportional-bias violations hidden by parametric LoAs alone.
- **Energy numbers were removed** (changed from `65 W TDP × latency` proxy to **UNMEASURED**) because real telemetry is blocked.

---

## 7. Which Claims Are Now Defensible

1. **Empirical Internal Capacity Knee at `~99k` Parameters:** Steep degradation below `98.9k` (`-3.92 pp` at `10.1k`, REM `-7.9 pp`) and flat plateau above `98.9k` (`66.60%–66.92%`), with `55.2×` larger `SLAMSS-IFS` adding only `+0.70 pp [-1.57, +0.15]`.
2. **Temporal Context & Multimodality Dominate Scale:** Full-night context (`+8.46 pp` vs. `30 min`) and IHR+ACC fusion (`+8.14 pp` vs. ACC-only) outweigh `55×` parameter scaling; all neural models beat `GBDT-57f` by `> 16 pp`.
3. **Competitive QC-Clean External Generalization & Exploratory Pyramid Advantage:** `Compact-BiGRU` (`62.51%`) tracks `SLAMSS-IFS` (`62.79%`) within `-0.28 pp [-1.79, +1.20]` on `SleepAccel n = 25`; exploratory `Pyramid-Only-BiGRU` (`182.5k`) reaches `63.96%` (`+1.03 pp [+0.14, +1.92]` over `Baseline-BiGRU`) at `29.91 ms` CPU 4T (`-28.2%` latency), while FiLM and demographic metadata contribute zero gain.
4. **Near-Lossless INT8 Storage Compression:** Compact models shrink `47%–51%` (`210–359 KiB` `.pt`) with `|ΔMacro-F1| ≤ 0.070 pp` (`|ΔF1| ≤ 0.12 pp` per stage).

---

## 8. Which Claims Must Be Weakened or Removed

- **REMOVE:** Proven/confirmatory non-inferiority or statistical equivalence.
- **REMOVE:** External generalization gain of the unified training recipe (`R1 confirmed` holds internally only).
- **REMOVE:** Real-world edge validation, `512 KiB` MCU compatibility, and TDP-estimated energy numbers.
- **REMOVE:** Clinical agreement / clinical readiness from epoch-level Macro-F1.
- **WEAKEN:** `SLAMSS-IFS` described as a protocol-matched adaptation (not exact original-corpus replication); `Pyramid-Only-BiGRU` labeled strictly exploratory; `BIDSleep` scores disclosed as development-affected internal estimates.

---

## 9. What Remains Unresolved (With Exact Blockers)

| Unresolved Item | Blocker Category | Minimum Requirement to Resolve |
| :--- | :--- | :--- |
| **1. Confirmatory Non-Inferiority & External Power** | Missing untouched data / methodological (`n=25`, post-hoc margins) | Evaluate frozen checkpoints on a fresh multi-center PSG dataset ($N \ge 100$, e.g., MESA / DREAMT) with a prospectively preregistered margin. |
| **2. Real Edge Latency, RAM & Energy Telemetry** | Missing edge hardware & kernel security block (`CVE-2020-8694` RAPL) | Export to ONNX Runtime Mobile / LiteRT on ARM64 smartphone/watch + inline physical power monitor (e.g., Monsoon / INA219). |
| **3. Uncalibrated PSG Clinical Bias (`-55` to `-77 min` Light)** | Methodological (Dreem 2 vs. PSG prior shift) | Add target-domain logit/prior calibration or multi-modality PSG fine-tuning. |
| **4. Severe Low-Coverage Dropout Collapse (`-28.89 pp` on `7749105`)** | Methodological (compact model robustness) | Enforce mandatory $\ge 60\%$ signal-coverage QC gate and/or retrain with random segment-dropout augmentation. |
| **5. Compact-Model Training Wall-Clock Logs** | Missing historical metadata | Re-time training epochs if wall-clock training cost comparison vs. `SLAMSS-IFS` (`38.4 h`) is required. |

---

## 10. Exact Paths to All Generated Deliverables

- **Inventory & Pipeline:** `FINAL_AUDIT_V3/00_PROJECT_INVENTORY/{PROJECT_INVENTORY.md, DATA_FLOW.md, SOURCE_OF_TRUTH.md}`, `FINAL_AUDIT_V3/01_PIPELINE_AUDIT/{PIPELINE_AUDIT.md, LEAKAGE_AUDIT.md, EVALUATION_PROTOCOL.md}`
- **Statistics & Selection Bias:** `FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/{STATISTICAL_REPORT.md, NON_INFERIORITY_ASSESSMENT.md, PAIRED_COMPARISONS.csv, BOOTSTRAP_RESULTS.csv}`, `FINAL_AUDIT_V3/03_SELECTION_BIAS/{MODEL_SELECTION_HISTORY.md, SELECTION_BIAS_REPORT.md}`
- **External, Quantization & Clinical:** `FINAL_AUDIT_V3/04_EXTERNAL_VALIDATION/{SLEEPACCEL_REPORT.md, PARTICIPANT_LEVEL_RESULTS.csv}`, `FINAL_AUDIT_V3/05_QUANTIZATION/{INT8_AUDIT.md, QUANTIZATION_RESULTS.csv}`, `FINAL_AUDIT_V3/06_CLINICAL_AGREEMENT/{CLINICAL_METRICS.md, CLINICAL_RESULTS.csv}`
- **Model Analysis & Profiling:** `FINAL_AUDIT_V3/07_MODEL_ANALYSIS/{CAPACITY_ANALYSIS.md, ABLATION_REPORT.md, PARETO_ANALYSIS.md}`, `FINAL_AUDIT_V3/08_RESOURCE_PROFILING/{HARDWARE_REPORT.md, ENERGY_MEASUREMENT_STATUS.md, MEMORY_RESULTS.csv, LATENCY_RESULTS.csv}`
- **Baselines, Reproducibility & Supplement:** `FINAL_AUDIT_V3/09_LITERATURE_AND_BASELINES/{BASELINE_AUDIT.md, LITERATURE_COMPARISON.md}`, `FINAL_AUDIT_V3/10_REPRODUCIBILITY/{ENVIRONMENT_REPORT.md, REPRODUCIBILITY_GUIDE.md, EXACT_COMMANDS.md}`, `FINAL_AUDIT_V3/12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md`
- **Figures (`12` PNG + `12` PDF):** `FINAL_AUDIT_V3/11_FIGURES/fig01..fig12.{png,pdf}`
- **Revised Manuscript:** `FINAL_AUDIT_V3/13_MANUSCRIPT/{REVISED_MANUSCRIPT.md, REVISED_ABSTRACT.md, LIMITATIONS_AND_CLAIMS.md}`
- **Reproducible Audit Scripts:** `FINAL_AUDIT_V3/scripts/{01_inventory_and_env.py, 02_dataset_and_pipeline_audit.py, 03_reproduce_models_stats_clinical_quant.py, 04_resource_profiling.py, 05_generate_figures.py, 06_build_supplementary_tables.py}`
