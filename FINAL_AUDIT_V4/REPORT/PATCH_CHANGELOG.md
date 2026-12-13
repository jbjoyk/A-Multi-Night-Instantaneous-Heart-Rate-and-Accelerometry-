# Patch Changelog — `FINAL_AUDIT_V4/REPORT/FINAL_RESEARCH_REPORT.md`

**Patch Date:** 2026-12-13  
**Scope:** Minimal, evidence-based technical patch applied directly to `FINAL_AUDIT_V4/REPORT/FINAL_RESEARCH_REPORT.md`, accompanied by an advisor-ready PDF export (`FINAL_AUDIT_V4/REPORT/FINAL_RESEARCH_REPORT.pdf`).  
**Non-Destructive Compliance:**
- No `FINAL_AUDIT_V5` directory was created.
- No capacity sweeps, dropout sweeps, model training, or full checkpoint reproduction pipelines were rerun.
- Zero locked experiments (`EXP-018`–`EXP-034`), source datasets, model checkpoints, `FINAL_AUDIT_V3` files, or `FINAL_AUDIT_V4/DATA/`, `TABLES/`, and `FIGURES/` artifacts were modified.
- All explanations below were verified directly from source scripts, CSV/JSON artifacts, read-only diagnostic probes, and primary literature.

---

## Summary of Patched Items

### 1. Prior Provenance Correction (Sections 1, 7, 7.2, 9A, 9B, 9D, 10)
- **What Changed:** Audited and scrubbed all occurrences of `zero test leakage`, `leakage-free`, `zero-label calibration`, `LOPO normative`, and `normative PSG prior` across the report (`0` outdated hits remain). Reclassified the `lopo_normative_prior` evaluation mode consistently as **"Target-cohort label-informed, leave-one-participant-out (LOPO) transductive prior adjustment"** (preserving the verbatim CSV key `lopo_normative_prior` only when referencing `DATA/clinical_prior_remediation.csv` and annotating frozen figure legends in captions for Figures 5–6).
- **Moved Epistemic Classification:** Removed LOPO prior adjustment from Section 9A (*Confirmed Findings*) and placed it strictly under Section 9B (*Exploratory / Transductive / Hypothesis-Generating Findings*). Updated Section 1 (Executive Summary), Section 7.2 table/insights, and Section 10 (*Candid Assessment*).
- **Evidence:** Direct inspection of `FINAL_AUDIT_V4/EXPERIMENTS/03_calibration_and_clinical_remediation.py` confirmed that for each held-out SleepAccel participant $i \in \{1,\dots,25\}$, the target prior $\hat{\pi}_{\text{target}}^{(-i)}$ is estimated from the PSG ground-truth labels of the other `24` SleepAccel participants. While this excludes participant $i$'s own labels (avoiding direct test-participant label leakage), it uses target-cohort PSG labels and therefore is **neither zero-label deployment nor an independent zero-label external evaluation**.

### 2. Independent Published-Prior Audit — Ohayon et al. (2004) (Sections 1, 7.2, 9D, 10)
- **What Changed:** Added an explicit audit note in Section 7.2 (Key Insight 3) and propagated the unresolved status into Sections 1, 9D, and 10. **Intentionally left the published-prior comparison unrun** rather than fabricating an unsupported 4-class prior.
- **Evidence & Why No Defensible 4-Class Prior Exists:**
  1. **Scoring System Mismatch:** Ohayon et al. (2004, *SLEEP* 27(7):1255–1273, DOI `10.1093/sleep/27.7.1255`) meta-analyzed 1960–2003 PSG studies scored under **Rechtschaffen & Kales (R&K, 1968)**—predating AASM (2007) by three years—making an `"AASM"` label invalid.
  2. **Population / Age Heterogeneity:** The meta-analysis reports lifespan regression trajectories (ages 5–102) whose estimates shift with age and screening strictness (unscreened vs. rigorously screened healthy sleepers) without a single universal adult 4-class vector.
  3. **Denominator Incompatibility:** Stage 1, Stage 2, SWS, and REM are reported as percentages of **Total Sleep Time (TST) / Sleep Period Time (SPT)**, whereas Wake is split across Sleep Onset Latency (SOL, minutes), Wake After Sleep Onset (WASO, minutes), and Sleep Efficiency (`TST / TIB`). Converting these into a normalized `[Wake, Light, Deep, REM]` prior over SleepAccel's full `[0, 30T)` epoch-grid denominator requires arbitrary assumptions about lights-off/lights-on padding and pre-sleep/post-wake cropping.
  4. **Artifact Availability:** Raw per-epoch SleepAccel probability arrays are not persisted in locked repository outputs (`DATA/`).
- **Unresolved Status:** Independent zero-label prior adaptation for PSG deployment remains explicitly open (Section 9D, Blocker 2).

### 3. Reproducibility Wording Precision (Section 10)
- **What Changed:** Replaced `"bit-reproducible"` in Section 10 with **`"artifact-verified and numerically reproducible"`** (noting the documented `0.015 pp` GPU FP16 AMP batch-grouping sensitivity on `SLAMSS-IFS`). Explicitly distinguished four separate reproducibility tiers:
  1. *Artifact integrity verification* (`VERIFICATION_LOG_V4.md` & `83/83` repository gate),
  2. *Numerical reproducibility* (re-executing saved checkpoints to match reported tables),
  3. *Statistical reproducibility* (recomputing participant-level CIs and paired tests), and
  4. *Independent scientific replication* (requires an untouched external cohort and is **not** proven by automated integrity checks).

### 4. `BiGRU-10k` Memory Measurement Explanation (Sections 1 & 8)
- **What Changed:** Annotated `BiGRU-10k`'s `42.66 MiB` live CUDA allocator peak in the Section 8 table (`42.66 (1st pass; 34.53 steady)`) and added a three-part evidence-backed explanation clarifying why `42.66 MiB` CUDA peak and `12.48 MiB` OS CPU RSS delta are non-comparable memory domains and why `BiGRU-10k` exceeded wider models on its first pass.
- **Direct Read-Only Diagnostic Evidence:**
  1. **Distinct Memory Domains & Scopes:** `cuda_live_allocator_peak_act_mib` measures GPU device memory (`torch.cuda.max_memory_allocated() - base_alloc`) sequentially in one shared Python process (`04_ba2007_and_allocator_memory.py`), whereas `os_cpu_ru_maxrss_delta_mib` measures Linux host-CPU RSS growth (`resource.getrusage`) in an isolated CPU subprocess (`04_resource_profiling.py`).
  2. **Verified First-Pass CUDA State Retention (`8.27 MiB`):** A live read-only probe on `cuda:0` reproducing `04_ba2007_and_allocator_memory.py`'s exact execution order confirmed that Run 1 (`BiGRU-10k, L = 1200`, the very first forward pass in the process) started at `base = 0.35 MiB`, peaked at `43.01 MiB` (`delta = 42.66 MiB`), and **persistently retained `8.27 MiB`** of PyTorch CUDA backend state after completion. On Run 2 of `BiGRU-10k` (and for all subsequent models `BiGRU-25k`–`SLAMSS-IFS`), that `8.27 MiB` sat inside `base_alloc` (`8.62 MiB`), yielding a steady-state transient CUDA peak delta of **`34.53 MiB`**, which is strictly monotonic with model width (`34.53 < 35.08 < 36.95 < 36.99 < 38.30 < 40.07 < 40.57 MiB`).
  3. **Verified `seq_len = 1` Baseline Floor:** `DATA/allocator_memory_profile.csv` shows `seq_len = 1` passes allocate a fixed `~32.0–32.4 MiB` GPU floor for 2-layer stacked BiGRUs (`~16.2 MiB` for 1-layer-per-branch pyramid models) even when top-2 leaf outputs are only `0.0018–0.0082 MiB`.

### 5. `SLAMSS-IFS` `62.79%` vs. `62.80%` Reconciliation (Section 7.2)
- **What Changed:** Retained both verified values in their respective tables (`62.79%` in Table 3.1; `62.80%` in Section 7.2) rather than forcing identical numbers, flagged `SLAMSS-IFS uncalibrated_em_off` in Section 7.2 with `*(25-subj AMP batch; see note)*`, and inserted an explicit **Reconciliation Note** citing the exact scripts, CSVs, and live probe verification.
- **Direct Read-Only Diagnostic Evidence:**
  - Table 3.1 (`FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv`): **`62.7853%` (`62.79%`)**, Acc `69.23%`, $\kappa = 0.5202$, produced by `FINAL_AUDIT_V3/scripts/03_reproduce_models_stats_clinical_quant.py` calling `predict_nights_batched(..., batch_size=16, use_amp=True)` over all `31` SleepAccel recordings (accumulating ensemble probabilities in `float32`) prior to subsetting `n = 25`.
  - Section 7.2 (`FINAL_AUDIT_V4/DATA/clinical_prior_remediation.csv`): **`62.80%`**, Acc `69.24%`, $\kappa = 0.5203$, produced by `FINAL_AUDIT_V4/EXPERIMENTS/03_calibration_and_clinical_remediation.py` calling `predict_nights_batched(..., batch_size=16, use_amp=True)` over only the `25` QC-clean recordings (accumulating in `float64`).
  - A live `fold1_seed42` GPU probe confirmed that changing batch-padded sequence companions (`31` vs. `25` subjects at `batch_size=16`) under FP16 AMP (`use_amp=True`) alters single-epoch probabilities by up to `1.15e-3` (vs. `1.16e-4` in pure FP32), flipping a small number of boundary `argmax` epochs across the 15-checkpoint ensemble and producing the legitimate `+0.015 pp` shift.

### 6. Embedded Figures & Advisor-Ready PDF Export
- **Embedded Figures in Markdown:** Embedded all eight existing V4 figures (`fig_v4_01` through `fig_v4_08`) inline inside `FINAL_RESEARCH_REPORT.md` with accurate captions (including clarifying the frozen legend labels on Figures 5 and 6 so they align with the corrected transductive provenance, and ensuring Figure 6's caption accurately describes its `SleepAccel n = 25` Uncalibrated vs. LOPO panels).
- **PDF Export (`FINAL_AUDIT_V4/REPORT/FINAL_RESEARCH_REPORT.pdf`):** Compiled cleanly via `pandoc` + `XeLaTeX` (2 passes, 13 pages, `461.4 KiB`, `0` missing characters, `0` overfull hboxes), embedding all 8 vector PDF figures (`FINAL_AUDIT_V4/FIGURES/fig_v4_01.pdf`–`fig_v4_08.pdf`) and all 8 tables in `booktabs` format with running headers, page numbers (`Page X of 13`), audit version, and verification date (`2026-12-13`).
- **Visual Page Verification:** Rendered all 13 pages to PNG (`pdftoppm -r 140`) and visually inspected them; caught and fixed four missing blank lines before Markdown lists (Sections 2.1, 7.1, 7.2 Key Insights, 7.3), orphan heading breaks before Sections 7.2 and 10, and the Figure 6 caption mismatch before finalizing the PDF.

---

## Remaining Unresolved Scientific Items (Unchanged by Patch)
1. **Independent Zero-Label Prior Adaptation:** Unsupervised Saerens EM failed under Dreem 2 → PSG conditional shift; LOPO prior adjustment is transductive (uses `24` other SleepAccel PSG labels); Ohayon et al. (2004) cannot supply a valid fixed 4-class AASM epoch-grid prior.
2. **Untouched Large External PSG Cohort ($N \ge 100$):** Required to resolve `n = 25` statistical power limits, `EXP-001`–`EXP-034` internal selection optimism, and `Pyramid-Only-BiGRU` multi-model winner's-curse risk.
3. **Real ARM64 Mobile/Watch Profiling & Physical Energy Telemetry:** Host Ryzen 7 7700 timing (`±15%` turbo variance) and kernel-blocked Linux RAPL (`CVE-2020-8694` / `perf_event_paranoid`) cannot establish true wearable latency or energy consumption.
4. **Training-Time Dropout Augmentation & Causal Streaming:** Untested whether training with random modality/tail dropout closes single-modality `100%` IHR/ACC gaps, or what accuracy causal unidirectional models retain.
