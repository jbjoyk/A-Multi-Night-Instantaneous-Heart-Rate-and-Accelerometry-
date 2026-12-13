# Independent Release Verification Report (`FINAL_AUDIT_V3`)

**Verification Date:** 2026-12-13  
**Verification Script & Evidence:** [`verify_release_gate.py`](./verify_release_gate.py) → [`release_verification_results.json`](./release_verification_results.json)  
**Scope:** Independent verification of statistical integrity, SleepAccel cohort provenance, computational reproducibility, manuscript consistency, scientific novelty, and submission readiness.

---

## Executive Verdict

- **Underlying Audit Computation (`FINAL_AUDIT_V3/scripts/` & `*.csv`):** **PASS (Reproducible & Verified).** Independent re-execution of Fold-1 checkpoints (`Compact-BiGRU` & `SLAMSS-IFS`, FP32 + INT8) reproduced `audit_full_reproduction.json` to **`0.0` absolute difference**, paired statistics matched `PAIRED_COMPARISONS.csv` to `< 1e-12`, and `scripts/verify_manuscript_numbers.py` remains `83/83 PASS`.
- **Saved Manuscript (`13_MANUSCRIPT/REVISED_MANUSCRIPT.md`) & Supplement (`12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md`):** **FAIL (`1. NOT READY`).** Direct line-by-line verification exposed **13 factual/statistical errors** introduced during manuscript drafting—including wrong `p`-values/Holm/`W/L/T` values across all 8 rows of Table 2, wrong clinical bias/LoA numbers in §5.4, sign inversions, a fabricated 4-class Walch et al. (2019) accuracy figure, wrong dropout modality on `7749105`, wrong training hyperparameters, and an empty Supplementary Table S4b (`0` rows).
- **Even After Textual/Statistical Corrections ([`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md)):** **`2. MAJOR REVISION REQUIRED`** for top-tier clinical/biomedical journal submission (internally consistent and ready for advisor/internal review, but blocked for external submission by substantive evidence gaps detailed in [`REMAINING_BLOCKERS.md`](./REMAINING_BLOCKERS.md)).

---

## 1. Statistical Correctness Verification

1. **Paired Comparisons & Sign Direction:** Independently recomputed all 5 core paired tests from `audit_full_reproduction.json` and confirmed `PAIRED_COMPARISONS.csv` is exact (`< 1e-12` error). Every comparison in `PAIRED_COMPARISONS.csv` is computed as `model_a − model_b`.
   - **Sign Inversion Confirmed:** `LIMITATIONS_AND_CLAIMS.md` (D1) and `FINAL_EXECUTION_REPORT.md` (§7) paired `+0.70 pp` (`SLAMSS − Compact`) with `[-1.57, +0.15]` (`Compact − SLAMSS`); `REVISED_MANUSCRIPT.md` (§7) paired `+0.70 pp` (`SLAMSS − Compact`) with `-0.28` to `+1.17 pp` (`Compact/Pyramid-Only − SLAMSS`). Exact `Compact-BiGRU − SLAMSS-IFS` is **`-0.6948 pp` (`-0.69 pp`, 95% CI `[-1.57, +0.15] pp`, Wilcoxon $p = 0.1498$, Holm $p = 0.4495$ [`m=8`] / `0.2996` [`m=4`])**.
   - **Table 2 Transcription Failure:** All 8 rows of `REVISED_MANUSCRIPT.md` Table 2 had incorrect `p`-values, Holm values, `W/L/T` counts, or LOPO shifts—most critically reporting `Baseline-BiGRU vs. SLAMSS-IFS` unadjusted Wilcoxon $p = 0.0543$ instead of the true **`0.0478`** (`< 0.05` unadjusted; non-significant after Holm `0.2388`). Full reconciliation in [`STATISTICAL_CORRECTIONS.md`](./STATISTICAL_CORRECTIONS.md).
2. **Statistical Unit & Repeated-Night Clustering:**
   - **BIDSleep:** `47` independent participants (`246` usable nights; `2–7` usable nights per participant, `median = 5.0`, `mean = 5.23`). Within each seed, all usable nights of a participant are concatenated (`np.concatenate`), scored once per `(participant, seed)`, and averaged across `3` seeds → `N = 47` independent participant scalars. Zero night-level or seed-level pseudo-replication occurs in Macro-F1 tests.
   - **Clustering Sensitivity Check (New):** Computing night-level Macro-F1 averaged per participant (`N = 47`) gives `-0.75 pp [-1.58, +0.04]` ($p = 0.1142$); a **two-stage cluster bootstrap** (resampling participants and nights within participants) gives **`[-1.75, +0.25] pp`** (`+0.28 pp` wider than the primary CI), confirming the non-significant gap and reinforcing that `-1.50 pp` non-inferiority fails.
   - **Clinical Bland–Altman Repeated-Measures Shrinkage (New):** Computing Bland & Altman (2007) repeated-measures single-night LoAs across all `246` nights (`Compact-BiGRU`) reveals that participant-averaging (`N = 47`) shrank BIDSleep LoAs by **`24.9%–47.1%`** (e.g., `TST`: `[-22.5, +35.4]` participant-averaged vs. **`[-40.3, +53.2] min`** single-night; `WASO`: `[-25.7, +10.6]` vs. **`[-41.9, +26.8] min`**).
3. **Holm Correction Audit:** `03_reproduce_models_stats_clinical_quant.py` defines an explicit `8`-pair primary neural family (`holm_p_family`, `m = 8`) plus a legacy `4`-pair subset (`holm_p_orig4`, `m = 4`), excluding `Pyramid-Only vs. Baseline` and the two `GBDT-57f` comparisons from the Holm family. Both `m = 8` and `m = 4` adjustments are mathematically correct in `PAIRED_COMPARISONS.csv`; the manuscript must state `m = 8` explicitly alongside `holm_p_family`.
4. **Non-Inferiority & Equivalence:** Confirmed strictly **post-hoc / exploratory** (no margin prespecified prior to viewing results). Confirmatory NI/TOST is properly disclaimed in prose, and exploratory status of `Pyramid-Only-BiGRU` is preserved (with chronology corrected: trained in `EXP-029` on `2026-11-24`, externally evaluated in `EXP-034`).

---

## 2. SleepAccel Cohort Verification

Direct inspection of `data/external/sleepaccel_v1.0.0/` and `experiments/EXP-027/sleepaccel_qc_summary.csv` verified:
- **1:1:1 Participant = Night = Recording Mapping:** Exactly `31` heart-rate files, `31` motion files, and `31` label files with `31` unique participant IDs. Therefore `N = 31` represents **`31` unique participants contributing `1` overnight PSG recording each**, and `n = 25` represents the **`25` participants/recordings** passing prospective QC.
- **Native HR Sampling Rate:** Median inter-sample interval across all `31` raw HR files is **`5.0 s`** (`0.2000 Hz`, range `5.0–7.0 s`), matching BIDSleep.
- **All 6 Excluded Recordings Verified:**
  - `5` recordings failed **duration only** (`< 600` epochs = `< 5.0 h`) despite high signal coverage (`95.6%–100.0%` usable, NOT `100%` as `SLEEPACCEL_REPORT.md` L37 claimed): `3509524` (`417` ep, `100.0%`), `4018081` (`510` ep, `97.3%`), `46343` (`567` ep, `97.7%`), `5132496` (`465` ep, `100.0%`), `759667` (`475` ep, `95.6%`).
  - `1` recording (`7749105`, `960` ep) failed **signal coverage** (`usable_frac = 0.1240` = `12.4%`), driven specifically by **severe accelerometry/motion dropout (`cov_mo_mean = 0.1365`, `13.6%`)** while HR coverage remained `79.7%` (`cov_hr_mean = 0.7973`)—contradicting `REVISED_MANUSCRIPT.md` §7's claim of *"PPG dropout"*. On `7749105`, `Compact-BiGRU` scored `21.43%` vs. `SLAMSS-IFS` `50.32%` (`-28.89 pp`).
- **External Model-Selection Integrity:** Git history confirms QC spec commit `c4947de` (`2026-11-22 23:14:01 +0600`) preceded first external inference `bfdfae4` (`2026-11-23 00:49:00 +0600`) by `95` minutes. Zero SleepAccel data touched model weights, early stopping, or hyperparameters (`em_off`). However, because `18` candidate models were eventually evaluated on the same `25/31` subjects, post-hoc selection of the top external performer (`Pyramid-Only-BiGRU`, `63.96%`) carries multi-model winner's-curse risk.

---

## 3. Reproducibility Verification (Independent Representative Re-Run)

Executed [`verify_release_gate.py`](./verify_release_gate.py) strictly read-only against existing outputs:
- **Dataset Split Hash:** `review_package/fold_manifests.csv` SHA-256 confirmed **`36d840207e937081655438a9aa4170a682cfb90e9bac3fb63c8ec0d9b15adfcf`**.
- **Fold-1 Checkpoint Parity (`10` test subjects × `3` seeds `42, 123, 2024`):**
  - `Compact-BiGRU` FP32: `max_abs_diff = 0.0` (**bit-exact**).
  - `Compact-BiGRU` Dynamic INT8 (`fbgemm`): `max_abs_diff = 0.0` (**bit-exact**); live leaf inspection verified `5 × LinearPackedParams` and `4 × PackedParameter` (GRU) executed as genuine quantized operators.
  - `SLAMSS-IFS` FP32: `max_abs_diff = 0.0` (**bit-exact**); live INT8 smoke test verified `4 × LinearPackedParams` and `12 × PackedParameter` (GRU) executed while `11 × Conv1d` remained FP32.
- **Training Hyperparameters Source Audit:** Grep of `run_exp029_cv.py` and `run_part2_train.py` confirmed **`Adam(lr=1e-4, wd=0.0)`, `max_epochs = 100`, `min_epochs = 40`, `patience = 25`, `grad_clip = 1.0`, no cosine scheduler**—exposing the incorrect `120 / 20 / cosine` claim in `REVISED_MANUSCRIPT.md` §4.
- **Memory & Latency Procedure Audit:**
  - `04_resource_profiling.py` runs isolated subprocesses for memory (valid for OS `ru_maxrss`), **but** its `peak_concurrent_act_mib` metric sums only the `top-2` largest leaf-module outputs (`L128`), which is a concurrency lower-bound heuristic rather than a true allocator trace.
  - Independent latency re-run (`CPU 4T`, `L=1200`, `B=1`): `Pyramid-Only-BiGRU` reproduced within `+1.8% / +2.2%` (`30.44` vs `29.91 ms` FP32; `30.89` vs `30.23 ms` INT8); `Compact-BiGRU` ran `13.7%–15.5%` faster (`38.31` vs `45.36 ms` FP32; `40.54` vs `46.98 ms` INT8), confirming qualitative ordering (`Pyramid-Only < Compact`; `INT8 > FP32` at 4T) while revealing `~15%` desktop turbo/thermal timing variance.

---

## 4. Scientific Contribution Evaluation

The paper's **strongest defensible scientific contribution** is NOT "we built a novel SOTA edge architecture" (which would fail review), nor "we proved non-inferiority" (unsupported). Rather, it is a **mechanistic empirical scaling and failure-mode study of wrist cardiorespiratory sleep staging**:
1. **Capacity-Knee Finding (Strong, Defensible):** Empirically locates a sharp internal capacity knee at `~99k` parameters (`10.1k → 98.9k` gains `+3.92 pp`, REM `+7.9 pp`; `98.9k → 5.47M` adds only `+0.69 pp` internally and `+0.28 pp` externally on QC-clean PSG).
2. **Temporal-Context & Multimodal Dominance (Strong, Defensible):** Proves quantitatively that whole-night ultradian context (`+8.46 pp` over 30-min windows) and IHR+ACC fusion (`+8.14 pp` over ACC-only) outweigh `55×` parameter scaling and explain the `>16 pp` gap over local-window `GBDT-57f`.
3. **Failure-Mode & Deployment Realism (Strong, High-Value Contribution):** Exposes three under-reported pitfalls in wearable sleep staging: (a) severe compact-model fragility to accelerometry dropout (`-28.89 pp` on `13.6%` motion coverage), (b) universal `~1-hour` uncalibrated Light-sleep bias under Dreem 2 → PSG transfer across all model scales, and (c) why weight-only compression (`210 KiB`) does not imply MCU readiness (`6.59 MiB` activation proxy, offline bidirectionality, 4T INT8 slowdown).
4. **Architectural Decoupling (`Pyramid-Only-BiGRU`, Exploratory Only):** Demonstrating that FiLM is dead weight while a `4×` temporal pyramid improves host-CPU latency (`-28%`) and external Macro-F1 (`63.96%`) is scientifically interesting, **but** remains hypothesis-generating until replicated on an unseen PSG cohort and evaluated in INT8.

**Single Highest-Leverage Missing Experiment:** Frozen evaluation of `Compact-BiGRU`, `Pyramid-Only-BiGRU` (FP32 + INT8), and `SLAMSS-IFS` on **one large, untouched public wrist-PPG/ACC + PSG cohort ($N \ge 100$, e.g., MESA Sleep or DREAMT)** with a **prospectively preregistered margin** and **post-hoc target-prior calibration**, paired with **one real ARM64 mobile/watch latency + physical power benchmark**.
