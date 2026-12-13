# Formal Manuscript Release & Submission Readiness Decision

**Release Gate Assessment Date:** 2026-12-13  
**Reviewed Artifacts:** Complete `FINAL_AUDIT_V3/` tree (`00_PROJECT_INVENTORY` through `13_MANUSCRIPT`, scripts `01`–`06`, all CSVs/JSONs, and `11_FIGURES/`).

---

## Official Release Gate Verdict

### Primary Decision on Current `FINAL_AUDIT_V3/13_MANUSCRIPT/REVISED_MANUSCRIPT.md` (As Saved on Disk):
> ## **1. NOT READY**
> *Critical numerical/statistical transcription errors, sign inversions, a fabricated literature number, and an empty supplementary table (`Table S4b`) remain in the saved draft.*

### Conditional Decision After Replacing `13_MANUSCRIPT/REVISED_MANUSCRIPT.md` with [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md) & Regenerating `Table S4b`:
> ## **2. MAJOR REVISION REQUIRED** *(for top-tier biomedical journal submission)*
> *(Note: Once the textual/statistical patches in [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md) are merged and `Table S4b` is populated, the manuscript reaches **3. READY FOR INTERNAL REVIEW** with your advisor/co-authors, but remains **2. MAJOR REVISION REQUIRED** for external journal submission due to substantive experimental blockers.)*

---

## Strict Justification of the Decision

### Why `13_MANUSCRIPT/REVISED_MANUSCRIPT.md` Failed Release Verification (`1. NOT READY`)
1. **Systemic Statistical Transcription Errors:** Every single row (`8/8`) of Table 2 contained wrong `p`-values, Holm-adjusted `p`-values, `W/L/T` counts, or LOPO shifts relative to `PAIRED_COMPARISONS.csv`—including flipping `Baseline-BiGRU vs. SLAMSS-IFS` from unadjusted $p = 0.0478$ (`< 0.05`) to `0.0543` (`> 0.05`).
2. **Systemic Clinical Agreement Transcription Errors:** Every BIDSleep and SleepAccel clinical bias/LoA number in §5.4 (except BIDSleep REM LoA) contradicted `CLINICAL_RESULTS.csv` (e.g., `Compact-BiGRU` BIDSleep TST reported as `+11.6 [-53.3, +76.6]` instead of `+6.5 [-22.5, +35.4]`; SleepAccel Light reported as `-70.6` instead of `-76.7`, REM as `+32.6` instead of `+50.9`).
3. **Sign Inversions:** Multiple files paired `+0.70 pp` (`SLAMSS − Compact`) with `[-1.57, +0.15]` (`Compact − SLAMSS`).
4. **Fabricated Literature Citation:** §2 attributed `"~65% 4-class accuracy"` to Walch et al. (2019), who only evaluated 2-class and 3-class staging.
5. **Factual Pipeline & Error-Analysis Misstatements:** Attributed `7749105` failure to PPG dropout (actually `13.6%` accelerometry coverage vs. `79.7%` HR coverage); cited wrong training hyperparameters (`120/20/cosine` vs. `100/40/25/constant`), wrong metadata (`demographics` vs. `freq/hr_mean/hr_std`), wrong normalization (`z-scoring` vs. `median/IQR`), wrong `SLAMSS-IFS` INT8 drift (`-0.006/-0.029` vs. `+0.018/+0.032`), and wrong `Pyramid-Only-BiGRU` chronology (`EXP-034` vs. `EXP-029`).
6. **Broken Supplementary Material:** `12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md` Table S4b had `0` rows due to a cohort-name string mismatch.

### Why Even the Corrected Manuscript Is `2. MAJOR REVISION REQUIRED` (Not `4. READY FOR SUBMISSION`)
Even with 100% numerical accuracy restored in [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md), a strict reviewer at *IEEE JBHI*, *SLEEP*, or *npj Digital Medicine* would still identify four unresolved scientific/engineering limitations:
1. **No prospective confirmatory cohort (`BLK-01`):** Internal BIDSleep OOF carries multi-experiment selection optimism (evidenced by the `+1.89 pp` recipe gain vanishing to `-0.01 pp` externally), while external `SleepAccel` (`n = 25`) is small, has been queried by `18` candidate models, and has no prospectively preregistered non-inferiority margin.
2. **No real edge-hardware or energy telemetry (`BLK-02`):** Desktop Ryzen 7 7700 latency and blocked RAPL cannot substantiate mobile/wearable deployment efficiency.
3. **Severe uncalibrated PSG clinical bias (`BLK-03`) & accelerometry-dropout failure (`BLK-04`):** `-55.6` to `-76.7 min` Light underestimation on PSG and `-28.89 pp` dropout collapse on `7749105` remain unmitigated (only diagnosed).
4. **Missing INT8 accuracy check on `Pyramid-Only-BiGRU` (`BLK-05`):** The strongest exploratory compact architecture was storage-profiled in INT8 (`359.2 KiB`) but not accuracy-evaluated in INT8.

---

## Recommended Release Path

1. **Immediate (Internal Advisor Review — Today):** Circulate [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md) alongside [`RELEASE_VERIFICATION_REPORT.md`](./RELEASE_VERIFICATION_REPORT.md) and [`REMAINING_BLOCKERS.md`](./REMAINING_BLOCKERS.md) for advisor alignment on target venue and scope.
2. **Before Any External Submission:**
   - Run the ~2-minute INT8 accuracy evaluation on `Pyramid-Only-BiGRU` (`BLK-05`) and fix `06_build_supplementary_tables.py` (`Table S4b`).
   - Decide with your advisor between:
     - **Path A (Top-Tier Clinical/Biomedical Journal — *IEEE JBHI* / *SLEEP*):** Execute `BLK-01` (one fresh $N \ge 100$ PSG cohort with preregistered margin), `BLK-02` (one ARM64 mobile/watch benchmark + power monitor), and `BLK-03` (post-hoc prior calibration).
     - **Path B (Scoped Methods / Machine Learning for Health Venue — *ML4H* / *CHIL* / *IEEE BHI*):** Frame the paper explicitly as an **empirical scaling, temporal-context, and cross-cohort failure-mode study** (dropping all edge-deployment and non-inferiority positioning, adding `Pyramid-Only-BiGRU` INT8 and prior-calibration remediation).
