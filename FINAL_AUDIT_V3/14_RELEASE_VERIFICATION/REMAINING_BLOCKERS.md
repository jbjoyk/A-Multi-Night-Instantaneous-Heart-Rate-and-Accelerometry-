# Remaining Blockers Before External Journal Submission

This ledger distinguishes **Immediately Fixable Manuscript/Artifact Defects** (already patched in [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md)) from **Substantive Experimental/Evidence Blockers** that cannot be resolved by editing prose alone.

---

## A. Resolved by Textual / Script Fixes (Must Be Merged Before Any Circulation)

| ID | Defect in Existing `FINAL_AUDIT_V3/` | Severity | Disposition |
| :--- | :--- | :--- | :--- |
| **FIX-01** | Wrong `p`, `Holm p`, `W/L/T`, `LOPO`, and `NI` values across all 8 rows of `13_MANUSCRIPT/REVISED_MANUSCRIPT.md` Table 2 & Abstract & §6 | **CRITICAL** | Corrected verbatim in `14_RELEASE_VERIFICATION/REVISED_MANUSCRIPT_CORRECTED.md` & `STATISTICAL_CORRECTIONS.md`. |
| **FIX-02** | Wrong BIDSleep & SleepAccel clinical biases/LoAs in `REVISED_MANUSCRIPT.md` §5.4 + omission of BA-2007 repeated-measures LoAs (`25%–47%` shrinkage) | **CRITICAL** | Corrected in `REVISED_MANUSCRIPT_CORRECTED.md` with exact `CLINICAL_RESULTS.csv` & BA-2007 single-night LoAs. |
| **FIX-03** | Sign inversions mixing `SLAMSS − Compact` (`+0.69 pp`) with `Compact − SLAMSS` CI (`[-1.57, +0.15]`) in `LIMITATIONS_AND_CLAIMS.md`, `FINAL_EXECUTION_REPORT.md`, & `REVISED_MANUSCRIPT.md` §7 | **CRITICAL** | Standardized to `Compact − SLAMSS` everywhere in `REVISED_MANUSCRIPT_CORRECTED.md`. |
| **FIX-04** | Empty Supplementary Table S4b (`0` rows) in `12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md` (`SleepAccel_qc_clean_n25` vs `_Ens` filter typo) | **CRITICAL** | Documented exact filter fix; full 88 rows already verified in `06_CLINICAL_AGREEMENT/CLINICAL_RESULTS.csv`. |
| **FIX-05** | Fabricated `"~65% 4-class accuracy"` attributed to Walch et al. (2019) in `REVISED_MANUSCRIPT.md` §2 | **CRITICAL** | Deleted in `REVISED_MANUSCRIPT_CORRECTED.md`. |
| **FIX-06** | Wrong dropout modality (`PPG` instead of `accelerometry` `13.6%` vs HR `79.7%`), wrong training hyperparameters (`120/20/cosine` vs `100/40/25/constant`), wrong metadata (`demographics` vs `freq/hr_mean/hr_std`), wrong scaling (`z-scoring` vs `median/IQR`), wrong `SLAMSS-IFS` INT8 drift (`-0.006/-0.029` vs `+0.018/+0.032`), wrong `Pyramid-Only` chronology (`EXP-034` vs `EXP-029`), wrong kernel string (`6.8.0` vs `7.0.0`) | **HIGH** | All 7 factual errors corrected in `REVISED_MANUSCRIPT_CORRECTED.md` & `STATISTICAL_CORRECTIONS.md`. |

---

## B. Substantive Scientific & Engineering Blockers (Require New Data / Hardware / Experiments)

| ID | Blocker | Category | Why It Blocks Top-Tier Journal Submission (`IEEE JBHI` / `SLEEP` / `npj Digital Medicine`) | Minimum Concrete Action Required |
| :--- | :--- | :--- | :--- | :--- |
| **BLK-01** | **Underpowered External PSG Cohort ($n = 25$) & Post-Hoc Margins** | Missing Data / Methodological | `SleepAccel` (`n=25`) yields wide 95% CIs (`[-1.79, +1.20] pp`), cannot support confirmatory non-inferiority, and has been evaluated across 18 models (winner's-curse risk for `Pyramid-Only-BiGRU`). | Evaluate locked `Compact-BiGRU`, `Pyramid-Only-BiGRU`, and `SLAMSS-IFS` once on an untouched public wrist-PPG/ACC + PSG cohort ($N \ge 100$, e.g., **MESA Sleep** or **DREAMT**) with a prospectively preregistered margin. |
| **BLK-02** | **No Real Edge Hardware or Physical Energy Measurements** | Missing Hardware / Blocked Telemetry (`CVE-2020-8694`) | Desktop Ryzen 7 7700 timing (`±15%` thermal variance) and blocked RAPL mean no wearable/mobile latency, RAM, or battery-energy validation exists. | Export to ONNX Runtime Mobile / LiteRT on an ARM64 smartphone or Wear OS watch and measure on-device latency, RSS, and inline power/coulomb energy. |
| **BLK-03** | **Severe Uncalibrated PSG Clinical Bias (`-55.6` to `-76.7 min` Light)** | Methodological (Domain Shift) | Clinical reviewers will question practical utility when every model misses Light sleep by `~1 hour` on in-lab PSG and single-night BIDSleep LoAs are `±40–95 min`. | Demonstrate whether lightweight target-prior logit calibration (or minimal PSG calibration) corrects the stage-duration bias without harming Macro-F1. |
| **BLK-04** | **Severe Accelerometry-Dropout Collapse (`-28.89 pp` on `7749105`)** | Methodological (Model Robustness) | Compact models fail catastrophically when motion coverage drops to `13.6%`, making deployment unsafe without hard QC gating. | Test training-time random modality/segment dropout augmentation and validate an explicit coverage-gating rejection curve. |
| **BLK-05** | **`Pyramid-Only-BiGRU` Dynamic INT8 Accuracy Unverified** | Missing Evaluation (Low Cost, ~2 min) | `Pyramid-Only-BiGRU` is the top-performing compact model externally and on CPU latency, and its INT8 `.pt` size (`359.2 KiB`) is reported, yet its INT8 accuracy was never run (only `Pyramid-BiGRU` was run). | Run the 15 `Pyramid-Only-BiGRU` checkpoints under `quantize_dynamic` on CPU (~2 min) before making any INT8 claim for `Pyramid-Only-BiGRU`. |
| **BLK-06** | **Unlogged Compact Training Wall-Clock Times & Top-2 Memory Heuristic** | Missing Historical Logs / Profiling Precision | Training wall-clock time exists only for `SLAMSS-IFS` (`38.4 h`); `peak_concurrent_act_mib` is a top-2 leaf-output proxy rather than a live allocator peak. | Time 1 representative training run per compact model (optional) and report `torch.profiler` / C++ allocator peak memory if strict RAM budgets are claimed. |
