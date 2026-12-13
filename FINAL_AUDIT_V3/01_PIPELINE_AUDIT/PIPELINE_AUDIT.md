# Experimental Pipeline Reconstruction & Code Audit

**Verification Script:** `FINAL_AUDIT_V3/scripts/02_dataset_and_pipeline_audit.py` → `audit_dataset_pipeline.json`

---

## 1. Raw Data to Epoch Tensor Construction

### 1.1 BIDSleep (`v1.0.0`, Primary Internal Cohort)
- **Raw Sources:** `Bidslab00`–`Bidslab68` (`47` subjects, `253` overnight recordings, `3–7` nights/subject). Each night folder contains `hr.csv` (headerless `[unix_ts, bpm]`), `motion.csv` (`Timestamp, x, y, z` in $g$), and `labels.mat` (`recStart`, `dreem_label`, `expert_label`).
- **Ground-Truth Label Mapping:** Verified directly against `README.md` and `labels.mat`: `expert_label` (manually reviewed 5-channel dry-EEG Dreem 2 headband annotations) encodes `0=Wake, 1=N1, 2=N2, 3=N3, 4=REM, 5=Unknown`. Four-class mapping collapses `{1, 2} -> 1 (Light)`, `3 -> 2 (Deep)`, `4 -> 3 (REM)`, and maps `5` (and padding) to `-100` (`ignore_index`).
- **Native Sampling Rate & Interpolation:** Direct inspection of `hr.csv` confirms a median inter-sample interval of `5.00 s` (`0.2000 Hz`, i.e., **6.0 native IHR samples per 30-second epoch**). Signals are linearly interpolated onto a uniform `1 Hz` epoch grid (`30` samples/epoch) aligned to `[recStart + 30*(k-1), recStart + 30*k)`. Three-axis accelerometry is converted to Euclidean magnitude ($\sqrt{x^2+y^2+z^2}$) at `1 Hz`.
- **Quality Control (QC):** Nights with $<60\%$ usable signal coverage are excluded prior to modeling (`7` nights excluded across `6` subjects: `Bidslab08__7`, `Bidslab16__2`, `Bidslab34__1`, `Bidslab42__1`, `Bidslab42__3`, `Bidslab49__1`, `Bidslab60__1`), leaving **246 usable nights** and **203,338 valid 30-s epochs** (`610,014` seed-replicated epoch evaluations across 3 seeds).
- **Per-Night Normalization:** Verified across all 246 cached `.npz` files (`prep_57738d534b`): IHR and ACC channels are robust-scaled (`(x - median) / max(IQR, floor)`) and clipped to `[-10, +10]` strictly **within each night**. Per-night IHR medians lie within `[-0.12, +0.20]` and ACC medians near `0.00`, confirming zero cross-subject scaler fitting.

### 1.2 PhysioNet SleepAccel (`v1.0.0`, External Clinical PSG Cohort)
- **Raw Sources:** `data/external/sleepaccel_v1.0.0/` (`31` healthy adults; `heart_rate/`, `motion/`, `labels/`, verified against `SHA256SUMS.txt`). Native HR median sampling rate is verified at `0.2000 Hz` (`6.0` samples/epoch).
- **Parity Preprocessing (`experiments/EXP-027/prepare_sleepaccel.py`):** Labels (`0=Wake, {1,2}=Light, 3=Deep, 5=REM`) are mapped onto the contiguous 30-s PSG grid `[0, 30*T)`. Pre-PSG timestamps (`t < 0`) are restricted to boundary anchor windows (`[-120, 0)` for IHR, `[-10, 0)` for ACC), trimmed to `[0, 30*T)` *before* percentile/IQR robust scaling and `[-10, +10]` clipping.
- **Pre-Specified QC Filter:** Locked at git commit `c4947de` (`2026-11-22 23:14:01 +0600`), 95 minutes prior to first external inference (`bfdfae4`, `2026-11-23 00:49:00 +0600`). Requires `n_epochs >= 600` ($\ge 5$ h) and `usable_frac >= 0.60`, yielding **$n=25$ QC-clean primary** (`22,633` valid epochs; 1 participant `1455390` has zero true Deep epochs) and **$N=31$ all-subject sensitivity** (`25,138` valid epochs; 6 excluded: 5 short recordings `<600` epochs and 1 low-coverage recording `7749105` at `12.4%` usable).

---

## 2. Splits, Training Procedures, and Inference Mechanics

- **Authoritative 5-Fold Nested CV (`review_package/fold_manifests.csv`, SHA-256 `36d840207e93...`):** Verified 100% identical to `experiments/EXP-014/EXP014_MANIFESTS/fold_{1..5}.json`. Each fold partitions all 47 subjects into strictly disjoint `inner_train` (32–33 subjects), `inner_val` (5 subjects), and `outer_test` (9–10 subjects), with all 47 subjects appearing in `outer_test` exactly once across the 5 folds.
- **Circadian Neutralization:** All neural pipelines (`SlidingWindowPredictor`, `LogitStitchingSlidingWindowPredictor`, `SLAMSSSlidingWindowPredictor`) zero the clock and elapsed-time channels in `x_meta = [freq, 0, 0, hr_mean, hr_std]` at both training and inference so models cannot exploit fixed bedtime clock shortcuts.
- **Training Recipes:**
  - *Legacy Fixed-Step (`Legacy-BiGRU` / `ModelA`, `EXP-018`):* Fixed `3,200` Adam steps (`lr=1e-4`), no inner-validation early stopping.
  - *Unified Early-Stopped Recipe (`EXP-029/030/031/034`):* Adam (`lr=1e-4`, `wd=0`, batch size `4` nights, gradient clip `1.0`), composite FP32 loss `CE + 0.01 * RCCLoss` computed outside AMP autocast, `min_epochs=40`, `max_epochs=100`, `patience=25` selecting the best checkpoint strictly on the 5 `inner_val` subjects per fold.
  - *Official `SLAMSS-IFS` (`EXP-021`):* Same 5-fold splits, composite FP32 `CE + 0.01 * RCCLoss`, Adam `lr=1e-4`, `teacher_forcing_ratio=0.0` at both train and inference (preventing $t=0$ target leakage).
  - *Classical `GBDT-57f` (`run_part2_classical_gbm.py`):* **Audit Note (Protocol Asymmetry):** Trains `HistGradientBoostingClassifier` on `inner_train + inner_val` (37–38 subjects) with internal random 15% epoch-level `validation_fraction` early stopping, evaluating strictly on disjoint `outer_test` subjects.
- **Full-Night Sliding-Window Inference ($L=1200$):** Nights $\le 1200$ epochs are right-padded to $1200$ and sliced `[0:N]` without margin discard; nights $> 1200$ epochs use stride `600`, central margin discard `300`, boundary anchors at `0` and `N-1200`, and probability/logit averaging across overlapping windows (100% epoch coverage invariant).
- **Random Seeds & Aggregation:** Three seeds (`42, 123, 2024`) $\times$ 5 folds = **15 checkpoints** per model. On BIDSleep, predictions are scored per subject per seed and averaged across the 3 seeds within each subject before computing cohort mean, `ddof=1` SD, bootstrap CIs, and paired tests ($N=47$ independent units). On SleepAccel, `Single` averages per-checkpoint subject Macro-F1 across all 15 checkpoints, whereas `Ensemble` averages predicted probabilities across all 15 checkpoints prior to `argmax`.
