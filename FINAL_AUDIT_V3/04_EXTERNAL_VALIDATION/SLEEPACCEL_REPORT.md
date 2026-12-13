# Independent External Validation Audit — PhysioNet SleepAccel v1.0.0

**Source Artifacts:** `FINAL_AUDIT_V3/04_EXTERNAL_VALIDATION/PARTICIPANT_LEVEL_RESULTS.csv`, `02_STATISTICAL_AUDIT/BOOTSTRAP_RESULTS.csv`, `scripts/audit_dataset_pipeline.json`

---

## 1. Cohort Verification & Zero-Shot Integrity

- **Dataset:** PhysioNet SleepAccel v1.0.0 (`31` healthy adults, Apple Watch PPG HR [`0.2000 Hz` median] + 3-axis ACC + gold-standard in-lab clinical PSG).
- **Pre-Specified QC Rule:** `n_epochs >= 600` ($\ge 5$ h) AND `usable_frac >= 0.60`, locked at Git commit `c4947de` (`2026-11-22 23:14:01 +0600`), 95 minutes prior to first external inference (`bfdfae4`).
- **Verified Cohort Counts:**
  - **Primary QC-clean ($n=25$):** `22,633` valid 30-s epochs (`Wake 8.24%, Light 57.74%, Deep 11.08%, REM 22.94%`). Participant `1455390` has `0` reference Deep epochs.
  - **Excluded ($n=6$):** `2,505` valid epochs — 5 short recordings (`3509524`: 417 ep., `4018081`: 510 ep., `46343`: 567 ep., `5132496`: 465 ep., `759667`: 475 ep.) and 1 severe sensor-dropout night (`7749105`: `12.4%` usable signal).
  - **All-Subject Sensitivity ($N=31$):** `25,138` valid 30-s epochs.
- **Zero-Shot Claim Verification:** **VERIFIED AT CHECKPOINT LEVEL** — zero SleepAccel subjects were ever used in training, early stopping, hyperparameter tuning, threshold calibration, or unsupervised adaptation (`em_off`). **Caveat:** Because 18 candidate models were sequentially evaluated on SleepAccel, post-hoc ranking among compact architectures (e.g., `Pyramid-Only-BiGRU` achieving `63.96%`) is exploratory and subject to external winner's-curse risk.

---

## 2. Primary QC-Clean ($n=25$) & Sensitivity ($N=31$) Performance Summary

| Model | Params | $n=25$ Single F1 [95% CI] | $n=25$ Ens F1 [95% CI] | $n=25$ Ens Acc / $\kappa$ | $N=31$ Single F1 [95% CI] | $N=31$ Ens F1 [95% CI] | $N=31$ Ens Acc / $\kappa$ |
|---|---:|---|---|---|---|---|---|
| **`Compact-BiGRU`** | 98,940 | 60.88% [57.57, 64.04] | 62.51% [59.06, 65.81] | 67.52% / 0.503 | 61.10% [57.02, 64.79] | 62.51% [58.01, 66.44] | 67.13% / 0.510 |
| **`Legacy-BiGRU`** | 163,940 | 60.51% [57.22, 63.63] | 62.94% [59.36, 66.34] | 68.04% / 0.512 | 60.65% [57.11, 63.95] | 62.94% [59.30, 66.31] | 67.96% / 0.518 |
| **`Baseline-BiGRU`** | 163,940 | 61.23% [58.07, 64.28] | 62.93% [59.59, 66.15] | 67.94% / 0.505 | 61.58% [57.76, 65.15] | 63.43% [59.61, 67.09] | 68.29% / 0.519 |
| **`Pyramid-BiGRU`** | 190,788 | 61.78% [58.35, 65.04] | 63.51% [59.94, 67.00] | 69.30% / 0.520 | 62.30% [58.39, 65.87] | 64.21% [60.31, 67.86] | 69.72% / 0.535 |
| **`Pyramid-Only-BiGRU`** *(Expl.)* | 182,468 | 62.32% [58.96, 65.55] | **63.96%** [60.49, 67.29] | **69.98% / 0.528** | 62.61% [58.68, 66.18] | **64.55%** [60.64, 68.15] | **70.29% / 0.541** |
| **`Parameter-Matched-BiGRU`** | 190,940 | 61.52% [58.28, 64.57] | 63.42% [60.08, 66.62] | 68.65% / 0.517 | 61.77% [57.79, 65.41] | 63.94% [59.58, 67.83] | 68.93% / 0.531 |
| **`SLAMSS-IFS`** | 5,465,768 | 61.08% [57.98, 63.92] | 62.79% [59.58, 65.80] | 69.23% / 0.520 | 61.82% [58.58, 64.87] | 63.60% [60.44, 66.64] | 70.17% / 0.538 |
| **`GBDT-57f`** | Classical | 45.67% [41.77, 49.14] | 46.20% [41.99, 49.94] | 50.82% / 0.299 | 45.99% [42.16, 49.56] | 46.49% [42.40, 50.27] | 50.70% / 0.304 |

---

## 3. Impact of the 6 Excluded Participants (`qc_pass = False`)

Inspecting `PARTICIPANT_LEVEL_RESULTS.csv` reveals an important asymmetry among the 6 excluded participants:
- The **5 short recordings** (`417–567` epochs, `usable_frac = 100%`) actually score *higher* on average than the $n=25$ cohort (`~67–71%` Macro-F1 across neural models), which pulls $N=31$ cohort means slightly upward (`+0.5` to `+0.8 pp`) for most models.
- The **1 severely corrupted recording (`7749105`, `12.4%` usable signal)** causes catastrophic degradation for the smallest architectures (`Compact-BiGRU` ensemble trails `SLAMSS-IFS` by **`-28.89 pp`** on `7749105`; `Parameter-Matched-BiGRU` by `-23.57 pp`; `Baseline-BiGRU` by `-14.75 pp`), inflating the $N=31$ SD (`12.00 pp` vs. `8.75 pp` on $n=25$) and widening the `Compact-BiGRU vs. SLAMSS-IFS` gap from `-0.28 pp` ($n=25$) to `-1.09 pp` ($N=31$).
- **Implication:** Pre-inference signal-coverage QC ($\ge 60\%$) is operationally indispensable for compact wearable models; under extreme sensor dropout (`12.4%`), large multi-scale convolutions (`SLAMSS-IFS`) degrade more gracefully.

---

## 4. Per-Stage Strengths & Weaknesses on External PSG ($n=25$ Ensemble)

From pooled $4\times 4$ confusion matrices (`audit_full_reproduction.json`):
- **REM** transfers strongly across all neural models (`F1 70.8%–72.6%`, Recall `84.8%–89.9%`).
- **Wake** recall drops sharply externally (`42.8%` for `SLAMSS-IFS`, `48.6%` for `Baseline-BiGRU`, `49.2%` for `Compact-BiGRU`), though compact models actually outperform `SLAMSS-IFS` on Wake F1 (`59.0%–59.2%` vs. `54.2%`).
- **Light** recall drops (`59.5%–64.7%`) because `14.9%–17.3%` of true Light epochs are predicted as Deep and `16.3%–22.5%` as REM — directly reflecting the BIDSleep-to-SleepAccel stage-prior shift (`44.2% -> 57.7%` Light).
- **Deep** exhibits high recall (`77.8%–81.5%`) but low precision (`F1 57.6%–59.7%`) due to false-positive spill from Light sleep.
