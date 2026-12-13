# Literature Comparison & Comparability Boundaries

To prevent invalid cross-study comparisons, prior literature is strictly separated into three comparability tiers. **No numbers from incompatible tasks or cohorts are directly compared as head-to-head superiority claims.**

---

## Tier 1: Directly Comparable Matched Baselines (Executed in This Study)

These models share identical datasets, identical 4-class labels (`Wake, Light, Deep, REM`), identical circadian-neutralized inputs, identical 5-fold subject-disjoint splits (`SHA-256: 36d84020`), and identical evaluation metrics:

| Model | Params | Protocol | Directly Comparable? |
|---|---:|---|---|
| **Official `SLAMSS-IFS` (`EXP-021`)** | 5,465,768 | Matched 5-fold CV (BIDSleep $N=47$) + zero-shot SleepAccel ($n=25 / N=31$) | **YES** (primary server-scale neural baseline) |
| **`Legacy-BiGRU` (`Model A`, `EXP-018`)** | 163,940 | Fixed-step 3,200-step Adam on identical 5-fold splits + zero-shot SleepAccel | **YES** (recipe control baseline) |
| **`Baseline-BiGRU` / `Compact-BiGRU` / `Pyramid-BiGRU` / `Pyramid-Only-BiGRU` / `Parameter-Matched-BiGRU`** | 98,940–190,940 | Unified early-stopped recipe on identical 5-fold splits + zero-shot SleepAccel | **YES** (compact architecture & capacity family) |
| **`GBDT-57f` (`HistGradientBoostingClassifier`)** | Classical (57 features) | Same 5-fold outer test splits (trains on `inner_train + inner_val`) + zero-shot SleepAccel | **YES** (classical feature-based baseline; minor inner-val asymmetry favors GBDT) |

---

## Tier 2: Contextual Literature References (Not Directly Comparable)

These publications establish the broader scientific context (wearable staging ceilings, Bland–Altman guidelines, multi-night personalization), **but cannot be compared numerically head-to-head** due to differing cohorts, label schemes, sensor resolutions, or splits:

| Publication | Dataset / Cohort | Sensor Modality | Task & Reference | Why NOT Directly Comparable |
|---|---|---|---|---|
| **Song et al. (*IEEE TBME* 2025/2026)** | BIDSleep (`47` adults; single 31/5/11 holdout) | Apple Watch IHR + ACC (+ un-neutralized clock metadata) | 4-class vs. Dreem 2 EEG (`71.04%` Acc, `70.79%` W-F1) | Different split (single 11-subject holdout vs. 47-subject 5-fold CV), clock channels retained, 500-epoch schedule, no 4-class SleepAccel evaluation. |
| **Walch et al. (*SLEEP* 2019)** | PhysioNet SleepAccel (`31` adults, in-lab PSG) | Apple Watch PPG HR + 3-axis ACC + clock/circadian proxies | **2-class** (Sleep/Wake) and **3-class** (Wake/NREM/REM) via within-cohort CV | Different classification task (2/3-class vs. our 4-class Wake/Light/Deep/REM), within-dataset CV (not cross-dataset zero-shot), and explicit circadian-clock features. |
| **Menghini et al. (*SLEEP* 2021)** | Standardized consumer wearable validation framework | Consumer wrist wearables vs. clinical PSG | Epoch-by-epoch + Bland–Altman clinical metrics (TST, SOL, WASO, SE, stage durations) | Methodological validation framework rather than a single staging model; defines our clinical agreement reporting protocol. |
| **van der Aar et al. (*Physiol. Meas.* 2025)** | Private clinical sleep-disordered cohort ($n=59$, up to 7 home nights) | Wrist PPG + ACC | 4-class staging with multi-night personalization | Private/restricted clinical disorder cohort (not healthy adults); raw PPG waveform rather than ~0.20 Hz HealthKit IHR. |
| **Phan et al. (2020) / Mikkelsen et al. (2018) / Heremans et al. (2022)** | EEG / wearable transfer & personalization benchmarks | Ear-EEG / scalp-EEG / PPG | Multi-stage sleep staging & subject adaptation | Different physiological sensing modalities (EEG vs. consumer wrist IHR+ACC) and cohorts. |

---

## Tier 3: Unavailable / Uncomparable Literature Numbers (Explicitly Not Manufactured)

- **No published 4-class zero-shot SleepAccel Macro-F1 benchmark exists** from either Walch et al. (2019) or Song et al. (2025/2026) under circadian-neutralized Apple Watch IHR + ACC inputs.
- Accordingly, our external benchmark relies on **head-to-head execution of the official 5.47M `SLAMSS-IFS` architecture (`EXP-021`) and `GBDT-57f` under the exact same zero-shot SleepAccel pipeline**, without manufacturing or extrapolating external literature numbers.
