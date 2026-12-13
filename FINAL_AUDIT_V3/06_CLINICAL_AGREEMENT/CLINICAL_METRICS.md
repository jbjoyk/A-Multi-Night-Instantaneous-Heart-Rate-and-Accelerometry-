# Clinical Sleep-Summary Agreement Audit (Menghini et al., *SLEEP* 2021)

**Source Artifact:** `FINAL_AUDIT_V3/06_CLINICAL_AGREEMENT/CLINICAL_RESULTS.csv` (all 8 primary models $\times$ 3 cohorts $\times$ 11 clinical sleep metrics = 264 verified rows).

---

## 1. Critical Distinction: Dreem 2 Surrogate Reference vs. Clinical PSG

- **BIDSleep ($N=47$):** Ground-truth labels derive from an ambulatory 5-channel dry-EEG **Dreem 2** headband (expert-reviewed) averaged across 3–7 home nights per participant. Participant-averaging narrows multi-night LoAs relative to single-night spot agreement, and Dreem 2 acts as a surrogate reference rather than full 10–20 clinical PSG.
- **SleepAccel ($n=25$ & $N=31$):** Ground-truth labels derive from gold-standard single-night **in-lab clinical PSG**.
- **Core Audit Verdict:** **High epoch-level Macro-F1 parity between compact and large models does NOT imply clinical-grade sleep-architecture agreement.** Under uncalibrated zero-shot wearable-to-PSG transfer, ALL architectures (both `Compact-BiGRU` and 5.47M `SLAMSS-IFS`) exhibit large, systematic stage-duration biases that preclude standalone individual-level clinical staging.

---

## 2. Verified Clinical Agreement Summary (`Bias = Pred − Ref` [Parametric 95% LoA] | `MAE`)

### A. Internal BIDSleep ($N=47$ Participant-Averaged Multi-Night Means)

| Metric | `Compact-BiGRU` | `Baseline-BiGRU` | `Pyramid-Only-BiGRU` | `SLAMSS-IFS` | `GBDT-57f` |
|---|---|---|---|---|---|
| **TST (min)** | $+6.5$ $[-22.5, +35.4]$ \| MAE `11.9` | $+6.6$ $[-23.0, +36.1]$ \| MAE `12.4` | $+8.1$ $[-19.6, +35.9]$ \| MAE `11.8` | $+9.7$ $[-18.7, +38.0]$ \| MAE `12.8` | $-29.4$ $[-79.8, +21.0]$ \| MAE `31.6` |
| **SOL (min)** | $+1.1$ $[-22.6, +24.9]$ \| MAE `7.9` | $+0.8$ $[-21.9, +23.4]$ \| MAE `7.5` | $-0.7$ $[-23.2, +21.8]$ \| MAE `7.2` | $-2.6$ $[-29.2, +24.0]$ \| MAE `8.5` | $-16.2$ $[-43.5, +11.1]$ \| MAE `16.4` |
| **WASO (min)** | $-7.6$ $[-25.7, +10.6]$ \| MAE `9.1` | $-7.3$ $[-26.7, +12.1]$ \| MAE `9.6` | $-7.4$ $[-24.9, +10.1]$ \| MAE `9.2` | $-7.1$ $[-26.6, +12.4]$ \| MAE `9.4` | $+45.6$ $[+4.4, +86.8]$ \| MAE `45.6` |
| **SE (%)** | $+1.5$ $[-5.6, +8.7]$ \| MAE `2.9` | $+1.6$ $[-5.7, +8.8]$ \| MAE `3.0` | $+1.9$ $[-4.8, +8.7]$ \| MAE `2.9` | $+2.3$ $[-4.5, +9.1]$ \| MAE `3.1` | $-7.1$ $[-19.2, +5.0]$ \| MAE `7.7` |
| **REM Lat (min)** | $+2.3$ $[-49.3, +53.8]$ \| MAE `19.0` | $+1.1$ $[-44.4, +46.6]$ \| MAE `16.5` | $+1.3$ $[-42.1, +44.8]$ \| MAE `15.5` | $+7.1$ $[-51.3, +65.4]$ \| MAE `21.2` | $-58.6$ $[-120.7, +3.6]$ \| MAE `58.6` |
| **Wake Dur (min)** | $-6.5$ $[-35.4, +22.5]$ \| MAE `11.9` | $-6.6$ $[-36.1, +23.0]$ \| MAE `12.4` | $-8.1$ $[-35.9, +19.6]$ \| MAE `11.8` | $-9.7$ $[-38.0, +18.7]$ \| MAE `12.8` | $+29.4$ $[-21.0, +79.8]$ \| MAE `31.6` |
| **Light Dur (min)** | $+1.1$ $[-55.3, +57.6]$ \| MAE `22.2` | $+3.1$ $[-54.9, +61.1]$ \| MAE `22.2` | $+9.8$ $[-47.6, +67.2]$ \| MAE `22.5` | $+15.7$ $[-52.7, +84.2]$ \| MAE `28.5` | $-64.2$ $[-121.3, -7.2]$ \| MAE `64.2` |
| **Deep Dur (min)** | $-0.8$ $[-49.7, +48.2]$ \| MAE `18.7` | $-2.1$ $[-47.2, +43.0]$ \| MAE `17.7` | $-3.4$ $[-49.2, +42.3]$ \| MAE `17.8` | $+0.9$ $[-42.4, +44.2]$ \| MAE `17.0` | $+21.1$ $[-29.9, +72.1]$ \| MAE `26.8` |
| **REM Dur (min)** | $+6.1$ $[-56.7, +68.9]$ \| MAE `24.6` | $+5.6$ $[-55.3, +66.5]$ \| MAE `23.6` | $+1.7$ $[-52.7, +56.1]$ \| MAE `20.9` | $-7.0$ $[-61.8, +47.8]$ \| MAE `22.6` | $+13.7$ $[-47.5, +74.9]$ \| MAE `26.1` |

### B. External Zero-Shot Clinical PSG — SleepAccel ($n=25$ Ensemble)

| Metric | `Compact-BiGRU` | `Baseline-BiGRU` | `Pyramid-Only-BiGRU` | `SLAMSS-IFS` | `GBDT-57f` |
|---|---|---|---|---|---|
| **TST (min)** | $+12.7$ $[-19.8, +45.1]$ \| MAE `16.0` | $+13.1$ $[-20.8, +47.0]$ \| MAE `16.5` | $+15.1$ $[-18.3, +48.5]$ \| MAE `18.2` | $+15.7$ $[-19.8, +51.3]$ \| MAE `19.6` | $-26.4$ $[-121.8, +68.9]$ \| MAE `42.2` |
| **SOL (min)** | $+2.6$ $[-12.5, +17.7]$ \| MAE `5.6` | $+3.5$ $[-6.5, +13.5]$ \| MAE `4.6` | $+3.0$ $[-8.0, +13.9]$ \| MAE `4.4` | $-0.4$ $[-16.3, +15.6]$ \| MAE `5.6` | $-11.0$ $[-34.9, +12.9]$ \| MAE `11.4` |
| **WASO (min)** | $-15.2$ $[-48.4, +18.0]$ \| MAE `17.9` | $-16.6$ $[-48.5, +15.2]$ \| MAE `17.8` | $-18.1$ $[-49.4, +13.2]$ \| MAE `18.6` | $-15.3$ $[-45.8, +15.2]$ \| MAE `17.8` | $+37.5$ $[-58.8, +133.7]$ \| MAE `49.9` |
| **SE (%)** | $+2.8$ $[-4.6, +10.2]$ \| MAE `3.6` | $+2.9$ $[-4.8, +10.6]$ \| MAE `3.7` | $+3.3$ $[-4.3, +11.0]$ \| MAE `4.1` | $+3.5$ $[-4.6, +11.6]$ \| MAE `4.4` | $-5.9$ $[-27.1, +15.4]$ \| MAE `9.4` |
| **REM Lat (min)** | $-12.0$ $[-116.9, +92.9]$ \| MAE `33.9` | $-18.1$ $[-105.5, +69.3]$ \| MAE `28.5` | $-17.0$ $[-119.3, +85.3]$ \| MAE `34.1` | $-19.6$ $[-130.7, +91.6]$ \| MAE `37.9` | $-95.5$ $[-201.3, +10.3]$ \| MAE `95.5` |
| **Wake Dur (min)** | $-12.7$ $[-45.1, +19.8]$ \| MAE `16.0` | $-13.1$ $[-47.0, +20.8]$ \| MAE `16.5` | $-15.1$ $[-48.5, +18.3]$ \| MAE `18.2` | $-15.7$ $[-51.3, +19.8]$ \| MAE `19.6` | $+26.4$ $[-68.9, +121.8]$ \| MAE `42.2` |
| **Light Dur (min)** | **$-76.7$** $[-145.2, -8.2]$ \| MAE `76.7` | **$-73.6$** $[-141.5, -5.8]$ \| MAE `73.6` | **$-55.6$** $[-125.9, +14.7]$ \| MAE `57.2` | **$-58.5$** $[-140.8, +23.8]$ \| MAE `62.2` | $-138.6$ $[-243.4, -33.7]$ \| MAE `138.6` |
| **Deep Dur (min)** | **$+38.4$** $[-15.1, +92.0]$ \| MAE `40.0` | **$+30.4$** $[-22.0, +82.8]$ \| MAE `33.2` | **$+30.4$** $[-15.6, +76.4]$ \| MAE `33.0` | **$+39.4$** $[-14.0, +92.8]$ \| MAE `41.5` | $+81.0$ $[-12.4, +174.3]$ \| MAE `81.0` |
| **REM Dur (min)** | **$+50.9$** $[-12.6, +114.5]$ \| MAE `51.4` | **$+56.3$** $[-11.5, +124.2]$ \| MAE `56.7` | **$+40.3$** $[-20.3, +100.9]$ \| MAE `42.9` | **$+34.8$** $[-41.8, +111.4]$ \| MAE `43.2` | $+31.2$ $[-87.3, +149.7]$ \| MAE `55.6` |

*(Complete tables including `Bias 95% CI`, Bland & Altman 1999 `LoA 95% CIs`, non-parametric `2.5th–97.5th` LoAs, Shapiro–Wilk normality `p`, proportional bias slope/p, and `SleepAccel N=31` are stored in `06_CLINICAL_AGREEMENT/CLINICAL_RESULTS.csv`.)*

---

## 3. Root-Cause Investigation of External Light/Deep/REM Bias & Normality Violations

1. **Why Light Duration Is Underestimated by `55.6–77.2 min` Externally:**
   - BIDSleep home Dreem 2 recordings have **44.20% Light / 18.91% Deep / 26.06% REM** vs. SleepAccel in-lab clinical PSG at **57.74% Light / 11.08% Deep / 22.94% REM** (`+13.5 pp` Light shift; `-7.8 pp` Deep shift; `-3.1 pp` REM shift).
   - Under uncalibrated zero-shot transfer (`em_off`), models retain their BIDSleep prior output distribution (~`41–44%` Light, `19–22%` Deep, `33–36%` REM), creating a structural `-55.6` to `-77.2 min` Light deficit absorbed almost 1-for-1 into `+30.4` to `+44.4 min` Deep and `+34.8` to `+56.3 min` REM overestimation.
   - Note that `Compact-BiGRU` shows *slightly lower* TST/WASO error than 5.47M `SLAMSS-IFS` externally (`TST MAE 16.0 vs 19.6 min`), while `Pyramid-Only-BiGRU` achieves the lowest external Light-duration MAE (`57.2 min`) and Deep-duration MAE (`33.0 min`) of any neural model.
2. **Statistical Assumptions Audit (Normality & Proportional Bias):**
   - **Shapiro–Wilk non-normality** is strongly triggered ($p < 0.01$) on **SOL** (`p = 3.2e-6` BIDSleep, `p = 0.0037` SleepAccel) and **REM Latency** (`p = 0.0103` SleepAccel for `Compact-BiGRU`, `p = 0.00096` for `Baseline-BiGRU`), as well as **WASO** on `Baseline-BiGRU`/`Pyramid-BiGRU` (`p <= 0.026`).
   - **Proportional bias** is significant on SleepAccel **REM Latency** (`slope = -0.50`, `p = 0.030` for `Compact-BiGRU`) and **WASO** (`slope = -0.67`, `p = 0.025` for `Baseline-BiGRU`).
   - Therefore, non-parametric 2.5th–97.5th percentile LoAs (included in `CLINICAL_RESULTS.csv`) MUST be reported alongside parametric LoAs.
3. **Note on SOL/WASO Definition Consistency:** Note that our independent `compute_night_clinical_metrics` defines `SOL` strictly as the first sleep epoch (`seq > 0`) on valid epochs and `WASO` as Wake epochs strictly *after* that first sleep epoch, so `TST + SOL + WASO = TIB` holds identically for both Ref and Pred (explaining the minor ~`0.8 min` difference in BIDSleep `Compact-BiGRU` WASO `-7.6` vs. earlier `-6.8` which used an older 10-epoch-bout SOL definition in `evaluator.py`).
