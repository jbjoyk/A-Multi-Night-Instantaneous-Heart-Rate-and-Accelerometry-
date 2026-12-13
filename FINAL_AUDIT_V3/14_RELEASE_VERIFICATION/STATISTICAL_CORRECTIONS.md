# Statistical, Numerical, and Methodological Corrections Ledger

**Verification Basis:** Independent programmatic cross-check of `FINAL_AUDIT_V3/13_MANUSCRIPT/REVISED_MANUSCRIPT.md`, `12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md`, `04_EXTERNAL_VALIDATION/SLEEPACCEL_REPORT.md`, `07_MODEL_ANALYSIS/*`, `08_RESOURCE_PROFILING/*`, and `FINAL_EXECUTION_REPORT.md` against authoritative CSV/JSON/source-code ground truth ([`verify_release_gate.py`](./verify_release_gate.py) → [`release_verification_results.json`](./release_verification_results.json)).

> **Preservation Policy:** Per strict verification rules, existing `FINAL_AUDIT_V3/00..13` files were left unmodified; all corrections are documented here verbatim and applied cleanly in [`REVISED_MANUSCRIPT_CORRECTED.md`](./REVISED_MANUSCRIPT_CORRECTED.md).

---

## 1. Critical Sign Inversions & Rounding Precision (`Compact-BiGRU` vs. `SLAMSS-IFS`)

### Exact Ground Truth (`PAIRED_COMPARISONS.csv` & `release_verification_results.json`)
- `Compact-BiGRU` mean (`N = 47`): `66.6726%` (`66.67%`)
- `SLAMSS-IFS` mean (`N = 47`): `67.3674%` (`67.37%`)
- **Exact paired difference (`Compact-BiGRU − SLAMSS-IFS`):** **`-0.6948 pp`** → rounds to **`-0.69 pp`** (subtracting the 2-decimal rounded means `66.67 - 67.37` gives `-0.70 pp`, which differs by `0.0052 pp` due to rounding).
- **Exact 95% participant-level bootstrap CI (`Compact-BiGRU − SLAMSS-IFS`):** **`[-1.57, +0.15] pp`** (`[-1.5657, +0.1542]`).
- **Exact reverse direction (`SLAMSS-IFS − Compact-BiGRU`):** **`+0.69 pp`** (`+0.6948 pp`), **95% bootstrap CI `[-0.15, +1.57] pp`** (NOT `[-1.57, +0.15]`).

### Locations Where Sign Inversions Occurred
1. **`FINAL_AUDIT_V3/13_MANUSCRIPT/LIMITATIONS_AND_CLAIMS.md` (Row D1) & `FINAL_AUDIT_V3/FINAL_EXECUTION_REPORT.md` (§7):** Wrote *"scaling 55.2× to 5.47M `SLAMSS-IFS` yields `+0.70 pp` (`67.37%`, 95% CI `[-1.57, +0.15]`)"* — mixed `+0.70` (`SLAMSS − Compact`) with `[-1.57, +0.15]` (`Compact − SLAMSS`).
2. **`FINAL_AUDIT_V3/13_MANUSCRIPT/REVISED_MANUSCRIPT.md` (§7 Discussion, line 152):** Wrote *"A 55× parameter expansion from `Compact-BiGRU` to `SLAMSS-IFS` yields at most `+0.70 pp` on BIDSleep (`-0.28 pp` to `+1.17 pp` on QC-clean SleepAccel)"* — inverted the external sign (`SLAMSS − Compact` is `+0.28 pp` and `SLAMSS − Pyramid-Only` is `-1.17 pp`, whereas `-0.28` and `+1.17` were `Compact/Pyramid-Only − SLAMSS`).

---

## 2. Critical Transcription Errors in `REVISED_MANUSCRIPT.md` Table 2, Abstract & §6

Every single row of Table 2 in `13_MANUSCRIPT/REVISED_MANUSCRIPT.md` had wrong `p`-values, `Holm p`-values, `W/L/T` counts, or `LOPO` shifts relative to `02_STATISTICAL_AUDIT/PAIRED_COMPARISONS.csv`:

| Comparison (`Model A − Model B`) | Cohort | Field | Wrong Value in `REVISED_MANUSCRIPT.md` | Verified Truth (`PAIRED_COMPARISONS.csv`) | Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Compact-BiGRU` vs. `SLAMSS-IFS` | BIDSleep (`N=47`) | Mean / Wilc $p$ / Holm $p$ / LOPO | `-0.70` / `0.0875` / `0.2625` / `0.14` | **`-0.69`** (`-0.6948`) / **`0.1498`** / **`0.4495` (`m=8`) or `0.2996` (`m=4`)** / **`0.17`** | Abstract, Table 2, §6 |
| `Baseline-BiGRU` vs. `SLAMSS-IFS` | BIDSleep (`N=47`) | Wilc $p$ / Holm $p$ / W/L/T / LOPO / NI `-2.00` | `0.0543` / `0.2172` / `17/30/0` / `0.14` / `0.0007` | **`0.0478`** (unadjusted $<0.05$!) / **`0.2388` (`m=8`) or `0.1433` (`m=4`)** / **`15/32/0`** / **`0.17`** / **`0.0005`** | Unadjusted $p$ crossed 0.05! |
| `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS` | BIDSleep (`N=47`) | Wilc $p$ / Holm $p$ / W/L/T / LOPO / NI | `0.2966` / `0.5932` / `21/26/0` / `0.14` / `0.0091 / 0.0005` | **`0.2005`** / **`0.4495` (`m=8`)** / **`17/30/0`** / **`0.20`** / **`0.0076 / 0.0001`** | Table 2 row 3 |
| `Baseline-BiGRU` vs. `Legacy-BiGRU` | BIDSleep (`N=47`) | Holm $p$ / W/L/T / LOPO | `1.5e-5` / `40/7/0` / `0.12` | **`1.59e-5` (`m=8`) / `8.48e-6` (`m=4`)** / **`36/11/0`** / **`0.11`** | Table 2 row 4 |
| `Compact-BiGRU` vs. `SLAMSS-IFS` | SleepAccel `n=25` Ens | Wilc $p$ / W/L/T / LOPO | `0.6526` (`0.653`) / `11/14/0` / `0.30` | **`0.6150`** / **`9/16/0`** / **`0.32`** | Abstract, Table 2, §6 |
| `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS` | SleepAccel `n=25` Ens | Wilc $p$ / W/L/T / LOPO / NI | `0.1912` / `16/9/0` / `0.42` / `0.0024 / 0.0008` | **`0.1730`** / **`15/10/0`** / **`0.49`** / **`0.0018 / 0.0002`** | Table 2 row 6 |
| `Baseline-BiGRU` vs. `Legacy-BiGRU` | SleepAccel `n=25` Ens | W/L/T / LOPO | `12/13/0` / `0.20` | **`11/14/0`** / **`0.22`** | Table 2 row 7 |
| `Compact-BiGRU` vs. `SLAMSS-IFS` | SleepAccel `N=31` Ens | Wilc $p$ / W/L/T / NI | `0.4332` / `14/17/0` / `0.3698 / 0.2371` | **`0.5294`** / **`12/19/0`** / **`0.3371 / 0.2113`** | Table 2 row 8 |

---

## 3. Critical Clinical Agreement Errors & Repeated-Night Bland–Altman (2007) LoA Shrinkage

### 3.1 Wrong Clinical Numbers in `REVISED_MANUSCRIPT.md` §5.4
- **BIDSleep (`N = 47`) `Compact-BiGRU`:**
  - *Wrong (§5.4):* `TST +11.6 [-53.3, +76.6]`, `SE +2.1%`, `WASO -6.6`, `Light +6.6`, `Deep +2.0 [-60.7, +64.8]`, `REM +3.0 [-56.7, +68.9]`.
  - *Verified (`CLINICAL_RESULTS.csv`, participant-averaged):* **`TST +6.5 [-22.5, +35.4] min`**, **`SE +1.5%`**, **`WASO -7.6 min`**, **`Light +1.1 min`**, **`Deep -0.8 [-49.7, +48.2] min`**, **`REM +6.1 [-56.7, +68.9] min`**.
- **SleepAccel (`n = 25` Ensemble):**
  - *Wrong (§5.4):* Neural Deep `+24.7 to +39.4`, REM `+16.5 to +34.7`, `Compact-BiGRU` Light `-70.6 / Deep +32.5 / REM +32.6`, `SLAMSS-IFS` Light `-55.6 / Deep +26.4 / REM +31.4`, `TST LoA [-60, +88]`.
  - *Verified (`CLINICAL_RESULTS.csv`):* Neural range across 7 neural models: **Light `-55.6` to `-77.2 min`**, **Deep `+30.4` to `+44.4 min`**, **REM `+34.8` to `+56.3 min`**; **`Compact-BiGRU`**: **Light `-76.7 min`**, **Deep `+38.4 min`**, **REM `+50.9 min`**, **TST `+12.7 [-19.8, +45.1] min`**; **`SLAMSS-IFS`**: **Light `-58.5 min`**, **Deep `+39.4 min`**, **REM `+34.8 min`**, **TST `+15.7 [-19.8, +51.3] min`**.
- **Empty Supplementary Table S4b (`12_SUPPLEMENTARY/SUPPLEMENTARY_TABLES.md`):** Filter bug queried `"SleepAccel_qc_clean_n25"` instead of `"SleepAccel_qc_clean_n25_Ens"` → `0` rows printed.

### 3.2 Repeated-Night Clustering & Bland–Altman (2007) Variance Audit on BIDSleep (`N = 47`, `246` Nights)
Independently verified in [`release_verification_results.json`](./release_verification_results.json):
- **Nights per participant:** `min = 2` (1 subject has `2` usable nights after 7-night QC exclusion; NOT `3–7`), `median = 5.0`, `mean = 5.23`, `max = 7`.
- **Macro-F1 repeated-night sensitivity (`Compact-BiGRU − SLAMSS-IFS`):**
  1. Participant-concatenated (`03` primary, `N=47`): **`-0.69 pp [-1.57, +0.15]`**, Wilcoxon $p = 0.1498$.
  2. Mean-of-nights per participant (`N=47`): **`-0.75 pp [-1.58, +0.04]`**, Wilcoxon $p = 0.1142$.
  3. Two-stage cluster bootstrap (resampling 47 participants, then resampling nights within participants): **`95% CI [-1.75, +0.25] pp`** (`+0.28 pp` wider than participant-level bootstrap, further reinforcing that `-1.50 pp` non-inferiority fails!).
- **Bland–Altman (2007) Repeated-Measures Single-Night LoA Shrinkage (`Compact-BiGRU`, `246` nights / `47` participants):** Averaging multi-night differences per participant shrinks single-night LoA width by **`24.9%–47.1%`**:

| Metric (`Compact-BiGRU`, BIDSleep) | Participant-Averaged 95% LoA (`N=47`) | Bland–Altman (2007) Single-Night Repeated-Measures 95% LoA (`246` nights) | LoA Shrinkage from Averaging |
| :--- | :--- | :--- | ---: |
| **TST (min)** | `[-22.5, +35.4]` (`SD = 14.8`) | **`[-40.3, +53.2]`** (`SD = 23.9`) | **38.1%** |
| **SOL (min)** | `[-22.7, +24.9]` (`SD = 12.1`) | **`[-33.8, +36.0]`** (`SD = 17.8`) | **31.9%** |
| **WASO (min)** | `[-25.7, +10.6]` (`SD = 9.3`) | **`[-41.9, +26.8]`** (`SD = 17.5`) | **47.1%** |
| **SE (%)** | `[-5.6, +8.7]` (`SD = 3.6`) | **`[-10.1, +13.1]`** (`SD = 5.9`) | **38.5%** |
| **REM Latency (min)** | `[-50.4, +55.3]` (`SD = 27.0`) | **`[-95.1, +102.1]`** (`SD = 50.3`) | **46.4%** |
| **Light Dur (min)** | `[-55.3, +57.6]` (`SD = 28.8`) | **`[-80.5, +83.6]`** (`SD = 41.9`) | **31.2%** |
| **Deep Dur (min)** | `[-49.8, +48.2]` (`SD = 25.0`) | **`[-66.6, +63.9]`** (`SD = 33.3`) | **24.9%** |
| **REM Dur (min)** | `[-56.7, +68.9]` (`SD = 32.0`) | **`[-80.4, +92.9]`** (`SD = 44.2`) | **27.6%** |

---

## 4. Other Factual, Methodological, and Literature Corrections Required

1. **Fabricated Literature Claim (`REVISED_MANUSCRIPT.md` §2):** Remove *"~65% 4-class accuracy"* attributed to Walch et al. (*SLEEP*, 2019), who evaluated only 2-class and 3-class sleep staging.
2. **Dropout Modality on `7749105` (`REVISED_MANUSCRIPT.md` §7):** Change *"extreme PPG dropout"* to **"severe accelerometry/motion dropout (`13.6%` motion coverage vs. `79.7%` HR coverage; `12.4%` joint usable epochs)"**.
3. **Training Hyperparameters (`REVISED_MANUSCRIPT.md` §4 & `CAPACITY_ANALYSIS.md`):** Change `120 max epochs, patience 20, cosine annealing` to **`max_epochs = 100, min_epochs = 40, patience = 25, constant Adam lr = 1e-4, wd = 0.0, grad_clip = 1.0`** (verified in `run_exp029_cv.py` & `run_part2_train.py`).
4. **Metadata, Scaling & ACC Channels (`REVISED_MANUSCRIPT.md` §§3.1, 4, 5.2 & `ABLATION_REPORT.md`):** Replace `"demographic metadata (age/sex/BMI)"` with **"recording-level signal metadata (`x_meta = [freq, 0, 0, hr_mean, hr_std]`, clock neutralized)"**; replace `"z-scoring"` with **"within-night median/IQR robust scaling clipped to `[-10, +10]`"**; replace `"magnitude/axes"` with **"1-channel Euclidean magnitude"**.
5. **Quantization Precision Details (`REVISED_MANUSCRIPT.md` §5.3):** Fix BIDSleep max `|ΔMacro-F1|` from `0.032 pp` to **`0.023 pp`**; fix `SLAMSS-IFS` drift from `-0.006 / -0.029 pp` to **`+0.018 pp [-0.006, +0.043]` (BIDSleep)** and **`+0.032 pp` (SleepAccel `n=25` Ens; `+0.027 pp` Single)**; explicitly state that **`Pyramid-Only-BiGRU` INT8 accuracy has NOT been evaluated** (the 5 accuracy-audited INT8 models are `Compact-BiGRU`, `Baseline-BiGRU`, `Pyramid-BiGRU`, `Parameter-Matched-BiGRU`, and `SLAMSS-IFS`).
6. **`Pyramid-Only-BiGRU` Chronology (`REVISED_MANUSCRIPT.md` §§4, 8 & `ABLATION_REPORT.md`):** Correct *"trained post-hoc during `EXP-034`"* to **"trained on `2026-11-24` in `EXP-029` (prior to `EXP-030`/`EXP-031`), then externally evaluated on `SleepAccel` during `EXP-034` (external promotion remains exploratory due to 18-model multiple evaluation)"**.
7. **Memory Heuristic & Kernel String (`HARDWARE_REPORT.md`, `ENERGY_MEASUREMENT_STATUS.md`, `REVISED_MANUSCRIPT.md` §3.3):** Fix kernel string `Linux 6.8.0-107-generic` → **`Linux 7.0.0-44-generic`**, and qualify the `6.59–35.16 MiB` activation numbers as a **top-2 leaf-output concurrency proxy** (from `04_resource_profiling.py` L128) rather than a full allocator trace.
8. **Excluded SleepAccel Coverage Range (`SLEEPACCEL_REPORT.md` L37):** Fix `"usable_frac = 100%"` for the 5 short excluded recordings to **`95.6%–100.0%`**.
