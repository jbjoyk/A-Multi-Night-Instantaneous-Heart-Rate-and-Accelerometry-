# Independent Statistical Audit Report

**Source Artifacts:** `FINAL_AUDIT_V3/02_STATISTICAL_AUDIT/PAIRED_COMPARISONS.csv` & `BOOTSTRAP_RESULTS.csv`  
**Verification Script:** `FINAL_AUDIT_V3/scripts/03_reproduce_models_stats_clinical_quant.py` (10,000-resample participant-level percentile bootstrap, `seed=42`; two-sided Wilcoxon signed-rank test + paired $t$-test sensitivity; Holm–Bonferroni correction; Leave-One-Participant-Out [LOPO] influence diagnostics)

---

## 1. Statistical Unit & Reproduction Verification

- **Unit of Analysis:** Strictly the **participant** ($N=47$ on BIDSleep after averaging across 3 seeds per subject; $n=25$ primary and $N=31$ sensitivity on SleepAccel). No repeated-measures pseudo-replication ($N=141$ or $N=246$) is used.
- **Exact Reproduction Status:** Independently evaluating all 15 checkpoints per architecture reproduced every locked primary Macro-F1, Accuracy, and Cohen's $\kappa$ to `0.00%` rounding difference.

---

## 2. Internal BIDSleep Paired Comparisons ($N=47$, Seed-Averaged OOF)

| Paired Comparison (`A − B`) | Mean $\Delta$ (pp) | Median $\Delta$ (pp) | 95% Boot CI (pp) | 2s Wilcoxon $p$ | Holm $p$ (4-pair / 8-pair) | Paired $t$ $p$ | Cohen's $d_z$ | W / L / T | LOPO Mean Range (pp) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`Compact-BiGRU` vs. `SLAMSS-IFS`** | **$-0.69$** | $-0.64$ | $[-1.57, +0.15]$ | $0.1498$ | $0.2996$ / $0.4495$ | $0.1234$ | $-0.229$ | 17 / 30 / 0 | $[-0.86, -0.53]$ |
| **`Baseline-BiGRU` vs. `SLAMSS-IFS`** | **$-0.69$** | $-0.88$ | $[-1.44, +0.09]$ | $0.0478$ | $0.1433$ / $0.2388$ | $0.0865$ | $-0.255$ | 15 / 32 / 0 | $[-0.86, -0.57]$ |
| **`Pyramid-BiGRU` vs. `SLAMSS-IFS`** | **$-0.63$** | $-1.10$ | $[-1.36, +0.16]$ | $0.0242$ | — / $0.1455$ | $0.1140$ | $-0.235$ | 18 / 29 / 0 | $[-0.82, -0.51]$ |
| **`Pyramid-Only-BiGRU` vs. `SLAMSS-IFS`** | **$-0.44$** | $-0.65$ | $[-1.30, +0.46]$ | $0.2005$ | — / $0.4495$ | $0.3264$ | $-0.145$ | 17 / 30 / 0 | $[-0.65, -0.33]$ |
| **`Parameter-Matched-BiGRU` vs. `SLAMSS-IFS`** | **$-0.77$** | $-1.27$ | $[-1.59, +0.07]$ | $0.0727$ | — / $0.2907$ | $0.0757$ | $-0.265$ | 18 / 29 / 0 | $[-0.93, -0.61]$ |
| **`Legacy-BiGRU` vs. `SLAMSS-IFS`** | **$-2.58$** | $-1.55$ | $[-3.53, -1.68]$ | $1.98\times 10^{-6}$ | — / $1.59\times 10^{-5}$ | $2.71\times 10^{-6}$ | $-0.780$ | 13 / 34 / 0 | $[-2.69, -2.38]$ |
| **`Baseline-BiGRU` vs. `Legacy-BiGRU`** | **$+1.89$** | $+1.84$ | $[+1.23, +2.56]$ | $2.12\times 10^{-6}$ | $8.48\times 10^{-6}$ / $1.59\times 10^{-5}$ | $1.32\times 10^{-6}$ | $+0.811$ | 36 / 11 / 0 | $[+1.78, +1.99]$ |
| **`Pyramid-BiGRU` vs. `Parameter-Matched-BiGRU`** | **$+0.14$** | $+0.05$ | $[-0.34, +0.61]$ | $0.4037$ | $0.4037$ / $0.4495$ | $0.5591$ | $+0.086$ | 26 / 21 / 0 | $[+0.07, +0.27]$ |
| **`Pyramid-Only-BiGRU` vs. `Baseline-BiGRU`** | **$+0.24$** | $+0.37$ | $[-0.20, +0.70]$ | $0.2321$ | — | $0.2977$ | $+0.154$ | 28 / 19 / 0 | $[+0.15, +0.34]$ |
| **`Compact-BiGRU` vs. `GBDT-57f`** | **$+16.59$** | $+16.14$ | $[+15.03, +18.16]$ | $2.84\times 10^{-14}$ | — | $6.77\times 10^{-25}$ | $+3.011$ | 46 / 1 / 0 | $[+16.27, +16.96]$ |
| **`Baseline-BiGRU` vs. `GBDT-57f`** | **$+16.60$** | $+16.59$ | $[+15.12, +18.07]$ | $1.42\times 10^{-14}$ | — | $3.96\times 10^{-26}$ | $+3.222$ | 47 / 0 / 0 | $[+16.33, +16.92]$ |

---

## 3. External SleepAccel Paired Comparisons ($n=25$ QC-Clean & $N=31$ Sensitivity, Ensemble)

| Cohort & Comparison (`A − B`) | Mean $\Delta$ (pp) | Median $\Delta$ (pp) | 95% Boot CI (pp) | 2s Wilcoxon $p$ | Cohen's $d_z$ | W / L | Highest-Leverage Subject (Diff) |
|---|---:|---:|---|---:|---:|---:|---|
| **`n=25` `Compact-BiGRU` vs. `SLAMSS-IFS`** | **$-0.28$** | $-0.71$ | $[-1.79, +1.20]$ | $0.6150$ | $-0.072$ | 9 / 16 | `844359` ($-7.48$ pp) / `1360686` ($+7.43$ pp) |
| **`n=25` `Baseline-BiGRU` vs. `SLAMSS-IFS`** | **$+0.15$** | $-0.38$ | $[-1.45, +1.76]$ | $0.8949$ | $+0.034$ | 12 / 13 | `844359` ($-10.20$ pp) / `9961348` ($+9.10$ pp) |
| **`n=25` `Pyramid-BiGRU` vs. `SLAMSS-IFS`** | **$+0.73$** | $+0.87$ | $[-1.07, +2.49]$ | $0.4578$ | $+0.156$ | 13 / 12 | `844359` ($-10.87$ pp) / `1360686` ($+12.19$ pp) |
| **`n=25` `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS`** | **$+1.17$** | $+1.38$ | $[-0.61, +2.89]$ | $0.1730$ | $+0.257$ | 15 / 10 | `844359` ($-10.57$ pp) / `1360686` ($+11.56$ pp) |
| **`n=25` `Baseline-BiGRU` vs. `Legacy-BiGRU`** | **$-0.01$** | $-0.44$ | $[-1.03, +1.03]$ | $0.8949$ | $-0.003$ | 11 / 14 | `9618981` ($+5.34$ pp) / `844359` ($-4.94$ pp) |
| **`n=25` `Compact-BiGRU` vs. `GBDT-57f`** | **$+16.31$** | $+15.79$ | $[+13.24, +19.59]$ | $5.96\times 10^{-8}$ | $+1.980$ | 25 / 0 | `9961348` ($+34.68$ pp) |
| **`N=31` `Compact-BiGRU` vs. `SLAMSS-IFS`** | **$-1.09$** | $-0.71$ | $[-3.59, +0.94]$ | $0.5294$ | $-0.167$ | 12 / 19 | **`7749105` ($-28.89$ pp, 12.4% usable!)** |
| **`N=31` `Baseline-BiGRU` vs. `SLAMSS-IFS`** | **$-0.18$** | $-0.38$ | $[-2.02, +1.58]$ | $0.8092$ | $-0.034$ | 15 / 16 | **`7749105` ($-14.75$ pp)** |
| **`N=31` `Pyramid-Only-BiGRU` vs. `SLAMSS-IFS`** | **$+0.95$** | $+1.15$ | $[-0.90, +2.79]$ | $0.2556$ | $+0.179$ | 18 / 13 | **`7749105` ($-12.02$ pp)** |

---

## 4. Key Skeptical Statistical Conclusions

1. **Internal BIDSleep Gap Is Real in Sign, Modest in Magnitude:** Every compact model trails `SLAMSS-IFS` by `0.44–0.77 pp` on BIDSleep OOF (`30–32` of `47` participants favor `SLAMSS-IFS`), with unadjusted Wilcoxon $p < 0.05$ for `Baseline-BiGRU` ($p=0.0478$) and `Pyramid-BiGRU` ($p=0.0242$), though **none** remain statistically significant after Holm–Bonferroni correction ($p_{\text{Holm}} \ge 0.1433$). LOPO diagnostics confirm the `-0.69 pp` gap for `Compact-BiGRU` is stable (`[-0.86, -0.53] pp`) and not driven by a single outlier.
2. **External Recipe Gain Is Zero:** On SleepAccel $n=25$ ensemble, `Baseline-BiGRU − Legacy-BiGRU = -0.01 pp [-1.03, +1.03]` ($p=0.8949$). The `+1.89 pp` BIDSleep recipe gain is strictly an in-cohort phenomenon.
3. **Sensor-Dropout Leverage in `N=31`:** Including the 6 QC-excluded SleepAccel subjects widens `Compact-BiGRU − SLAMSS-IFS` from `-0.28 pp` to `-1.09 pp` (`[-3.59, +0.94]`), driven almost entirely by a single severely corrupted recording (`7749105`, only `12.4%` usable signal, `-28.89 pp` delta). Dropping `7749105` alone restores the mean difference to `-0.16 pp`.
4. **Overwhelming Neural Superiority Over Classical GBDT:** Both `Compact-BiGRU` and `Baseline-BiGRU` beat `GBDT-57f` by `+16.6 pp` on BIDSleep ($46/47$ and $47/47$ wins, $p < 10^{-13}$) and `+16.3–16.7 pp` on SleepAccel ($25/25$ and $31/31$ wins, $p < 10^{-7}$).
