# Critical Assessment of Non-Inferiority, Equivalence (TOST), and Superiority Testing

## 1. Fundamental Methodological Distinctions

This audit enforces three strict inferential boundaries:
1. **Superiority Testing ($H_0: \Delta = 0$):** A non-significant superiority test (e.g., `Compact-BiGRU vs. SLAMSS-IFS` Holm $p = 0.2996$ on BIDSleep or $p = 0.6150$ on SleepAccel) **never proves equivalence or non-inferiority**. It indicates only absence of statistically significant evidence of a difference given the sample size ($N=47$ / $n=25$).
2. **Non-Inferiority Testing ($H_0: \Delta \le -\delta$ vs. $H_1: \Delta > -\delta$ at one-sided $\alpha = 0.025$):** Requires the lower bound of the 95% CI to lie strictly above $-\delta$ (and one-sided Wilcoxon $p < 0.025$ as non-parametric sensitivity).
3. **Equivalence Testing / TOST ($H_0: |\Delta| \ge \delta$ vs. $H_1: |\Delta| < \delta$ at $\alpha = 0.05$):** Requires **both** one-sided tests to reject ($\iff$ the 90% CI lies strictly inside $[-\delta, +\delta]$).

---

## 2. Provenance Verdict: Strictly Post-Hoc / Exploratory

**Neither $\delta = 1.50\text{ pp}$ nor $\delta = 2.00\text{ pp}$ was prospectively preregistered before viewing `EXP-021` (`SLAMSS-IFS`) and `EXP-030` (`Compact-BiGRU`) BIDSleep results.**  
Therefore:
- **Confirmatory non-inferiority CANNOT be claimed** in the manuscript.
- **Confirmatory equivalence (TOST) CANNOT be claimed** in the manuscript.
- Every margin check below is strictly **post-hoc / exploratory** and serves only to quantify precision bounds on the observed performance trade-off.

---

## 3. Complete Post-Hoc NI & TOST Matrix vs. `SLAMSS-IFS`

| Cohort & Model | Mean $\Delta$ [95% CI] | 90% CI (for TOST) | Post-Hoc NI ($\delta=1.50$ pp): Boot $p$ / Wil $p$ | Post-Hoc NI ($\delta=2.00$ pp): Boot $p$ / Wil $p$ | Post-Hoc TOST ($\pm 2.00$ pp): 90% CI / Wil $p$ |
|---|---|---|---:|---:|---|
| **BIDSleep ($N=47$) `Compact-BiGRU`** | $-0.69$ $[-1.57, +0.15]$ | $[-1.43, +0.02]$ | **FAIL** ($0.0351$ / $0.0338$) | **PASS** ($0.0021$ / $0.0014$) | **PASS** ($0.0014$) |
| **BIDSleep ($N=47$) `Baseline-BiGRU`** | $-0.69$ $[-1.44, +0.09]$ | $[-1.32, -0.04]$ | **MIXED** ($0.0175$ / $0.0330$) | **PASS** ($0.0005$ / $0.0009$) | **PASS** ($0.0009$) |
| **BIDSleep ($N=47$) `Pyramid-BiGRU`** | $-0.63$ $[-1.36, +0.16]$ | $[-1.24, +0.03]$ | **PASS** ($0.0099$ / $0.0239$) | **PASS** ($0.0001$ / $0.0002$) | **PASS** ($0.0002$) |
| **BIDSleep ($N=47$) `Pyramid-Only-BiGRU`** | $-0.44$ $[-1.30, +0.46]$ | $[-1.16, +0.32]$ | **PASS** ($0.0076$ / $0.0189$) | **PASS** ($0.0001$ / $0.0010$) | **PASS** ($0.0010$) |
| **BIDSleep ($N=47$) `Parameter-Matched-BiGRU`** | $-0.77$ $[-1.59, +0.07]$ | $[-1.46, -0.08]$ | **FAIL** ($0.0411$ / $0.0780$) | **PASS** ($0.0021$ / $0.0030$) | **PASS** ($0.0030$) |
| **BIDSleep ($N=47$) `Legacy-BiGRU`** | $-2.58$ $[-3.53, -1.68]$ | $[-3.38, -1.81]$ | **FAIL** ($0.9911$ / $0.9391$) | **FAIL** ($0.8825$ / $0.6683$) | **FAIL** ($0.6683$) |
| **SleepAccel ($n=25$ Ens) `Compact-BiGRU`** | $-0.28$ $[-1.79, +1.20]$ | $[-1.53, +0.95]$ | **FAIL** ($0.0537$ / $0.0567$) | **PASS** ($0.0109$ / $0.0197$) | **PASS** ($0.0197$) |
| **SleepAccel ($n=25$ Ens) `Baseline-BiGRU`** | $+0.15$ $[-1.45, +1.76]$ | $[-1.20, +1.50]$ | **MIXED** ($0.0223$ / $0.0377$) | **PASS** ($0.0054$ / $0.0034$) | **PASS** ($0.0159$) |
| **SleepAccel ($n=25$ Ens) `Pyramid-Only-BiGRU`** | $+1.17$ $[-0.61, +2.89]$ | $[-0.29, +2.63]$ | **PASS** ($0.0018$ / $0.0013$) | **PASS** ($0.0002$ / $0.0003$) | **FAIL upper** ($0.1205$) |
| **SleepAccel ($N=31$ Ens) `Compact-BiGRU`** | $-1.09$ $[-3.59, +0.94]$ | $[-3.12, +0.65]$ | **FAIL** ($0.3371$ / $0.0977$) | **FAIL** ($0.2113$ / $0.0397$) | **FAIL** ($0.0397$) |

---

## 4. What the Evidence Honestly Supports (and Does NOT Support)

- **Supported:** Under both BIDSleep ($N=47$) and QC-clean SleepAccel ($n=25$ ensemble), `Compact-BiGRU` ($98{,}940$ params) stays within **`-2.00 pp`** of 5.47M-parameter `SLAMSS-IFS` on post-hoc exploratory NI and TOST checks, and shows **no statistically significant superiority deficit** after Holm correction.
- **NOT Supported:**
  1. `Compact-BiGRU` **fails** the tighter `-1.50 pp` margin on BOTH BIDSleep (`CI_low = -1.57 pp`, `p_boot = 0.0351`) and SleepAccel $n=25$ (`CI_low = -1.79 pp`, `p_boot = 0.0537`), and **fails** even `-2.00 pp` on SleepAccel $N=31$ (`CI_low = -3.59 pp`) due to severe signal-dropout subject `7749105`.
  2. `Baseline-BiGRU` is **test-sensitive** at `-1.50 pp` (bootstrap passes `p=0.0175`, Wilcoxon fails `p=0.0330` on BIDSleep; same split on SleepAccel $n=25$: `0.0223` vs `0.0377`).
  3. Because the margin was not prespecified before data inspection, **the manuscript must report the exact paired differences and 95% CIs directly, framing NI/TOST strictly as exploratory sensitivity analyses rather than confirmatory proof of non-inferiority.**
