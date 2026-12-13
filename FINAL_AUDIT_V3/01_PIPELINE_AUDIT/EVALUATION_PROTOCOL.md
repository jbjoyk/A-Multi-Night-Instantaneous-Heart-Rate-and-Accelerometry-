# Formal Evaluation Protocol Specification

This document specifies the exact, reproducible evaluation protocol verified across `FINAL_AUDIT_V3`:

1. **Statistical Unit of Analysis:** The **participant** is the sole unit of statistical inference ($N=47$ on BIDSleep; $n=25$ primary and $N=31$ sensitivity on SleepAccel). On BIDSleep, multi-night recordings within each participant are concatenated per seed, scored per seed, and then averaged across the 3 seeds (`42, 123, 2024`) to yield exactly one scalar per participant per metric. This eliminates repeated-measures pseudo-replication (preventing invalid $N=141$ subject-seed or $N=246$ night-level tests).
2. **Primary & Secondary Classification Metrics:**
   - Subject-averaged **4-class Macro-F1** (primary), **Accuracy**, **Cohen's $\kappa$**, and per-stage **Precision, Recall (Sensitivity), Specificity, and F1** (both participant-averaged and epoch-pooled from summed $4\times 4$ confusion matrices).
   - Note on undefined subject-level sensitivity: SleepAccel participant `1455390` contains `0` reference Deep-sleep epochs, making subject-level Deep recall `NaN` for that participant; epoch-pooled confusion-matrix metrics are therefore reported alongside participant-averaged metrics.
3. **Uncertainty & Hypothesis Testing:**
   - **Confidence Intervals:** 10,000-resample participant-level percentile bootstrap (`seed=42`, `numpy.random.default_rng(42)`) for both single-model metrics and paired differences (`95% CI` for superiority/NI; `90% CI` for TOST equivalence).
   - **Paired Tests:** Two-sided Wilcoxon signed-rank test (primary non-parametric test) and paired $t$-test (sensitivity), with **Holm–Bonferroni** family-wise error correction across pre-defined comparison families.
   - **Effect Size & Influence:** Paired Cohen's $d_z = \bar{d} / s_d$, participant win/loss/tie counts, and **Leave-One-Participant-Out (LOPO)** leverage diagnostics.
   - **Distinction of Testing Frameworks:**
     - *Superiority:* Two-sided $H_0: \Delta = 0$. A non-significant $p > 0.05$ is **never** interpreted as proof of equivalence.
     - *Non-Inferiority (Post-Hoc / Exploratory):* One-sided $H_0: \Delta \le -\delta$ at $\alpha = 0.025$ (bootstrap CI lower bound $> -\delta$ and one-sided Wilcoxon $p < 0.025$). Because margins ($\delta \in \{1.50, 2.00, 2.50\}$ pp) were chosen *after* observing initial results, all NI results are strictly labeled **exploratory**.
     - *Equivalence (TOST, Post-Hoc / Exploratory):* Two one-sided tests at $\alpha = 0.05$ ($\iff$ 90% CI strictly inside $[-\delta, +\delta]$).
4. **Clinical Sleep-Summary Agreement (Menghini et al., *SLEEP* 2021):**
   - Computed on identical valid 30-s epoch sequences for reference and predicted hypnograms: `TST (min)`, `SOL (min)`, `WASO (min)`, `SE (%)`, `REM Latency (min)`, `Wake/Light/Deep/REM Duration (min)`, `Deep% TST`, and `REM% TST`.
   - On BIDSleep ($N=47$), night-level clinical values are averaged within each participant first (resolving multi-night clustering per Bland & Altman 1999/2007).
   - Reports **MAE**, **Mean Signed Error (Bias = Pred − Ref)**, **SD of differences**, **95% CI on Bias**, **Parametric 95% LoA (`Bias ± 1.96 SD`) with Bland & Altman (1999) 95% CIs on both LoA bounds**, **Non-parametric 2.5th–97.5th percentile LoA**, **Shapiro–Wilk normality test**, and **OLS proportional-bias regression** (`diff` vs. `(Pred + Ref)/2`).
5. **External Zero-Shot Protocol:** All 15 trained BIDSleep checkpoints are applied to SleepAccel with zero retraining, zero threshold tuning, and zero unsupervised prior-shift adaptation, reporting both `Single` (mean of 15 per-checkpoint subject scores) and `Ensemble` (mean of 15 probability distributions followed by `argmax`) on both `n=25` QC-clean and `N=31` all-subject cohorts.
