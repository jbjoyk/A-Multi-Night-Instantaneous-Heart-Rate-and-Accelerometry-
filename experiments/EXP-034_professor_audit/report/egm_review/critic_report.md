# Stage 7 — Critic Review Report (`egm-design`, `egm-structural`, `egm-style`)
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (lines 1–314)

## Part A: Hostile Design Critique (`egm-design`)

### Blockers
- **B-1. Post-Hoc Non-Inferiority Rule-Shifting, Uncorrected Multiplicity & Contaminated Cohort** (L42, L152–163): Switching from conjunctive bootstrap+Wilcoxon to bootstrap-only flips `W100` at `-1.50 pp` to PASS (`p_boot=0.0175`), while `p1_100k` still fails (`p_boot=0.0351`). All 8 one-sided NI tests lack Holm multiplicity control (even 2-test Holm pushes `W100` to `0.0350 > 0.025`, FAIL). Strip "Non-Inferiority Validated" and add external SleepAccel paired NI/equivalence CIs.
- **B-2. Severe Empirical Selection Bias Contradicts "Mild Optimism" & Undermines `p1_100k` Selection** (L41, L65, L135–140, L265): The `+1.89 pp` BIDSleep recipe gain vanishes to `-0.01 pp` on unbiased SleepAccel (`n=25` ens), proving material (not "mild") internal-to-external optimism. Externally, `p1_100k` (`62.51%`) ranks last among all deep models (`N=31` widens gap to `-1.09 pp` vs. `SLAMSS-IFS` and `-1.70 pp` vs. `full_v5`).
- **B-3. Apples-to-Oranges Deployment Mismatch: 15-Model Ensemble Accuracy vs. Single-Model Footprint** (Tables 4–6 vs. Table 8): Clinical/per-stage external metrics use 15-model ensembles (`+1.63 pp` over single model), while Table 8 profiles 1 checkpoint (`15×` Flash/latency mismatch).
- **B-4. Mathematical Contradiction in Table 8 `65W TDP Bound (4T)` Column** (L304–308): `full_v5` (`≤ 2,049 mJ` < `65 × 32.08 = 2,085 mJ`) and `SLAMSS-IFS` (`≤ 207,124 mJ` < `65 × 3,230.8 = 210,002 mJ`) violate the upper-bound definition due to stale pre-reconciliation latency inputs.
- **B-5. Bland–Altman Assumption Violations, Multi-Night Variance Shrinkage & Undisclosed Clinical Non-Viability** (L217–261): `reconciliation_metrics.json` flags non-normality and proportional bias across multiple Table 6 metrics (e.g., SOL `shapiro_p = 2.75e-6`, WASO `prop_bias_p = 0.0189`), yet only parametric LoAs are shown. Participant-averaging shrinks BIDSleep LoAs by `~1/sqrt(k)` vs. single-night SleepAccel. Omitted `Deep (min)` (`+38.4 min`, `+76.6%`) and `REM (min)` (`+50.9 min`, `+49.1%`) hide severe individual-level errors, and in-domain BIDSleep correlations for REM% (`r=0.067`) and Deep% (`r=0.244`) are near zero.

### Majors
- **M-1. Pareto Selection vs. Target Hardware Incoherence** (L43, L265, L280, L291): On a smartwatch SoC/smartphone, `pyramid_only` (`182.5k`, `66.92%` BIDSleep, `63.96%` SleepAccel, faster GRU) beats `p1_100k` on every relevant axis yet is omitted from main tables.
- **M-2. Unvalidated Target Hardware Claim** (L43, L291, Table 8): Zero ARM SoC benchmarks exist; replace "validated target hardware" with "plausible target hardware class (unbenchmarked on ARM)" and disclose offline-only bidirectionality limitation.
- **M-3. Misleading "INT8" Characterization & Distorted Compression Ratio** (L42, L167, Table 8): `quantize_dynamic` leaves `Conv1d` in FP32 (`29.5%` of `p1_100k` vs. `91.3%` of `SLAMSS-IFS`), artificially inflating Flash ratio from `55.2×` to `109.7×`. 4T INT8 is slower than FP32 on every model, and `SLAMSS-IFS` INT8 accuracy is untested.
- **M-4. Unseparated Confounds in Dreem 2 vs. PSG Attribution** (L172–173): Conflates home-vs-lab first-night effect, Apple Watch generation/IHR pipeline drift, cohort demographics, and scoring rules; soften "directly drives."
- **M-5. Pooled vs. Subject-Averaged Metric Mismatch (Table 2 vs. Table 4)** (L133–140, L177–195): Pooled SleepAccel `W100` mean F1 (`64.9%`) masks subject-averaged variance (`Wake 56.8 ± 23.0%`, `Deep 55.5 ± 21.9%`) and `NaN` Deep sensitivity on zero-Deep subject(s).

### Nits
- **N-1.** Stale `64–87%` recurrent share in L293 (actual warm-boosted: `47–70%` 1T, `72–87%` 4T).
- **N-2.** Rounding mismatch between Table 4 & Table 5 (`68.8` vs. `68.9`; `89.9` vs. `90.0`).
- **N-3.** Dead metadata stream (`-0.04 pp`) unnoted; Table 2 `GBDT` format switch; Table 7 merged rows.
- **N-4.** Omission of sequential-epoch CNN encoding (`~356 KiB` GRU buffer) and stale `p_boot` prose in `audit/reconciliation.md` L28 (`0.0176/0.0365/0.0014` vs. JSON `0.0175/0.0351/0.0021`).

---

## Part B: Structural Layout Validation (`egm-structural`)

### Majors
1. **Zero `\label`/`\ref` Cross-References** across all 8 tables and 9 figures; hardcoded `Section~5` on L94.
2. **Table 7 Schema & Row-Symmetry Breakdown** (L278, L281, L283): Packed dual-variant rows drop SDs, `pp` units, exact param counts, and 2-decimal precision.
3. **Table 2 `GBDT` Column-Schema Violation** (L133, L141): `± SD` placed in `[95% CI]` columns without footnote.
4. **Prose-Free Subsections (4.2, 4.3) & Rigid `[H]` Placement on All 17 Floats**: Add brief interpretive prose and relax `[H]` to `[htbp]`.
5. **Incomplete Captions & Undocumented Subsets** (Tables 4–8, Figures 7–9): Missing model lists in Figs 7–9, unexpanded `TST/SOL/WASO/SE`, omitted Deep/REM durations in Table 6, unexplained 3-model subset in Tables 4–6, undefined `(S/E)` and `1T/4T`.

### Nits
1. Inconsistent Section 2 subsection heading punctuation/code styling (2.1–2.5).
2. Missing `\midrule`/`\addlinespace` group separators in Tables 4–7.
3. Cross-table label & decimal inconsistencies (Table 6 vs. 4–5; Table 8 `SLAMSS-IFS` 1-decimal vs. 2-decimal).
4. Table captions placed below tabular bodies instead of above (IEEE convention).
5. Unused `\definecolor{accent}`/`subtext` (L18–19); unguarded `\textit{SLEEP}` in `\subsection` (L217); `\fbox` width alignment (L39).

---

## Part C: Technical Copy Editing (`egm-style`)

### Majors
1. **Uncalibrated Hardware Validation Claim (`CALIBRATE`)** (L43, L291): Replace "validated target hardware" with "intended deployment tier (profiled on x86_64 host CPU, not benchmarked on ARM SoC)."
2. **INT8 Drift Bounds Mismatch (`CALIBRATE`)** (L42 vs. L167): `P190` BIDSleep `+0.0232 pp > 0.02 pp`; align summary and body bounds (`≤ 0.03 pp` BIDSleep, `≤ 0.07 pp` SleepAccel including single-model `-0.0699 pp`).
3. **Diagonal Sensitivity Mismatch** (Table 4 vs. Table 5: `68.8`/`68.9`, `89.9`/`90.0`).
4. **Silent Metric-Format Switch in Table 2 `GBDT` Row** (L133, L141).
5. **Overstated Causal & Mechanistic Phrasing (`CALIBRATE`)** (L173 `"directly drives"`, `"uniform"`; L293 `"Mechanistically Resolved"`, `"slightly"`).
6. **Inconsistent Formatting, Precision & Delimiters in Tables 7 & 8** (L274–284, L302–308).

### Nits
1. Neutralize defensive/audit-changelog meta-language (`Concession`, `We explicitly concede`, `100% Zero-Shot`, `tracemalloc is explicitly discarded`).
2. Clarify `84.9%` denominator in Section 2.2 (`of total params`).
3. Replace hardcoded `Section~5` with `\label`/`\ref`.
4. Standardize units/prefixes (`512~KB` vs. `KiB`, `30-s` vs. `thirty-second`, `65W` vs. `65~W`, `1s`/`2s` gloss, Python `==` syntax in L36, `\texttt{W100} vs.\ \texttt{SLAMSS-IFS}`).
5. Standardize `\texttt{...}` for all model IDs.
6. Remove redundant subjective qualifiers (`minimal`, `moderate`, `negligible`).
7. Split long parenthetical sentence (L124) and parallelize captions of Figures 7 & 9.
