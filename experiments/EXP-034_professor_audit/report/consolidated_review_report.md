# Consolidated EGM Goldfish Review Report
**Target Document:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (Lines 1–314)  
**Pipeline Mode:** Consolidated report with all review rubrics (Stages 5, 6, 7, 8, and 9)  
**Stage Reports:** `egm_review/zoom_out_report.md`, `egm_review/comprehension_report.md`, `egm_review/critic_report.md`, `egm_review/intermediate_zoom_out_report.md`, `egm_review/implementation_readiness_report.md`

---

## Executive Verdict

All 9 figure paths, all 7 model parameter counts (`98,940`–`5,465,768`), cohort counts, stage mixes, deep-model Macro-F1/CI/Acc/$\kappa$, NI `p_boot`, ablation deltas, and Flash/RAM/latency numbers match the authoritative JSONs and Python code. However, the review uncovered **6 🔴 Blockers**, **8 🟡 Majors**, and **5 🟢 Nits** (after Stage 8 anti-bloat filtering) that must be fixed before sending the PDF to the advisor. Every Blocker and Major can be resolved via **pure LaTeX edits** using already-verified numbers in `reconciliation_metrics.json` and `part2_task7_classical_gbm.json` (**zero retraining, zero new compute**).

---

## 🔴 Blockers (Must Fix Before Advisor Submission)

### [ACT-01] Delete or Recompute Arithmetically Invalid `65W TDP Bound (4T)` Column in Table 8
- **Scope:** Section 6, Table 8 (Lines 291, 302–308).
- **Finding:** Table 8 pairs warm-boosted 4T latencies from `reconciliation_metrics.json` with `65W TDP Bound (4T)` values computed from an older `EXP-031/interleaved_cpu_latency.json` run. As a result, `full_v5` (`≤ 2,049 mJ` < `65 W × 33.71 ms = 2,191 mJ` and < `65 W × 32.08 ms = 2,085 mJ`) and `SLAMSS-IFS` (`≤ 207,124 mJ` < `65 W × 3,397.8 ms = 220,857 mJ` and < `65 W × 3,230.8 ms = 210,002 mJ`) strictly violate the upper-bound inequality. Desktop 65 W TDP is also physically uninformative for smartwatch/phone battery budgets.
- **Action:** **Delete the `65W TDP Bound (4T)` column** from Table 8 and retain a single sentence noting Linux RAPL was unreadable without root (`CVE-2020-8694`), so energy was not directly measured.

### [ACT-02] Calibrate Three Overstated Validation Claims (NI, Selection Bias, Target Hardware)
- **Scope:** Executive Box (Lines 42–43), Table 1 (Line 65), Table 3 (Lines 152–163), Section 6 (Line 291).
- **Finding:**
  1. **Non-Inferiority:** Line 42 claims `"Non-Inferiority & INT8 Validated"`, but Table 3's 8 one-sided NI tests are post-hoc, clinically unjustified engineering margins, and **unadjusted for multiplicity** (even 2-test Holm pushes `W100` at `-1.50 pp` from `p_boot = 0.0175` to `0.0350 > 0.025`, FAIL; `p1_100k` fails `-1.50 pp` at `0.0351`).
  2. **Selection Bias:** Line 65 calls sequential BIDSleep selection `"mild post-selection optimism"`, yet Line 41 proves the `+1.89 pp` BIDSleep recipe gain vanishes to `-0.01 pp` on unbiased SleepAccel (`n=25` ens)—material internal-to-external optimism, not mild.
  3. **Target Hardware:** Lines 43 and 291 call a smartwatch SoC / paired smartphone `"validated target hardware"`, despite zero ARM SoC benchmarks (all timings are desktop x86_64 Ryzen 7 7700) and no disclosure that bidirectional full-night GRU inference restricts deployment to offline post-sleep batching.
- **Action:** Change Line 42 to `"Exploratory Non-Inferiority (post-hoc, unadjusted for multiplicity)"`; change Line 65 `"mild"` → `"material"`; change Lines 43/291 `"validated target hardware"` → `"intended deployment tier (smartwatch SoC or paired smartphone; profiled on x86_64 host CPU, unbenchmarked on ARM SoC; offline full-night inference due to bidirectionality)"`.

### [ACT-03] Resolve `p1_100k` Flagship Contradiction & Add `pyramid_only` Pareto Dominance
- **Scope:** Section 2.4 (Lines 102–103), Section 5 (Lines 265, 279–280).
- **Finding:** Once 512 KB SRAM MCU limits are disclaimed, crowning `p1_100k` (`98.9k`) as `"Selected Compact Pareto Model"` contradicts its own metrics: it fails `-1.50 pp` NI, ranks **last** among all deep models on unbiased SleepAccel (`62.51%` on both `n=25` and `N=31`), is slower than `full_v5` (`38.39 ms` vs. `32.08 ms` 4T FP32), and saves only `~128–178 KiB` of Flash. Meanwhile, `pyramid_only` (`182.5k`, `66.92%` BIDSleep, `63.96%` SleepAccel $n=25$) strictly dominates `full_v5` (`190.8k`) on both datasets while matching its `37.5%` GRU step reduction, yet is omitted from the Section 5 Pareto discussion.
- **Action:** Reframe `p1_100k` as the **empirical lower-bound capacity knee** (minimum width before monotonic degradation); add 1 sentence in Section 5 stating `pyramid_only` dominates `full_v5` (and `P190` is dominated by `p1_100k`/`W100`) and noting the YAGNI finding that `FiLM` (`-0.01 pp`) and `metadata` (`-0.04 pp`) add zero measurable gain.

### [ACT-04] Disclose 15-Model Ensemble vs. Single-Model Footprint Mismatch (`15×` Scaling)
- **Scope:** Tables 4–6 (Lines 177–237) vs. Table 8 (Lines 295–312).
- **Finding:** All external per-stage metrics, confusion matrices, and Bland–Altman results use a **15-checkpoint probability ensemble** (`+1.63–1.73 pp` over single model), whereas Table 8 profiles a **single checkpoint** (`1×`). Deploying the clinically evaluated ensemble requires `15×` storage and latency (`~3.15–5.88 MiB` `.pt`, `~0.5–0.7 s`/night).
- **Action:** Explicitly state in Section 6 / Table 8 caption that profiled storage/latency reflect a single checkpoint (`1×`), whereas deploying the 15-model external ensemble scales weight storage and latency by `15×` (with single-model external Macro-F1 reported in Table 2).

### [ACT-05] Close Table 6 Bland–Altman Omissions & Statistical Caveats
- **Scope:** Section 4.1 (Line 173), Section 4.3 / Table 6 (Lines 217–237).
- **Finding:** Section 4.1 cites `"compensatory Deep/REM over-estimation"` and `"-58.5 to -76.7 min"` Light under-estimation (`Model A` actually reaches `-77.2 min`), yet Table 6 omits `Deep Dur` and `REM Dur` (`+38.4 min` Deep, `+50.9 min` REM on SleepAccel `p1_100k`). Table 6 also omits the bias sign (`Bias = Pred − Ref`), leaves `TST/SOL/WASO/SE` unexpanded, omits non-normality/proportional-bias flags recorded in `reconciliation_metrics.json`, and does not disclose that BIDSleep LoAs are participant-averaged across 3–7 nights (narrower than single-night clinical LoAs).
- **Action:** Add `Deep Dur` and `REM Dur` (already in `reconciliation.md`) to Table 6 or a companion row/sentence; fix `-76.7` → `-77.2 min` (or specify "across the 3 tabulated models"); define `Bias = Pred − Ref` and expand `TST/SOL/WASO/SE`; add a 1-sentence caveat on non-normality/proportional bias, multi-night participant-averaging shrinkage, and clinical non-viability of uncalibrated zero-shot stage durations.

### [ACT-06] Define Load-Bearing Protocol Terms (`EXP-031-A1` vs. `Model A` Recipe, `GATE_tau`, `em_off`, `Single/Ens`)
- **Scope:** Executive Box (Line 41), Table 1 (Line 65), Section 2.1 (Line 76), Table 2 (Lines 133–145).
- **Finding:** A reader without repo context cannot interpret the `+1.89 pp` `W100` vs. `Model A` comparison or external evaluation because `older fixed-step recipe`, `EXP-031-A1 recipe`, `GATE_tau`, `em_off`, and `Single` vs. `Ensemble` are never defined. Also Line 48 calls 22,633 SleepAccel epochs `"masked"` while Line 61 calls them `"valid"`.
- **Action:** Add a compact 3–4 sentence protocol gloss in Section 1/2 defining those four terms (plus noting modality ablations use input zero-masking and `L=60/600` are retrained from scratch) and fix `masked` → `valid` on Line 48.

---

## 🟡 Majors (High-Leverage Fixes)

### [ACT-07] Fix Double-Rounding Contradictions & Table 2 `GBDT` Row Schema
- **Scope:** Table 2 (Line 141), Table 4 (Lines 186, 190), Table 5 (Lines 206, 210), Table 6 (Line 233).
- **Action:**
  - Fix 4 double-rounding errors from raw JSON floats: Table 5 L206 `BIDSleep p1_100k` Deep `68.9` → **`68.8`**; Table 5 L210 `SleepAccel W100` REM `90.0` → **`89.9`** and Light→REM `22.6` → **`22.5`**; Table 2 L141 `GBDT` BIDSleep $\kappa$ `0.315` → **`0.314`**; Table 6 L233 `SleepAccel SLAMSS-IFS` WASO upper LoA `+14.4` → **`+14.3`**.
  - Populate Table 2 `GBDT` row with its verified `[95% CI]` and `Acc / κ` from `part2_task7_classical_gbm.json`: `n=25` Single `45.67% [41.77, 49.14]`, `n=25` Ens `46.20% [41.99, 49.94]`, `n=25` Ens Acc/$\kappa$ `50.82% / 0.299`, `N=31` Ens `46.49% [42.40, 50.27]`.

### [ACT-08] Fix Stale Recurrent Wall-Time Share (`64–87%`) & Mixed-INT8 Framing
- **Scope:** Executive Box (Line 42), Section 3 (Line 167), Section 6 (Lines 291–293), Table 8 (Lines 300–311).
- **Action:**
  - Update Line 293 recurrent share `64--87%` → **`72--87% at 4T (47--70% at 1T)`** across compact models (from warm-boosted `reconciliation_metrics.json`).
  - Align INT8 drift bounds: Line 42 `0.02 pp` → **`0.03 pp`** (covering `P190`'s `+0.0232 pp`), and add single-model SleepAccel drift (`-0.0699 pp` on `W100`, `|Δκ| ≤ 0.00111`) to Line 167 so `0.07 pp` is backed by body text.
  - Relabel Table 8 `Raw INT8` → **`Mixed FP32/INT8 (KiB)`**, noting `quantize_dynamic` leaves `Conv1d` in FP32 (`29.5%` of `p1_100k` vs. `91.3%` of `SLAMSS-IFS`, whose all-INT8 theoretical size is `5,337.7 KiB`) and that `SLAMSS-IFS` INT8 accuracy was not evaluated.

### [ACT-09] Unpack Merged Rows in Table 7 & Clean Table 3 NI Columns
- **Scope:** Table 3 (Lines 158–159), Table 7 (Lines 272–286).
- **Action:** Split Table 7's 3 crammed dual-variant rows (`W050 / W_50k`, `IHR only / ACC only`, `L=60 / L=600`) into individual rows with uniform `Params`, `BIDSleep F1 ± SD`, `Δ (pp)`, and 2-decimal SleepAccel `(S/E)`. In Table 3, replace NI `PASS/PASS` on `W100 vs. Model A` and `full_v5 vs. P190` with `—` (superiority/ablation controls, not NI tests) and specify the `Holm p (2s)` base test (two-sided Wilcoxon, $m=4$) and bootstrap seed (`42`).

### [ACT-10] Soften Causal & Mechanistic Overstatements (Section 4.1 & Section 6)
- **Scope:** Section 4.1 (Line 173), Section 6 (Line 293).
- **Action:** Replace `"directly drives"` / `"uniform"` on Line 173 with `"is consistent with (alongside home-vs-lab first-night, hardware/IHR-pipeline, and demographic confounds)"` / `"consistent"`; replace `"Mechanistically Resolved"` / `"slightly"` on Line 293 with `"Latency Behavior Analysis"` and drop `"slightly"`.

### [ACT-11] Remove Redundant Architecture Diagrams (Figs 4 & 5) & Add Missing `\label`/`\ref`
- **Scope:** Section 2 (Figures 1, 4, 5 at Lines 78–118), all 8 tables & 9 figures, Line 94.
- **Action:** Delete redundant Figs 4 (`p1_100k`) and 5 (`P190`)—identical dual-stream CNN-BiGRU topology to Fig 1—retaining their width parameters in prose/Table 2. Add `\label`/`\ref` to all tables, figures, and Section 5 (fixing hardcoded `Section~5` on L94), and relax rigid `[H]` → `[htbp]` where appropriate.

### [ACT-12] Clarify Pooled vs. Subject-Averaged Per-Stage Metrics & `NaN` Deep Sensitivity
- **Scope:** Table 2 vs. Table 4 (Lines 133–140, 177–195), Captions of Tables 4–6 & Figs 7–9.
- **Action:** Note in Table 4 caption that per-stage metrics are epoch-pooled (hence mean F1 differs from Table 2 subject-averaged Macro-F1) and disclose that subject-level SleepAccel Deep sensitivity is undefined (`NaN`) on subject(s) with zero true Deep epochs. List plotted models (`W100` and `p1_100k`) in captions of Figures 7–9 and note why Tables 4–6 show the 3-model subset (`p1_100k`, `W100`, `SLAMSS-IFS`).

### [ACT-13] Add Brief Closing Summary & Artifact/Script Pointers
- **Scope:** Header (Lines 35–36), End of Document (Line 312).
- **Action:** Add a concise 3–4 bullet **Summary & Open Limitations** block after Table 8 (preventing the abrupt ending) plus a 2-line **Reproducibility Pointers** note citing the script filenames (`run_part1_eval.py`, `run_reconciliation_pass.py`, `scripts/verify_manuscript_numbers.py`), JSON paths, `review_package/fold_manifests.csv`, and `numpy`/`scipy`/`scikit-learn` versions.

### [ACT-14] Fix Minor Factual Inaccuracies (`Bidslab34` & `full_v5` `fusion` Params)
- **Scope:** Section 2.2–2.3 (Lines 85, 94), Section 3 (Line 166).
- **Action:** Qualify Line 166 (`Bidslab34` is 3rd-worst in 4/6 models; `Model A`: `Bidslab65` `50.3%`, `SLAMSS-IFS`: `Bidslab44` `54.7%`); note `SLAMSS-IFS` `teacher_forcing_ratio = 0.0` holds at both training and inference (L85); split `full_v5` `fusion 18,720` into `fusion_proj 18,528 + LayerNorm 192` (L94); specify `84.9% of total params` (L85).

---

## 🟢 Nits (Low-Cost Polish)

- **[ACT-15] Neutralize Audit-Changelog Meta-Language:** Replace `Concession:` / `We explicitly concede` with neutral scientific phrasing (`Selection-Bias Note:`); replace `100% Zero-Shot` with `Strict Zero-Shot`; reframe `tracemalloc` positively.
- **[ACT-16] Add 1-Sentence Sequential CNN Encoding Note:** Note from `edge_claim.md` §1 that running the 1D-CNN epoch-by-epoch cuts scratchpad RAM from `6.59 MiB` to `~5.6 KiB`/epoch + `~356 KiB` GRU buffer.
- **[ACT-17] Typographic & Unit Consistency:** Standardize `\texttt{...}` for all model IDs, `KiB` vs. `KB`, `30-s` vs. `thirty-second`, `10~h` vs. `10-hour`, `65~W` vs. `65W`, `1T`/`4T` gloss, `\texorpdfstring{\textit{SLEEP}}{SLEEP}` in L217, and uniform 2-decimal precision in Table 8 (`SLAMSS-IFS`).
- **[ACT-18] Visual Table Separators:** Add `\addlinespace` / `\midrule` between BIDSleep and SleepAccel blocks in Tables 4–6 and between ablation categories in Table 7; drop unused `\definecolor{accent}`/`subtext` (L18–19).
- **[ACT-19] Sync Stale Prose in `audit/reconciliation.md` L28 (Optional, Outside Target `.tex`):** Sync `p_boot = 0.0176/0.0365/0.0014` in `audit/reconciliation.md` L28 to `0.0175/0.0351/0.0021` (matching `reconciliation_metrics.json` and `.tex`).

---

## Traceability Matrix (Raw Stage Findings → Consolidated Action Items)

| Action ID | Priority | Source Stage Findings Mapped |
|---|---|---|
| `ACT-01` | 🔴 Blocker | S5-ZoomOut #3, S6-Comp #7, S7-Design B-4, S8-IntZoom #1, S9-Ready B1, S9-Code #1 |
| `ACT-02` | 🔴 Blocker | S5-ZoomOut #1, S7-Design B-1/B-2/M-2, S7-Style M1, S8-IntZoom #2 |
| `ACT-03` | 🔴 Blocker | S5-ZoomOut #1/#2/#6, S5-TRIZ #2, S7-Design M-1/N-3, S8-IntZoom #3, S9-Ready N1 |
| `ACT-04` | 🔴 Blocker | S5-TRIZ #1, S7-Design B-3, S8-IntZoom #4 |
| `ACT-05` | 🔴 Blocker | S5-ZoomOut #7, S6-Comp #4, S7-Design B-5, S7-Struct #5, S8-IntZoom #5, S9-Ready M2, S9-Code #5 |
| `ACT-06` | 🔴 Blocker | S5-ZoomOut #6, S6-Comp #1/#2/#3/#5, S8-IntZoom #6, S9-Ready B2/M6 |
| `ACT-07` | 🟡 Major | S5-ZoomOut #8/#10, S6-Comp #6, S7-Design N-2/N-3, S7-Struct #3, S7-Style M3/M4, S8-IntZoom #8, S9-Ready M1/M3, S9-Code #2/#3/#7 |
| `ACT-08` | 🟡 Major | S7-Design M-3/N-1, S7-Style M2, S8-IntZoom #8, S9-Ready M4/M5/M7, S9-Code #4/#6 |
| `ACT-09` | 🟡 Major | S5-ZoomOut #7/#9, S6-Comp #5/#6, S7-Struct #2, S7-Style M6, S8-IntZoom #8, S9-Ready M1/M6 |
| `ACT-10` | 🟡 Major | S7-Design M-4, S7-Style M5, S8-IntZoom #8 |
| `ACT-11` | 🟡 Major | S5-ZoomOut #5, S7-Struct #1/#4, S7-Style N3, S8-IntZoom #7/#9 |
| `ACT-12` | 🟡 Major | S6-Comp #12, S7-Design M-5, S7-Struct #5, S9-Ready M1 |
| `ACT-13` | 🟡 Major | S5-ZoomOut #4, S6-Comp #8, S8-IntZoom #10, S9-Ready B3/N4 |
| `ACT-14` | 🟡 Major | S7-Style N2, S9-Code #8/#9 |
| `ACT-15` | 🟢 Nit | S7-Style N1/N6/N7, S8-IntZoom #10 |
| `ACT-16` | 🟢 Nit | S5-TRIZ #3, S7-Design N-4 |
| `ACT-17` | 🟢 Nit | S6-Comp #10/#11, S7-Struct N1/N3/N5, S7-Style N4/N5 |
| `ACT-18` | 🟢 Nit | S7-Struct N2/N4/N5 |
| `ACT-19` | 🟢 Nit | S7-Design N-4 |

---

## Explicitly Deferred Out-of-Scope Proposals (Per Stage 8 Anti-Bloat Gate)
- New `<100k` pyramidal model training, ensemble-to-single distillation/souping, ONNX/XNNPACK static INT8 runtime export, normative Bayes prior adjustment (Stage 5 TRIZ #1–#5): valid **future work**, out of scope for this evaluation-only audit report.
- New SleepAccel paired NI CIs, non-parametric Bland–Altman recomputation, single-model Bland–Altman figures, new Pareto PNGs (Stage 5 #5, Stage 7 B-1/B-5): deferred to preserve zero-compute reconciliation scope.
