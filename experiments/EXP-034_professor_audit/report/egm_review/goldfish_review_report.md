# Goldfish Annotated Review Report (Resolved)
**Status:** `resolved`  
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (`1–314`)  
**Source Findings:** `experiments/EXP-034_professor_audit/report/consolidated_review_report.md` (`ACT-01`–`ACT-19`)

## Resolution Summary
- **Accepted & Applied (`PROPOSE FIX`):** `17` items (`ACT-01`–`ACT-10`, `ACT-11` [cross-refs/floats only, keeping Figs 4 & 5 per locked user decision], `ACT-12`–`ACT-19`)
- **Contested / Deferred (`CONTEST` — Scope Creep per User Locked Decisions):**
  1. Training a new `<100k` pyramidal model, ensemble distillation/souping, or normative Bayes logit adjustment (deferred as out-of-scope R&D).
  2. Computing new external SleepAccel paired NI/equivalence CIs or non-parametric Bland–Altman LoAs (deferred to preserve zero-compute reconciliation scope).
  3. Deleting Figures 4 & 5 (`p1_100k` and `P190` architecture diagrams — retained per locked user decision).
  4. Adding a full 57-feature GBDT list, full hyperparameter tables, or restructuring into Abstract + Appendix (deferred as inappropriate bloat for this concise advisor report).
- **Escalated:** `0`
- **Remaining Unaddressed Blockers/Majors:** `0`

## Item-by-Item Resolution Log

| Action ID | Priority | Decision | Applied Edit |
|---|---|---|---|
| `ACT-01` | 🔴 Blocker | **APPLIED** | Deleted stale `65W TDP Bound (4T)` column from Table~\ref{tab:edge}; retained 1-sentence RAPL `PermissionError` (CVE-2020-8694) note. |
| `ACT-02` | 🔴 Blocker | **APPLIED** | Calibrated NI headline to `"Exploratory Non-Inferiority (post-hoc, unadjusted for multiplicity)"`, `"mild"` → `"material"` optimism, and `"validated target hardware"` → `"intended deployment tier (profiled on x86_64 host CPU, unbenchmarked on ARM SoC; offline full-night inference due to bidirectionality)"`. |
| `ACT-03` | 🔴 Blocker | **APPLIED** | Reframed `p1_100k` as empirical lower-bound capacity knee; documented `pyramid_only` dominance over `full_v5` (`P190` dominated by `p1_100k`/`W100`) and zero-gain `FiLM`/`metadata`. |
| `ACT-04` | 🔴 Blocker | **APPLIED** | Explicitly stated Table~\ref{tab:edge} profiles `1×` single checkpoint while 15-model external ensembles scale compact storage/latency by `15×` (`~3.08–5.92 MiB` `.pt`, `~0.51–0.68 s`/night at 4T INT8). |
| `ACT-05` | 🔴 Blocker | **APPLIED** | Added `Deep Dur (min)` and `REM Dur (min)` to Table~\ref{tab:ba}, fixed Light-duration range to `-58.5 to -77.2 min`, defined `Bias = Pred - Ref`, expanded `TST/SOL/WASO/SE`, added non-normality/proportional-bias/multi-night-shrinkage/clinical-non-viability caveat. |
| `ACT-06` | 🔴 Blocker | **APPLIED** | Added 3-sentence Protocol Gloss defining `EXP-031-A1` vs. `Model A` recipe, `GATE_tau`, `em_off`, and `Single` vs. `Ensemble`; fixed `22,633 masked epochs` → `22,633 valid epochs`; noted modality zero-masking and `L=60/600` retraining. |
| `ACT-07` | 🟡 Major | **APPLIED** | Populated `GBDT` `[95% CI]` and `Acc / κ` (`50.82% / 0.299`) in Table~\ref{tab:main_perf}; fixed all 5 double-rounding errors (`GBDT` BIDSleep $\kappa$ `0.314`, Table~\ref{tab:cm} `68.8`/`89.9`/`22.5`, Table~\ref{tab:ba} WASO upper LoA `+14.3`). |
| `ACT-08` | 🟡 Major | **APPLIED** | Updated recurrent share to `47--70%` (1T) / `72--87%` (4T); aligned INT8 summary to `0.03 pp` BIDSleep / `0.07 pp` SleepAccel (`|Δκ| ≤ 0.0012`, noting single-model `W100` `-0.0699 pp`, FP32 `Conv1d`, untested `SLAMSS-IFS` INT8); relabeled Table~\ref{tab:edge} `Mixed FP32/INT8`. |
| `ACT-09` | 🟡 Major | **APPLIED** | Unpacked Table~\ref{tab:ablations}'s 3 merged rows into 11 uniform rows; replaced NI cells on `W100 vs. Model A` and `full_v5 vs. P190` in Table~\ref{tab:paired_ni} with `—`. |
| `ACT-10` | 🟡 Major | **APPLIED** | Softened `"directly drives"` → `"is consistent with"` (§4.1) and `"Mechanistically Resolved"` → `"Latency Behavior Analysis"`, dropping `"slightly"` (§6). |
| `ACT-11` | 🟡 Major | **MODIFIED** | Added `\label`/`\ref` for all sections, tables, and figures; relaxed `[H]` → `[htbp]`. **Retained Figures 4 & 5** per locked user decision. |
| `ACT-12` | 🟡 Major | **APPLIED** | Noted 3-model subset, pooled vs. subject-averaged F1 distinction, `NaN` Deep sensitivity, and plotted models (`W100` & `p1_100k`) in captions of Tables~\ref{tab:perstage}--\ref{tab:ba} and Figs~\ref{fig:ba1}--\ref{fig:ba4}. |
| `ACT-13` | 🟡 Major | **APPLIED** | Added closing Section~\ref{sec:summary} (**Summary, Open Limitations, and Reproducibility Pointers**). |
| `ACT-14` | 🟡 Major | **APPLIED** | Qualified `Bidslab34` (3rd-worst in 4/6 models); noted `SLAMSS-IFS` `teacher_forcing_ratio=0.0` at train+inference and `84.9% of total params`; split `full_v5` `fusion_proj 18,528 + LayerNorm 192`. |
| `ACT-15`–`ACT-18` | 🟢 Nit | **APPLIED** | Neutralized meta-language, added sequential CNN scratchpad note, standardized typography/units/2-decimal Table~\ref{tab:edge}, added `\addlinespace` separators, removed unused `\definecolor`, fixed `\texorpdfstring{\textit{SLEEP}}{SLEEP}`. |
| `ACT-19` | 🟢 Nit | **APPLIED** | Synced `audit/reconciliation.md` L28 prose `p_boot` values to `0.0175 / 0.0351 / 0.0021`. |
