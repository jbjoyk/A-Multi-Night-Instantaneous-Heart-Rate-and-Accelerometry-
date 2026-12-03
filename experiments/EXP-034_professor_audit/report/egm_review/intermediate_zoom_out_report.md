# Stage 8 — Intermediate Zoom Out Report (`egm-zoom-out`)
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (lines 1–314)

**Verdict:** Stages 5–7 surfaced **5 genuine Blockers** (mathematical errors, overstated claims, and evaluation-vs-deployment mismatches) alongside **significant scope creep**—treating a concise, evaluation-only advisor reconciliation report (314 lines) as if it were a standalone journal submission or a new R&D phase. Applying the minimal remediation set below resolves every Blocker and high-leverage Major in pure LaTeX edits with **zero new experiments, zero new statistics, and zero figure regeneration**.

---

## Prioritized Findings (Minimal Fix vs. Over-Engineered Proposals)

### Blockers
1. **Mathematically Invalid `65W TDP Bound (4T)` Column in Table 8** (L291–312): `full_v5` (`≤ 2,049 mJ` < `65 W × 32.08 ms = 2,085 mJ`) and `SLAMSS-IFS` (`≤ 207,124 mJ` < `65 W × 3,230.8 ms = 210,002 mJ`) violate the upper-bound definition due to stale latencies, and desktop 65 W TDP bounds are meaningless for a smartwatch/phone target. **Minimal Edit:** Delete the `65W TDP Bound (4T)` column; keep one sentence noting RAPL was blocked (CVE-2020-8694).
2. **Overstated Statistical & Hardware Validation Claims** (L42–43, L65, L152–163, L291): Calibrate three claims directly in place: `"Exploratory Non-Inferiority (unadjusted for multiplicity)"`, `"material internal-to-external optimism"`, and `"intended deployment tier (profiled on x86_64 host CPU; unbenchmarked on ARM SoC)"` + offline full-night bidirectionality note. **Reject** Stage 7 B-1's request to compute new external SleepAccel paired NI/equivalence CIs.
3. **Flagship Selection Contradiction (`p1_100k`) & Incomplete Pareto Frontier (`pyramid_only` Omitted)** (L102–103, L265, L279–280): Reframe `p1_100k` as the empirical lower-bound capacity knee (not sole flagship); add one sentence acknowledging `pyramid_only` dominates `full_v5` (`P190` dominated by `p1_100k`/`W100`) and `FiLM`/`metadata` are removable zero-gain complexity. **Reject** Stage 5B #2's proposal to train a new `<100k` pyramidal model.
4. **15-Model Ensemble vs. Single-Model Footprint Mismatch** (Tables 4–6 vs. Table 8): Add one sentence in Section 6 / Table 8 stating profiling reflects a single checkpoint (`1×`) while external ensemble evaluation scales storage/latency by `15×` (`~3.15–5.88 MiB` `.pt`, `~0.5–0.7 s`/night). **Reject** distillation/souping and new single-model Bland–Altman plots.
5. **Table 6 Omissions & Bland–Altman Statistical Caveats** (L173, L217–237): Add `Deep Dur` and `REM Dur` from `reconciliation.md`, state `Bias = Pred − Ref`, expand `TST/SOL/WASO/SE`, and add a 1-sentence caveat on non-normality/proportional bias and multi-night participant-averaging shrinkage. **Reject** recomputing non-parametric LoAs.

### Majors
6. **Undefined Load-Bearing Protocol Terms** (L41, L48, L65, L76, L133–145): Add a 3–4 sentence gloss defining `EXP-031-A1` vs. `Model A` recipe, `GATE_tau`, `em_off`, and `Single/Ens`; fix `masked` → `valid` (L48). **Reject** full 57-feature lists, full hyperparameter tables, and expanding standard acronyms.
7. **Redundant Architecture Figures (Figs 1, 4, 5)** (L78–118): Keep Figs 1–3; delete redundant Figs 4 & 5 and note `d_enc`/`hidden` widths in prose/Table 2. **Reject** creating new parameterized/Pareto PNGs.
8. **Table & Number Consistency Fixes** (L42/L167, L141, L158–159, L173, L186–210, L278–283, L293): Fix INT8 summary (`0.02` → `0.03 pp`, note FP32 `Conv1d`, untested `SLAMSS-IFS` INT8); fill/footnote Table 2 `GBDT` row; replace NI cells on superiority/ablation rows in Table 3 with `—`; fix Table 4/5 rounding (`68.8`, `89.9`, `22.5`) and `GBDT` $\kappa$ (`0.314`); fix L293 recurrent share (`47–70%` 1T / `72–87%` 4T); soften L173 `"directly drives"` → `"is consistent with"`; unpack Table 7's 3 merged rows.

### Nits
9. Add `\label`/`\ref` for Section 5 (L94) and relax `[H]` → `[htbp]` where needed.
10. Add a 3-bullet closing "Summary & Open Limitations" block; trim defensive meta-language (`We explicitly concede`).
