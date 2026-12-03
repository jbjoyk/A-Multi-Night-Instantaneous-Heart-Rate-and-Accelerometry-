# Stage 9 — Implementation & Technical Reproducibility Readiness Report (`egm-implementation-readiness`, `egm-codebase-details`)
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (lines 1–314)

## Part A: Reproducibility Readiness (`egm-implementation-readiness`)
**Verdict:** NOT READY FOR INDEPENDENT REPRODUCTION (3 Blockers, 7 Majors, 4 Nits).

### Blockers
- **B1. Arithmetic Contradiction in Table 8 (`65W TDP Bound (4T)` vs. Reconciled 4T Latencies)** (L300–312): `full_v5` (`65 × 33.71 = 2,191 mJ` vs. `≤ 2,049 mJ`) and `SLAMSS-IFS` (`65 × 3,397.8 = 220,857 mJ` vs. `≤ 207,124 mJ`) fail the upper-bound inequality; all 5 rows disagree with `65 × t_4T`.
- **B2. Complete Omission of Training, Preprocessing, and Inference Hyperparameters** (L61–118, L267–287): Both recipes (`Model A` vs. `EXP-031-A1`), `GATE_tau`, `em_off`, 5 metadata features, IHR/ACC normalization, `L=1200/stride 600` stitching, QC criterion, CNN layer specs, capacity sweep widths (`W_10k`..`W_50k`), GBDT hyperparameters/57 features, and Single vs. Ensemble definitions are omitted.
- **B3. Missing Script, Artifact, and Split Provenance Pointers** (L35–36, L48, L80–116, L241–259): Missing script names, JSON paths, split manifest path, 6 excluded SleepAccel subject IDs, compile directory assumption, and `numpy`/`scipy`/`scikit-learn` versions.

### Majors
- **M1.** Unstated statistical test specs (`Holm p` base test & family size, bootstrap type/seed, subject-avg vs. pooled `Acc/κ`, `NaN` Deep-sensitivity handling on zero-Deep subjects, `GBDT` row format/blank `Acc/κ`, Table 7 Wilcoxon sidedness).
- **M2.** Unspecified clinical sleep-summary definitions (`SOL`, `WASO`, `SE`, `REM Lat`, `Deep%`/`REM%`), Bias sign (`Pred − Ref`), BIDSleep multi-night aggregation (`N=47` participant-averaged vs. mixed-effects), and omitted normality/proportional-bias flags.
- **M3.** Double-rounding contradiction between Table 4 & Table 5 (`68.8`/`68.9`, `89.9`/`90.0`) and unstated BIDSleep 3-seed pooling unit.
- **M4.** Stale `recurrent_share_pct` (`64--87%` vs. reconciled `71.8%–86.9%` 4T / `46.8%–69.9%` 1T).
- **M5.** Missing hardware profiling & memory accounting protocol details (warmup/repeats, `fbgemm`, `torch.qint8`, Mixed-INT8 byte formula, `Batched Act Peak` & `OS RSS Δ` precision, `MMACs` tool).
- **M6.** Ambiguous modality/context ablation setup (zero-masking vs. stream removal; `L=60/600` retrain vs. zero-shot) and merged rows in Table 7.
- **M7.** Unsubstantiated `0.07 pp` INT8 drift claim between L42 and L167 (omits single-model SleepAccel `-0.0699 pp` and why `Model A`/`SLAMSS-IFS` are excluded).

### Nits
- **N1.** Formal Pareto inequality and `P190`/`full_v5` dominance omitted from Section 5 prose.
- **N2.** Missing external parity test (`W100 vs. SLAMSS-IFS`, `+0.14 pp`, `p=0.9578`) in Section 3.
- **N3.** Worst-case subject aggregation unit unstated (L166).
- **N4.** Secondary library versions (`numpy`, `scipy`, `scikit-learn`) missing from L36.

---

## Part B: Pedantic Codebase Fidelity Audit (`egm-codebase-details`)

### Blocker
1. **Arithmetically Self-Contradictory `65W TDP Bound (4T)` Column in Table 8** (L302–308): Computed from older `EXP-031/interleaved_cpu_latency.json` (`run_part1_edge_profile.py` L291–309) rather than the warm-boosted `reconciliation_metrics.json` latencies tabulated beside it (`full_v5` `2,049` vs. `2,191 mJ`; `SLAMSS-IFS` `207,124` vs. `220,857 mJ`).

### Majors
2. **Double-Rounding Errors Causing Internal Contradictions:**
   - Table 5 L206 (`BIDSleep p1_100k` Deep diag): `68.9` vs. raw `68.8473%` → **`68.8`** (matches Table 4).
   - Table 5 L210 (`SleepAccel W100` REM diag): `90.0` vs. raw `89.9461%` → **`89.9`** (matches Table 4).
   - Table 5 L210 (`SleepAccel W100` Light→REM): `22.6` vs. raw `2947/13069 = 22.5495%` → **`22.5`**.
   - Table 2 L141 (`GBDT` BIDSleep $\kappa$): `0.315` vs. raw `0.314476` → **`0.314`**.
3. **Table 2 `GBDT` Row Substitutes `± SD` for Available `[95% CI]` and Leaves Available `Acc / κ` Blank**: Exact values exist in `part2_task7_classical_gbm.json`: `n=25` Single `45.67% [41.77, 49.14]`, `n=25` Ens `46.20% [41.99, 49.94]`, `n=25` Ens Acc/κ `50.82% / 0.299`, `N=31` Ens `46.49% [42.40, 50.27]`.
4. **Stale Recurrent Wall-Time Share (`64–87%`)** (L293): From discarded powersave run; reconciled warm-boosted 4T share is **`71.8%–86.9%`** (`46.8%–69.9%` at 1T).
5. **Understated SleepAccel Light-Duration Under-Estimation Range** (L173): States `-58.5 to -76.7 min` across all architectures, but `Model A` reaches **`-77.2 min`**.
6. **Dynamic INT8 Bounds & Omitted Single-Model Drifts** (L42, L167): `P190` BIDSleep `+0.0232 pp > 0.02 pp`; L167 omits single-model SleepAccel drifts (`W100` `-0.0699 pp`, `p=0.0010`, `Δκ = -0.00111 > 0.0011`; `P190` `-0.0514 / -0.0569 pp`, `p ≤ 0.0004`).

### Nits
7. **Table 6 `SleepAccel SLAMSS-IFS` WASO Upper LoA** (L233): Reports `+14.4` vs. raw `14.34886` → **`+14.3`**.
8. **Over-Generalized `Bidslab34` 3rd-Worst Claim** (L166): `Bidslab34` is 3rd-worst in 4/6 models (`Model A`: `Bidslab65` `50.3%`; `SLAMSS-IFS`: `Bidslab44` `54.7%`).
9. **Layer-Breakdown Bundling (`full_v5` `fusion 18,720` bundles `18,528 + 192` `temp_norm`) & `SLAMSS-IFS` `teacher_forcing_ratio = 0.0` applies at both training and inference** (L85, L94).

### Verified Clean
All 9 figure paths, all 7 parameter counts (`163,940`, `5,465,768`, `190,788`, `98,940`, `190,940`, `172,260`, `182,468`), `55.24×` compression ratio, cohort/epoch counts (`253`, `246`, `203,338`, `610,014`, `22,633`), stage mixes, deep-model Table 2 CIs/Acc/κ, Table 3 NI `p_boot`, Table 7 ablations, and Table 8 Flash/RAM/1T/4T latencies match the authoritative JSONs and Python source files.
