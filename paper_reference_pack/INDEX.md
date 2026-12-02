# Paper Reference Pack (`paper_reference_pack/`)

Read-only mirror of canonical truth files, current manuscript drafts, experiment summaries, and publication figures/tables for author-led writing and review sessions.

> [!NOTE]
> All files in `paper_reference_pack/` are read-only copies (`chmod 444`). Original files remain untouched in their canonical repository locations so `scripts/verify_manuscript_numbers.py` continues to pass against live sources.

---

## `01_verified_truth/`
Canonical ground-truth numbers, claim registry, and verification gate outputs:
- `claim_registry.yaml` — Locked claim-to-evidence registry (`CLM-*` entries and provenance).
- `facts.yaml` — Canonical verified numerical facts and hardware/dataset constants.
- `verification_summary.md` — Latest output of `scripts/verify_manuscript_numbers.py` (`83/83 PASS`, `100.00%` numeric token coverage).
- `internal_id_map.md` — Mapping between internal experiment/model identifiers and manuscript terminology.

## `02_current_drafts/`
Current manuscript drafts and full technical report:
- `manuscript_jbhi.tex` — Primary IEEE JBHI LaTeX manuscript (`paper_orchestra_out/manuscript_jbhi.tex`).
- `MANUSCRIPT_DRAFT_v2.0.md` — Primary Markdown manuscript draft (`research_knowledge/updates/MANUSCRIPT_DRAFT_v2.0.md`).
- `TECHNICAL_EXPERIMENTAL_REPORT.md` — Detailed technical experimental report (`author_report_bundle/TECHNICAL_EXPERIMENTAL_REPORT.md`).

## `03_experiment_summaries/`
Core JSON/CSV summaries backing the manuscript numbers and splits:
- `architecture_specs.json` — Exact parameter counts and layer breakdowns (`author_report_bundle/data/architecture_specs.json`).
- `W100_retrained_summary.json` — `W100` (`163,940` params) retrained recipe summary (`experiments/EXP-031/W100_retrained_summary.json`).
- `exp031_confirmatory_summary.json` — EXP-031 width sweep confirmatory summary (`experiments/EXP-031/exp031_confirmatory_summary.json`).
- `full_v5_summary.json` & `full_v5_bidsleep_paired_stats.json` — EXP-029 `full_v5` summary and paired stats (`experiments/EXP-029/`, included in place of a single `exp029_summary.json`, which does not exist on disk).
- `exp027_summary.json` — External zero-shot SleepAccel validation summary (`experiments/EXP-027/exp027_summary.json`).
- `interleaved_cpu_latency_fp32_4t_rerun.json` — Re-run 4-thread FP32 interleaved CPU latency (`docs/verification/interleaved_cpu_latency_fp32_4t_rerun.json`).
- `interleaved_cpu_latency.json` — Full interleaved round-robin CPU latency benchmark (`experiments/EXP-031/interleaved_cpu_latency.json`).
- `fold_manifests.csv` — 5-fold subject split manifest (`review_package/fold_manifests.csv`).

## `04_figures_and_tables/`
Publication-ready figures and CSV data tables from `author_report_bundle/`:
- Architecture diagrams: `fig1a_model_a.png`, `fig1b_official_slamss_ifs.png`, `fig1c_full_v5.png`, `fig1d_p1_100k.png`, `fig1e_p190.png`, `fig1_baseline_vs_proposed_architectures.pdf`
- Results & dataset figures: `fig2_dataset_and_splits.pdf`, `fig3_confusion_matrices.pdf`, `fig4_latency_memory_pareto.pdf`
- Tables (`*.csv`): `table1_dataset_splits.csv`, `table2_architecture_layer_breakdown.csv`, `table2b_exact_math_and_layers.csv`, `table3_bidsleep_master_comparison.csv`, `table4_exp031_width_sweep.csv`, `table5_sleepaccel_zeroshot.csv`, `table6_sleepaccel_bland_altman.csv`, `table7_personalization_k_curve.csv`, `table7b_exp020_gate_tau_comparison.csv`, `table8_edge_int8_latency_memory.csv`
