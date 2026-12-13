# Exact Reproduction Commands

All commands are executed from the repository root:
```bash
cd "/home/rj2826/ai-research/sleep/02. A Multi-Night Instantaneous Heart Rate and Accelerometry Dataset with EEG Sleep Stage Labels"
```

## 1. End-to-End Independent Audit Reproduction (`FINAL_AUDIT_V3`)

```bash
# Phase 1: Project inventory, live model parameter counts & environment verification
.venv/bin/python FINAL_AUDIT_V3/scripts/01_inventory_and_env.py

# Phase 2/6: Independent raw BIDSleep, cache, SleepAccel, and 5-fold split integrity audit
.venv/bin/python FINAL_AUDIT_V3/scripts/02_dataset_and_pipeline_audit.py

# Phase 2/3/5/6/7: Independent 18-model FP32 & 5-model Dynamic INT8 evaluation,
# paired statistics (Superiority, Post-Hoc NI/TOST, LOPO), external SleepAccel,
# and 11-metric Bland-Altman clinical agreement
.venv/bin/python FINAL_AUDIT_V3/scripts/03_reproduce_models_stats_clinical_quant.py

# Phase 5: Independent SLAMSS-IFS 15-checkpoint Dynamic INT8 evaluation (8 spawn workers)
.venv/bin/python experiments/EXP-034_professor_audit/run_slamss_int8_eval.py

# Phase 5: Isolated memory, CPU (1T/4T, FP32/INT8, B=1/4, L=1/1200), GPU, and RAPL probes
.venv/bin/python FINAL_AUDIT_V3/scripts/04_resource_profiling.py

# Phase 8: Generate all 12 publication figures directly from verified CSV/JSON outputs
.venv/bin/python FINAL_AUDIT_V3/scripts/05_generate_figures.py
```

## 2. Locked Manuscript Verification Gate

```bash
# Verify zero drift on locked EXP-018..EXP-033 claims (must pass 83/83)
.venv/bin/python scripts/verify_manuscript_numbers.py
```

## 3. Original Training Commands (Reference Only — Checkpoints Already Archived)

```bash
# External SleepAccel download & BIDSleep-parity preprocessing
.venv/bin/python experiments/EXP-027/prepare_sleepaccel.py

# Official SLAMSS-IFS 5-fold x 3-seed matched training (EXP-021)
.venv/bin/python experiments/EXP-021/run_tsk08_slamss_matched.py --device cuda:0

# Compact-BiGRU (p1_100k) capacity sweep (EXP-030)
.venv/bin/python experiments/EXP-030/run_exp030_pareto_sweep.py --arm p1_100k --device cuda:0

# Pyramid-BiGRU / FiLM-BiGRU / Pyramid-Only-BiGRU (EXP-029)
.venv/bin/python experiments/EXP-029/run_exp029_cv.py --arm full_v5 --device cuda:0

# Baseline-BiGRU (W100), BiGRU-43k (W050), Parameter-Matched-BiGRU (P190) (EXP-031)
.venv/bin/python experiments/EXP-031/run_exp031_width_sweep.py --device cuda:0

# Lower-bound capacity (10k/25k/50k), modality & context ablations (EXP-034)
.venv/bin/python experiments/EXP-034_professor_audit/run_part2_train.py --arm W_10k --device cuda:0
```
