# Reproducibility Guide & Artifact Traceability Map

## 1. Prerequisites & Environment Setup

1. **Python Virtual Environment:** Activate or invoke `.venv/bin/python` (Python `3.14.7`, PyTorch `2.14.1+cu130`, CUDA `13.0`). Exact package pins are archived in `experiments/EXP-034_professor_audit/report/environment_lock.txt`.
2. **Datasets Required (Not Committed to Git):**
   - **BIDSleep v1.0.0 Raw:** `a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.0/` (PhysioNet DOI `10.13026/rees-1092`).
   - **BIDSleep Preprocessed Cache:** `/home/rj2826/ai-research/sleep/sleepchannelnet_v8_preprocessing_audit_work_REAL/cache/prep_57738d534b/` (`246` `.npz` files).
   - **SleepAccel v1.0.0 Raw & Preprocessed:** `data/external/sleepaccel_v1.0.0/` (downloaded via `experiments/EXP-027/prepare_sleepaccel.py`, DOI `10.13026/hmhs-py35`) → `experiments/EXP-027/cache/preprocessed/` (`31` `.npz` files).
3. **Locked 5-Fold Splits:** `review_package/fold_manifests.csv` (SHA-256 prefix `36d84020`, mirrored in `experiments/EXP-014/EXP014_MANIFESTS/fold_{1..5}.json`).
4. **Random Seeds:** All neural training, GBDT training, and cross-validation runs use deterministic seeds **`42`, `123`, `2024`** across folds **`1..5`** (`15` models per architecture). All 10,000-resample participant-level bootstrap CIs use `seed=42`.

## 2. Experiment-to-Checkpoint-to-Script Traceability Matrix

| Model (Scientific Name) | Internal ID | Training Script | Checkpoint Path Pattern (`fold={1..5}`, `seed={42,123,2024}`) |
|---|---|---|---|
| **Compact-BiGRU** | `p1_100k` | `experiments/EXP-030/run_exp030_pareto_sweep.py` | `experiments/EXP-030/checkpoints/p1_100k/p1_100k_L1200_fold{f}_seed{s}.pt` |
| **Legacy-BiGRU** | `ModelA` | `experiments/EXP-018/run_exp018_execution.py` | `experiments/EXP-018/checkpoints/modelA_L1200_fold{f}_seed{s}.pt` |
| **Baseline-BiGRU** | `W100` | `experiments/EXP-031/run_exp031_width_sweep.py` | `experiments/EXP-031/runs/W100/checkpoints/W100_L1200_fold{f}_seed{s}.pt` |
| **Pyramid-BiGRU** | `full_v5` | `experiments/EXP-029/run_exp029_cv.py` | `experiments/EXP-029/checkpoints/full_v5/full_v5_L1200_fold{f}_seed{s}.pt` |
| **Pyramid-Only-BiGRU** | `pyramid_only` | `experiments/EXP-029/run_exp029_cv.py` | `experiments/EXP-029/checkpoints/pyramid_only/pyramid_only_L1200_fold{f}_seed{s}.pt` |
| **FiLM-BiGRU** | `film_only` | `experiments/EXP-029/run_exp029_cv.py` | `experiments/EXP-029/checkpoints/film_only/film_only_L1200_fold{f}_seed{s}.pt` |
| **Parameter-Matched-BiGRU** | `P190` | `experiments/EXP-031/run_exp031_width_sweep.py` | `experiments/EXP-031/checkpoints/P190/P190_L1200_fold{f}_seed{s}.pt` |
| **SLAMSS-IFS** | `SLAMSS_IFS` | `experiments/EXP-021/run_tsk08_slamss_matched.py` | `experiments/EXP-021/checkpoints/slamss_ifs_official_L1200_fold{f}_seed{s}.pt` |
| **BiGRU-43k** | `W050` | `experiments/EXP-031/run_exp031_width_sweep.py` | `experiments/EXP-031/checkpoints/W050/W050_L1200_fold{f}_seed{s}.pt` |
| **BiGRU-10k/25k/50k, Modality & Context Ablations** | `W_10k`, `W_25k`, `W_50k`, `W100_*` | `experiments/EXP-034_professor_audit/run_part2_train.py` | `experiments/EXP-034_professor_audit/part2_runs/{arm}/checkpoints/{arm}_fold{f}_seed{s}.pt` |
| **GBDT-57f** | `HistGradientBoostingClassifier` | `experiments/EXP-034_professor_audit/run_part2_classical_gbm.py` | Refit deterministically in ~15 s (seeds `42, 123, 2024`) |
