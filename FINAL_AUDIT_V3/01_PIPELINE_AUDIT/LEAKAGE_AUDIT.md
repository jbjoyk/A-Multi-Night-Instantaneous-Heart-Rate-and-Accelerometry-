# Data Leakage & Boundary Integrity Audit

Every stage of the pipeline was audited against 9 potential leakage vectors:

| # | Leakage Vector | Audit Verdict | Direct Code / Data Evidence |
|---|---|---|---|
| 1 | **Participant overlap across CV folds** | **CLEAN (0 leakage)** | `02_dataset_and_pipeline_audit.py` verified `inner_train ∩ inner_val = ∅`, `inner_train ∩ outer_test = ∅`, `inner_val ∩ outer_test = ∅` for all 5 folds, with 47/47 unique outer-test subjects (`SHA-256: 36d840207e93...`). |
| 2 | **Night overlap across splits** | **CLEAN (0 leakage)** | Nights are grouped strictly by `subject_id`; no subject's nights span multiple roles in any fold. |
| 3 | **Cross-subject normalization leakage** | **CLEAN (0 leakage)** | Both BIDSleep (`prep_57738d534b`) and SleepAccel (`prepare_sleepaccel.py` L105–109) fit median/IQR `robust_scale` strictly **within each single night**. |
| 4 | **Within-night temporal look-ahead (Non-causality)** | **PRESENT BY DESIGN (Offline Only)** | Per-night robust scaling, bidirectional GRU layers, and centered 5-min/15-min GBDT filters all inspect the entire night `[0, 30*T)`. This is NOT train-test leakage (each night is normalized independently), **but it strictly prohibits real-time causal streaming claims**. |
| 5 | **Seq2Seq label leakage (`SLAMSS-IFS`)** | **CLEAN (0 leakage)** | `official_slamss_ifs_adapter.py` L110–116 passes an all-zero `trg_zeros` tensor with `teacher_forcing_ratio=0.0` at both train and inference. |
| 6 | **Cardiac leakage into ACC-only ablation** | **CLEAN (0 leakage)** | `run_part2_train.py` L130–134 zeros BOTH `x_ihr` AND `x_meta` (removing `hr_mean`, `hr_std`, `freq`) for `Baseline-ACC-Only`. |
| 7 | **GBDT internal early-stopping split** | **MINOR PROTOCOL ASYMMETRY (No outer-test leakage)** | `run_part2_classical_gbm.py` L172 merges `inner_train + inner_val` and uses random 15% epoch-level `validation_fraction` for GBDT early stopping. `outer_test` subjects remain 100% untouched; asymmetry slightly *favors* GBDT (5 extra training subjects) yet GBDT still trails neural models by `-16.6 pp`. |
| 8 | **External test-set (`SleepAccel`) training/tuning leakage** | **CLEAN (Zero-shot at checkpoint level)** | SleepAccel is never loaded during training, checkpoint selection, or threshold tuning (`em_off` disables prior-shift adaptation). QC rule (`n=25`) was committed 95 min before first inference (`c4947de` vs. `bfdfae4`). |
| 9 | **Researcher-induced multi-experiment selection bias** | **PRESENT — MUST BE DISCLOSED** | Across `EXP-001`–`EXP-034`, BIDSleep OOF (`N=47`) was repeatedly observed across >25 experimental configurations (`EXP-001`–`EXP-012` single splits are formally SPENT; `EXP-018`–`EXP-031` iteratively selected recipe and compact widths). Furthermore, evaluating 18 models on SleepAccel creates post-hoc winner's-curse risk if an unplanned variant (`Pyramid-Only-BiGRU`) is promoted retroactively. Full forensic analysis in `03_SELECTION_BIAS/SELECTION_BIAS_REPORT.md`. |
