# End-to-End Project Data Flow & Dependency Map

```mermaid
flowchart TD
    subgraph RAW["1. Raw Datasets (Source of Truth #1)"]
        BRAW["BIDSleep v1.0.0 (47 subjects, 253 nights)\nhr.csv (~0.20 Hz), motion.csv (3-axis g), labels.mat (expert_label)"]
        SRAW["PhysioNet SleepAccel v1.0.0 (31 subjects, 31 nights)\nheartrate.txt (~0.20 Hz), acceleration.txt, labeled_sleep.txt"]
    end

    subgraph PREP["2. Per-Night Preprocessing & QC"]
        BPREP["BIDSleep Cache prep_57738d534b\nPer-night 1 Hz interpolation + robust IQR scaling + [-10, 10] clip\nQC >= 60% usable -> 246 usable nights (7 excluded), 203,338 valid epochs"]
        SPREP["prepare_sleepaccel.py -> EXP-027/cache/preprocessed/*.npz\nExact BIDSleep parity per-night robust scaling\nPre-locked QC (>=600 epochs & >=60% usable) -> n=25 clean / N=31 all"]
    end

    subgraph SPLIT["3. Subject-Disjoint 5-Fold Nested CV Splits"]
        MAN["review_package/fold_manifests.csv (SHA-256: 36d84020...)\nMatches EXP-014/EXP014_MANIFESTS/fold_{1..5}.json\nPer fold: ~32-33 inner_train | 5 inner_val | 9-10 outer_test"]
    end

    subgraph TRAIN["4. Training & Checkpoint Artifacts (5 Folds x 3 Seeds = 15 Ckpts)"]
        T1["Legacy-BiGRU (EXP-018): Fixed 3,200 Adam steps"]
        T2["Unified Recipe (EXP-029/030/031/034): Adam lr=1e-4, CE+0.01*RCCLoss\nEarly stop on 5 inner_val subjects (min 40, max 100, patience 25)"]
        T3["Official SLAMSS-IFS (EXP-021): 5.47M params, matched 5-fold CV\nteacher_forcing_ratio=0.0, circadian neutralized"]
        T4["GBDT-57f (EXP-034): HistGradientBoostingClassifier\n57 handcrafted epoch + centered 5m/15m features"]
    end

    subgraph EVAL["5. Independent Audit Reproduction (FINAL_AUDIT_V3/scripts/)"]
        E1["01_inventory_and_env.py -> Live param counts & environment lock"]
        E2["02_dataset_and_pipeline_audit.py -> Raw/cache/split/QC verification"]
        E3["03_reproduce_models_stats_clinical_quant.py -> 18 models FP32 + 5 models INT8\nParticipant-level bootstrap/Wilcoxon/Holm/NI/TOST/LOPO + 11 Clinical BA metrics"]
        E4["04_resource_profiling.py -> Isolated OS ru_maxrss, tensor RAM, CPU 1T/4T, GPU, RAPL probe"]
        E5["05_generate_figures.py -> 12 publication-grade figures (11_FIGURES/)"]
    end

    subgraph OUT["6. Revised Scientific Package (FINAL_AUDIT_V3/)"]
        O1["Audit Reports (00..10) + Verified CSVs"]
        O2["Supplementary Tables (12_SUPPLEMENTARY/)"]
        O3["Revised Manuscript & Claim Guardrails (13_MANUSCRIPT/)"]
    end

    BRAW --> BPREP
    SRAW --> SPREP
    BPREP --> MAN
    MAN --> T1 & T2 & T3 & T4
    T1 & T2 & T3 & T4 --> E3
    BPREP --> E2 & E3
    SPREP --> E2 & E3
    E1 & E2 & E3 & E4 --> E5 --> O1 & O2 & O3
```

## Key Dependency Boundaries

1. **Zero Upstream Mutation:** Raw BIDSleep (`v1.0.0`), cached BIDSleep (`prep_57738d534b`), raw/preprocessed SleepAccel (`v1.0.0`), locked `EXP-018`–`EXP-033` artifacts, `paper_orchestra_out/manuscript_jbhi.tex`, and `docs/verification/*` are strictly read-only inputs.
2. **Preprocessing Isolation:** Both BIDSleep and SleepAccel apply median/IQR robust scaling strictly **within each individual night**, preventing any cross-subject distribution leakage across training, validation, and test splits (at the trade-off of non-causal full-night normalization).
3. **Evaluation Separation:** Internal BIDSleep evaluation aggregates out-of-fold predictions strictly from each participant's held-out outer test fold; external SleepAccel evaluation loads all 15 BIDSleep checkpoints directly without retraining, threshold tuning, or prior-shift adaptation.
