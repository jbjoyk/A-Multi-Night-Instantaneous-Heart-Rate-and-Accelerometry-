# Stage 6 — Comprehension Test Report (`egm-comprehension`)
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (lines 1–314, read standalone with zero external context)

## What this proposes
This document presents a reconciled benchmark and audit report for compact neural network models (primarily `p1_100k` at 98,940 parameters and `W100` at 163,940 parameters, alongside `full_v5` and `P190`) performing 4-class sleep-stage classification (Wake, Light, Deep, REM) from Apple Watch instantaneous heart rate (IHR) and 3-axis accelerometry (ACC). Following advisor review, it formally drops a prior claim of external training-recipe superiority and instead frames its contribution around parameter compression (up to 55.24× vs. the 5.47M-parameter `SLAMSS-IFS` baseline), full-night 10-hour temporal context, and cross-modality transfer from dry-EEG headband labels to in-lab polysomnography. It reports paired non-inferiority testing, dynamic INT8 quantization validation, per-stage and Bland–Altman clinical agreement, capacity/modality/context ablations, and host-CPU memory/latency profiling targeting smartwatch application processors (SoCs) or paired smartphones rather than bare-metal 512 KB SRAM microcontrollers.

## How the existing system works, per this document
All evaluated neural architectures take full-night 1 Hz resampled IHR, 3-axis ACC magnitude, and 5-dimensional circadian-neutralized epoch metadata over $L=1200$ thirty-second epochs (10 hours) and output 4-class sleep-stage logits. Models are trained on the internal BIDSleep cohort (47 healthy adults, 246 usable multi-night recordings with Dreem 2 dry-EEG labels) using subject-disjoint 5-fold nested cross-validation across 3 seeds, where an inner validation loop selects early-stopping checkpoints and a `GATE_tau` parameter, and all 15 trained checkpoints are then evaluated strictly zero-shot (`em_off`) on the external PhysioNet SleepAccel cohort (25 QC-clean subjects primary, 31 all-subject sensitivity, in-lab clinical PSG labels). Existing baselines include `Model A` (163,940-parameter dual-stream 1D-CNN + 2-layer BiGRU trained with an older fixed-step recipe), `Official SLAMSS-IFS` (5,465,768-parameter multi-branch CNN + Seq2Seq GRU with Bahdanau attention), and a classical `HistGradientBoostingClassifier` (`GBDT`) trained on 57 handcrafted features.

---

## Findings

### Blockers
1. **Undefined Training Recipes (`older fixed-step recipe` vs. `EXP-031-A1 recipe`)** (Lines 41, 65, 76, 158): Central `W100` vs. `Model A` (`+1.89 pp`) comparison never defines either recipe (optimizer, LR, loss, class weights, batch size, epochs, regularization).
2. **Undefined Load-Bearing Inference/Evaluation Mechanisms (`GATE_tau`, `em_off`, `Single` vs. `Ensemble`)** (Lines 41, 65, 133–145, 274–285): None of these three mechanisms are defined anywhere in the document.

### Majors
3. **Undefined Input Features, Windowing/Stride, QC Criteria & Contradictory `masked` vs. `valid` Wording** (Lines 48, 61, 65, 73): 5 metadata features & "circadian-neutralized" undefined; scalar ACC magnitude formula unstated; `L=1200, stride 600` padding/stitching unstated; `22,633 masked epochs` (L48) contradicts `22,633 valid epochs` (L61).
4. **Unexpanded Clinical Sleep-Summary Acronyms & Missing Bias Sign Convention** (Lines 217–261): `TST`, `SOL`, `WASO`, `SE`, `REM Lat`, `Light Dur` never expanded/defined; Bias sign (`Pred − Ref`) unstated in Table 6.
5. **Undefined Ablation Variants, Identical Parameter Counts & Ambiguous Cell Formatting in Table 7** (Lines 267–287): `W_10k`/`W_25k`/`W050`/`W_50k` widths unstated; why `IHR only`/`ACC only`/`no metadata` keep `163,940` params unstated; `L=60`/`L=600` retrain vs. eval unstated; mixed delimiters (`/` vs. `|` vs. `--`) and dropped SDs.
6. **Table 2 & Table 3 Statistical Method Gaps** (Lines 122–163): `GBDT` row puts `± SD` into `[95% CI]` columns and leaves `Acc / κ` blank; Table 2 CI method & `Acc / κ` aggregation unstated; Table 3 `Holm p (2s)` base test & family size unstated; NI margin rationale absent.
7. **Table 8 Compute, Memory & Energy Profiling Definitions** (Lines 289–312): `65W TDP Bound (4T)` formula unstated and contradicts `full_v5` (`65 × 32.08 = 2,085 mJ > 2,049 mJ`); `Batched Act Peak` batch size, `OS RSS Δ` baseline, and latency repeats/statistic unstated.
8. **Opaque Internal Provenance & Experiment References** (Lines 35, 48, 65): `EXP-034_professor_audit`, `83/83 PASS`, `EXP-018--EXP-031`, `labels.mat`, `earlier draft` assume unstated institutional history.
9. **Underspecified Architectural Components** (Lines 84–118, 293): `FiLM` unexpanded/undefined; `full_v5` BiGRU layer counts unstated (needed for `2,400 -> 1,500` step claim); `SLAMSS-IFS` and `cnn3` undefined; 57 GBDT features unlisted.

### Nits
10. **Unexpanded Acronyms Across Document** (`pp`, `PSG` until L173, `IHR`, `QC`, `ACC`, `PPG`, `EEG`, `AASM` 5-to-4 mapping, `OOF`, `GBDT`, `MCC`, `NI`, `MMACs`, `RAPL`, `CVE-2020-8694`, `TDP`, `MCU`, `SoC`, `1T/4T`).
11. **Forward References Before Definition** (Lines 41–43, 102, 265): Model IDs, cohort names, "Pareto Model", and `4T FP32` appear before definition.
12. **Minor Clarity & Notation Polish** (Lines 166–167, 177–215, 291, 311): Clarify marginal SDs vs. variance components, FP32 `Conv1d` in INT8, pooled vs. subject-averaged Table 4 vs. Table 2 F1, Table 5 transposed layout, and `"warm-boosted"` gloss.
