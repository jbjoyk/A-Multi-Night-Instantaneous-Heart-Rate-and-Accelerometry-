# Baseline Implementations Audit (`SLAMSS-IFS` & `GBDT-57f`)

## 1. Official `SLAMSS-IFS` Implementation Audit

**Reference Sources:**
- Published paper: Song et al., *IEEE Transactions on Biomedical Engineering* (2025/2026; DOI `10.1109/TBME.2025.3612158`).
- Official author repository code: `experiments/EXP-005/official_slamss_ifs/model/SLAMSS_IFS_Model.py`.
- Project matched-protocol adapter: `experiments/EXP-021/official_slamss_ifs_adapter.py`.

### Exact Architecture & Parameter Verification
- Instantiating `OfficialSLAMSSIFSWrapper` yields **`5,465,768` trainable parameters**:
  - Multi-branch `CNN` encoder: `5,166,272` parameters (dominated by `cnn3` multi-scale 1D convolutions at `4,637,696` parameters = `84.85%` of total).
  - `Seq2Seq` GRU encoder–decoder with Bahdanau additive attention: `299,496` parameters.
- **Paper-Text vs. Official Repository Discrepancy (Documented under `DEC-011`):**
  - The IEEE TBME paper text describes a smaller ~`666k`-parameter model using **BiLSTM** units and omits the large `cnn3` multi-scale block.
  - The official `BIDSLabUMass/SLAMSS-IFS` GitHub repository (`SLAMSS_IFS_Model.py`) actually implements **GRU** units (`Encode_micro`, `Encoder`, `Decoder`) and the `5.47M`-parameter `cnn3` + `cnn_ACT` architecture.

### Documented Deviations from Song et al.'s Original Evaluation Protocol
Because of these deviations, our `SLAMSS-IFS` numbers MUST be described as a **protocol-matched adaptation of the official `SLAMSS-IFS` repository architecture** — **not** an exact reproduction of Song et al.'s published table numbers:

| Dimension | Song et al. Published Paper | Project Matched Benchmark (`EXP-021`) | Audit Impact |
|---|---|---|---|
| **Architecture Code** | Paper text describes ~666k BiLSTM; official GitHub repo implements 5.47M GRU | Official GitHub repo `SLAMSS_IFS_Model.py` (`5,465,768` params) | Faithful to released author code (`Classification B`). |
| **Data Split** | Single 31/5/11 subject holdout (`11` test subjects) | Subject-disjoint **5-fold nested CV across all 47 subjects** $\times$ 3 seeds (`15` runs) | Eliminates single-split holdout variance; evaluates all 47 subjects. |
| **Training Horizon** | Up to 500 epochs | Max 100 epochs, min 40 epochs, early stopping patience 25 on 5 `inner_val` subjects (matched to compact models) | Controlled compute/recipe parity across all architectures. |
| **Circadian Clock Channels** | Elapsed-time / clock channels retained in original metadata | **Circadian-neutralized** (`clock = 0`, `time = 0` in `x_meta`) across ALL models | Prevents clock-shortcut exploitation; lowers absolute scores equally across architectures. |
| **Teacher Forcing** | `teacher_forcing_ratio = 0.0` in official training loop | Strictly `teacher_forcing_ratio = 0.0` with all-zero `trg_zeros` at both train and inference | Guarantees zero $t=0$ target label leakage. |
| **Loss Function** | Composite `CE + 0.01 * RCCLoss` (asymmetric $4\times 4$ FP/FN weights) | Identical FP32 `CE + 0.01 * RCCLoss` outside AMP autocast | Verified via 10/10 unit tests (`test_rccloss_audit.py`). |
| **Reported Metrics** | Accuracy (`71.04%`), Weighted-F1 (`70.79%`), MCC on 11-subject holdout | Participant-averaged 4-class **Macro-F1** (`67.37%`), Accuracy (`68.75%`), $\kappa$ (`0.538`) on $N=47$ | Not directly comparable to Song et al.'s single-split 71.04% Accuracy; strictly comparable to our matched models. |

---

## 2. Classical Feature-Based Baseline (`GBDT-57f`) Audit

**Source:** `experiments/EXP-034_professor_audit/run_part2_classical_gbm.py` (`HistGradientBoostingClassifier`).

### Verified 57-Feature Inventory
1. **Intra-Epoch IHR Features (8):** `mean`, `std`, `min`, `max`, `median`, `IQR (Q75-Q25)`, `linear slope`, `within-night z-score`.
2. **Intra-Epoch ACC Magnitude Features (8):** `mean`, `std`, `min`, `max`, `IQR`, `energy (mean x^2)`, `log1p(energy)`, `within-night z-score`.
3. **Metadata Feature (1):** `freq` (sampling-rate proxy; circadian clock/time excluded to match neural models).
4. **Rolling Context Features (40):** Across 2 centered window sizes (`10` epochs = 5 min; `30` epochs = 15 min) $\times$ 4 core channels (`ihr_mean`, `ihr_std`, `acc_mean`, `acc_energy`) $\times$ 5 statistics (`rolling mean`, `rolling std`, `rolling min`, `rolling max`, `epoch - rolling mean`) = `2 × 4 × 5 = 40` features.
- **Total:** `8 + 8 + 1 + 40 = 57` features per 30-s epoch (verified programmatically).

### Implementation & Protocol Audit Findings
- **Zero Outer-Test Leakage:** Features are computed strictly within each night; outer-test subjects are never touched during fitting.
- **Non-Causal Matching:** Within-night z-scoring and centered 5-min/15-min rolling filters inspect future epochs within the same night, matching the offline full-night setting of the bidirectional neural models.
- **Protocol Asymmetry Disclosed:** Lines 172–194 of `run_part2_classical_gbm.py` train `HistGradientBoostingClassifier` on `inner_train + inner_val` (37–38 subjects) using scikit-learn's internal random 15% epoch-level `validation_fraction` for early stopping, whereas neural models train only on `inner_train` (32–33 subjects) and early-stop on 5 disjoint `inner_val` subjects. This asymmetry *favors* `GBDT-57f` (more training subjects), yet `GBDT-57f` still trails `Compact-BiGRU` and `Baseline-BiGRU` by `-16.6 pp` on BIDSleep and `-16.3 pp` on SleepAccel, confirming that long-range ($L=1200$) temporal sequence modeling—not merely local epoch statistics—drives neural staging accuracy.
