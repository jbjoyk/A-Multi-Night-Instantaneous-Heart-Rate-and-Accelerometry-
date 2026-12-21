# EXP-036 Rerun Decision Rule

> **IMPORTANT — NOT A TRUE PREREGISTRATION:** This document is a **decision rule for the EXP-036 rerun, NOT a true preregistration**. Prior BIDSleep and SleepAccel results (`EXP-018` through `EXP-035` and `FINAL_AUDIT_V4`) have already been observed before this rule was written. All locked `EXP-018`–`EXP-035` and `FINAL_AUDIT_V4` artifacts remain untouched.

## 1. Purpose & Exact Model Definitions

Evaluate whether **`Compact-BiGRU`** remains non-inferior ("no worse") to the official **`SLAMSS-IFS`** repository architecture under Song et al.'s published training recipe and with the epoch-varying clock-proxy time features enabled, using the identical BIDSleep 5-fold subject-disjoint nested CV manifest.

- **`Compact-BiGRU`:** **`p1_100k`** (`ScaledConventionalCNNBiGRU` from `experiments/EXP-030/exp030_models.py`, `d_enc=48, d_temp=72, head_hidden=48, n_meta=5`), verified **`98,940` parameters** (`+0` parameters when enabling the 5-channel `x_meta`), **zero `BatchNorm` layers** (uses `GroupNorm` and `LayerNorm` only). *(Note: `ConventionalCNNBiGRU`, `163,940` parameters, is `Baseline-BiGRU` / `W100` and is NOT `Compact-BiGRU`.)*
- **`SLAMSS-IFS`:** Official `BIDSLabUMass/SLAMSS-IFS` repository architecture (`OfficialSLAMSSIFSWrapper` wrapping `experiments/EXP-005/official_slamss_ifs/model/SLAMSS_IFS_Model.py`), verified **`5,465,768` parameters**, **zero `BatchNorm` layers**, `teacher_forcing_ratio=0.0` at both train and inference (zero label leakage).

## 2. Locked Cohort, Splits, and Seed

- **Authoritative Manifest:** `review_package/fold_manifests.csv` (SHA-256: `36d840207e937081655438a9aa4170a682cfb90e9bac3fb63c8ec0d9b15adfcf`)
- **Cross-Validation:** 5-fold subject-disjoint nested CV across all `N = 47` subjects (`246` usable nights, all `length >= 610` epochs; `7` nights `> 1200`, max `1282`).
  - Fold 1: `32` `inner_train` (`168` nights) / `5` `inner_val` (`24` nights) / `10` `outer_test` (`54` nights)
  - Fold 2: `32` `inner_train` (`168` nights) / `5` `inner_val` (`25` nights) / `10` `outer_test` (`53` nights)
  - Fold 3: `33` `inner_train` (`175` nights) / `5` `inner_val` (`26` nights) / `9` `outer_test` (`45` nights)
  - Fold 4: `33` `inner_train` (`174` nights) / `5` `inner_val` (`25` nights) / `9` `outer_test` (`47` nights)
  - Fold 5: `33` `inner_train` (`171` nights) / `5` `inner_val` (`28` nights) / `9` `outer_test` (`47` nights)
- **Random Seed:** `seed = 42` across all 5 folds.

## 3. Locked Training Recipe & Resolved Step 1 Decisions

1. **Optimizer:** Persistent `Adam` (`betas=(0.9, 0.999)`, `weight_decay=0.0`, `clip_grad_norm_(1.0)`). The upstream notebook's Cell 15 bug (re-instantiating `Adam` inside the epoch loop) is intentionally **not** reproduced.
2. **Learning Rate:** `0.00015` (`1.5e-4`, constant, no scheduler) for `SLAMSS-IFS` published recipe and `Compact-BiGRU` `recipe_pub`; `0.0001` (`1e-4`, constant) for `Compact-BiGRU` `recipe_orig`.
3. **Batch Size & Gradient Accumulation:**
   - Published recipe (`SLAMSS-IFS` and `Compact-BiGRU` `recipe_pub`): effective `B = 20` via `micro_batch_size = 4 × grad_accum_steps = 5` (`drop_last=False` for train, val, and test).
   - Original recipe (`Compact-BiGRU` `recipe_orig`): `micro_batch_size = 4 × grad_accum_steps = 1` (`B = 4`, `drop_last=False`).
   - **Equivalence Guarantee:** Neither `SLAMSS-IFS` nor `p1_100k` contains `BatchNorm` layers (`BatchNorm = []` verified for both), making `micro=4 × accum=5` mathematically equivalent to `B = 20`.
   - **Partial Final Window:** Each micro-batch loss is divided by the **actual** number of micro-batches in its accumulation window (`cur_accum = min(accum_steps, remaining_batches)`), and `optimizer.step()` is flushed at epoch end so zero micro-batches are dropped or mis-scaled.
4. **Epochs & Resume Safety:** Fixed **`500` epochs** with **no early stopping**.
   - `best_ckpt.pt` is saved strictly on best **`inner_val` Macro-F1** (never `outer_test`).
   - `last_ckpt.pt` is saved every epoch (model, optimizer, scaler, epoch, best `inner_val` F1, RNG states) to support clean `--resume` recovery across multi-day `tmux` runs.
   - Both **best `inner_val` epoch** and **final epoch `500`** checkpoints are evaluated and logged on `outer_test`; only the `inner_val`-selected best checkpoint is used for the primary decision rule.
5. **Loss Function & Reduction:** Valid-epoch **mean** in FP32 (`L_CE + 0.01 * L_RCCLoss`, outside AMP autocast), averaged across accumulation steps.
6. **Class Weights:** Exact upstream notebook constants (`get_official_weights()` from `test_rccloss_audit.py`) for strict published-recipe reproduction. Documented upstream Cell 12 quirks preserved verbatim:
   - `w=16433, l=63668, d=25685, r=32015` (`w/sum = 0.1193`), whereas `fn_weights` diagonal hard-codes `[1/0.0878, 1/0.4636, 1/0.1940, 1/0.2548]`.
   - `fp_weights4[2][3]` (Deep→REM) uses `(r/l)**0.5 * 0.5` rather than `(d/r)**0.5`.
7. **Data Filtering, Cropping & Scaling:** Preprocessed cache `prep_57738d534b` (246 usable nights, per-night robust scaling), uniform random crop `L = 1200` during training, `mask=False` on right-padded tails (`N <= 1200`), and 50%-overlap sliding-window probability stitching for `N > 1200`.
8. **Epoch-Varying Clock-Proxy Time Features (`n_meta = 5`, `+0` params):**
   - `x_meta[:, 0]`: `freq` (per-epoch IHR sampling rate proxy)
   - `x_meta[:, 1]`: `clock` — local UMass Amherst (`America/New_York`, DST-aware) noon-to-noon normalized clock-of-day:
     `clock[t] = ((local_hour(rec_start_unix + 30*t) + 12.0) % 24.0) / 24.0`
     Verified across all 246 nights (211,841 epochs): `0` missing `rec_start_unix`, `0` NaNs, `0` non-monotonic midnight jumps, range `[0.327153, 0.977905]`, mean `0.652795`, std `0.101266`.
   - `x_meta[:, 2]`: `time_feat = t / 1200.0` (un-neutralized elapsed epoch index). Verified across all 246 nights: `0` NaNs, range `[0.000000, 1.067500]`, mean `0.367542`, std `0.223065`.
   - `x_meta[:, 3]`: per-epoch `ihr.mean()`
   - `x_meta[:, 4]`: per-epoch `ihr.std()`
   - **Zero Label Leakage:** Both `x_meta[:, 1]` and `x_meta[:, 2]` are derived strictly from `rec_start_unix` and epoch index `t` — never from EEG sleep-stage labels.

## 4. Fair Two-Recipe Rule for `Compact-BiGRU` (`p1_100k`)

`run_exp036_compact_matched.py` runs **both** recipes for `p1_100k` (`98,940` params) with the identical 5-channel time feature and 500 epochs:
- **`recipe_orig`:** `lr = 1e-4`, `micro_batch_size = 4`, `grad_accum_steps = 1` (effective `B = 4`).
- **`recipe_pub`:** `lr = 1.5e-4`, `micro_batch_size = 4`, `grad_accum_steps = 5` (effective `B = 20`).

The winning recipe is selected **strictly on mean `inner_val` Macro-F1 across the 5 folds** (`seed = 42`, never `outer_test`), and only the winning recipe enters the primary `Compact − SLAMSS` OOF comparison (both recipes are logged in full).

## 5. Primary Endpoint & Decision Rule

- **Primary Metric:** Out-of-fold (OOF) unweighted 4-class **Macro-F1** (Wake, Light, Deep, REM) across all `N = 47` `outer_test` subjects (`seed = 42`), using each fold's best `inner_val` checkpoint.
- **Contrast:** `Δ = Macro-F1(Compact-BiGRU) − Macro-F1(SLAMSS-IFS)` in percentage points (`pp`).
- **Uncertainty:** **10,000-resample participant-level paired bootstrap** (resampling the 47 subjects with replacement) yielding the percentile **95% CI** `[CI_low, CI_high]`.
- **Non-Inferiority Margin:** `−1.50 pp`.

| Outcome | Criterion on 95% CI of `Compact − SLAMSS` Macro-F1 |
| :--- | :--- |
| **PASS (No Worse)** | Lower 95% CI bound `> −1.50 pp` |
| **FAIL** | Upper 95% CI bound `< −1.50 pp` |
| **INCONCLUSIVE** | 95% CI straddles `−1.50 pp` (`CI_low <= −1.50 <= CI_high`) |
