# EXP-037 — Engineering Fixes & Sanity Checks Report

**Directory:** `experiments/EXP-037_engineering_fixes/`  
**Locked artifacts untouched:** `EXP-018`–`EXP-035`, `EXP-036`, `FINAL_AUDIT_V4` (verified via `git status`).

---

## Part 1 — GRU Sequence-Length Padding Bug Fix & `SLAMSS-IFS` Tail-Leakage Audit

- **Scripts & Outputs:** `run_part1_padding_fix.py`, `padding_fix_results.csv`, `part1_padding_and_slamss_diagnostics.json`.
- **Root Cause (Compact BiGRUs):** `LogitStitchingSlidingWindowPredictor.predict_night()` passed `seq_len = len(record["y"])` (`N`) to `pack_padded_sequence`, even when a night had trailing all-zero sensor epochs (e.g., SleepAccel `7749105`: `active_len=135` vs `N=960`; 123/246 BIDSleep nights; `joint_tail_zero`). The backward BiGRU marched across non-zero bias embeddings of zero-padded tail epochs and corrupted active prefix states.
- **Fix (`SensorAwareLogitStitchingPredictor`):** Determines `active_N` strictly from sensor coverage (`(|ihr|.max(-1) > 0) | (|accel|.max(-1) > 0)`), **never from labels**, and passes `seq_len = active_N` to `pack_padded_sequence`.
- **Strict Scoring Parity Gate:** **PASSED (`0` previously scored epochs removed)**. Every valid labeled epoch across `BIDSleep (N=47)` (`203,338` epochs), `SleepAccel (n=25)` (`22,633` epochs), and `SleepAccel 7749105` (`119` epochs) has non-zero sensor coverage, so `identical_epochs` and `observed_epochs_only` metrics are 100% identical (`max |Δ Macro-F1| = 0.00 pp`).

### SleepAccel Subject `7749105` (135 active / 960 total epochs; 119 valid labels)

| Model | Original Pipeline (Macro-F1 / Acc) | Fixed Pipeline (Macro-F1 / Acc) | Delta |
|---|---|---|---|
| **Compact-BiGRU** (`p1_100k`) | `21.43%` / `25.21%` | **`39.54%`** / **`58.82%`** | **`+18.11 pp`** F1 / **`+33.61 pp`** Acc |
| **Baseline-BiGRU** (`W100`) | `35.57%` / `47.06%` | **`41.38%`** / **`62.18%`** | **`+5.81 pp`** F1 / **`+15.12 pp`** Acc |
| **Pyramid-Only-BiGRU** | `38.30%` / `48.74%` | **`45.02%`** / **`65.55%`** | **`+6.72 pp`** F1 / **`+16.81 pp`** Acc |
| **SLAMSS-IFS** *(separate)* | `50.32%` / `68.91%` (`padded_L1200`) | `32.45%` / `39.50%` (`unpadded_135`) | `-17.87 pp` F1 *(see architectural note)* |

### Controlled `joint_tail_zero` Stress Curves (`identical_epochs` = `observed_epochs_only`)

| Model | Cohort | 0% (Orig → Fixed) | 50% (Orig → Fixed) | 75% (Orig → Fixed) | 86.4% (Orig → Fixed) |
|---|---|---|---|---|---|
| **Compact-BiGRU** | BIDSleep (`N=47`) | `66.67% → 66.73%` | `62.99% → 64.45%` (`+1.46`) | `56.53% → 59.86%` (`+3.33`) | `42.77% → 48.02%` (`+5.25`) |
| **Compact-BiGRU** | SleepAccel (`n=25`) | `62.51% → 62.50%` | `56.67% → 59.96%` (`+3.29`) | `46.21% → 52.03%` (`+5.82`) | `39.02% → 45.66%` (`+6.64`) |
| **Baseline-BiGRU** | BIDSleep (`N=47`) | `66.68% → 66.72%` | `63.43% → 64.28%` (`+0.85`) | `57.34% → 59.61%` (`+2.27`) | `45.00% → 48.71%` (`+3.71`) |
| **Baseline-BiGRU** | SleepAccel (`n=25`) | `62.93% → 62.93%` | `59.21% → 60.12%` (`+0.91`) | `49.14% → 53.29%` (`+4.15`) | `44.06% → 47.22%` (`+3.16`) |
| **Pyramid-Only-BiGRU** | BIDSleep (`N=47`) | `66.92% → 66.97%` | `63.45% → 62.76%` (`-0.69`) | `57.72% → 57.65%` (`-0.07`) | `45.77% → 44.84%` (`-0.93`) |
| **Pyramid-Only-BiGRU** | SleepAccel (`n=25`) | `63.96% → 63.96%` | `59.62% → 61.86%` (`+2.24`) | `50.02% → 55.00%` (`+4.98`) | `47.52% → 48.11%` (`+0.59`) |
| **SLAMSS-IFS** *(separate)* | BIDSleep (`N=47`) | `67.37% → 63.41%` | `62.24% → 63.19%` (`+0.95`) | `53.46% → 59.68%` (`+6.22`) | `36.26% → 48.06%` (`+11.80`) |
| **SLAMSS-IFS** *(separate)* | SleepAccel (`n=25`) | `62.80% → 60.73%` | `58.50% → 58.92%` (`+0.42`) | `47.78% → 52.89%` (`+5.11`) | `35.71% → 48.00%` (`+12.29`) |

### Separate `SLAMSS-IFS` Bahdanau Attention & Encoder/Decoder Behavior
- `experiments/EXP-005/official_slamss_ifs/model/SLAMSS_IFS_Model.py` has **no** `pack_padded_sequence` in `CNN.rnn` or `Encoder.rnn`, **no** attention key mask in `Attention.forward()` (`F.softmax` normalizes over all `L=1200` keys), and `Encoder.forward()` initializes the decoder with `hidden[-1]` at `t = 1199` (after traversing the entire padded zero tail).
- **Measured Bahdanau attention mass leaking onto padded/zero-tail keys:**
  - `SleepAccel 7749105` (`88.75%` zero/pad tail): **`31.13%` mean** (`79.50%` max; `24.20%` on record zero-tail + `6.93%` on `L=1200` pad).
  - `SleepAccel 1066528` under `joint_tail_zero`: `0%` → `2.54%` mean (`11.23%` max); `50%` → `31.78%` mean (`56.21%` max); `86.4%` → **`81.43%` mean (`93.59%` max)**.
- Because `SLAMSS-IFS` checkpoints were trained with fixed right-padding to `L=1200`, feeding unpadded shorter sequences (`seq_len = active_N`) degrades clean `0%`-dropout accuracy (`67.37% → 63.41%` BIDSleep; `50.32% → 32.45%` on `7749105`) while strongly mitigating extreme `75%`–`86.4%` tail collapse (`+6.22` to `+12.29 pp`).

---

## Part 2 — Compact ONNX `Loop` Export for `SLAMSS-IFS` & Android Re-Benchmark Bundle

- **Scripts & Outputs:** `run_part2_export_loop_onnx.py`, `onnx_loop_export_summary.json`, `android_rebench_bundle/` (`bench_android_rebench.py`, `sample_input_L1200.npz`, and 8 `.onnx` files).
- **Unrolling Diagnosis (`EXP-035`):** `SLAMSSExportWrapper` traced a Python `for t in range(1200):` loop with `dynamo=False`, unrolling 1,200 decoder steps into **`62,530` total nodes** and **`1,206` GRU nodes** (`29.09 MiB`).
- **Fixed ONNX `Loop` Graph (`slamss_ifs_loop_fp32.onnx`):** Constructed directly via `onnx.helper` combining `SLAMSSPrefix` (`6` GRU nodes) + 1-step `SLAMSSDecoderStep` (`1` GRU node inside a `Loop` with `M=1200`):
  - **Total nodes:** `62,530` → **`187`** (**`334.4x` fewer**)
  - **GRU nodes:** `1,206` → **`7`** (`1` `Loop` node)
  - **File size:** `29.09 MiB` → **`21.46 MiB`** (`1.36x` smaller)
  - **FP32 parity vs. PyTorch:** `max |Δ| = 5.007e-6` (`< 1e-4`), **`100.00%` argmax match**
  - **Dynamic INT8 (`MatMul,Gemm`):** `21.42 MiB`, `max |Δ| = 6.173e-3`, **`100.00%` argmax match**
- **Additional Small BiGRUs Exported (`fold1_seed42`):**
  - `bigru_10k` (`10,124` params): `73.8 KiB` FP32 (`max |Δ| = 3.26e-6`, `100.0%`), `94.1 KiB` INT8 (`99.3%`)
  - `bigru_25k` (`25,060` params): `132.3 KiB` FP32 (`max |Δ| = 2.50e-6`, `100.0%`), `137.6 KiB` INT8 (`100.0%`)
  - `bigru_50k` (`50,388` params): `231.5 KiB` FP32 (`max |Δ| = 5.16e-6`, `100.0%`), `215.5 KiB` INT8 (`99.5%`)
- **Exact Termux Command (Infinix X6831):**
  ```bash
  cd ~/sleep_rebench && python bench_android_rebench.py --out ~/sleep_rebench/android_rebench_results.json 2>&1 | tee ~/sleep_rebench/rebench_live.log
  ```

---

## Part 3 — Synthetic Pure Label-Shift Sanity Check for Saerens EM

- **Scripts & Outputs:** `run_part3_em_synthetic_check.py`, `em_synthetic_check.json`.
- **Protocol:** Resampled BIDSleep OOF predictions strictly within each true class (`N = 20,000` / fold-seed, 5 folds × 3 seeds) to match SleepAccel's `[8.24%, 57.74%, 11.08%, 22.94%]` prior without altering $P(x \mid y)$, using each fold's training-fold class prior (`inner_train_subjects`) as `pi_src`, on both raw and inner-val temperature-scaled probabilities.

| Model (Mean $T$) | Mode | Estimated Prior `[W, L, D, R]` (True: `[0.0824, 0.5774, 0.1108, 0.2294]`) | Prior TV Err | Macro-F1 (Pre → Post) | Acc (Pre → Post) | NLL (Pre → Post) |
|---|---|---|---|---|---|---|
| **Compact-BiGRU** (`1.049`) | Raw | `[0.1106, 0.4729, 0.1192, 0.2973]` | `0.1108` | `65.05% → 64.59%` (`-0.47`) | `68.49% → 68.39%` (`-0.10`) | `0.7545 → 0.7602` |
| **Compact-BiGRU** (`1.049`) | Temp-Scaled | `[0.1213, 0.4576, 0.1187, 0.3024]` | `0.1265` | `65.05% → 63.76%` (`-1.29`) | `68.49% → 67.35%` (`-1.14`) | `0.7566 → 0.7816` |
| **Baseline-BiGRU** (`1.078`) | Raw | `[0.1069, 0.4872, 0.1161, 0.2898]` | `0.1044` | `65.12% → 64.52%` (`-0.60`) | `68.70% → 68.75%` (`+0.05`) | `0.7541 → 0.7607` |
| **Baseline-BiGRU** (`1.078`) | Temp-Scaled | `[0.1207, 0.4689, 0.1159, 0.2946]` | `0.1240` | `65.12% → 63.93%` (`-1.19`) | `68.70% → 68.01%` (`-0.69`) | `0.7538 → 0.7749` |
| **Pyramid-Only-BiGRU** (`1.048`) | Raw | `[0.0957, 0.5379, 0.1023, 0.2640]` | `0.0794` | `65.78% → 64.42%` (`-1.35`) | `69.77% → 70.14%` (`+0.38`) | `0.7330 → 0.7346` |
| **Pyramid-Only-BiGRU** (`1.048`) | Temp-Scaled | `[0.1028, 0.5295, 0.1020, 0.2657]` | `0.0868` | `65.78% → 64.22%` (`-1.56`) | `69.77% → 69.92%` (`+0.16`) | `0.7338 → 0.7395` |
| **SLAMSS-IFS** (`1.241`) | Raw | `[0.0945, 0.5398, 0.1277, 0.2381]` | `0.0756` | `65.99% → 65.22%` (`-0.76`) | `69.91% → 70.56%` (`+0.65`) | `0.7570 → 0.7495` |
| **SLAMSS-IFS** (`1.241`) | Temp-Scaled | `[0.1373, 0.4859, 0.1335, 0.2433]` | `0.1275` | `65.99% → 63.32%` (`-2.66`) | `69.91% → 67.87%` (`-2.04`) | `0.7443 → 0.7886` |

- **Interpretation & Explicit Caveat:** Even under 100% pure synthetic label shift ($P(x \mid y)$ unchanged), Saerens EM using the training-fold class prior underestimates Light sleep (`-3.76` to `-10.45 pp` raw; `-4.79` to `-11.98 pp` temp-scaled) and degrades Macro-F1 across all 4 models (`-0.47` to `-2.66 pp`). This is consistent with asymmetric `RCCLoss` cost-weighting skewing source posteriors away from `pi_train` and scalar temperature scaling ($T > 1$) pushing probabilities toward uniform without class-bias recalibration (BCTS). **Note explicitly:** Passing (or diagnosing) this synthetic test makes a basic implementation bug much less likely, **without** proving that conditional shift caused the SleepAccel EM failure.
