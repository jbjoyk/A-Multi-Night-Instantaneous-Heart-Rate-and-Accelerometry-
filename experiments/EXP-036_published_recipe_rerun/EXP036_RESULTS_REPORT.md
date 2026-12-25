# EXP-036 Results Report: Published Recipe Rerun (`Compact-BiGRU` vs. `SLAMSS-IFS`)

> **Governance Note:** Executed strictly under [`RERUN_RULE.md`](./RERUN_RULE.md) (locked at commit `f0b9143` prior to launching 500-epoch training). As stated in `RERUN_RULE.md`, this is a **decision rule for the rerun, NOT a true preregistration** (prior BIDSleep/SleepAccel results were observed). Zero locked `EXP-018`–`EXP-035` or `FINAL_AUDIT_V4` artifacts were modified.

## 1. Executive Verdict

- **Primary Endpoint (`Compact-BiGRU` `recipe_pub` − `SLAMSS-IFS`, `N = 47` OOF, `seed = 42`, best `inner_val` checkpoint, 10,000-resample participant-level paired bootstrap):**
  - **Paired Δ Macro-F1:** **`−0.22 pp`** (**95% CI: `[−1.32, +0.83 pp]`**, wins on `25 / 47` subjects)
  - **Non-Inferiority Margin:** `−1.50 pp` (`CI_low = −1.32 pp > −1.50 pp`)
  - **VERDICT:** **`PASS (No Worse)`**
- **`Compact-BiGRU` (`p1_100k`, `98,940` params, `55.2×` fewer parameters than `SLAMSS-IFS`'s `5,465,768` params)** passes the `−1.50 pp` non-inferiority margin under the primary rule **and** across every sensitivity check (`recipe_orig`, `recipe_pub`, best `inner_val` checkpoint, and final epoch `500`).

## 2. `inner_val`-Only Recipe Selection (Zero `outer_test` Access)

| Model / Recipe | Params | 5-Fold Mean `inner_val` Macro-F1 | Best `inner_val` Epochs (Folds 1–5) | Selected? |
| :--- | :---: | :---: | :---: | :---: |
| `SLAMSS-IFS` (published: `lr=1.5e-4, eff B=20`) | `5,465,768` | `69.88%` | `[63, 44, 61, 33, 62]` | Reference |
| `Compact-BiGRU` `recipe_orig` (`lr=1e-4, B=4`) | `98,940` | `69.59%` | `[101, 113, 155, 143, 104]` | Logged (sensitivity) |
| `Compact-BiGRU` `recipe_pub` (`lr=1.5e-4, eff B=20`) | `98,940` | **`69.77%`** | `[282, 124, 259, 196, 270]` | **Primary Winner** |

## 3. Out-of-Fold (`N = 47`) Performance Summary (Subject-Level Mean)

| Model / Checkpoint | Macro-F1 | Accuracy | Weighted-F1 | Cohen's κ | Wake / Light / Deep / REM F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SLAMSS-IFS` (`pub`, **best `inner_val`**) | `66.65%` | `68.43%` | `68.23%` | `0.5284` | `63.6 / 69.8 / 67.9 / 65.3` |
| `Compact-BiGRU` (`orig`, **best `inner_val`**) | `66.87%` | `68.03%` | `68.03%` | `0.5322` | `64.5 / 68.0 / 68.1 / 66.9` |
| `Compact-BiGRU` (`pub`, **best `inner_val`**) | `66.43%` | `67.75%` | `67.75%` | `0.5280` | `63.7 / 67.9 / 67.1 / 67.0` |
| `SLAMSS-IFS` (`pub`, **epoch 500**) | `61.21%` | `63.32%` | `63.24%` | `0.4520` | `56.6 / 65.8 / 63.9 / 58.6` |
| `Compact-BiGRU` (`orig`, **epoch 500**) | `64.02%` | `65.40%` | `65.29%` | `0.4911` | `62.3 / 66.4 / 64.5 / 62.9` |
| `Compact-BiGRU` (`pub`, **epoch 500**) | `64.51%` | `66.06%` | `66.03%` | `0.5018` | `62.5 / 67.3 / 64.3 / 63.9` |

## 4. Paired Bootstrap Comparisons (`Compact − SLAMSS`, `N = 47`, `10,000` Resamples)

| Comparison | Δ Macro-F1 (pp) | 95% Bootstrap CI (pp) | Win / Loss (of 47) | Verdict (`> −1.50 pp`) |
| :--- | :---: | :---: | :---: | :---: |
| **Primary: `Compact_pub − SLAMSS` (best `inner_val`)** | **`−0.22`** | **`[−1.32, +0.83]`** | **`25 / 22`** | **`PASS (No Worse)`** |
| Sensitivity: `Compact_orig − SLAMSS` (best `inner_val`) | `+0.22` | `[−0.75, +1.14]` | `29 / 18` | `PASS (No Worse)` |
| Diagnostic: `Compact_pub − SLAMSS` (epoch 500) | `+3.30` | `[+1.87, +4.61]` | `38 / 9` | `n/a (superiority diag.)` |
| Diagnostic: `Compact_orig − SLAMSS` (epoch 500) | `+2.81` | `[+1.67, +3.93]` | `35 / 12` | `n/a (superiority diag.)` |

> **Erratum (2026-12-25):** An earlier revision of this table manually transcribed `24 / 23`, `37 / 10`, and `37 / 10` for the bottom three rows because `evaluate_exp036.py` printed `win/loss` to stdout only for the primary row (`25 / 22`). The counts above (`29 / 18`, `38 / 9`, `35 / 12`; zero ties across all `N = 47` subjects) match `exp036_subject_metrics.csv` and `exp036_summary.json` verbatim (reconciliation logged in `experiments/EXP-037_engineering_fixes/pre_send_checks.json`).

## 5. Key Takeaways

1. **Non-inferiority holds under Song et al.'s published recipe:** Even when `SLAMSS-IFS` is given its exact published `lr = 0.00015`, effective `B = 20`, `500` epochs, official `CE + 0.01 × RWL` loss, and verified DST-aware `America/New_York` clock-of-day + elapsed time features, `Compact-BiGRU` (`98,940` params, `55.2×` smaller) achieves statistically indistinguishable Macro-F1 (`−0.22 pp`, 95% CI `[−1.32, +0.83 pp]`, **PASS**).
2. **Severe 500-epoch overfitting in 5.47M `SLAMSS-IFS`:** `SLAMSS-IFS` peaks early on `inner_val` (epochs `33–63`) and loses **`−5.44 pp`** OOF Macro-F1 by epoch 500 (`66.65% → 61.21%`), whereas `Compact-BiGRU` (`recipe_pub`) loses only **`−1.92 pp`** (`66.43% → 64.51%`), leading by **`+3.30 pp`** `[+1.87, +4.61 pp]` at epoch 500.
3. **Training efficiency:** `Compact-BiGRU` trains `~45×` faster per epoch (`~3.08s/ep` vs `~141s/ep`) and uses `~14×` less peak VRAM (`~500 MiB` vs `~7,000 MiB`).

## 6. Artifacts

- [`evaluate_exp036.py`](./evaluate_exp036.py)
- [`exp036_summary.json`](./exp036_summary.json)
- [`exp036_subject_metrics.csv`](./exp036_subject_metrics.csv)
- `run_results/` (all 15 completed fold-model JSONs)
