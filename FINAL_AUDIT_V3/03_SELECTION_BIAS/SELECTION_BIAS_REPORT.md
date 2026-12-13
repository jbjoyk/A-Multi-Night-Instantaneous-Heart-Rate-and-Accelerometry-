# Selection Bias & Experimental Validity Assessment

## 1. Core Finding: Nested CV Does NOT Eliminate Cross-Experiment Researcher Selection Bias

Within any single experiment (`EXP-029`, `EXP-030`, `EXP-031`, `EXP-034`), the 5-fold nested CV pipeline enforces strict mechanical isolation:
- Early stopping and checkpoint selection use strictly the 5 `inner_val` subjects per fold.
- `outer_test` subjects (9–10 per fold) are never used for weight updates or checkpoint selection inside a run.

**However, across the multi-month research sequence (`EXP-018` → `EXP-029` → `EXP-030` → `EXP-031` → `EXP-034`), the same 47-subject BIDSleep OOF benchmark was observed repeatedly while refining:**
1. The training recipe (moving from `Legacy-BiGRU`'s 3,200 fixed steps to `Baseline-BiGRU`'s early-stopped composite-loss recipe after seeing `EXP-029` gain `+1.95 pp` on BIDSleep OOF).
2. Architectural complexity (proposing `Pyramid-BiGRU`, then testing `Compact-BiGRU` at `98.9k` and `Parameter-Matched-BiGRU` at `190.9k` on the exact same 47 BIDSleep subjects).

**Empirical Proof of Internal-to-External Optimism:**
The clearest proof that BIDSleep OOF selection introduced internal optimism is the `Baseline-BiGRU` vs. `Legacy-BiGRU` comparison:
- On **BIDSleep OOF ($N=47$)**, the unified recipe increased Macro-F1 by **`+1.89 pp`** (`64.79% -> 66.68%`, $p < 10^{-5}$).
- On **strictly zero-shot SleepAccel ($n=25$ ensemble)**, `Baseline-BiGRU` scored **`62.93%`** vs. `Legacy-BiGRU` **`62.94%`** ($\Delta = -0.01\text{ pp}$, $p = 0.8949$)!
- Thus, the `+1.89 pp` recipe improvement did **not** transfer externally to clinical PSG. Any claim of superior external generalization from the recipe alone is empirically refuted and has been formally withdrawn.

---

## 2. Role & Nuanced Limitations of External `SleepAccel` Validation

- **Why SleepAccel is substantially cleaner than BIDSleep:**
  1. Zero SleepAccel subjects were ever used for training, early stopping, hyperparameter tuning, or threshold calibration.
  2. The `n=25` QC exclusion rule was locked in Git (`c4947de`) 95 minutes *before* the first external inference (`bfdfae4`).
  3. All 15 checkpoints per architecture were evaluated strictly zero-shot without domain adaptation.
- **Residual External Risk (Multi-Model Evaluation / Winner's Curse):**
  - Although no model was *trained* on SleepAccel, **18 model variants** (`EXP-027` through `EXP-034`) have now been evaluated on the same 25/31 SleepAccel participants.
  - Consequently, selecting the single highest-scoring SleepAccel variant post-hoc — specifically `Pyramid-Only-BiGRU` (`63.96%` ensemble on $n=25$) — would incur **external winner's-curse bias**.
  - By contrast, the core structural finding — that **all compact dual-stream CNN–BiGRU models (`98.9k`–`191k` params, `62.51%`–`63.96%` ensemble) operate in the same external accuracy band as 5.47M-parameter `SLAMSS-IFS` (`62.79%`)** — is robust across every independently trained architecture and is NOT dependent on picking a single lucky checkpoint.

---

## 3. Clear Taxonomy of Evidence Tiers

| Evidence Tier | Specific Results in This Project | Scientific Standing |
|---|---|---|
| **Exploratory / Spent Development** | `EXP-001`–`EXP-014` (`70/15/15` & `31/5/11` splits, NAS 1–18) | Historical context only; excluded from final claims. |
| **Internal Validation (Post-Selection Optimistic)** | BIDSleep 5-fold OOF comparisons (`Compact-BiGRU`, `Baseline-BiGRU`, `Pyramid-BiGRU`, `Parameter-Matched-BiGRU` vs. `SLAMSS-IFS`) | Valid matched-protocol internal benchmarks, but subject to multi-round researcher selection optimism. |
| **Exploratory Post-Hoc Findings** | Non-inferiority margins (`-1.50/-2.00 pp`), TOST equivalence, `Pyramid-Only-BiGRU` decoupling (`66.92%` / `63.96%`), lower-bound `10k/25k/50k` sweep | Hypothesis-generating / mechanistic evidence; **cannot** be framed as confirmatory. |
| **Independent Zero-Shot External Check** | SleepAccel v1.0.0 (`n=25` primary & `N=31` sensitivity, unadapted) comparing `Compact-BiGRU` / `Baseline-BiGRU` / `Legacy-BiGRU` vs. `SLAMSS-IFS` | Cleanest unbiased estimate of cross-cohort wearable-to-PSG generalization available in the workspace. |

## 4. What Would Be Required for a Fully Confirmatory Evaluation

A strictly confirmatory claim (e.g., prospective non-inferiority of `Compact-BiGRU` or `Pyramid-Only-BiGRU` against `SLAMSS-IFS`) cannot be established from the existing two datasets alone because BIDSleep OOF was iterated on and SleepAccel ($n=25$) is underpowered for tight $\pm 1.5\text{ pp}$ equivalence bounds. Achieving confirmatory status requires **a fresh, previously unseen external wearable-to-PSG cohort** (e.g., $N \ge 100$ independent participants with wrist PPG/IHR + ACC and clinical PSG) evaluated **once** under a prospectively preregistered margin and single locked model.
