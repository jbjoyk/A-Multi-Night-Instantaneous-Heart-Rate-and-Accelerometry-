# Dynamic INT8 Quantization Audit (`FP32` vs. `Dynamic INT8`)

**Source Artifacts:** `FINAL_AUDIT_V3/05_QUANTIZATION/QUANTIZATION_RESULTS.csv`, `08_RESOURCE_PROFILING/MEMORY_RESULTS.csv`, `scripts/audit_full_reproduction.json`

---

## 1. Operator & Runtime Verification

All 5 quantized architectures were audited directly after calling `torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8)` under the `fbgemm` CPU backend:
- **Verified Quantized Operators Executed:** Live inspection of leaf modules (`quant_operator_report`) confirms `nn.Linear` and `nn.GRU` are genuinely replaced by `torch.ao.nn.quantized.dynamic.modules.linear.Linear` and `torch.ao.nn.quantized.dynamic.modules.rnn.GRU` using packed `qint8` weights.
- **Layers Retained in FP32:** All `nn.Conv1d`, `nn.BatchNorm1d`, `nn.GroupNorm`, `nn.LayerNorm`, and activation modules remain strictly in FP32.
  - For compact models (`Compact-BiGRU`, `Baseline-BiGRU`, `Pyramid-BiGRU`, `Parameter-Matched-BiGRU`), `66.3%–70.5%` of parameters are quantized, cutting serialized `.pt` archive size by **~45%–49%** (`386.5 KiB -> 210.0 KiB` for `Compact-BiGRU`).
  - For **`SLAMSS-IFS`**, `91.32%` (`4,991,200` `Conv1d`/BatchNorm params) remain in FP32, cutting serialized `.pt` size by only **`-6.5%`** (`21,350.66 KiB -> 20,005.70 KiB` `.pt` / `19,960.51 KiB` raw in-memory payload).
- **PyTorch Deprecation Finding (Runtime Caveat):** PyTorch `2.14.1+cu130` emits a `DeprecationWarning` noting `torch.ao.quantization.quantize_dynamic` is deprecated in favor of `torchao` eager/PT2E APIs. Production deployment should migrate to static PT2E/ONNX/LiteRT INT8 (which also quantizes `Conv1d` layers).

---

## 2. Full 5-Model Accuracy, $\kappa$, and Per-Stage Preservation (`INT8 − FP32`)

| Model | Cohort / Mode | FP32 F1 | INT8 F1 | $\Delta$F1 (pp) [95% CI] | Wilcoxon $p$ | $\Delta$Acc (pp) | $\Delta\kappa$ | Per-Stage $\Delta$F1 [W / L / D / R] (pp) |
|---|---|---:|---:|---|---:|---:|---:|---|
| **`Compact-BiGRU`** | BIDSleep ($N=47$) | 66.67% | 66.66% | $-0.011$ $[-0.048, +0.025]$ | $0.6787$ | $-0.015$ | $-0.00014$ | $-0.02$ / $-0.01$ / $-0.02$ / $+0.02$ |
| **`Compact-BiGRU`** | SA $n=25$ (Single / Ens) | 60.88% / 62.51% | 60.84% / 62.50% | $-0.034$ / $-0.010$ | $0.0588$ / $0.9176$ | $-0.028$ / $-0.016$ | $-0.00044$ / $-0.00011$ | Ens: $+0.04$ / $-0.05$ / $+0.07$ / $-0.04$ |
| **`Baseline-BiGRU`** | BIDSleep ($N=47$) | 66.68% | 66.68% | $+0.003$ $[-0.031, +0.036]$ | $0.8298$ | $+0.003$ | $+0.00002$ | $+0.03$ / $0.00$ / $-0.02$ / $+0.01$ |
| **`Baseline-BiGRU`** | SA $n=25$ (Single / Ens) | 61.23% / 62.93% | 61.16% / 62.90% | **$-0.070$** / $-0.033$ | $0.0010$ / $0.3341$ | $-0.082$ / $-0.047$ | **$-0.00111$** / $-0.00063$ | Ens: $+0.01$ / $-0.05$ / $-0.04$ / $-0.06$ |
| **`Pyramid-BiGRU`** | BIDSleep ($N=47$) | 66.74% | 66.73% | $-0.012$ $[-0.047, +0.023]$ | $0.8958$ | $-0.010$ | $-0.00018$ | $+0.01$ / $-0.01$ / $0.00$ / $-0.04$ |
| **`Pyramid-BiGRU`** | SA $n=25$ (Single / Ens) | 61.78% / 63.51% | 61.80% / 63.56% | $+0.022$ / $+0.049$ | $0.1730$ / $0.0352$ | $+0.024$ / $+0.068$ | $+0.00033$ / $+0.00103$ | Ens: $0.00$ / $+0.08$ / $+0.04$ / $+0.07$ |
| **`Parameter-Matched-BiGRU`** | BIDSleep ($N=47$) | 66.60% | 66.62% | $+0.023$ $[+0.001, +0.047]$ | $0.0817$ | $+0.009$ | $+0.00033$ | $0.00$ / $-0.02$ / $+0.07$ / $+0.02$ |
| **`Parameter-Matched-BiGRU`** | SA $n=25$ (Single / Ens) | 61.52% / 63.42% | 61.47% / 63.40% | $-0.051$ / $-0.020$ | $0.0004$ / $0.4204$ | $-0.068$ / $-0.022$ | $-0.00076$ / $-0.00012$ | Ens: $-0.02$ / $-0.04$ / $+0.03$ / $-0.01$ |
| **`SLAMSS-IFS`** | BIDSleep ($N=47$) | 67.37% | 67.39% | $+0.018$ $[-0.006, +0.043]$ | $0.1070$ | $+0.015$ | $-0.00009$ | $+0.02$ / $+0.03$ / $-0.03$ / $0.00$ |
| **`SLAMSS-IFS`** | SA $n=25$ (Single / Ens) | 61.08% / 62.79% | 61.11% / 62.82% | $+0.027$ / $+0.032$ | $0.0851$ / $0.4654$ | $+0.049$ / $+0.065$ | $+0.00033$ / $+0.00054$ | Ens: $-0.06$ / $+0.09$ / $+0.12$ / $-0.03$ |

## 3. Audit Conclusion

Dynamic INT8 quantization is **numerically lossless in practical terms** across all five evaluated models on both BIDSleep ($|\Delta\text{F1}| \le 0.023\text{ pp}$, per-stage $|\Delta| \le 0.07\text{ pp}$) and SleepAccel ($|\Delta\text{F1}| \le 0.070\text{ pp}$, $|\Delta\kappa| \le 0.00111$, per-stage $|\Delta| \le 0.12\text{ pp}$). Statistically significant sub-0.07 pp shifts on SleepAccel single-model means (`Baseline-BiGRU` `-0.070 pp`, `Parameter-Matched-BiGRU` `-0.051 pp`) are orders of magnitude below inter-subject variability (`~8 pp` SD) and vanish under probability ensembling (`p >= 0.33`).
