# Stage 5 — Initial Zoom Out & Inventive Catalyst Report
**Target:** `experiments/EXP-034_professor_audit/report/updated_benchmark_report_v2.tex` (lines 1–314)

## Part A: Initial Zoom Out (`egm-zoom-out`)

### Blockers
1. **Architectural Contradiction Between Hardware Target and "Selected Compact Pareto Model" (`p1_100k`)** (Lines 42–43, 102–103, 265, 291): Bare-metal 512 KB SRAM MCU deployment is disclaimed in favor of a smartwatch SoC / paired smartphone (`30–36 MiB` RSS, `6.6–8.8 MiB` batched act peak). Once MCU Flash/SRAM limits are off the table, crowning `p1_100k` (`98.9k` params) as the selected flagship contradicts its own metrics: it fails `-1.50 pp` NI vs. `SLAMSS-IFS` (`W100` passes), ranks last externally on SleepAccel (`62.51%`), is slower than `full_v5` (`38.39 ms` vs. `32.08 ms` 4T FP32), and saves only `~128–178 KiB` of Flash. Reframe `p1_100k` as the empirical capacity knee, or justify `W100` / `pyramid_only` as the SoC/phone operating point.
2. **Incomplete & Selectively Framed Pareto Frontier (Omits `pyramid_only` Dominance)** (Lines 265, 279–280): `pyramid_only` (`182.5k` params, `66.92%` BIDSleep, `62.32% / 63.96%` SleepAccel) strictly dominates `full_v5` (`190.8k`, `66.74%`, `61.78% / 63.51%`) on both datasets while matching its `37.5%` GRU step reduction, and `P190` is strictly dominated by `p1_100k`/`W100`. Omitting `pyramid_only` from the Pareto discussion and profiling table distorts the efficiency frontier.
3. **Stale / Mathematically Invalid `65W TDP Bound (4T)` Column in Table 8** (Lines 291, 302–308): `65 W × 33.71 ms = 2,191 mJ` (`full_v5`) and `65 W × 3,397.8 ms = 220,857 mJ` (`SLAMSS-IFS`), yet Table 8 reports `<= 2,049 mJ` and `<= 207,124 mJ`—strictly below `65 W × latency` because values were carried over from an earlier latency run. Drop the desktop 65 W TDP column entirely (keep a one-sentence note that RAPL was unavailable).

### Major
4. **Document Identity Confusion & Missing High-Altitude Framing** (Lines 35–49, 312): Opens with git hashes, CI gate labels, and errata about an unseen draft before stating the problem, and ends abruptly after Table 8 with no conclusion. Add an Abstract/Scope and Conclusion; move audit provenance/errata to an Appendix.
5. **Visual Bloat: Three Redundant Full-Width Diagrams for Identical CNN-BiGRU Topologies** (Figures 1, 4, 5 & Figures 6–9): `Model A/W100`, `p1_100k`, and `P190` share the same topology; consolidate into 1 parameterized schematic + width table. Move secondary Bland–Altman plots to a supplement and add a capacity-knee / Pareto figure.
6. **Unexplained Internal Jargon & Missing Methodological Definitions** (Lines 65, 73, 76, 282): `older fixed-step recipe`, `EXP-031-A1 recipe`, `GATE_tau`, `em_off`, and `circadian-neutralized epoch metadata` are undefined; state the YAGNI takeaway that `no metadata` (`-0.04 pp`) and `film_only` (`-0.01 pp`) are removable complexity.
7. **Table 3 Non-Inferiority Noise & Table 6 / Text Mismatch** (Lines 158–159, 173, 226–236): NI PASS/FAIL columns on `W100 vs. Model A` and `full_v5 vs. P190` are noise; Section 4.1 cites compensatory Deep/REM over-estimation that Table 6 omits (`Deep Dur`, `REM Dur` absent).

### Nits
8. **Mixed Metric Format in Table 2 (`GBDT` Row)** (Line 141): Switches silently from `[95% CI]` to `± SD`.
9. **Crammed Multi-Variant Rows & Missing Anchors in Table 7** (Lines 272–285): Split merged rows and include anchor scores.
10. **Minor Rounding Discrepancies Between Table 4 and Table 5** (Lines 186, 190 vs. 206, 210): `68.8` vs. `68.9` and `89.9` vs. `90.0`.

---

## Part B: Inventive Catalyst (`egm-inventive-catalyst`)

1. **[Major] Single-Model Wearable Footprint vs. 15-Model Ensemble External Clinical Evaluation** (Tables 2, 4–5, 7): External clinical metrics use a 15-model ensemble (`+1.63–1.73 pp`), while footprint profiles a single checkpoint (`15×` deployment mismatch). Resolution: ensemble-to-single distillation / within-basin souping (future pre-registered stage) or explicit `15×` ensemble cost + single-model Bland–Altman reporting.
2. **[Major] Model Size vs. Wall-Clock Latency & External Transfer (`p1_100k` vs. `full_v5`/`pyramid_only`)** (Sections 2.3–2.4, 5, 6): Strip zero-gain FiLM (`8,320` params) and metadata (`96` params) and place the 2-scale pyramidal BiGRU inside the `<100k` width envelope to resolve `{Size vs. Latency}` without compromise.
3. **[Major] Full-Night Bidirectional Context ($L=1200$) vs. Wearable Activation RAM** (Sections 2, 5, 6): Decouple online per-epoch 1D-CNN encoding (`~5.6 KiB` scratchpad, appending `1200 × 112` INT8 `≈ 134 KiB` embeddings) from morning reverse-GRU backfill (`<20 ms`) to eliminate the `6.59–9.89 MiB` batched CNN activation peak.
4. **[Major] Zero-Shot External Integrity vs. Dreem 2 vs. PSG Prior Shift** (Sections 1, 4.1, 4.3): Separate removable base-rate shift from irreducible scoring discrepancy via label-free normative Bayes logit adjustment using fixed published adult AASM PSG norms (never fitted to SleepAccel).
5. **[Nit] Dynamic INT8 vs. 4T CPU Regression & `.pt` Archive Overhead** (Section 6, Table 8): Static/QAT INT8 AOT lowering (ONNX/XNNPACK/ExecuTorch flat buffers) + heterogeneous thread partitioning (4T CNN encoder, 1T/2T sequential BiGRU).
