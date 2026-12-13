# Complete Project Inventory (`FINAL_AUDIT_V3`)

**Audit Date:** 2026-12-13  
**Repository Root:** `/home/rj2826/ai-research/sleep/02. A Multi-Night Instantaneous Heart Rate and Accelerometry Dataset with EEG Sleep Stage Labels`  
**Git Branch / HEAD:** `main` (`1d87d13`, 231+ commits synced with `origin/main`)  
**Source Verification Script:** `FINAL_AUDIT_V3/scripts/01_inventory_and_env.py` → `audit_inventory.json`

---

## 1. Datasets Inventory

| Dataset | Role | Exact Path on Disk | Version / Source | Participants / Recordings | Valid 30-s Epochs |
|---|---|---|---|---|---|
| **BIDSleep (Raw)** | Primary Internal Development | `a-multi-night-instantaneous-heart-rate-and-accelerometry-dataset-with-eeg-sleep-stage-labels-1.0.0/` | **v1.0.0** on disk (PhysioNet DOI `10.13026/rees-1092`; Song et al., *IEEE TBME* 2025/2026) | 47 adults (`Bidslab00`–`Bidslab68`), 253 recorded nights (3–7/subject) | 207,461+ raw `expert_label` valid epochs across 253 nights |
| **BIDSleep (Preprocessed Cache)** | Training & 5-Fold Nested CV Input | `/home/rj2826/ai-research/sleep/sleepchannelnet_v8_preprocessing_audit_work_REAL/cache/prep_57738d534b/` | Preprocessed `*.npz` (`X`: `(T, 10, 30)`, `y`: `(T,)`, `meta`: `(T, 5)`) | 47 adults, **246 usable nights** (7 excluded by $\ge 60\%$ sensor coverage QC) | **203,338** valid 30-s epochs (`610,014` seed-replicated epoch observations across 3 seeds) |
| **PhysioNet SleepAccel (Raw)** | External Clinical PSG Validation | `data/external/sleepaccel_v1.0.0/` | **v1.0.0** (PhysioNet DOI `10.13026/hmhs-py35`; Walch et al., *SLEEP* 2019) | 31 adults (`heart_rate/`, `motion/`, `labels/`, SHA-256 verified) | 31 overnight PSG recordings |
| **PhysioNet SleepAccel (Preprocessed)** | Zero-Shot Inference Input | `experiments/EXP-027/cache/preprocessed/*.npz` | BIDSleep parity preprocessing (`prepare_sleepaccel.py`) | **25 QC-clean** primary ($\ge 600$ epochs & $\ge 60\%$ usable); **31 all-subject** sensitivity (6 excluded) | **22,633** ($n=25$); **25,138** ($N=31$) |

> **Audit Finding (Dataset Version Naming Discrepancy):** Earlier project reports referred to the internal cohort as `"BIDSleep v1.0.1"`, whereas the verified PhysioNet directory on disk is `...-1.0.0` (with `LICENSE.txt`, `README.md`, and `SHA256SUMS.txt`). All revised reports in `FINAL_AUDIT_V3` cite the exact on-disk release (`v1.0.0`).

---

## 2. Workspace File & Artifact Census

Excluding `.venv/`, `.git/`, `Bidslab*`, `graphify-out/`, and `FINAL_AUDIT_V3/`:

- **Python Source Files (`.py`):** `237` files (model definitions, data loaders, training/evaluation harnesses, profiling scripts, verification gates, figure generators).
- **Jupyter Notebooks (`.ipynb`):** `6` historical exploratory notebooks (`experiments/EXP-001/sleepchannelnet_protocol_patch_v2*.ipynb` and copies; unused by the final `EXP-018`–`EXP-034` Python pipelines).
- **Saved Model Checkpoints (`.pt`):** `735` checkpoints across 39 experiment subdirectories (including complete 15-checkpoint ensembles [5 folds $\times$ 3 seeds] for all primary models, capacity sweep models, modality/context ablations, and `Official SLAMSS-IFS`).
- **Markdown Reports & Governance Logs (`.md`):** `549` files (including `RESEARCH_STATE.md`, `HANDOFF.md`, `DECISIONS.md` [`DEC-001`–`DEC-046`], `EXPERIMENTS.md`, `NOTEBOOK_STATE.md`, preregistration specs `PREREG_*.md`, and audit reports).
- **Structured Data Outputs:** `229` CSV files and `1,119` JSON files (per-fold run logs, metrics summaries, SHA-256 manifests, and verification registries).
- **Locked Verification Gate:** `scripts/verify_manuscript_numbers.py` (`docs/verification/claim_registry.yaml`, `83/83 PASS`).

---

## 3. Verified Model Implementations & Live Parameter Counts

All parameter counts were independently verified by instantiating each PyTorch `nn.Module` directly from source code (`01_inventory_and_env.py`), not copied from prior tables:

| Scientific Name | Internal Code ID | Source Module | Checkpoint Directory (15 ckpts: 5 folds $\times$ 3 seeds) | Live Params | FP32 Weight (KiB) | Linear+GRU Quant-Eligible (%) |
|---|---|---|---|---:|---:|---:|
| **BiGRU-10k** | `W_10k` | `exp030_models.py` / `run_part2_train.py` | `EXP-034_professor_audit/part2_runs/W_10k/checkpoints/` | 10,124 | 39.55 | 64.84% |
| **BiGRU-25k** | `W_25k` | `exp030_models.py` / `run_part2_train.py` | `EXP-034_professor_audit/part2_runs/W_25k/checkpoints/` | 25,060 | 97.89 | 69.45% |
| **BiGRU-43k** | `W050` | `exp031_models.py` | `EXP-031/checkpoints/W050/` | 43,108 | 168.39 | 69.19% |
| **BiGRU-50k** | `W_50k` | `exp030_models.py` / `run_part2_train.py` | `EXP-034_professor_audit/part2_runs/W_50k/checkpoints/` | 50,388 | 196.83 | 73.61% |
| **Compact-BiGRU** | `p1_100k` | `exp030_models.py` | `EXP-030/checkpoints/p1_100k/` | **98,940** | **386.48** | **70.54%** |
| **Legacy-BiGRU** | `ModelA` | `exp013_models.py` | `EXP-018/checkpoints/` | 163,940 | 640.39 | 68.81% |
| **Baseline-BiGRU** | `W100` | `exp031_models.py` | `EXP-031/runs/W100/checkpoints/` | 163,940 | 640.39 | 68.81% |
| **FiLM-BiGRU** | `film_only` | `exp029_models.py` | `EXP-029/checkpoints/film_only/` | 172,260 | 672.89 | 65.48% |
| **Pyramid-Only-BiGRU** | `pyramid_only` | `exp029_models.py` | `EXP-029/checkpoints/pyramid_only/` | 182,468 | 712.77 | 71.98% |
| **Pyramid-BiGRU** | `full_v5` | `exp029_models.py` | `EXP-029/checkpoints/full_v5/` | 190,788 | 745.27 | 68.84% |
| **Parameter-Matched-BiGRU** | `P190` | `exp031_models.py` | `EXP-031/checkpoints/P190/` | 190,940 | 745.86 | 66.27% |
| **SLAMSS-IFS** | `SLAMSS_IFS` | `EXP-005/.../SLAMSS_IFS_Model.py` + `EXP-021/official_slamss_ifs_adapter.py` | `EXP-021/checkpoints/` | **5,465,768** | **21,350.66** | **8.68%** |
| **GBDT-57f** | `HistGradientBoostingClassifier` | `EXP-034_professor_audit/run_part2_classical_gbm.py` | Refit reproducibly (15 CV models: 5 folds $\times$ 3 seeds) | Tree ensemble (57 features) | N/A | N/A |

---

## 4. Verified Hardware & Software Environment

- **OS / Kernel:** Linux `7.0.0-44-generic` (`Ubuntu 24.04.1 LTS`, `x86_64`)
- **CPU:** `AMD Ryzen 7 7700 8-Core Processor` (8 physical cores, 16 logical threads)
- **System Memory:** `30.48 GiB` RAM (`32 GB` nominal installed minus integrated GPU reservation) + `8.0 GiB` swap
- **GPUs:** `2 × NVIDIA GeForce RTX 3060` (`12,288 MiB` VRAM each), NVIDIA Driver `595.112.07`
- **Python / Core ML Stack (`.venv/bin/python`):** Python `3.14.7`, PyTorch `2.14.1+cu130`, CUDA `13.0`, cuDNN `92000`, NumPy `2.5.3`, SciPy `1.18.1`, scikit-learn `1.9.1`, pandas `3.0.6`, matplotlib `3.11.2`
- **Energy Telemetry Status:** `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` returns `Permission denied` (Linux kernel CVE-2020-8694 mitigation).
