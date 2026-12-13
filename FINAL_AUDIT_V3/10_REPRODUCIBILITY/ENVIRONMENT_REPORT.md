# Verified Software & Hardware Environment Report

**Verified Live:** 2026-12-13 via `FINAL_AUDIT_V3/scripts/01_inventory_and_env.py`

## 1. Hardware Specifications (Verified Live)

| Component | Verified Value | Verification Method |
|---|---|---|
| **CPU** | `AMD Ryzen 7 7700 8-Core Processor` (8 physical cores, 16 logical threads) | `lscpu` |
| **RAM** | `30.48 GiB` usable (`32 GB` installed; `8.0 GiB` swap) | `os.sysconf` / `free -h` |
| **GPUs** | `2 × NVIDIA GeForce RTX 3060` (`12,288 MiB` VRAM each) | `nvidia-smi` & `torch.cuda` |
| **NVIDIA Driver** | `595.112.07` | `nvidia-smi` |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`Ubuntu 24.04.1 LTS`, `x86_64`) | `uname -a` |
| **CPU Energy Telemetry (RAPL)** | **BLOCKED** (`Permission denied` on `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`, CVE-2020-8694) | Direct file read |

## 2. Software Versions (Verified Live in `.venv/bin/python`)

| Package | Verified Live Version | Listed in `requirements.txt`? | Notes |
|---|---:|---|---|
| **Python** | `3.14.7` | N/A | Virtual environment `.venv/` |
| **PyTorch (`torch`)** | `2.14.1+cu130` | Yes (unpinned) | CUDA `13.0`, cuDNN `92000`, `fbgemm` quantized engine |
| **NumPy** | `2.5.3` | Yes (unpinned) | — |
| **SciPy** | `1.18.1` | Yes (unpinned) | — |
| **scikit-learn** | `1.9.1` | Yes (unpinned) | `HistGradientBoostingClassifier` |
| **pandas** | `3.0.6` | Yes (unpinned) | — |
| **matplotlib** | `3.11.2` | Yes (unpinned) | — |
| **tqdm** | `4.70.1` | Yes (unpinned) | — |
| **torch-geometric** | `2.8.0.post1` | Yes (unpinned) | Used only by legacy `EXP-001` notebooks |
| **optuna** | `5.0.0` | Yes (unpinned) | Used only by legacy `EXP-004` notebooks |
| **pytest** | `9.1.1` | Yes (unpinned) | Verification unit tests |
| **ipykernel** | `7.4.0` | Yes (unpinned) | Jupyter kernel |

## 3. Dependency Reproducibility Audit Finding

- The repository root `requirements.txt` lists 11 **unpinned** package names (`numpy`, `pandas`, `scipy`, `scikit-learn`, `tqdm`, `torch`, `torch-geometric`, `matplotlib`, `ipykernel`, `pytest`, `optuna`). Running `pip install -r requirements.txt` on a fresh machine will **not** reproduce exact minor versions or the `+cu130` PyTorch wheel.
- **Resolution:** The exact pinned dependency freeze is preserved at `experiments/EXP-034_professor_audit/report/environment_lock.txt` (generated via `uv pip freeze --python .venv/bin/python`), and the original `requirements.txt` is left untouched per preservation rules. Note also that `.venv` is managed via `uv` (`pip` is not installed inside `.venv`).
