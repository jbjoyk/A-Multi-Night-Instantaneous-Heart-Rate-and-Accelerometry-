# Energy Measurement Telemetry Audit Status

**Audit Status:** **UNMEASURED (CPU & Wearable Energy Blocked by Kernel Security Policy).**  
**Strict Governance Rule:** No energy-per-night numbers (`mJ/night` or `J/night`) are reported, estimated from latency × TDP, or fabricated anywhere in `FINAL_AUDIT_V3/`.

---

## 1. Legitimate Hardware Telemetry Probes Executed

During [`04_resource_profiling.py`](../scripts/04_resource_profiling.py) (logged in [`audit_resource_profiling.json`](../scripts/audit_resource_profiling.json)), three standard Linux hardware power interfaces were probed directly on the host workstation (`AMD Ryzen 7 7700`, Linux `6.8.0-107-generic`):

| Probe Method | Target Interface / Command | Status | Exact Recorded Failure / Output |
| :--- | :--- | :--- | :--- |
| **1. Linux Intel/AMD RAPL (`powercap`)** | `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` | **BLOCKED** | `PermissionError: [Errno 13] Permission denied: '/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj'` (root-only `0400` since Linux mitigation of **CVE-2020-8694 / PLATYPUS** side-channel). |
| **2. Linux `perf` Package Energy Counter** | `perf stat -e power/energy-pkg/ -- sleep 0.1` | **BLOCKED** | Exit code `1`: `No supported events found. Access to performance monitoring and observability operations is limited. Consider adjusting /proc/sys/kernel/perf_event_paranoid setting... without CAP_PERFMON, CAP_SYS_PTRACE or CAP_SYS_ADMIN`. |
| **3. NVIDIA GPU Board Power Telemetry** | `nvidia-smi --query-gpu=index,name,power.draw,power.limit --format=csv,noheader` | **READABLE (GPU ONLY — NOT EDGE)** | `GPU 0 (RTX 3060): 124.00 W / 170.00 W` (under active load); `GPU 1 (RTX 3060): 16.21 W / 170.00 W` (idle). Discrete desktop PCIe GPU power is completely irrelevant to wearable/mobile inference energy. |

---

## 2. Why TDP × Latency Bounds Were Rejected

Earlier project drafts reported a `65 W TDP × CPU latency` upper bound (e.g., `2.9 J/night` for `Compact-BiGRU` vs. `204 J/night` for `SLAMSS-IFS`). In this audit, **all TDP-derived energy numbers are formally removed** because:
1. A desktop `65 W` Ryzen 7 7700 package TDP does not represent an actual energy measurement (neither idle power nor dynamic frequency/voltage scaling is captured).
2. Desktop x86_64 power cannot be extrapolated to an ARM Cortex-A smartwatch SoC (`~0.2–2 W`) or companion smartphone (`~1–5 W`).
3. Presenting `latency × constant` as an "energy" metric creates a circular, unmeasured proxy that misleads reviewers.

---

## 3. Exact Hardware & Privilege Requirements to Close This Gap

To legitimately report inference energy in a future publication revision, one of the following must be executed:
1. **Target Edge Hardware (Preferred for Publication):** Deploy quantized models (via ONNX Runtime Mobile, ExecuTorch, or TFLite/LiteRT) onto an actual target mobile/wearable device (e.g., Android ARM64 smartphone or Wear OS smartwatch) and measure battery current/voltage via an external inline USB/battery power monitor (e.g., Monsoon Power Monitor or INA219 shunt) or calibrated on-device fuel-gauge coulomb counter over `N ≥ 100` repeated full-night passes.
2. **Host-CPU Only (Secondary):** Run RAPL measurement on a host where the operator grants non-bypassed system administration permission (`CAP_PERFMON` or `sudo`), strictly labeled as desktop CPU package energy rather than edge energy.
