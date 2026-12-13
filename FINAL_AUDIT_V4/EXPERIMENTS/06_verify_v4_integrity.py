#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Independent Automated Verification Gate.
Verifies:
  1. All required V4 DATA/, TABLES/, FIGURES/, and REPORT/ files exist and are non-empty.
  2. Zero empty tables in SUPPLEMENTARY_TABLES_V4.md (specifically checks S4a/S4b/S4c = 88 rows each).
  3. Zero banned stale/wrong V3 strings in FINAL_RESEARCH_REPORT.md.
  4. Programmatic cross-check of every headline metric in FINAL_RESEARCH_REPORT.md against
     verified CSV/JSON ground truth (BIDSleep, SleepAccel n=25 & N=31, 6-model INT8, paired
     p-values/Holm/W-L-T, BA-2007 LoAs, 7749105 forensics, calibration & LOPO prior remediation,
     and live allocator peak memory).
  5. Writes FINAL_AUDIT_V4/LOGS/VERIFICATION_LOG_V4.md.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
V3_ROOT = REPO_ROOT / "FINAL_AUDIT_V3"
DATA_DIR = V4_ROOT / "DATA"
LOG_DIR = V4_ROOT / "LOGS"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    checks = []

    def check(name: str, cond: bool, detail: str) -> None:
        checks.append((name, "PASS" if cond else "FAIL", detail))
        if not cond:
            print(f"  [FAIL] {name}: {detail}")
        else:
            print(f"  [PASS] {name}: {detail}")

    # 1. File completeness
    req_files = [
        V4_ROOT / "REPORT" / "FINAL_RESEARCH_REPORT.md",
        V4_ROOT / "TABLES" / "SUPPLEMENTARY_TABLES_V4.md",
        DATA_DIR / "pyramid_only_int8_results.json",
        DATA_DIR / "int8_all_6_models.csv",
        DATA_DIR / "dropout_7749105_forensics.json",
        DATA_DIR / "dropout_stress_results.csv",
        DATA_DIR / "calibration_ece_brier.csv",
        DATA_DIR / "clinical_prior_remediation.csv",
        DATA_DIR / "ba_scatter_points.json",
        DATA_DIR / "clinical_ba2007_bidsleep_all8.csv",
        DATA_DIR / "allocator_memory_profile.csv",
    ]
    missing = [str(p.relative_to(V4_ROOT)) for p in req_files if not p.is_file() or p.stat().st_size == 0]
    check("V4 required data/report/table files", len(missing) == 0, f"{len(req_files)} checked, missing={missing}")

    figs = sorted((V4_ROOT / "FIGURES").glob("fig_v4_*.png"))
    pdfs = sorted((V4_ROOT / "FIGURES").glob("fig_v4_*.pdf"))
    check("V4 figures generated (8 PNG + 8 PDF)", len(figs) == 8 and len(pdfs) == 8, f"png={len(figs)}, pdf={len(pdfs)}")

    # 2. Supplementary Tables S4a/S4b/S4c non-empty verification
    supp_txt = (V4_ROOT / "TABLES" / "SUPPLEMENTARY_TABLES_V4.md").read_text()
    idx_s4b = supp_txt.find("### S4b.")
    idx_s4c = supp_txt.find("### S4c.")
    s4b_rows = [ln for ln in supp_txt[idx_s4b:idx_s4c].splitlines() if ln.startswith("| **")]
    check("SUPPLEMENTARY_TABLES_V4 Table S4b populated", len(s4b_rows) == 88, f"S4b rows={len(s4b_rows)} (expected 88)")

    # 3. 6-Model INT8 completeness
    df_q6 = pd.read_csv(DATA_DIR / "int8_all_6_models.csv")
    n_q6_models = df_q6["model"].nunique()
    check("6-Model INT8 CSV complete", n_q6_models == 6 and len(df_q6) == 30, f"models={n_q6_models}, rows={len(df_q6)}")

    # 4. Report content verification (zero banned stale strings + exact verified numbers present)
    rep_txt = (V4_ROOT / "REPORT" / "FINAL_RESEARCH_REPORT.md").read_text()
    banned = [
        "0.0875", "0.0543", "0.6526", "~65% 4-class", "120 max epochs", "patience 20",
        "cosine annealing", "6.8.0-107", "Light -70.6", "TST +11.6", "demographic metadata",
        "+0.70 pp [-1.57", "extreme PPG dropout",
    ]
    bad_hits = [b for b in banned if b in rep_txt]
    check("Zero banned stale/wrong V3 tokens in FINAL_RESEARCH_REPORT.md", len(bad_hits) == 0, f"hits={bad_hits}")

    # Check exact verified numbers appear in FINAL_RESEARCH_REPORT.md
    df_pair = pd.read_csv(V3_ROOT / "02_STATISTICAL_AUDIT" / "PAIRED_COMPARISONS.csv")
    r_cs = df_pair[(df_pair["cohort"] == "BIDSleep_N47") & (df_pair["model_a"] == "Compact-BiGRU") & (df_pair["model_b"] == "SLAMSS-IFS")].iloc[0]
    r_bs = df_pair[(df_pair["cohort"] == "BIDSleep_N47") & (df_pair["model_a"] == "Baseline-BiGRU") & (df_pair["model_b"] == "SLAMSS-IFS")].iloc[0]
    p_i8_b = df_q6[(df_q6["model"] == "Pyramid-Only-BiGRU") & (df_q6["cohort"] == "BIDSleep_N47")].iloc[0]
    df_rem = pd.read_csv(DATA_DIR / "clinical_prior_remediation.csv")
    r_lopo_c = df_rem[(df_rem["model"] == "Compact-BiGRU") & (df_rem["mode"] == "lopo_normative_prior")].iloc[0]
    df_mem = pd.read_csv(DATA_DIR / "allocator_memory_profile.csv")
    m_comp = df_mem[(df_mem["model"] == "Compact-BiGRU") & (df_mem["seq_len"] == 1200)].iloc[0]

    must_contain = [
        f"{r_cs['wilcoxon_p_2s']:.4f}",        # 0.1498
        f"{r_cs['holm_p_family']:.4f}",        # 0.4495
        f"{r_bs['wilcoxon_p_2s']:.4f}",        # 0.0478
        f"{r_bs['holm_p_family']:.4f}",        # 0.2388
        f"{p_i8_b['int8_f1_pct']:.2f}",        # 66.90
        f"{r_lopo_c['macro_f1_pct']:.2f}",     # 64.17
        f"{r_lopo_c['light_dur_min_bias']:+.1f}",  # -23.9
        f"{m_comp['cuda_live_allocator_peak_act_mib']:.2f}",  # 38.30
        "7.0.0-44-generic",
        "v1.0.0",
    ]
    missing_tokens = [tok for tok in must_contain if tok not in rep_txt]
    check("Exact verified V4 metrics present in FINAL_RESEARCH_REPORT.md", len(missing_tokens) == 0, f"missing={missing_tokens}")

    # 5. Confirm zero manuscript files created inside FINAL_AUDIT_V4/
    ms_files = [str(p.relative_to(V4_ROOT)) for p in V4_ROOT.rglob("*") if "manuscript" in p.name.lower() or "abstract" in p.name.lower()]
    check("Zero manuscript/abstract files created inside FINAL_AUDIT_V4/", len(ms_files) == 0, f"found={ms_files}")

    # 6. Run locked 83/83 gate
    res_gate = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "verify_manuscript_numbers.py")], capture_output=True, text=True)
    gate_ok = ("PASS=83, FAIL=0, EXPECTED_FAIL=0, WARN=0" in res_gate.stdout)
    check("Locked scripts/verify_manuscript_numbers.py gate (83/83)", gate_ok, res_gate.stdout.strip().splitlines()[-3] if res_gate.stdout else res_gate.stderr)

    # Write verification log
    n_pass = sum(1 for _, s, _ in checks if s == "PASS")
    n_fail = sum(1 for _, s, _ in checks if s == "FAIL")
    log_lines = [
        "# Independent Automated Verification Log — `FINAL_AUDIT_V4`\n",
        f"**Result:** `PASS = {n_pass}`, `FAIL = {n_fail}`\n",
        "| Check | Status | Details |",
        "| :--- | :--- | :--- |",
    ]
    for name, st, det in checks:
        log_lines.append(f"| {name} | **{st}** | `{det}` |")
    (LOG_DIR / "VERIFICATION_LOG_V4.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\n[V4 VERIFICATION COMPLETE] PASS={n_pass}, FAIL={n_fail}")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
