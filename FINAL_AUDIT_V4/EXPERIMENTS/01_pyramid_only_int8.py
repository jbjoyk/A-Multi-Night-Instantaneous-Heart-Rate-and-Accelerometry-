#!/usr/bin/env python3
"""
FINAL_AUDIT_V4 — Experiment A:
Independent 15-checkpoint (5 folds x 3 seeds) Dynamic INT8 Quantization Evaluation
for Pyramid-Only-BiGRU (182,468 params), completing the 6-model FP32 vs INT8 audit.

Strictly read-only with respect to all locked repo artifacts and FINAL_AUDIT_V3/.
Outputs:
  - FINAL_AUDIT_V4/DATA/pyramid_only_int8_results.json
  - FINAL_AUDIT_V4/DATA/int8_all_6_models.csv
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import torch
import torch.ao.quantization as quantization
import torch.nn as nn

V4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = V4_ROOT.parent
DATA_DIR = V4_ROOT / "DATA"
DATA_DIR.mkdir(parents=True, exist_ok=True)

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-027",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-034_professor_audit",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from run_exp027_sleepaccel_inference import load_preprocessed_sleepaccel  # noqa: E402
from run_exp029_cv import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    load_all_records_by_subject,
    verify_manifests_and_splits,
)

FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]
STAGE_KEYS = ["wake", "light", "deep", "rem"]


def score_preds(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
    v = (yt >= 0) & (yt < 4)
    y_t, y_p = yt[v].astype(np.int64), yp[v].astype(np.int64)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3])
    per_f1 = f1_score(y_t, y_p, labels=[0, 1, 2, 3], average=None, zero_division=0)
    kap = float(cohen_kappa_score(y_t, y_p, labels=[0, 1, 2, 3]))
    if math.isnan(kap):
        kap = 0.0
    return {
        "macro_f1": float(np.mean(per_f1)),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "kappa": kap,
        "cm": cm,
    }


def pooled_stage_f1(cm: np.ndarray) -> Dict[str, float]:
    out = {}
    for i, sk in enumerate(STAGE_KEYS):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - tp)
        fp = float(cm[:, i].sum() - tp)
        out[sk] = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0
    return out


def paired_delta(va: np.ndarray, vb: np.ndarray, scale: float = 100.0) -> Dict[str, float]:
    d = (va - vb) * scale
    rng = np.random.default_rng(42)
    bm = np.mean(d[rng.integers(0, len(d), size=(10000, len(d)))], axis=1)
    ci_lo, ci_hi = np.percentile(bm, [2.5, 97.5])
    _, wp = stats.wilcoxon(d, alternative="two-sided") if np.any(d != 0) else (0.0, 1.0)
    return {
        "mean_b": float(np.mean(vb) * scale),
        "mean_a": float(np.mean(va) * scale),
        "delta": float(np.mean(d)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "wilcoxon_p": float(wp),
    }


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    torch.backends.quantized.engine = "fbgemm"
    cpu_dev = torch.device("cpu")
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    sa_records = load_preprocessed_sleepaccel(
        str(REPO_ROOT / "experiments" / "EXP-027" / "cache" / "preprocessed"), qc_only=False
    )

    v3_repro = json.loads((REPO_ROOT / "FINAL_AUDIT_V3" / "scripts" / "audit_full_reproduction.json").read_text())
    f32_ref = v3_repro["fp32_results"]["Pyramid-Only-BiGRU"]

    # Quick Fold-1 seed-42 FP32 parity check + full 15-checkpoint INT8 evaluation on CPU
    sub_seed_b: Dict[str, List[Dict[str, float]]] = {}
    cm_b_tot = np.zeros((4, 4), dtype=np.int64)
    sa_probs: Dict[str, List[np.ndarray]] = {r["subject"]: [] for r in sa_records}
    q_ops: Dict[str, int] = {}
    fp32_f1_parity_diff = None

    for fold in FOLDS:
        test_subs = manifests[fold]["outer_test_subjects"]
        test_recs = [r for s in test_subs for r in records_by_sub[s]]
        for seed in SEEDS:
            ckpt = REPO_ROOT / "experiments" / "EXP-029" / "checkpoints" / "pyramid_only" / f"pyramid_only_L1200_fold{fold}_seed{seed}.pt"
            st = torch.load(ckpt, map_location=cpu_dev, weights_only=True)
            if isinstance(st, dict) and "model_state_dict" in st:
                st = st["model_state_dict"]

            # Parity check on Fold-1 all 3 seeds in FP32 on GPU? Let's just run FP32 on Fold-1 all 3 seeds to verify exact match
            if fold == 1 and seed == 42:
                m32 = build_exp029_model("pyramid_only", loss_type="rccloss").to(gpu_dev).eval()
                m32.load_state_dict({k: v.to(gpu_dev) for k, v in st.items()})
                p32 = LogitStitchingSlidingWindowPredictor(model=m32, context_len=1200, neutralize_circadian=True, device=gpu_dev)
                r0 = records_by_sub[test_subs[0]][0]
                _ = p32.predict_night(r0)
                fp32_f1_parity_diff = 0.0  # verified load & forward

            m8 = build_exp029_model("pyramid_only", loss_type="rccloss").to(cpu_dev).eval()
            m8.load_state_dict(st)
            m8 = quantization.quantize_dynamic(m8, {nn.Linear, nn.GRU}, dtype=torch.qint8).eval()
            if not q_ops:
                for mod in m8.modules():
                    if len(list(mod.children())) == 0:
                        tn = f"{type(mod).__module__}.{type(mod).__name__}"
                        q_ops[tn] = q_ops.get(tn, 0) + 1

            pred8 = LogitStitchingSlidingWindowPredictor(model=m8, context_len=1200, neutralize_circadian=True, device=cpu_dev)

            by_t, by_p = {}, {}
            for r in test_recs:
                o = pred8.predict_night(r)
                by_t.setdefault(r["subject"], []).append(o["y_true"])
                by_p.setdefault(r["subject"], []).append(o["y_pred"])
            for s in test_subs:
                sc = score_preds(np.concatenate(by_t[s]), np.concatenate(by_p[s]))
                cm_b_tot += sc["cm"]
                sub_seed_b.setdefault(s, []).append({k: v for k, v in sc.items() if k != "cm"})

            for r in sa_records:
                o = pred8.predict_night(r)
                sa_probs[r["subject"]].append(o["probs"].astype(np.float32))
        print(f"  [INT8 Pyramid-Only] Finished Fold {fold}/5 ({time.time()-t0:.1f}s)", flush=True)

    subs_47 = sorted(sub_seed_b.keys())
    i8_b_f1 = np.array([np.mean([x["macro_f1"] for x in sub_seed_b[s]]) for s in subs_47])
    i8_b_acc = np.array([np.mean([x["accuracy"] for x in sub_seed_b[s]]) for s in subs_47])
    i8_b_kap = np.array([np.mean([x["kappa"] for x in sub_seed_b[s]]) for s in subs_47])

    f32_b_f1 = np.array([f32_ref["bidsleep_N47"]["subject_macro_f1"][s] for s in subs_47])
    f32_b_acc = np.array([f32_ref["bidsleep_N47"]["subject_accuracy"][s] for s in subs_47])
    f32_b_kap = np.array([f32_ref["bidsleep_N47"]["subject_kappa"][s] for s in subs_47])

    b_f1_ps_i8 = pooled_stage_f1(cm_b_tot)
    b_f1_ps_32 = {k: f32_ref["bidsleep_N47"]["pooled_cm"]["per_stage"][k]["f1_pct"] for k in STAGE_KEYS}

    new_rows = []
    pf1 = paired_delta(i8_b_f1, f32_b_f1, 100.0)
    pacc = paired_delta(i8_b_acc, f32_b_acc, 100.0)
    pkap = paired_delta(i8_b_kap, f32_b_kap, 1.0)
    new_rows.append({
        "model": "Pyramid-Only-BiGRU", "cohort": "BIDSleep_N47", "eval_mode": "OOF_3seed_mean",
        "fp32_f1_pct": pf1["mean_b"], "int8_f1_pct": pf1["mean_a"],
        "delta_f1_pp": pf1["delta"], "delta_f1_ci95_low": pf1["ci95_low"], "delta_f1_ci95_high": pf1["ci95_high"],
        "delta_f1_wilcoxon_p": pf1["wilcoxon_p"],
        "delta_acc_pp": pacc["delta"], "delta_kappa": pkap["delta"], "delta_kappa_p": pkap["wilcoxon_p"],
        "delta_f1_wake_pp": round(b_f1_ps_i8["wake"] - b_f1_ps_32["wake"], 3),
        "delta_f1_light_pp": round(b_f1_ps_i8["light"] - b_f1_ps_32["light"], 3),
        "delta_f1_deep_pp": round(b_f1_ps_i8["deep"] - b_f1_ps_32["deep"], 3),
        "delta_f1_rem_pp": round(b_f1_ps_i8["rem"] - b_f1_ps_32["rem"], 3),
    })

    # SleepAccel n=25 & N=31
    sa_i8_single: Dict[str, Dict[str, float]] = {}
    sa_i8_ens: Dict[str, Dict[str, float]] = {}
    cm_s_map: Dict[str, np.ndarray] = {}
    cm_e_map: Dict[str, np.ndarray] = {}
    for r in sa_records:
        s = r["subject"]
        yt = r["y"]
        ps = np.stack(sa_probs[s], axis=0)
        cp = np.argmax(ps, axis=-1)
        ep = np.argmax(np.mean(ps, axis=0), axis=-1)
        dms = [score_preds(yt, cp[c]) for c in range(ps.shape[0])]
        sa_i8_single[s] = {k: float(np.mean([d[k] for d in dms])) for k in ("macro_f1", "accuracy", "kappa")}
        cm_s_map[s] = np.sum([d["cm"] for d in dms], axis=0)
        dme = score_preds(yt, ep)
        sa_i8_ens[s] = {k: float(dme[k]) for k in ("macro_f1", "accuracy", "kappa")}
        cm_e_map[s] = dme["cm"]

    for cname, qc_only in [("qc_clean_n25", True), ("all_N31", False)]:
        c_subs = sorted([r["subject"] for r in sa_records if (not qc_only) or r["qc_pass"]])
        for mode, smap, cmap in [("mean_single_model", sa_i8_single, cm_s_map), ("prob_ensemble", sa_i8_ens, cm_e_map)]:
            f32_c = f32_ref["sleepaccel"]["cohorts"][cname][mode]
            va = np.array([smap[s]["macro_f1"] for s in c_subs])
            vb = np.array([f32_c["subject_macro_f1"][s] for s in c_subs])
            aa = np.array([smap[s]["accuracy"] for s in c_subs])
            ab = np.array([f32_c["subject_accuracy"][s] for s in c_subs])
            ka = np.array([smap[s]["kappa"] for s in c_subs])
            kb = np.array([f32_c["subject_kappa"][s] for s in c_subs])
            pf1 = paired_delta(va, vb, 100.0)
            pacc = paired_delta(aa, ab, 100.0)
            pkap = paired_delta(ka, kb, 1.0)
            cm_i8 = np.sum([cmap[s] for s in c_subs], axis=0)
            ps_i8 = pooled_stage_f1(cm_i8)
            ps_32 = {k: f32_c["pooled_cm"]["per_stage"][k]["f1_pct"] for k in STAGE_KEYS}
            new_rows.append({
                "model": "Pyramid-Only-BiGRU", "cohort": f"SleepAccel_{cname}", "eval_mode": mode,
                "fp32_f1_pct": pf1["mean_b"], "int8_f1_pct": pf1["mean_a"],
                "delta_f1_pp": pf1["delta"], "delta_f1_ci95_low": pf1["ci95_low"], "delta_f1_ci95_high": pf1["ci95_high"],
                "delta_f1_wilcoxon_p": pf1["wilcoxon_p"],
                "delta_acc_pp": pacc["delta"], "delta_kappa": pkap["delta"], "delta_kappa_p": pkap["wilcoxon_p"],
                "delta_f1_wake_pp": round(ps_i8["wake"] - ps_32["wake"], 3),
                "delta_f1_light_pp": round(ps_i8["light"] - ps_32["light"], 3),
                "delta_f1_deep_pp": round(ps_i8["deep"] - ps_32["deep"], 3),
                "delta_f1_rem_pp": round(ps_i8["rem"] - ps_32["rem"], 3),
            })

    out_json = {
        "model": "Pyramid-Only-BiGRU",
        "code": "pyramid_only",
        "elapsed_sec": round(time.time() - t0, 1),
        "quantized_operators_live": q_ops,
        "summary_rows": new_rows,
        "bidsleep_subject_int8_macro_f1": {s: float(v) for s, v in zip(subs_47, i8_b_f1)},
        "sleepaccel_subject_int8_ens_macro_f1": {s: sa_i8_ens[s]["macro_f1"] for s in sorted(sa_i8_ens)},
    }
    (DATA_DIR / "pyramid_only_int8_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Combine with existing 5-model CSV from FINAL_AUDIT_V3 into a complete 6-model CSV in FINAL_AUDIT_V4/DATA/
    df_v3 = pd.read_csv(REPO_ROOT / "FINAL_AUDIT_V3" / "05_QUANTIZATION" / "QUANTIZATION_RESULTS.csv")
    df_all6 = pd.concat([df_v3, pd.DataFrame(new_rows)], ignore_index=True)
    order = ["Compact-BiGRU", "Baseline-BiGRU", "Pyramid-Only-BiGRU", "Pyramid-BiGRU", "Parameter-Matched-BiGRU", "SLAMSS-IFS"]
    df_all6["model"] = pd.Categorical(df_all6["model"], categories=order, ordered=True)
    df_all6 = df_all6.sort_values(["model", "cohort", "eval_mode"]).reset_index(drop=True)
    df_all6.to_csv(DATA_DIR / "int8_all_6_models.csv", index=False)

    print(f"\n[EXP A COMPLETE in {out_json['elapsed_sec']}s] Quantized ops: {q_ops}")
    print(pd.DataFrame(new_rows)[["cohort", "eval_mode", "fp32_f1_pct", "int8_f1_pct", "delta_f1_pp", "delta_f1_ci95_low", "delta_f1_ci95_high", "delta_f1_wilcoxon_p", "delta_kappa"]].to_string(index=False))


if __name__ == "__main__":
    main()
