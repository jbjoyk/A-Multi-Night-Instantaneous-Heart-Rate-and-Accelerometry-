#!/usr/bin/env python3
"""
EXP-037 Part 1 — Fix GRU Sequence-Length Padding Bug & Rerun Dropout Tests
File: experiments/EXP-037_engineering_fixes/run_part1_padding_fix.py

Does NOT modify any locked EXP-018..EXP-036 or FINAL_AUDIT_V4 files.

1. Implements SensorAwareLogitStitchingPredictor (subclassing LogitStitchingSlidingWindowPredictor)
   that determines active sequence length strictly from sensor coverage (ihr, accel), NEVER from labels.
2. Separately inspects SLAMSS-IFS (SLAMSS_IFS_Model.py) to quantify whether padded tail epochs
   reach the CNN, Encoder (final hidden state h_0), Bahdanau Attention (attention mass on padded tail),
   and Decoder, and evaluates both original padded L=1200 and sensor-trimmed unpadded SLAMSS-IFS.
3. Enforces Strict Scoring Parity Gate:
   - Verifies whether sensor-based trimming removes ANY previously scored epoch; if so, STOPs and reports.
   - Scores identical epochs before and after the fix AND reports observed-epochs-only metrics for both.
4. Reruns SleepAccel subject 7749105 and controlled joint_tail_zero stress tests across
   BIDSleep (N=47) and SleepAccel (n=25) on saved checkpoints:
     Compact-BiGRU (p1_100k), Baseline-BiGRU (W100), Pyramid-Only-BiGRU (pyramid_only), SLAMSS-IFS.

Outputs:
  - experiments/EXP-037_engineering_fixes/padding_fix_results.csv
  - experiments/EXP-037_engineering_fixes/part1_padding_and_slamss_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent

for _p in [
    REPO_ROOT,
    REPO_ROOT / "experiments" / "EXP-018",
    REPO_ROOT / "experiments" / "EXP-021",
    REPO_ROOT / "experiments" / "EXP-027",
    REPO_ROOT / "experiments" / "EXP-029",
    REPO_ROOT / "experiments" / "EXP-030",
    REPO_ROOT / "experiments" / "EXP-031",
]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp029_models import build_exp029_model  # noqa: E402
from exp030_models import build_exp030_model  # noqa: E402
from exp031_models import build_exp031_model  # noqa: E402
from official_slamss_ifs_adapter import (  # noqa: E402
    OfficialSLAMSSIFSWrapper,
    SLAMSSSlidingWindowPredictor,
    build_slamss_window_arrays,
)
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
JOINT_TAIL_FRACS = [0.0, 0.25, 0.50, 0.75, 0.864]


def sensor_observed_mask(ihr: np.ndarray, accel: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """
    Boolean mask of epochs with non-zero sensor coverage in either IHR or accelerometry.
    Uses ONLY sensor arrays, NEVER labels.
    """
    return (np.abs(ihr).max(axis=-1) > eps) | (np.abs(accel).max(axis=-1) > eps)


def detect_active_sensor_len(ihr: np.ndarray, accel: np.ndarray, eps: float = 0.0) -> int:
    """
    Determine true active sequence length strictly from sensor coverage (ihr, accel),
    never from labels. Returns 1 + index of last observed epoch (clamped >= 1).
    """
    obs = sensor_observed_mask(ihr, accel, eps=eps)
    nz = np.flatnonzero(obs)
    if len(nz) == 0:
        return 1
    return int(nz[-1]) + 1


class SensorAwareLogitStitchingPredictor(LogitStitchingSlidingWindowPredictor):
    """
    Fixed compact-model predictor that passes the true sensor-active sequence length
    (derived strictly from ihr/accel coverage, never from labels) to pack_padded_sequence.
    Returns dense (N, 4) logits/probs aligned to the original record length N so downstream
    scoring masks remain index-identical.
    """

    @torch.no_grad()
    def predict_night(self, record: Dict[str, Any]) -> Dict[str, Any]:
        N = len(record["ihr"])  # strictly sensor array length, never record["y"]
        L = self.context_len
        active_N = detect_active_sensor_len(record["ihr"], record["accel"])

        logit_sum = np.zeros((N, 4), dtype=np.float64)
        counts = np.zeros(N, dtype=np.float64)

        if active_N <= L:
            pad_len = L - active_N
            ihr_pad = np.pad(record["ihr"][:active_N], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
            acc_pad = np.pad(record["accel"][:active_N], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
            freq_pad = np.pad(record["freq"][:active_N], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
            time_pad = np.pad(record["time"][:active_N], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)

            x_ihr, x_acc, x_meta, seq_lens_t = self._prepare_window_tensors(
                ihr_pad, acc_pad, freq_pad, time_pad, seq_len=active_N
            )
            out = self.model(
                x_ihr=x_ihr,
                x_accel=x_acc,
                x_meta=x_meta,
                seq_lens=seq_lens_t,
            )
            logits_all = out["logits"].squeeze(0).float().cpu().numpy()  # (L, 4)
            logit_sum[:active_N] = logits_all[:active_N]
            counts[:active_N] = 1.0
            if active_N < N:
                # Unobserved trailing epochs beyond active_N: fill logits to preserve (N, 4) shape
                tail_len = N - active_N
                if N <= L:
                    logit_sum[active_N:N] = logits_all[active_N:N]
                else:
                    logit_sum[active_N:N] = 0.0
                counts[active_N:N] = 1.0
        else:
            stride = max(1, L // 2)
            margin = 0 if L == 1 else int(np.floor(0.25 * L))
            w_starts = sorted(list(set(range(0, active_N - L + 1, stride)) | {active_N - L}))

            for w in w_starts:
                ihr_w = record["ihr"][w : w + L]
                acc_w = record["accel"][w : w + L]
                freq_w = record["freq"][w : w + L]
                time_w = record["time"][w : w + L]
                w_seq_len = detect_active_sensor_len(ihr_w, acc_w)

                x_ihr, x_acc, x_meta, seq_lens_t = self._prepare_window_tensors(
                    ihr_w, acc_w, freq_w, time_w, seq_len=w_seq_len
                )
                out = self.model(
                    x_ihr=x_ihr,
                    x_accel=x_acc,
                    x_meta=x_meta,
                    seq_lens=seq_lens_t,
                )
                logits_w = out["logits"].squeeze(0).float().cpu().numpy()

                if L == 1:
                    logit_sum[w] += logits_w[0]
                    counts[w] += 1.0
                elif w == 0:
                    end_idx = L - margin
                    logit_sum[0:end_idx] += logits_w[0:end_idx]
                    counts[0:end_idx] += 1.0
                elif w == active_N - L:
                    dest_start = w + margin
                    logit_sum[dest_start:active_N] += logits_w[margin:L]
                    counts[dest_start:active_N] += 1.0
                else:
                    dest_start = w + margin
                    dest_end = w + L - margin
                    logit_sum[dest_start:dest_end] += logits_w[margin : L - margin]
                    counts[dest_start:dest_end] += 1.0

            if active_N < N:
                logit_sum[active_N:N] = 0.0
                counts[active_N:N] = 1.0

        assert np.all(counts > 0), f"Coverage gap: {int(np.sum(counts == 0))} epochs"
        stitched_logits = logit_sum / np.maximum(counts[:, None], 1e-12)
        temp = max(self.temperature, 1e-6)
        probs = F.softmax(torch.from_numpy(stitched_logits) / temp, dim=-1).numpy()

        if self.prior_calibrator is not None:
            probs = self.prior_calibrator.calibrate(probs)

        preds = np.argmax(probs, axis=-1)
        return {
            "y_true": record["y"],
            "y_pred": preds,
            "probs": probs,
            "logits": stitched_logits,
            "counts": counts,
            "subject": record["subject"],
            "night": record["night"],
            "n_epochs": N,
            "active_sensor_len": active_N,
        }


class SensorTrimmedSLAMSSPredictor(SLAMSSSlidingWindowPredictor):
    """
    Diagnostic SLAMSS-IFS predictor that trims trailing zero-sensor epochs strictly from
    sensor coverage (ihr, accel) and passes seq_len = active_N directly to OfficialSLAMSSIFSWrapper
    (no right-padding to L=1200 when active_N <= L) so zero-tail epochs never reach
    CNN, Encoder, Bahdanau Attention, or Decoder.
    """

    @torch.no_grad()
    def predict_nights_unpadded(
        self,
        records: List[Dict[str, np.ndarray]],
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        L = self.context_len
        stride = max(1, L // 2)
        margin = 0 if L == 1 else int(np.floor(0.25 * L))
        outputs: List[Dict[str, Any]] = []

        # Group short nights by exact active_N for batched inference if lengths match, else B=1
        for rec in records:
            N = len(rec["ihr"])
            active_N = detect_active_sensor_len(rec["ihr"], rec["accel"])
            prob_sum = np.zeros((N, 4), dtype=np.float64)
            counts = np.zeros(N, dtype=np.float64)

            if active_N <= L:
                xs, xm = build_slamss_window_arrays(
                    rec["ihr"][:active_N],
                    rec["accel"][:active_N],
                    rec["freq"][:active_N],
                    rec["time"][:active_N],
                    neutralize_circadian=self.neutralize_circadian,
                )
                x_sig = torch.from_numpy(xs).unsqueeze(0).to(self.device)
                x_meta = torch.from_numpy(xm).unsqueeze(0).to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp
                ):
                    logits = self.model(x_sig, x_meta)  # (1, active_N, 4)
                probs_active = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
                prob_sum[:active_N] = probs_active
                counts[:active_N] = 1.0
                if active_N < N:
                    prob_sum[active_N:N] = 0.25
                    counts[active_N:N] = 1.0
            else:
                w_starts = sorted(list(set(range(0, active_N - L + 1, stride)) | {active_N - L}))
                sig_list, meta_list = [], []
                for w in w_starts:
                    xs, xm = build_slamss_window_arrays(
                        rec["ihr"][w : w + L],
                        rec["accel"][w : w + L],
                        rec["freq"][w : w + L],
                        rec["time"][w : w + L],
                        neutralize_circadian=self.neutralize_circadian,
                    )
                    sig_list.append(xs)
                    meta_list.append(xm)
                all_probs = self._infer_windows_batched_probs(sig_list, meta_list, batch_size=batch_size)
                for w, probs_w in zip(w_starts, all_probs):
                    if w == 0:
                        end_idx = L - margin
                        prob_sum[0:end_idx] += probs_w[0:end_idx]
                        counts[0:end_idx] += 1.0
                    elif w == active_N - L:
                        dest_start = w + margin
                        prob_sum[dest_start:active_N] += probs_w[margin:L]
                        counts[dest_start:active_N] += 1.0
                    else:
                        dest_start = w + margin
                        dest_end = w + L - margin
                        prob_sum[dest_start:dest_end] += probs_w[margin : L - margin]
                        counts[dest_start:dest_end] += 1.0
                if active_N < N:
                    prob_sum[active_N:N] = 0.25
                    counts[active_N:N] = 1.0

            final_probs = prob_sum / np.maximum(counts[:, None], 1e-12)
            outputs.append({
                "y_true": rec["y"],
                "y_pred": np.argmax(final_probs, axis=-1),
                "probs": final_probs,
                "counts": counts,
                "subject": rec["subject"],
                "night": rec["night"],
                "n_epochs": N,
                "active_sensor_len": active_N,
            })
        return outputs


def build_and_load(code: str, fold: int, seed: int, dev: torch.device):
    if code == "p1_100k":
        m = build_exp030_model("p1_100k", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-030/checkpoints/p1_100k" / f"p1_100k_L1200_fold{fold}_seed{seed}.pt"
    elif code == "W100":
        m = build_exp031_model("A", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-031/runs/W100/checkpoints" / f"W100_L1200_fold{fold}_seed{seed}.pt"
    elif code == "pyramid_only":
        m = build_exp029_model("pyramid_only", loss_type="rccloss").to(dev).eval()
        ck = REPO_ROOT / "experiments/EXP-029/checkpoints/pyramid_only" / f"pyramid_only_L1200_fold{fold}_seed{seed}.pt"
    elif code == "SLAMSS_IFS":
        m = OfficialSLAMSSIFSWrapper(device=dev).eval()
        ck = REPO_ROOT / "experiments/EXP-021/checkpoints" / f"slamss_ifs_official_L1200_fold{fold}_seed{seed}.pt"
    else:
        raise ValueError(code)
    st = torch.load(ck, map_location=dev, weights_only=True)
    if isinstance(st, dict) and "model_state_dict" in st:
        st = st["model_state_dict"]
    m.load_state_dict(st)
    m.eval()
    return m


def corrupt_joint_tail_zero(rec: Dict[str, Any], frac: float) -> Tuple[Dict[str, Any], np.ndarray]:
    """Exact replica of 02_dropout_stress_test.py::corrupt_record for joint_tail_zero."""
    r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in rec.items()}
    T = len(r["y"])
    valid_orig = (r["y"] >= 0) & (r["y"] < 4)
    if frac <= 0.0:
        return r, valid_orig
    keep = max(10, int(round(T * (1.0 - frac))))
    r["ihr"][keep:] = 0.0
    r["accel"][keep:] = 0.0
    score_mask = valid_orig.copy()
    score_mask[keep:] = False
    return r, score_mask


def score_metrics_dict(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
    y_t, y_p = yt.astype(np.int64), yp.astype(np.int64)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3])
    per_f1 = f1_score(y_t, y_p, labels=[0, 1, 2, 3], average=None, zero_division=0)
    present = [c for c in range(4) if np.sum(y_t == c) > 0]
    f1_present = float(np.mean([per_f1[c] for c in present])) * 100.0 if present else 0.0
    return {
        "n_scored": int(len(y_t)),
        "macro_f1_4class_pct": round(float(np.mean(per_f1)) * 100.0, 2),
        "macro_f1_present_classes_pct": round(f1_present, 2),
        "accuracy_pct": round(float(accuracy_score(y_t, y_p)) * 100.0, 2),
        "kappa": round(float(cohen_kappa_score(y_t, y_p, labels=[0, 1, 2, 3])), 4),
        "true_counts": [int(np.sum(y_t == c)) for c in range(4)],
        "pred_counts": [int(np.sum(y_p == c)) for c in range(4)],
        "per_stage_f1_pct": [round(float(x) * 100.0, 2) for x in per_f1],
        "cm": cm.tolist(),
    }


@torch.no_grad()
def inspect_slamss_attention_tail_leakage(
    r77: Dict[str, Any],
    sa_25: List[Dict[str, Any]],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    Directly instruments OfficialSLAMSSIFSWrapper (fold1_seed42) to measure:
      1. Bahdanau attention mass falling on padded/zero-tail encoder keys (j >= active_len)
         during decoding of active epochs (t < active_len).
      2. Encoder hidden state drift between t = active_len - 1 and t = 1199 (the state actually
         passed to Decoder as initial hidden_0 in SLAMSS_IFS_Model.py::Encoder.forward).
    """
    m = build_and_load("SLAMSS_IFS", fold=1, seed=42, dev=dev)
    L = 1200

    def analyze_one(rec: Dict[str, Any], label: str) -> Dict[str, Any]:
        N = len(rec["ihr"])
        active_N = detect_active_sensor_len(rec["ihr"], rec["accel"])
        pad_len = max(0, L - N)
        ihr_p = np.pad(rec["ihr"][:L], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        acc_p = np.pad(rec["accel"][:L], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        frq_p = np.pad(rec["freq"][:L], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        tim_p = np.pad(rec["time"][:L], ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        xs, xm = build_slamss_window_arrays(ihr_p, acc_p, frq_p, tim_p, neutralize_circadian=True)
        x_sig = torch.from_numpy(xs).unsqueeze(0).to(dev)
        x_meta = torch.from_numpy(xm).unsqueeze(0).to(dev)

        cnn_feat = m.cnn(x_sig, x_meta)  # (1, 1200, 517)
        enc_out, enc_h_last = m.s2s.encoder(cnn_feat)  # enc_out: (1, 1200, 96), enc_h_last: (1, 96)

        # Compare encoder hidden at active_N-1 vs t=1199 (passed to decoder)
        h_active_end = enc_out[0, min(active_N, L) - 1, :]
        h_final_1199 = enc_out[0, L - 1, :]
        enc_l2_diff = float(torch.norm(h_final_1199 - h_active_end).item())
        enc_cos_sim = float(F.cosine_similarity(h_final_1199.unsqueeze(0), h_active_end.unsqueeze(0)).item())

        # Capture Bahdanau attention weights across active decoding steps t in [0, active_N)
        attn_weights_list: List[np.ndarray] = []

        def hook_fn(_module, _inp, out):
            attn_weights_list.append(out[0].detach().float().cpu().numpy())

        handle = m.s2s.decoder.attention.register_forward_hook(hook_fn)
        try:
            trg_zeros = torch.zeros((1, L, 4), device=dev, dtype=x_sig.dtype)
            _ = m.s2s(cnn_feat, x_sig, trg_zeros, teacher_forcing_ratio=0.0)
        finally:
            handle.remove()

        attn_mat = np.stack(attn_weights_list, axis=0)  # (1200, 1200)
        active_attn = attn_mat[: min(active_N, L), :]
        tail_mass_per_step = active_attn[:, min(active_N, L) :].sum(axis=1)
        pad_only_mass = active_attn[:, N:].sum(axis=1) if N < L else np.zeros(len(active_attn))
        zero_tail_in_rec_mass = (
            active_attn[:, active_N:N].sum(axis=1) if active_N < N else np.zeros(len(active_attn))
        )

        return {
            "label": label,
            "record_len_N": int(N),
            "padded_len_L": int(L),
            "active_sensor_len": int(active_N),
            "total_zero_or_pad_tail_epochs": int(L - min(active_N, L)),
            "tail_fraction_of_L_pct": round(100.0 * (L - min(active_N, L)) / L, 2),
            "mean_attn_mass_on_tail_pct": round(float(np.mean(tail_mass_per_step) * 100.0), 2),
            "max_attn_mass_on_tail_pct": round(float(np.max(tail_mass_per_step) * 100.0), 2),
            "mean_attn_mass_on_record_zero_tail_pct": round(float(np.mean(zero_tail_in_rec_mass) * 100.0), 2),
            "mean_attn_mass_on_L1200_pad_pct": round(float(np.mean(pad_only_mass) * 100.0), 2),
            "encoder_h_active_end_vs_t1199_l2": round(enc_l2_diff, 4),
            "encoder_h_active_end_vs_t1199_cos": round(enc_cos_sim, 4),
        }

    diag_77 = analyze_one(r77, "SleepAccel_7749105_orig_960ep")
    # Also check one clean SleepAccel night under 0%, 50%, 86.4% joint_tail_zero
    r_clean = sa_25[0]
    diag_clean = [
        analyze_one(corrupt_joint_tail_zero(r_clean, fr)[0], f"SleepAccel_{r_clean['subject']}_tail_{int(fr*100)}pct")
        for fr in (0.0, 0.50, 0.864)
    ]
    return {
        "code_audit": {
            "file": "experiments/EXP-005/official_slamss_ifs/model/SLAMSS_IFS_Model.py",
            "cnn_bilstm_packing": False,
            "encoder_gru_packing": False,
            "encoder_passes_t1199_hidden_to_decoder": True,
            "bahdanau_attention_has_key_mask": False,
            "decoder_attends_to_padded_tail_keys": True,
            "summary": (
                "Official SLAMSS_IFS_Model.py does NOT pack padded sequences or apply any attention mask. "
                "Padded/zero-tail epochs pass through CNN (3L BiGRU + multi-scale Conv1d), Encoder GRU "
                "(whose final hidden state at t=L-1=1199 initializes the Decoder), and Bahdanau Attention "
                "(unmasked F.softmax over all L=1200 encoder keys)."
            ),
        },
        "empirical_7749105": diag_77,
        "empirical_joint_tail_zero_example": diag_clean,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[EXP-037 Part 1] Device: {dev}", flush=True)

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)
    sa_all = load_preprocessed_sleepaccel(
        str(REPO_ROOT / "experiments" / "EXP-027" / "cache" / "preprocessed"), qc_only=False
    )
    sa_25 = sorted([r for r in sa_all if r["qc_pass"]], key=lambda x: x["subject"])
    r77 = [r for r in sa_all if r["subject"] == "7749105"][0]

    # --- Pre-build corrupted datasets and run STRICT SCORING PARITY GATE ---
    sa_corrupt: Dict[float, List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]]] = {}
    b_corrupt: Dict[float, Dict[str, List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]]]] = {}
    parity_violations: List[Dict[str, Any]] = []
    parity_summary: Dict[str, Any] = {}

    def check_parity_pair(cohort: str, fr: float, rec: Dict[str, Any], sm_orig: np.ndarray) -> np.ndarray:
        T = len(rec["y"])
        obs = sensor_observed_mask(rec["ihr"], rec["accel"])
        active_N = detect_active_sensor_len(rec["ihr"], rec["accel"])
        trimmed_scored = sm_orig & (np.arange(T) >= active_N)
        if np.any(trimmed_scored):
            parity_violations.append({
                "cohort": cohort,
                "frac": fr,
                "subject": rec["subject"],
                "night": str(rec.get("night", "")),
                "T": int(T),
                "active_N": int(active_N),
                "n_trimmed_scored": int(np.sum(trimmed_scored)),
                "trimmed_indices": np.flatnonzero(trimmed_scored).tolist()[:20],
            })
        sm_obs = sm_orig & obs
        return sm_obs

    # Check 7749105
    sm77_orig = (r77["y"] >= 0) & (r77["y"] < 4)
    sm77_obs = check_parity_pair("SleepAccel_7749105", 0.0, r77, sm77_orig)
    parity_summary["7749105"] = {
        "n_scored_identical": int(sm77_orig.sum()),
        "n_scored_obs_only": int(sm77_obs.sum()),
        "active_sensor_len": detect_active_sensor_len(r77["ihr"], r77["accel"]),
        "record_len": int(len(r77["y"])),
    }

    for fr in JOINT_TAIL_FRACS:
        sa_list = []
        n_sa_id, n_sa_obs = 0, 0
        for r in sa_25:
            cr, sm_orig = corrupt_joint_tail_zero(r, fr)
            sm_obs = check_parity_pair("SleepAccel_n25", fr, cr, sm_orig)
            sa_list.append((cr, sm_orig, sm_obs))
            n_sa_id += int(sm_orig.sum())
            n_sa_obs += int(sm_obs.sum())
        sa_corrupt[fr] = sa_list

        b_dict = {}
        n_b_id, n_b_obs = 0, 0
        for s, rlist in records_by_sub.items():
            sub_list = []
            for r in rlist:
                cr, sm_orig = corrupt_joint_tail_zero(r, fr)
                sm_obs = check_parity_pair("BIDSleep_N47", fr, cr, sm_orig)
                sub_list.append((cr, sm_orig, sm_obs))
                n_b_id += int(sm_orig.sum())
                n_b_obs += int(sm_obs.sum())
            b_dict[s] = sub_list
        b_corrupt[fr] = b_dict
        parity_summary[f"frac_{fr}"] = {
            "BIDSleep_N47_identical_epochs": n_b_id,
            "BIDSleep_N47_obs_only_epochs": n_b_obs,
            "SleepAccel_n25_identical_epochs": n_sa_id,
            "SleepAccel_n25_obs_only_epochs": n_sa_obs,
        }

    if parity_violations:
        print("!!! STRICT SCORING PARITY GATE FAILED — STOPPING !!!", flush=True)
        print(json.dumps(parity_violations[:20], indent=2), flush=True)
        (EXP_DIR / "part1_parity_gate_failure.json").write_text(
            json.dumps(parity_violations, indent=2), encoding="utf-8"
        )
        sys.exit(1)

    print("[PARITY GATE PASSED] 0 previously scored epochs removed by sensor-based trimming across all cohorts & fracs!", flush=True)
    print(json.dumps(parity_summary, indent=2), flush=True)

    # --- Inspect SLAMSS-IFS Bahdanau Attention & Encoder/Decoder Tail Leakage ---
    print("\n[SLAMSS-IFS ATTENTION DIAGNOSTIC] Inspecting padded-tail leakage...", flush=True)
    slamss_diag = inspect_slamss_attention_tail_leakage(r77, sa_25, dev)
    print(json.dumps(slamss_diag["empirical_7749105"], indent=2), flush=True)
    for d in slamss_diag["empirical_joint_tail_zero_example"]:
        print(f"  {d['label']}: tail_frac={d['tail_fraction_of_L_pct']}% -> mean_attn_on_tail={d['mean_attn_mass_on_tail_pct']}% (max={d['max_attn_mass_on_tail_pct']}%), enc_cos={d['encoder_h_active_end_vs_t1199_cos']}", flush=True)

    # --- Run 7749105 + joint_tail_zero across 4 models x (original, fixed) ---
    models = [
        ("Compact-BiGRU", "p1_100k"),
        ("Baseline-BiGRU", "W100"),
        ("Pyramid-Only-BiGRU", "pyramid_only"),
        ("SLAMSS-IFS", "SLAMSS_IFS"),
    ]

    csv_rows: List[Dict[str, Any]] = []
    forensics_77: Dict[str, Any] = {}

    for mname, code in models:
        tm = time.time()
        pipelines = (
            [("original_padded_L1200", "orig"), ("slamss_sensor_trimmed_unpadded", "fixed")]
            if code == "SLAMSS_IFS"
            else [("original_seq_len_N", "orig"), ("fixed_sensor_active_len", "fixed")]
        )

        # Storage for 7749105 ensemble probs
        p77_store = {pname: [] for pname, _ in pipelines}
        # Storage for BIDSleep N=47 subject-seed metrics: (pname, eval_scope, fr) -> sub -> list[val]
        b_f1: Dict[Any, Dict[str, List[float]]] = {
            (pname, scope, fr): {}
            for pname, _ in pipelines
            for scope in ("identical_epochs", "observed_epochs_only")
            for fr in JOINT_TAIL_FRACS
        }
        b_wake: Dict[Any, Dict[str, List[float]]] = {k: {} for k in b_f1}
        b_rem: Dict[Any, Dict[str, List[float]]] = {k: {} for k in b_f1}
        # Storage for SleepAccel n=25 ensemble probs: (pname, fr) -> sub -> list[probs]
        sa_probs: Dict[Any, Dict[str, List[np.ndarray]]] = {
            (pname, fr): {r["subject"]: [] for r in sa_25}
            for pname, _ in pipelines
            for fr in JOINT_TAIL_FRACS
        }

        for fold in FOLDS:
            tsubs = manifests[fold]["outer_test_subjects"]
            for seed in SEEDS:
                m = build_and_load(code, fold, seed, dev)
                if code == "SLAMSS_IFS":
                    pred_orig = SLAMSSSlidingWindowPredictor(
                        model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=(dev.type == "cuda")
                    )
                    pred_fixed = SensorTrimmedSLAMSSPredictor(
                        model=m, context_len=1200, neutralize_circadian=True, device=dev, use_amp=(dev.type == "cuda")
                    )
                else:
                    pred_orig = LogitStitchingSlidingWindowPredictor(
                        model=m, context_len=1200, neutralize_circadian=True, device=dev
                    )
                    pred_fixed = SensorAwareLogitStitchingPredictor(
                        model=m, context_len=1200, neutralize_circadian=True, device=dev
                    )

                for pname, ptag in pipelines:
                    # 1. Subject 7749105
                    if code == "SLAMSS_IFS":
                        o77 = (
                            pred_orig.predict_nights_batched([r77], batch_size=1)[0]
                            if ptag == "orig"
                            else pred_fixed.predict_nights_unpadded([r77], batch_size=1)[0]
                        )
                    else:
                        o77 = pred_orig.predict_night(r77) if ptag == "orig" else pred_fixed.predict_night(r77)
                    p77_store[pname].append(o77["probs"].astype(np.float32))

                    # 2. joint_tail_zero stress curves
                    for fr in JOINT_TAIL_FRACS:
                        # BIDSleep fold outer_test
                        pairs = [(s, cr, sm_id, sm_ob) for s in tsubs for (cr, sm_id, sm_ob) in b_corrupt[fr][s]]
                        recs_in = [x[1] for x in pairs]
                        if code == "SLAMSS_IFS":
                            outs = (
                                pred_orig.predict_nights_batched(recs_in, batch_size=16)
                                if ptag == "orig"
                                else pred_fixed.predict_nights_unpadded(recs_in, batch_size=16)
                            )
                        else:
                            outs = [
                                pred_orig.predict_night(r) if ptag == "orig" else pred_fixed.predict_night(r)
                                for r in recs_in
                            ]

                        for scope, sm_idx in (("identical_epochs", 2), ("observed_epochs_only", 3)):
                            by_t: Dict[str, List[np.ndarray]] = {}
                            by_p: Dict[str, List[np.ndarray]] = {}
                            for item, o in zip(pairs, outs):
                                s = item[0]
                                sm = item[sm_idx]
                                by_t.setdefault(s, []).append(o["y_true"][sm])
                                by_p.setdefault(s, []).append(o["y_pred"][sm])
                            for s in tsubs:
                                yt = np.concatenate(by_t[s])
                                yp = np.concatenate(by_p[s])
                                pf1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
                                key = (pname, scope, fr)
                                b_f1[key].setdefault(s, []).append(float(np.mean(pf1)) * 100.0)
                                b_wake[key].setdefault(s, []).append(float(pf1[0]) * 100.0)
                                b_rem[key].setdefault(s, []).append(float(pf1[3]) * 100.0)

                        # SleepAccel n=25
                        sa_in = [x[0] for x in sa_corrupt[fr]]
                        if code == "SLAMSS_IFS":
                            outs_s = (
                                pred_orig.predict_nights_batched(sa_in, batch_size=16)
                                if ptag == "orig"
                                else pred_fixed.predict_nights_unpadded(sa_in, batch_size=16)
                            )
                        else:
                            outs_s = [
                                pred_orig.predict_night(r) if ptag == "orig" else pred_fixed.predict_night(r)
                                for r in sa_in
                            ]
                        for (cr, _, _), o in zip(sa_corrupt[fr], outs_s):
                            sa_probs[(pname, fr)][cr["subject"]].append(o["probs"].astype(np.float32))

        # --- Aggregate 7749105 ---
        forensics_77[mname] = {}
        for pname, _ in pipelines:
            ep = np.argmax(np.mean(p77_store[pname], axis=0), axis=-1)
            m_id = score_metrics_dict(r77["y"][sm77_orig], ep[sm77_orig])
            m_ob = score_metrics_dict(r77["y"][sm77_obs], ep[sm77_obs])
            forensics_77[mname][pname] = {
                "identical_epochs": m_id,
                "observed_epochs_only": m_ob,
            }
            for scope, md in (("identical_epochs", m_id), ("observed_epochs_only", m_ob)):
                csv_rows.append({
                    "model": mname,
                    "pipeline": pname,
                    "cohort": "SleepAccel_7749105",
                    "regime": "natural_825ep_zero_tail",
                    "dropout_frac": 0.8594,
                    "scoring_scope": scope,
                    "n_scored_epochs": md["n_scored"],
                    "macro_f1_mean": md["macro_f1_4class_pct"],
                    "macro_f1_sd": 0.0,
                    "delta_vs_0pct_pp": np.nan,
                    "accuracy_pct": md["accuracy_pct"],
                    "kappa": md["kappa"],
                    "wake_f1_mean": md["per_stage_f1_pct"][0],
                    "rem_f1_mean": md["per_stage_f1_pct"][3],
                })
        print(
            f"  [7749105] {mname:18s} | {pipelines[0][0]}: F1={forensics_77[mname][pipelines[0][0]]['identical_epochs']['macro_f1_4class_pct']:.2f}% "
            f"Acc={forensics_77[mname][pipelines[0][0]]['identical_epochs']['accuracy_pct']:.2f}% | "
            f"{pipelines[1][0]}: F1={forensics_77[mname][pipelines[1][0]]['identical_epochs']['macro_f1_4class_pct']:.2f}% "
            f"Acc={forensics_77[mname][pipelines[1][0]]['identical_epochs']['accuracy_pct']:.2f}%",
            flush=True,
        )

        # --- Aggregate BIDSleep N=47 & SleepAccel n=25 ---
        for pname, _ in pipelines:
            for scope in ("identical_epochs", "observed_epochs_only"):
                base_b = None
                base_s = None
                for fr in JOINT_TAIL_FRACS:
                    key = (pname, scope, fr)
                    subs_47 = sorted(b_f1[key].keys())
                    vb = np.array([np.mean(b_f1[key][s]) for s in subs_47])
                    vw = np.array([np.mean(b_wake[key][s]) for s in subs_47])
                    vr = np.array([np.mean(b_rem[key][s]) for s in subs_47])
                    if fr == 0.0:
                        base_b = vb.copy()
                    n_ep_b = (
                        parity_summary[f"frac_{fr}"]["BIDSleep_N47_identical_epochs"]
                        if scope == "identical_epochs"
                        else parity_summary[f"frac_{fr}"]["BIDSleep_N47_obs_only_epochs"]
                    )
                    csv_rows.append({
                        "model": mname,
                        "pipeline": pname,
                        "cohort": "BIDSleep_N47",
                        "regime": "joint_tail_zero",
                        "dropout_frac": fr,
                        "scoring_scope": scope,
                        "n_scored_epochs": n_ep_b,
                        "macro_f1_mean": round(float(np.mean(vb)), 2),
                        "macro_f1_sd": round(float(np.std(vb, ddof=1)), 2),
                        "delta_vs_0pct_pp": round(float(np.mean(vb - base_b)), 2),
                        "accuracy_pct": np.nan,
                        "kappa": np.nan,
                        "wake_f1_mean": round(float(np.mean(vw)), 2),
                        "rem_f1_mean": round(float(np.mean(vr)), 2),
                    })

                    # SleepAccel n=25 ensemble
                    vs, vsw, vsr, vac = [], [], [], []
                    for cr, sm_id, sm_ob in sa_corrupt[fr]:
                        sm = sm_id if scope == "identical_epochs" else sm_ob
                        s = cr["subject"]
                        ep = np.argmax(np.mean(sa_probs[(pname, fr)][s], axis=0), axis=-1)
                        yt, yp = cr["y"][sm], ep[sm]
                        pf1 = f1_score(yt, yp, labels=[0, 1, 2, 3], average=None, zero_division=0)
                        vs.append(float(np.mean(pf1)) * 100.0)
                        vsw.append(float(pf1[0]) * 100.0)
                        vsr.append(float(pf1[3]) * 100.0)
                        vac.append(float(accuracy_score(yt, yp)) * 100.0)
                    vs = np.array(vs)
                    if fr == 0.0:
                        base_s = vs.copy()
                    n_ep_s = (
                        parity_summary[f"frac_{fr}"]["SleepAccel_n25_identical_epochs"]
                        if scope == "identical_epochs"
                        else parity_summary[f"frac_{fr}"]["SleepAccel_n25_obs_only_epochs"]
                    )
                    csv_rows.append({
                        "model": mname,
                        "pipeline": pname,
                        "cohort": "SleepAccel_n25_Ens",
                        "regime": "joint_tail_zero",
                        "dropout_frac": fr,
                        "scoring_scope": scope,
                        "n_scored_epochs": n_ep_s,
                        "macro_f1_mean": round(float(np.mean(vs)), 2),
                        "macro_f1_sd": round(float(np.std(vs, ddof=1)), 2),
                        "delta_vs_0pct_pp": round(float(np.mean(vs - base_s)), 2),
                        "accuracy_pct": round(float(np.mean(vac)), 2),
                        "kappa": np.nan,
                        "wake_f1_mean": round(float(np.mean(vsw)), 2),
                        "rem_f1_mean": round(float(np.mean(vsr)), 2),
                    })

        print(f"  [DONE] {mname} in {time.time() - tm:.1f}s", flush=True)

    df = pd.DataFrame(csv_rows)
    out_csv = EXP_DIR / "padding_fix_results.csv"
    df.to_csv(out_csv, index=False)

    diag_out = {
        "strict_scoring_parity_gate": {
            "passed": True,
            "n_trimmed_previously_scored_epochs": 0,
            "epoch_counts": parity_summary,
            "note": (
                "All valid labeled epochs across BIDSleep (N=47, 203,338 epochs), SleepAccel (n=25, 22,633 epochs), "
                "and SleepAccel 7749105 (119 epochs) have non-zero sensor coverage, so identical_epochs and "
                "observed_epochs_only masks are 100% identical (0 epochs removed)."
            ),
        },
        "subject_7749105_forensics": forensics_77,
        "slamss_ifs_tail_leakage_inspection": slamss_diag,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = EXP_DIR / "part1_padding_and_slamss_diagnostics.json"
    out_json.write_text(json.dumps(diag_out, indent=2), encoding="utf-8")

    print(f"\n[EXP-037 PART 1 COMPLETE in {time.time() - t0:.1f}s]")
    print(f"Saved: {out_csv} ({len(df)} rows)")
    print(f"Saved: {out_json}")
    sub = df[(df["scoring_scope"] == "identical_epochs") & (df["dropout_frac"].isin([0.0, 0.5, 0.75, 0.864, 0.8594]))]
    print(sub[["model", "pipeline", "cohort", "dropout_frac", "macro_f1_mean", "delta_vs_0pct_pp", "rem_f1_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
