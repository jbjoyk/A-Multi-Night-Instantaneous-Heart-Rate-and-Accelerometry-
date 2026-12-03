#!/usr/bin/env python3
"""
EXP-034 Professor Audit — PART 2: Targeted Supplementary Training Runs
File: experiments/EXP-034_professor_audit/run_part2_train.py

Uses the exact EXP-031 training recipe (Adam lr=1e-4, wd=0.0, max_epochs=100,
min_epochs=40, patience=25, grad_clip=1.0, FP32 CE + 0.01*RCCLoss outside autocast,
LogitStitchingSlidingWindowPredictor, review_package/fold_manifests.csv SHA-256 36d84020)
to train:
  Capacity Breakpoint Sweep:
    - W_10k  (d_enc=16, d_temp=20, head_hidden=16 -> 10,124 params)
    - W_25k  (d_enc=24, d_temp=36, head_hidden=24 -> 25,060 params)
    - W_50k  (d_enc=32, d_temp=56, head_hidden=32 -> 50,388 params)
  Modality Ablations on W100 (163,940 params):
    - W100_ihr_only  (x_accel zeroed)
    - W100_acc_only  (x_ihr zeroed)
    - W100_no_meta   (x_meta zeroed)
  Context Ablations on W100 (163,940 params, token- and step-matched per epoch):
    - W100_L60   (context_len=60,  20 crops/night, B=80 -> 4,800 tokens/step, 40 steps/epoch)
    - W100_L600  (context_len=600,  2 crops/night, B=8  -> 4,800 tokens/step, 40 steps/epoch)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
for _p in [
    REPO_ROOT,
    os.path.join(REPO_ROOT, "experiments", "EXP-018"),
    os.path.join(REPO_ROOT, "experiments", "EXP-029"),
    os.path.join(REPO_ROOT, "experiments", "EXP-030"),
    os.path.join(REPO_ROOT, "experiments", "EXP-031"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp018_dataset import RandomCropSleepDataset  # noqa: E402
from exp029_calibration import LogitStitchingSlidingWindowPredictor  # noqa: E402
from exp030_models import ScaledConventionalCNNBiGRU  # noqa: E402
from run_exp031_width_sweep import (  # noqa: E402
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    FOLDS_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    SEEDS_DEFAULT,
    compute_stage_loss_fp32,
    evaluate_records,
    load_all_records_by_subject,
    set_deterministic_seed,
    sha256_file,
    verify_manifests_and_splits,
)


PART2_ARMS: Dict[str, Dict[str, Any]] = {
    "W_10k": {
        "d_enc": 16, "d_temp": 20, "head_hidden": 16, "expected_params": 10124,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "none",
    },
    "W_25k": {
        "d_enc": 24, "d_temp": 36, "head_hidden": 24, "expected_params": 25060,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "none",
    },
    "W_50k": {
        "d_enc": 32, "d_temp": 56, "head_hidden": 32, "expected_params": 50388,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "none",
    },
    "W100_ihr_only": {
        "d_enc": 64, "d_temp": 96, "head_hidden": 64, "expected_params": 163940,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "ihr_only",
    },
    "W100_acc_only": {
        "d_enc": 64, "d_temp": 96, "head_hidden": 64, "expected_params": 163940,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "acc_only",
    },
    "W100_no_meta": {
        "d_enc": 64, "d_temp": 96, "head_hidden": 64, "expected_params": 163940,
        "context_len": 1200, "crops_per_night": 1, "batch_size": 4, "mask_mode": "no_meta",
    },
    "W100_L60": {
        "d_enc": 64, "d_temp": 96, "head_hidden": 64, "expected_params": 163940,
        "context_len": 60, "crops_per_night": 20, "batch_size": 80, "mask_mode": "none",
    },
    "W100_L600": {
        "d_enc": 64, "d_temp": 96, "head_hidden": 64, "expected_params": 163940,
        "context_len": 600, "crops_per_night": 2, "batch_size": 8, "mask_mode": "none",
    },
}


class ModalityMaskedWrapper(nn.Module):
    """Wraps ScaledConventionalCNNBiGRU to cleanly zero ablated modalities in both train and eval."""

    def __init__(self, base: ScaledConventionalCNNBiGRU, mask_mode: str = "none"):
        super().__init__()
        self.base = base
        self.mask_mode = mask_mode
        # Expose loss attributes expected by compute_stage_loss_fp32
        self.n_classes = base.n_classes
        self.use_rcc_loss = base.use_rcc_loss
        self.ce_loss = base.ce_loss
        self.rcc_loss = base.rcc_loss

    def forward(
        self,
        x_ihr: torch.Tensor,
        x_accel: torch.Tensor,
        x_meta: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        subject_idx: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.mask_mode == "ihr_only":
            x_accel = torch.zeros_like(x_accel)
        elif self.mask_mode == "acc_only":
            # Zero both raw IHR and IHR-derived metadata channels [freq, clock, time, hr_mean, hr_std]
            # so ACC-only has strictly zero cardiac information leakage.
            x_ihr = torch.zeros_like(x_ihr)
            x_meta = torch.zeros_like(x_meta)
        elif self.mask_mode == "no_meta":
            x_meta = torch.zeros_like(x_meta)
        return self.base(
            x_ihr=x_ihr,
            x_accel=x_accel,
            x_meta=x_meta,
            targets=targets,
            mask=mask,
            subject_idx=subject_idx,
            seq_lens=seq_lens,
        )


class MultiCropWrapperDataset(Dataset):
    """Repeats RandomCropSleepDataset K times per epoch so short-context arms match tokens/epoch."""

    def __init__(self, base_ds: RandomCropSleepDataset, crops_per_night: int = 1):
        self.base_ds = base_ds
        self.crops_per_night = crops_per_night

    def __len__(self) -> int:
        return len(self.base_ds) * self.crops_per_night

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.base_ds[idx % len(self.base_ds)]


def build_part2_model(arm: str) -> nn.Module:
    cfg = PART2_ARMS[arm]
    base = ScaledConventionalCNNBiGRU(
        d_enc=cfg["d_enc"],
        d_temp=cfg["d_temp"],
        head_hidden=cfg["head_hidden"],
        n_classes=4,
        n_meta=5,
        dropout=0.2,
        use_rcc_loss=True,
    )
    n_params = sum(p.numel() for p in base.parameters())
    assert n_params == cfg["expected_params"], f"{arm}: expected {cfg['expected_params']}, got {n_params}"
    if cfg["mask_mode"] != "none":
        return ModalityMaskedWrapper(base, mask_mode=cfg["mask_mode"])
    return base


def run_fold_seed(
    arm: str,
    fold: int,
    seed: int,
    manifest: Dict[str, Any],
    records_by_sub: Dict[str, List[Dict[str, np.ndarray]]],
    device_str: str,
    force: bool = False,
) -> Dict[str, Any]:
    cfg = PART2_ARMS[arm]
    arm_dir = os.path.join(OUT_DIR, "part2_runs", arm)
    runs_dir = os.path.join(arm_dir, "run_results")
    ckpt_dir = os.path.join(arm_dir, "checkpoints")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    run_json_path = os.path.join(runs_dir, f"{arm}_fold{fold}_seed{seed}.json")
    ckpt_path = os.path.join(ckpt_dir, f"{arm}_fold{fold}_seed{seed}.pt")

    if (not force) and os.path.exists(run_json_path) and os.path.exists(ckpt_path):
        print(f"[SKIP] {arm} F{fold} S{seed} already done.", flush=True)
        with open(run_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    device = torch.device(device_str)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.set_device(device)
        gc.collect()
        torch.cuda.empty_cache()

    set_deterministic_seed(seed)

    train_subs = manifest["inner_train_subjects"]
    val_subs = manifest["inner_val_subjects"]
    test_subs = manifest["outer_test_subjects"]
    train_records = [r for s in train_subs for r in records_by_sub[s]]
    val_records = [r for s in val_subs for r in records_by_sub[s]]
    test_records = [r for s in test_subs for r in records_by_sub[s]]

    subject_to_idx = {s: i for i, s in enumerate(sorted(train_subs))}
    base_ds = RandomCropSleepDataset(
        records=train_records,
        subject_to_idx=subject_to_idx,
        context_len=cfg["context_len"],
        neutralize_circadian=True,
        seed=seed,
    )
    train_ds = MultiCropWrapperDataset(base_ds, crops_per_night=cfg["crops_per_night"])
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=dl_gen,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = build_part2_model(arm).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    max_epochs = 100
    min_epochs = 40
    patience = 25
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            x_ihr = batch["ihr"].to(device, non_blocking=True)
            x_acc = batch["accel"].to(device, non_blocking=True)
            x_meta = batch["meta"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            seq_len = batch["seq_len"]

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x_ihr=x_ihr, x_accel=x_acc, x_meta=x_meta, seq_lens=seq_len)

            loss = compute_stage_loss_fp32(model, out["logits"], y, mask)
            assert torch.isfinite(loss), f"Non-finite loss at {arm} F{fold} S{seed} ep{epoch}: {loss}"

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        val_predictor = LogitStitchingSlidingWindowPredictor(
            model=model,
            context_len=cfg["context_len"],
            neutralize_circadian=True,
            device=device,
        )
        val_pooled, _ = evaluate_records(val_predictor, val_records)
        val_f1 = val_pooled["macro_f1"]

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            tmp_ckpt = ckpt_path + ".tmp"
            torch.save(model.state_dict(), tmp_ckpt)
            os.replace(tmp_ckpt, ckpt_path)
        else:
            epochs_no_improve += 1

        if epoch >= min_epochs and epochs_no_improve >= patience:
            break

    wall_sec = time.time() - t_start
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    test_predictor = LogitStitchingSlidingWindowPredictor(
        model=model,
        context_len=cfg["context_len"],
        neutralize_circadian=True,
        device=device,
    )
    test_pooled, test_per_sub = evaluate_records(test_predictor, test_records)

    result = {
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "n_params": n_params,
        "context_len": cfg["context_len"],
        "mask_mode": cfg["mask_mode"],
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "wall_sec": wall_sec,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "outer_test_pooled": test_pooled,
        "outer_test_per_subject": test_per_sub,
    }
    tmp_json = run_json_path + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp_json, run_json_path)

    print(
        f"[DONE {arm} F{fold} S{seed} on {device_str}] best_ep={best_epoch} | "
        f"Test F1={test_pooled['macro_f1']*100:.2f}% | Time={wall_sec:.1f}s",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-034 Part 2 Supplementary Training Driver")
    parser.add_argument("--arm", type=str, required=True, choices=list(PART2_ARMS.keys()))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS_DEFAULT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifests = verify_manifests_and_splits(MANIFESTS_DIR_DEFAULT, AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    records_by_sub = load_all_records_by_subject(CACHE_DIR_DEFAULT)

    for fold in args.folds:
        for seed in args.seeds:
            run_fold_seed(args.arm, fold, seed, manifests[fold], records_by_sub, args.device, args.force)


if __name__ == "__main__":
    main()
