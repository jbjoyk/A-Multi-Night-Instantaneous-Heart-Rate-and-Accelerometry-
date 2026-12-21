"""
run_exp036_compact_matched.py: EXP-036 Two-Recipe Matched Driver for Compact-BiGRU (p1_100k).

Locked Configuration (RERUN_RULE.md):
  - Architecture: p1_100k (ScaledConventionalCNNBiGRU, 98,940 params, +0 with n_meta=5, 0 BatchNorm layers)
  - Two Recipes (both 500 epochs, identical 5-channel x_meta with clock + elapsed time, persistent Adam):
      * recipe_orig: lr=1e-4,   micro_batch_size=4 x grad_accum_steps=1 (effective B=4)
      * recipe_pub:  lr=1.5e-4, micro_batch_size=4 x grad_accum_steps=5 (effective B=20)
  - Partial final accumulation window scaled by min(accum_steps, remaining_batches) and flushed at epoch end.
  - Loss:         FP32 valid-epoch mean (CE + 0.01 * RCCLoss with get_official_weights()), outside AMP autocast.
  - Checkpoints:  best_ckpt.pt strictly on inner_val Macro-F1; last_ckpt.pt every epoch for --resume;
                  logs BOTH best inner_val epoch & final epoch 500 on outer_test.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

EXP036_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EXP036_DIR, "..", ".."))
EXP021_DIR = os.path.join(REPO_ROOT, "experiments", "EXP-021")
EXP030_DIR = os.path.join(REPO_ROOT, "experiments", "EXP-030")
for _p in (REPO_ROOT, EXP021_DIR, EXP030_DIR, EXP036_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp030_models import build_exp030_model
from official_slamss_ifs_adapter import OfficialSLAMSSCompositeLoss
from exp036_common import (
    AUTHORITATIVE_MANIFEST_CSV_DEFAULT,
    CACHE_DIR_DEFAULT,
    MANIFESTS_DIR_DEFAULT,
    aggregate_night_predictions,
    assert_no_batchnorm,
    atomic_json_save,
    atomic_torch_save,
    build_meta_5ch,
    get_rng_state,
    load_all_bidsleep_records_with_clock,
    set_deterministic_seed,
    set_rng_state,
    verify_manifests_and_splits,
)

EXPECTED_COMPACT_PARAMS = 98940

RECIPE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "orig": {"name": "recipe_orig", "lr": 1.0e-4, "micro_batch_size": 4, "grad_accum_steps": 1},
    "pub":  {"name": "recipe_pub",  "lr": 1.5e-4, "micro_batch_size": 4, "grad_accum_steps": 5},
}


class CompactMatchedDataset(Dataset):
    """L=1200 random-crop dataset for Compact-BiGRU (p1_100k) with verified clock + elapsed time."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        context_len: int = 1200,
        random_crop: bool = True,
        seed: Optional[int] = None,
    ):
        assert len(records) > 0
        self.records = records
        self.context_len = int(context_len)
        self.random_crop = bool(random_crop)
        self.rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        native_len = len(rec["y"])
        L = self.context_len

        if native_len > L:
            s = int(self.rng.randint(0, native_len - L + 1)) if self.random_crop else 0
            e = s + L
            ihr_s = rec["ihr"][s:e]
            acc_s = rec["accel"][s:e]
            freq_s = rec["freq"][s:e]
            clk_s = rec["clock"][s:e]
            time_s = rec["time"][s:e]
            y_s = rec["y"][s:e]
            mask_s = np.ones(L, dtype=bool)
            seq_len = L
        else:
            pad = L - native_len
            seq_len = native_len
            ihr_s = np.pad(rec["ihr"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            acc_s = np.pad(rec["accel"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            freq_s = np.pad(rec["freq"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            clk_s = np.pad(rec["clock"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            time_s = np.pad(rec["time"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            y_s = np.pad(rec["y"], (0, pad), mode="constant", constant_values=-100)
            mask_s = np.zeros(L, dtype=bool)
            mask_s[:native_len] = True

        x_meta = build_meta_5ch(ihr_s, freq_s, clk_s, time_s)
        return {
            "ihr": torch.from_numpy(ihr_s.astype(np.float32)),
            "accel": torch.from_numpy(acc_s.astype(np.float32)),
            "meta": torch.from_numpy(x_meta),
            "y": torch.from_numpy(y_s.astype(np.int64)),
            "mask": torch.from_numpy(mask_s),
            "seq_len": torch.tensor(seq_len, dtype=torch.int64),
        }


@torch.no_grad()
def evaluate_compact_sliding(
    model: torch.nn.Module,
    records: List[Dict[str, Any]],
    device: torch.device,
    context_len: int = 1200,
    batch_size: int = 16,
    use_amp: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """50%-overlap sliding-window batched inference for Compact-BiGRU (p1_100k) with clock+time."""
    model.eval()
    L = context_len
    stride = max(1, L // 2)
    margin = int(np.floor(0.25 * L))

    ihr_list, acc_list, meta_list, slen_list = [], [], [], []
    win_index: List[Tuple[int, bool, int, int]] = []
    prob_sums: List[np.ndarray] = []
    counts_list: List[np.ndarray] = []

    for rec_idx, rec in enumerate(records):
        N = len(rec["y"])
        prob_sums.append(np.zeros((N, 4), dtype=np.float64))
        counts_list.append(np.zeros(N, dtype=np.float64))

        if N <= L:
            pad = L - N
            ihr_p = np.pad(rec["ihr"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            acc_p = np.pad(rec["accel"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            freq_p = np.pad(rec["freq"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            clk_p = np.pad(rec["clock"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            time_p = np.pad(rec["time"], ((0, pad), (0, 0)), mode="constant", constant_values=0.0)
            ihr_list.append(ihr_p)
            acc_list.append(acc_p)
            meta_list.append(build_meta_5ch(ihr_p, freq_p, clk_p, time_p))
            slen_list.append(N)
            win_index.append((rec_idx, True, 0, N))
        else:
            w_starts = sorted(list(set(range(0, N - L + 1, stride)) | {N - L}))
            for w in w_starts:
                ihr_w = rec["ihr"][w : w + L]
                acc_w = rec["accel"][w : w + L]
                ihr_list.append(ihr_w)
                acc_list.append(acc_w)
                meta_list.append(
                    build_meta_5ch(
                        ihr_w,
                        rec["freq"][w : w + L],
                        rec["clock"][w : w + L],
                        rec["time"][w : w + L],
                    )
                )
                slen_list.append(L)
                win_index.append((rec_idx, False, w, N))

    all_probs_chunks: List[np.ndarray] = []
    for start in range(0, len(ihr_list), batch_size):
        end = min(start + batch_size, len(ihr_list))
        x_ihr = torch.from_numpy(np.stack(ihr_list[start:end], axis=0)).to(device, non_blocking=True)
        x_acc = torch.from_numpy(np.stack(acc_list[start:end], axis=0)).to(device, non_blocking=True)
        x_meta = torch.from_numpy(np.stack(meta_list[start:end], axis=0)).to(device, non_blocking=True)
        slens = torch.tensor(slen_list[start:end], dtype=torch.int64, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x_ihr, x_acc, x_meta, targets=None, seq_lens=slens)
        all_probs_chunks.append(F.softmax(out["logits"].float(), dim=-1).cpu().numpy())
    all_probs = np.concatenate(all_probs_chunks, axis=0)

    for k, (rec_idx, is_short, w, N) in enumerate(win_index):
        pw = all_probs[k]
        if is_short:
            prob_sums[rec_idx][:N] += pw[:N]
            counts_list[rec_idx][:N] += 1.0
        elif w == 0:
            end_idx = L - margin
            prob_sums[rec_idx][0:end_idx] += pw[0:end_idx]
            counts_list[rec_idx][0:end_idx] += 1.0
        elif w == N - L:
            dest_start = w + margin
            prob_sums[rec_idx][dest_start:N] += pw[margin:L]
            counts_list[rec_idx][dest_start:N] += 1.0
        else:
            dest_start = w + margin
            dest_end = w + L - margin
            prob_sums[rec_idx][dest_start:dest_end] += pw[margin : L - margin]
            counts_list[rec_idx][dest_start:dest_end] += 1.0

    night_preds: List[Dict[str, Any]] = []
    for rec_idx, rec in enumerate(records):
        counts = counts_list[rec_idx]
        assert np.all(counts > 0), f"Uncovered epochs in {rec['subject']}/{rec['night']}"
        probs = prob_sums[rec_idx] / np.maximum(counts[:, None], 1e-12)
        night_preds.append(
            {
                "subject": rec["subject"],
                "night": rec["night"],
                "y_true": rec["y"],
                "y_pred": np.argmax(probs, axis=-1),
            }
        )
    return aggregate_night_predictions(night_preds)


def run_fold_recipe(
    fold: int,
    seed: int,
    recipe_key: str,
    manifest: Dict[str, Any],
    records_by_sub: Dict[str, List[Dict[str, Any]]],
    feature_stats: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rcfg = RECIPE_CONFIGS[recipe_key]
    recipe_name = rcfg["name"]
    lr = float(rcfg["lr"])
    micro_bs = int(rcfg["micro_batch_size"])
    accum_steps = int(rcfg["grad_accum_steps"])
    eff_bs = micro_bs * accum_steps

    out_root = os.path.join(args.output_dir, "smoke_test") if args.smoke_test else args.output_dir
    runs_dir = os.path.join(out_root, "run_results")
    ckpt_dir = os.path.join(out_root, "checkpoints", f"compact_{recipe_key}_fold{fold}_seed{seed}")
    os.makedirs(runs_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    run_json_path = os.path.join(runs_dir, f"compact_{recipe_key}_fold{fold}_seed{seed}.json")
    best_ckpt_path = os.path.join(ckpt_dir, "best_ckpt.pt")
    last_ckpt_path = os.path.join(ckpt_dir, "last_ckpt.pt")

    if (not args.smoke_test) and (not args.force) and os.path.exists(run_json_path):
        print(f"[SKIP] Completed run exists: {run_json_path}")
        return {}

    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    set_deterministic_seed(seed)

    train_records = [r for s in manifest["inner_train_subjects"] for r in records_by_sub[s]]
    val_records = [r for s in manifest["inner_val_subjects"] for r in records_by_sub[s]]
    test_records = [r for s in manifest["outer_test_subjects"] for r in records_by_sub[s]]

    model = build_exp030_model("p1_100k", loss_type="rccloss").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_COMPACT_PARAMS, (
        f"Expected Compact-BiGRU (p1_100k) to have {EXPECTED_COMPACT_PARAMS:,} params, got {n_params:,}"
    )
    assert_no_batchnorm(model, "Compact-BiGRU (p1_100k)")

    loss_fn = OfficialSLAMSSCompositeLoss(rcc_weight=0.01, n_classes=4).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    train_dataset = CompactMatchedDataset(
        records=train_records, context_len=args.context_len, random_crop=True, seed=seed
    )
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=micro_bs,
        shuffle=True,
        generator=dl_gen,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    first_b = next(iter(train_loader))
    assert float(first_b["meta"][:, :, 1].abs().max()) > 0.0, "clock feature meta[:,1] is all-zero!"
    assert float(first_b["meta"][:, :, 2].abs().max()) > 0.0, "time feature meta[:,2] is all-zero!"

    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    total_optimizer_steps = 0
    history: List[Dict[str, float]] = []

    if args.resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        total_optimizer_steps = int(ckpt["total_optimizer_steps"])
        history = list(ckpt["history"])
        if "rng_state" in ckpt:
            set_rng_state(ckpt["rng_state"], device)
        print(
            f"[RESUME] Compact ({recipe_name}) F{fold} S{seed} at epoch {start_epoch}/{args.max_epochs}"
        )
    else:
        for p in (best_ckpt_path, last_ckpt_path):
            if os.path.exists(p):
                os.remove(p)

    n_batches = len(train_loader)
    print("=" * 84)
    print(
        f"EXP-036 COMPACT-BiGRU (p1_100k) | {recipe_name} | Fold {fold}/5 | Seed {seed} | "
        f"Device: {device} | Params: {n_params:,} (0 BatchNorm)"
    )
    print(
        f"Recipe: lr={lr}, micro_B={micro_bs} x accum={accum_steps} "
        f"(eff_B={eff_bs}, drop_last=False), epochs={args.max_epochs} (no early stop), AMP={use_amp}"
    )
    print("=" * 84)

    t_start = time.time()
    for epoch in range(start_epoch, args.max_epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_samples = 0

        for step_idx, batch in enumerate(train_loader):
            x_ihr = batch["ihr"].to(device, non_blocking=True)
            x_acc = batch["accel"].to(device, non_blocking=True)
            x_meta = batch["meta"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            slens = batch["seq_len"].to(device, non_blocking=True)

            group_start = (step_idx // accum_steps) * accum_steps
            cur_accum = min(accum_steps, n_batches - group_start)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x_ihr, x_acc, x_meta, targets=None, seq_lens=slens)
            loss = loss_fn(out["logits"], y, mask=mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at Compact {recipe_key} F{fold} Ep{epoch}: {loss}")

            scaler.scale(loss / float(cur_accum)).backward()
            bs = x_ihr.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

            if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                total_optimizer_steps += 1

        train_loss = running_loss / max(n_samples, 1)

        val_pooled, _ = evaluate_compact_sliding(
            model, val_records, device=device, context_len=args.context_len,
            batch_size=args.val_batch_size, use_amp=use_amp
        )
        val_f1 = float(val_pooled["macro_f1"])
        ep_sec = time.time() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "optimizer_steps": total_optimizer_steps,
                "train_loss": round(train_loss, 6),
                "val_macro_f1": round(val_f1, 6),
                "val_accuracy": round(float(val_pooled["accuracy"]), 6),
                "val_weighted_f1": round(float(val_pooled["weighted_f1"]), 6),
                "val_kappa": round(float(val_pooled["kappa"]), 6),
                "epoch_sec": round(ep_sec, 3),
            }
        )

        marker = ""
        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_epoch = epoch
            atomic_torch_save(
                {
                    "fold": fold,
                    "seed": seed,
                    "recipe": recipe_name,
                    "epoch": epoch,
                    "optimizer_steps": total_optimizer_steps,
                    "val_macro_f1": val_f1,
                    "model_state_dict": model.state_dict(),
                    "n_parameters": n_params,
                },
                best_ckpt_path,
            )
            marker = " * BEST"

        atomic_torch_save(
            {
                "fold": fold,
                "seed": seed,
                "recipe": recipe_name,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "total_optimizer_steps": total_optimizer_steps,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
                "rng_state": get_rng_state(device),
            },
            last_ckpt_path,
        )

        if epoch <= 5 or epoch % args.log_every == 0 or epoch == args.max_epochs or marker:
            print(
                f"[Compact-{recipe_key} F{fold}] Ep {epoch:03d}/{args.max_epochs:03d} (steps={total_optimizer_steps:5d}) | "
                f"Loss={train_loss:.4f} | Val F1={val_f1:.4f} | Val Acc={val_pooled['accuracy']:.4f} | "
                f"{ep_sec:.2f}s{marker}"
            )

    total_train_sec = time.time() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_reserved(device) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    )

    final_test_pooled, final_test_per_sub = evaluate_compact_sliding(
        model, test_records, device=device, context_len=args.context_len,
        batch_size=args.val_batch_size, use_amp=use_amp
    )

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    assert int(best_ckpt["epoch"]) == best_epoch
    model.load_state_dict(best_ckpt["model_state_dict"])
    best_test_pooled, best_test_per_sub = evaluate_compact_sliding(
        model, test_records, device=device, context_len=args.context_len,
        batch_size=args.val_batch_size, use_amp=use_amp
    )

    ep_secs = [h["epoch_sec"] for h in history]
    ep2_plus_mean = float(np.mean(ep_secs[1:])) if len(ep_secs) > 1 else float(ep_secs[0])

    payload = {
        "experiment_id": "EXP-036",
        "model_name": "Compact_BiGRU_p1_100k",
        "recipe": recipe_name,
        "recipe_key": recipe_key,
        "n_parameters": n_params,
        "batchnorm_layers": 0,
        "fold": fold,
        "seed": seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "lr": lr,
        "micro_batch_size": micro_bs,
        "grad_accum_steps": accum_steps,
        "effective_batch_size": eff_bs,
        "max_epochs": args.max_epochs,
        "amp_enabled": use_amp,
        "smoke_test": bool(args.smoke_test),
        "feature_stats": feature_stats,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "final_epoch": args.max_epochs,
        "final_val_macro_f1": float(history[-1]["val_macro_f1"]),
        "total_optimizer_steps": total_optimizer_steps,
        "train_time_sec": round(total_train_sec, 2),
        "epoch_sec_ep2_plus_mean": round(ep2_plus_mean, 3),
        "peak_vram_reserved_mb": round(peak_vram_mb, 2),
        "best_ckpt_test_pooled": best_test_pooled,
        "best_ckpt_test_per_subject": best_test_per_sub,
        "final_ckpt_test_pooled": final_test_pooled,
        "final_ckpt_test_per_subject": final_test_per_sub,
        "training_history": history,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "SMOKE_TEST_PASSED" if args.smoke_test else "COMPLETED",
    }
    atomic_json_save(payload, run_json_path)

    print(
        f"[DONE Compact-{recipe_key} F{fold}] BestEp={best_epoch} (ValF1={best_val_f1:.4f}, TestF1={best_test_pooled['macro_f1']:.4f}) | "
        f"FinalEp={args.max_epochs} (TestF1={final_test_pooled['macro_f1']:.4f}) | "
        f"Ep2+ mean={ep2_plus_mean:.2f}s | PeakVRAM={peak_vram_mb:.1f} MiB"
    )
    del model, optimizer, scaler, train_loader, train_dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-036 Compact-BiGRU (p1_100k) Two-Recipe Driver")
    parser.add_argument("--cache-dir", default=CACHE_DIR_DEFAULT)
    parser.add_argument("--manifests-dir", default=MANIFESTS_DIR_DEFAULT)
    parser.add_argument("--authoritative-manifest-csv", default=AUTHORITATIVE_MANIFEST_CSV_DEFAULT)
    parser.add_argument("--output-dir", default=EXP036_DIR)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recipe", choices=["orig", "pub", "both"], default="both")
    parser.add_argument("--context-len", type=int, default=1200)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    manifests = verify_manifests_and_splits(args.manifests_dir, args.authoritative_manifest_csv)
    records_by_sub, feature_stats = load_all_bidsleep_records_with_clock(args.cache_dir)
    print(
        f"Loaded {feature_stats['n_nights']} nights ({feature_stats['n_subjects']} subjects) | "
        f"clock=[{feature_stats['clock_min']:.4f}, {feature_stats['clock_max']:.4f}] "
        f"(mean={feature_stats['clock_mean']:.4f}, NaNs={feature_stats['clock_nans']}) | "
        f"time=[{feature_stats['time_min']:.4f}, {feature_stats['time_max']:.4f}]"
    )
    recipes = ["orig", "pub"] if args.recipe == "both" else [args.recipe]
    for recipe_key in recipes:
        for fold in args.folds:
            run_fold_recipe(fold, args.seed, recipe_key, manifests[fold], records_by_sub, feature_stats, args)


if __name__ == "__main__":
    main()
