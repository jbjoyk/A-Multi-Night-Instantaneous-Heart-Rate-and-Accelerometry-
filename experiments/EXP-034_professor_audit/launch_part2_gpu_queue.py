#!/usr/bin/env python3
"""
Parallel Dual-GPU Worker Queue for EXP-034 Part 2 Supplementary Training Runs.
File: experiments/EXP-034_professor_audit/launch_part2_gpu_queue.py

Runs up to `--workers-per-gpu` concurrent fold-seed jobs per GPU across all 8 Part 2 arms:
  W_10k, W_25k, W_50k, W100_ihr_only, W100_acc_only, W100_no_meta, W100_L60, W100_L600
"""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from typing import List, Tuple

OUT_DIR = os.path.abspath(os.path.dirname(__file__))
TRAIN_SCRIPT = os.path.join(OUT_DIR, "run_part2_train.py")

ALL_ARMS = [
    "W_10k",
    "W_25k",
    "W_50k",
    "W100_ihr_only",
    "W100_acc_only",
    "W100_no_meta",
    "W100_L60",
    "W100_L600",
]
FOLDS = [1, 2, 3, 4, 5]
SEEDS = [42, 123, 2024]


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Dual-GPU Queue for EXP-034 Part 2")
    parser.add_argument("--devices", type=str, nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--workers-per-gpu", type=int, default=3)
    parser.add_argument("--arms", type=str, nargs="+", default=ALL_ARMS)
    args = parser.parse_args()

    q: queue.Queue[Tuple[str, int, int]] = queue.Queue()
    total_jobs = 0
    skipped = 0
    for arm in args.arms:
        for fold in FOLDS:
            for seed in SEEDS:
                jpath = os.path.join(OUT_DIR, "part2_runs", arm, "run_results", f"{arm}_fold{fold}_seed{seed}.json")
                cpath = os.path.join(OUT_DIR, "part2_runs", arm, "checkpoints", f"{arm}_fold{fold}_seed{seed}.pt")
                if os.path.exists(jpath) and os.path.exists(cpath):
                    skipped += 1
                    continue
                q.put((arm, fold, seed))
                total_jobs += 1

    print(
        f"[QUEUE] Queued {total_jobs} jobs ({skipped} already completed) across "
        f"{args.devices} x {args.workers_per_gpu} workers/GPU.",
        flush=True,
    )
    if total_jobs == 0:
        return

    t0 = time.time()
    lock = threading.Lock()
    done_cnt = [0]
    failed: List[str] = []

    def worker(dev: str, wid: int) -> None:
        while True:
            try:
                arm, fold, seed = q.get_nowait()
            except queue.Empty:
                return
            cmd = [
                sys.executable,
                TRAIN_SCRIPT,
                "--arm", arm,
                "--device", dev,
                "--folds", str(fold),
                "--seeds", str(seed),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            with lock:
                done_cnt[0] += 1
                if proc.returncode != 0:
                    failed.append(f"{arm} F{fold} S{seed} on {dev}: {proc.stderr[-300:]}")
                    print(f"[FAIL {done_cnt[0]}/{total_jobs}] {arm} F{fold} S{seed} on {dev}", flush=True)
                else:
                    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
                    elapsed_min = (time.time() - t0) / 60.0
                    print(f"[{done_cnt[0]}/{total_jobs} | {elapsed_min:.1f}m] {last_line}", flush=True)
            q.task_done()

    threads = []
    for dev in args.devices:
        for wid in range(args.workers_per_gpu):
            th = threading.Thread(target=worker, args=(dev, wid), daemon=True)
            th.start()
            threads.append(th)

    for th in threads:
        th.join()

    print(f"[QUEUE DONE] Completed {done_cnt[0]}/{total_jobs} jobs in {(time.time()-t0)/60.0:.1f} min. Failed={len(failed)}", flush=True)
    if failed:
        for err in failed:
            print("  ERROR:", err, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
