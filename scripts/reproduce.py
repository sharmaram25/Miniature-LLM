"""Reproduce every number in README.md with one command.

    python scripts/reproduce.py            # full pipeline (~2.5 h on an RTX 3050 Laptop GPU)
    python scripts/reproduce.py --quick    # small isolated pass to check the pipeline (~2 min)

Steps: tests -> data + tokenizer -> scaling study -> flagship training -> BPC eval -> ablations ->
profiling -> plots -> samples.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> None:
    print(f"\n$ {' '.join(args)}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny data / steps, to validate the pipeline")
    args = ap.parse_args()

    run(["-m", "pytest", "tests/"])
    if args.quick:  # isolated dirs: never touches data/tinystories, checkpoints/best.pt or runs/
        q = ["train.data_dir=data/quick", "train.out_dir=checkpoints/quick"]
        run(["-m", "src.data.prepare", "--out", "data/quick", "--n_train", "20000", "--n_val", "2000",
             "--tok_train_docs", "20000"])
        run(["-m", "src.training.train", "--config", "configs/tiny_smoke.yaml",
             "--set", *q, "train.run_name=quick_smoke", "train.log_dir=checkpoints/quick/logs_smoke"])
        run(["-m", "src.training.train", "--config", "configs/main_4gb.yaml",
             "--set", *q, "train.run_name=quick_main", "train.log_dir=checkpoints/quick/logs_main",
             "train.max_steps=200", "train.eval_interval=100", "train.warmup_steps=20"])
        run(["-m", "src.inference.generate", "--ckpt", "checkpoints/quick/best.pt", "--seed", "7"])
        return
    run(["-m", "src.data.prepare"])
    run(["-m", "src.eval.scaling"])
    run(["-m", "src.training.train", "--config", "configs/main_4gb.yaml"])
    run(["-m", "src.eval.bpc", "--ckpt", "checkpoints/best.pt"])
    run(["-m", "src.eval.ablations"])
    run(["-m", "src.eval.profile_sys", "--ckpt", "checkpoints/best.pt"])
    run(["scripts/plot_metrics.py"])
    run(["-m", "src.inference.generate", "--ckpt", "checkpoints/best.pt", "--seed", "7"])


if __name__ == "__main__":
    main()
