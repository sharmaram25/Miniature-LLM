"""Small-scale scaling study: loss vs. parameters and vs. training compute.

Five model sizes (width and depth scaled together, same recipe otherwise) are trained on the
*same* token budget with the same data order. Every validation point along each run is logged
with its training compute C = 6 * N * D (N = non-embedding params, D = tokens seen; the
Kaplan et al. convention), which gives a loss-vs-compute frontier. Final losses are fit with a
saturating power law  L(N) = E + A * N^(-alpha).

Usage:
    python -m src.eval.scaling                       # 30M tokens per size (~30 min on an RTX 3050)
    python -m src.eval.scaling --tokens 5e6          # quick
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model.config import ModelConfig
from src.training.train import TrainConfig, train

OUT = Path("runs/scaling")

# name -> (d_model, n_layer, n_head, n_kv_head, peak lr). LR decreases mildly with width.
SIZES: dict[str, tuple[int, int, int, int, float]] = {
    "xs": (128, 4, 4, 2, 3e-3),
    "s": (192, 6, 6, 3, 2.5e-3),
    "m": (256, 8, 8, 4, 2e-3),
    "l": (384, 8, 8, 4, 1.5e-3),
    "xl": (512, 8, 8, 4, 1.2e-3),
}


def model_config(d: int, layers: int, heads: int, kv: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=4096, block_size=512, n_layer=layers, n_head=heads, n_kv_head=kv, d_model=d,
        mlp_type="swiglu", norm_type="rmsnorm", pos_type="rope", qk_norm=True, z_loss_coef=1e-4,
    )


def fit_power_law(n: np.ndarray, loss: np.ndarray) -> dict[str, float]:
    """Fit L = E + A * N^-alpha by grid-searching E and least-squares in log space."""
    best: dict[str, float] = {}
    best_err = math.inf
    for e in np.linspace(0.0, float(loss.min()) - 1e-3, 400):
        y = np.log(loss - e)
        slope, intercept = np.polyfit(np.log(n), y, 1)
        pred = e + np.exp(intercept) * n**slope
        err = float(np.mean((pred - loss) ** 2))
        if err < best_err:
            best_err = err
            best = {"E": float(e), "A": float(np.exp(intercept)), "alpha": float(-slope), "mse": err}
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=float, default=30e6, help="training tokens per model size")
    ap.add_argument("--only", nargs="*", default=None, choices=list(SIZES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    micro, accum, block = 16, 2, 512
    tokens_per_step = micro * accum * block
    steps = int(args.tokens // tokens_per_step)
    results: list[dict[str, Any]] = []
    for name in args.only or list(SIZES):
        d, layers, heads, kv, lr = SIZES[name]
        mcfg = model_config(d, layers, heads, kv)
        tcfg = TrainConfig(
            data_dir="data/tinystories", out_dir=f"checkpoints/scaling_{name}", run_name=f"scaling_{name}",
            log_dir=str(OUT / name), seed=1337, data_seed=1337, micro_batch_size=micro, grad_accum_steps=accum,
            max_steps=steps, warmup_steps=max(1, steps // 20), lr=lr, min_lr=lr / 10, weight_decay=0.1,
            amp_dtype="bf16", compile=True, eval_interval=max(1, steps // 10), eval_iters=60, log_interval=50,
            save_interval=10**9, save_checkpoints=False,
        )
        print(f"\n=== {name}: d={d} L={layers} H={heads}/{kv} lr={lr} steps={steps} ===")
        torch._dynamo.reset()
        s = train(mcfg, tcfg, verbose=True)
        n_ne = s["params_non_embedding"]
        with open(OUT / name / "val_log.csv", newline="", encoding="utf-8") as f:
            curve = [
                {"tokens": float(r["tokens"]), "val_loss": float(r["val_loss"]),
                 "flops": 6.0 * n_ne * float(r["tokens"])}
                for r in csv.DictReader(f)
            ]
        results.append({
            "name": name, "d_model": d, "n_layer": layers, "n_head": heads, "n_kv_head": kv, "lr": lr,
            "params": s["params"], "params_non_embedding": n_ne, "tokens": s["tokens_seen"],
            "flops": 6.0 * n_ne * s["tokens_seen"], "final_val_loss": s["final_val_loss"],
            "tokens_per_sec": s["mean_tokens_per_sec"], "peak_vram_mb": s["peak_vram_mb"],
            "wall_time_s": s["wall_time_s"], "curve": curve,
        })

    n = np.array([r["params_non_embedding"] for r in results], dtype=float)
    loss = np.array([r["final_val_loss"] for r in results], dtype=float)
    fit = fit_power_law(n, loss) if len(results) >= 3 else {}
    payload = {"tokens_per_model": steps * tokens_per_step, "block_size": block, "fit": fit, "results": results}
    (OUT / "scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n| size | params (non-emb) | val loss | tok/s | wall s |")
    for r in results:
        print(f"| {r['name']} | {r['params']/1e6:.2f}M ({r['params_non_embedding']/1e6:.2f}M) | "
              f"{r['final_val_loss']:.4f} | {r['tokens_per_sec']/1e3:.1f}k | {r['wall_time_s']:.0f} |")
    if fit:
        print(f"fit: L(N) = {fit['E']:.3f} + {fit['A']:.3g} * N^-{fit['alpha']:.3f}")


if __name__ == "__main__":
    main()
