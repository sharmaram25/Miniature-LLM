"""Controlled short-horizon architecture ablations.

Every run shares: model init seed, token budget, data order (same DeterministicBatcher seed),
optimizer + LR schedule, AMP mode, and the same fixed validation windows. Exactly one
architectural switch differs from the baseline per ablation:

    1. RMSNorm  vs LayerNorm
    2. RoPE     vs learned absolute position embeddings
    3. SwiGLU   vs GELU MLP (parameter-matched hidden size)
    4. GQA      vs MHA

Two extra baseline seeds (different init, identical data order) measure run-to-run noise: the
reported noise is the standard deviation of final val loss over the three baseline inits.

Usage:
    python -m src.eval.ablations                 # all runs (~10 min on an RTX 3050)
    python -m src.eval.ablations --steps 300     # quicker
    python -m src.eval.ablations --only baseline gelu
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from src.model.config import ModelConfig
from src.training.train import TrainConfig, train

OUT = Path("runs/ablations")

BASE_MODEL = ModelConfig(
    vocab_size=4096,
    block_size=256,
    n_layer=6,
    n_head=8,
    n_kv_head=2,
    d_model=256,
    mlp_type="swiglu",
    norm_type="rmsnorm",
    pos_type="rope",
    qk_norm=True,
    z_loss_coef=1e-4,
)

# name -> (ablation group, description, model overrides, train overrides)
VARIANTS: dict[str, tuple[str, str, dict[str, Any], dict[str, Any]]] = {
    "baseline": ("baseline", "RMSNorm + RoPE + SwiGLU + GQA(8q/2kv)", {}, {}),
    "layernorm": ("norm", "RMSNorm -> LayerNorm", {"norm_type": "layernorm"}, {}),
    "learned_pos": ("position", "RoPE -> learned absolute PosEmb", {"pos_type": "learned"}, {}),
    "gelu": ("mlp", "SwiGLU -> GELU (param-matched)", {"mlp_type": "gelu"}, {}),
    "mha": ("attention", "GQA(2 kv heads) -> MHA(8 kv heads)", {"n_kv_head": 8}, {}),
    "baseline_seed2": ("noise", "baseline, init seed 2 (same data order)", {}, {"seed": 2024}),
    "baseline_seed3": ("noise", "baseline, init seed 3 (same data order)", {}, {"seed": 7}),
}


def base_train(steps: int) -> TrainConfig:
    return TrainConfig(
        data_dir="data/tinystories",
        out_dir="checkpoints/ablations",
        seed=1337,
        data_seed=1337,
        micro_batch_size=8,
        grad_accum_steps=2,  # 4096 tokens / step
        max_steps=steps,
        warmup_steps=max(1, steps // 15),
        lr=2e-3,
        min_lr=2e-4,
        weight_decay=0.1,
        amp_dtype="bf16",
        compile=True,
        eval_interval=max(1, steps // 8),
        eval_iters=50,
        log_interval=25,
        save_interval=10**9,
        save_checkpoints=False,
    )


def run(names: list[str], steps: int) -> list[dict[str, Any]]:
    OUT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for name in names:
        group, desc, m_over, t_over = VARIANTS[name]
        mcfg = replace(BASE_MODEL, **m_over)
        tcfg = replace(base_train(steps), run_name=f"ablation_{name}", log_dir=str(OUT / name), **t_over)
        print(f"\n=== {name}: {desc} ===")
        torch._dynamo.reset()  # fresh compile per architecture
        s = train(mcfg, tcfg, verbose=True)
        results.append(
            {
                "variant": name,
                "group": group,
                "change": desc,
                "params": s["params"],
                "tokens": s["tokens_seen"],
                "final_val_loss": s["final_val_loss"],
                "final_val_ppl": s["final_val_ppl"],
                "best_val_loss": s["best_val_loss"],
                "final_train_loss": s["final_train_loss"],
                "tokens_per_sec": s["mean_tokens_per_sec"],
                "peak_vram_mb": s["peak_vram_mb"],
                "wall_time_s": s["wall_time_s"],
            }
        )
    return results


def write_tables(results: list[dict[str, Any]]) -> None:
    by = {r["variant"]: r for r in results}
    base = by.get("baseline")
    noise = None
    seeds = [by[k]["final_val_loss"] for k in ("baseline", "baseline_seed2", "baseline_seed3") if k in by]
    if len(seeds) >= 2:
        mean = sum(seeds) / len(seeds)
        noise = math.sqrt(sum((s - mean) ** 2 for s in seeds) / (len(seeds) - 1))  # sample std
    for r in results:
        if base:
            r["delta_val_loss_vs_baseline"] = r["final_val_loss"] - base["final_val_loss"]
            r["throughput_vs_baseline"] = r["tokens_per_sec"] / base["tokens_per_sec"]
        if noise is not None:
            r["seed_noise_val_loss"] = noise
    with open(OUT / "ablations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    payload = {
        "base_model": BASE_MODEL.to_dict(),
        "steps": results[0]["tokens"] // (8 * 2 * BASE_MODEL.block_size),
        "tokens_per_run": results[0]["tokens"],
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed_noise_val_loss": noise,
        "results": results,
    }
    (OUT / "ablations.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n| variant | change | params | val loss | Δ vs base | ppl | tok/s | peak VRAM MB |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        d = r.get("delta_val_loss_vs_baseline", float("nan"))
        print(
            f"| {r['variant']} | {r['change']} | {r['params']/1e6:.2f}M | {r['final_val_loss']:.4f} | "
            f"{d:+.4f} | {r['final_val_ppl']:.2f} | {r['tokens_per_sec']/1e3:.1f}k | {r['peak_vram_mb']:.0f} |"
        )
    if noise is not None:
        print(f"seed noise (std of final val loss over {len(seeds)} baseline inits): {noise:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1500, help="optimizer steps per run (4096 tokens each)")
    ap.add_argument("--only", nargs="*", default=None, choices=list(VARIANTS))
    args = ap.parse_args()
    names = args.only or list(VARIANTS)
    results = run(names, args.steps)
    if not all(math.isfinite(r["final_val_loss"]) for r in results):
        raise SystemExit("non-finite loss in an ablation run")
    write_tables(results)


if __name__ == "__main__":
    main()
