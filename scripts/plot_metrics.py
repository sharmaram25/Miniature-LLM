"""Render PNG plots into assets/ from the real logs in runs/.

    python scripts/plot_metrics.py

Reads runs/main/*.csv, runs/ablations/*, runs/profile/profile.json. Missing inputs are skipped.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS, ASSETS = ROOT / "runs", ROOT / "assets"

# Reference palette (light mode, validated categorical order) + text/grid inks.
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#efefef"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def read_csv(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(f)]


def end_label(ax, x: float, y: float, text: str, color: str = TEXT, dy: float = 0.0) -> None:
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", ha="left",
                fontsize=9, color=color)


def save(fig, name: str) -> None:
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name)
    plt.close(fig)
    print(f"wrote assets/{name}")


# --------------------------------------------------------------------------- flagship
def plot_main_loss() -> None:
    tr, va = read_csv(RUNS / "main" / "train_log.csv"), read_csv(RUNS / "main" / "val_log.csv")
    if not tr:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tx = [r["tokens"] / 1e6 for r in tr]
    ax.plot(tx, [r["train_loss"] for r in tr], color=BLUE, label="train")
    train_low = not va or tr[-1]["train_loss"] <= va[-1]["val_loss"]
    end_label(ax, tx[-1], tr[-1]["train_loss"], f"train {tr[-1]['train_loss']:.3f}", dy=-7 if train_low else 7)
    if va:
        vx = [r["tokens"] / 1e6 for r in va]
        ax.plot(vx, [r["val_loss"] for r in va], color=ORANGE, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="validation")
        end_label(ax, vx[-1], va[-1]["val_loss"], f"val {va[-1]['val_loss']:.3f}", dy=7 if train_low else -7)
    ax.set_ylim(top=min(6.0, max(r["train_loss"] for r in tr)))
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross-entropy loss (nats/token)")
    summ = json.loads((RUNS / "main" / "summary.json").read_text(encoding="utf-8"))
    ax.set_title(f"Flagship model ({summ['params'] / 1e6:.1f}M params): training and validation loss")
    ax.legend(loc="upper right")
    ax.margins(x=0.12)
    save(fig, "loss_curves.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot([r["step"] for r in tr], [r["tokens_per_sec"] / 1e3 for r in tr], color=BLUE, linewidth=1.5)
    axs[0].set_title("Training throughput")
    axs[0].set_ylabel("thousand tokens / sec")
    axs[0].set_xlabel("optimizer step")
    axs[0].set_ylim(bottom=0)
    axs[1].plot([r["step"] for r in tr], [r["lr"] * 1e3 for r in tr], color=BLUE, linewidth=1.5)
    axs[1].set_title("Learning rate (warmup + cosine)")
    axs[1].set_ylabel("learning rate (×1e-3)")
    axs[1].set_xlabel("optimizer step")
    axs[1].set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, "training_dynamics.png")


# --------------------------------------------------------------------------- ablations
PAIRS = [("layernorm", "RMSNorm vs LayerNorm", "LayerNorm"), ("learned_pos", "RoPE vs learned PosEmb", "Learned"),
         ("gelu", "SwiGLU vs GELU", "GELU"), ("mha", "GQA vs MHA", "MHA")]
BASE_NAMES = {"layernorm": "RMSNorm", "learned_pos": "RoPE", "gelu": "SwiGLU", "mha": "GQA"}


def plot_ablations() -> None:
    p = RUNS / "ablations" / "ablations.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    res = {r["variant"]: r for r in data["results"]}
    base = res["baseline"]
    noise = data.get("seed_noise_val_loss")

    # Δ val loss dot plot (diverging around the baseline at 0).
    names = [n for n, _, _ in PAIRS if n in res]
    labels = [f"{BASE_NAMES[n]} → {lab}" for n, _, lab in PAIRS if n in res]
    deltas = [res[n]["final_val_loss"] - base["final_val_loss"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = list(range(len(names)))[::-1]
    if noise:
        ax.axvspan(-noise, noise, color=NEUTRAL, zorder=0)
    ax.axvline(0, color=TEXT2, linewidth=1)
    for yi, d in zip(y, deltas):
        ax.plot([0, d], [yi, yi], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(d, yi, "o", color=BLUE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{d:+.3f}", (d, yi), xytext=(8 if d >= 0 else -8, 0), textcoords="offset points",
                    ha="left" if d >= 0 else "right", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    span = max(abs(d) for d in deltas + [noise or 0]) * 1.35
    ax.set_xlim(-span, span)
    if noise:
        ax.text(span * 0.97, y[-1], f"grey band = ±1 std across 3 baseline seeds ({noise:.3f})", color=TEXT2, fontsize=8, ha="right", va="center")
    ax.set_xlabel("Δ final validation loss vs baseline (positive = worse than baseline)")
    ax.set_title(f"Ablations: swapping one component ({data['tokens_per_run']/1e6:.1f}M tokens/run, fixed seed & data order)")
    save(fig, "ablation_delta.png")

    # Small multiples: baseline vs variant validation curves.
    base_curve = read_csv(RUNS / "ablations" / "baseline" / "val_log.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey=True)
    for ax, (n, title, lab) in zip(axs.flat, PAIRS):
        cur = read_csv(RUNS / "ablations" / n / "val_log.csv")
        if not cur or not base_curve:
            ax.set_visible(False)
            continue
        base_lower = base_curve[-1]["val_loss"] <= cur[-1]["val_loss"]
        for rows, color, name, lower in ((base_curve, BLUE, BASE_NAMES[n], base_lower), (cur, ORANGE, lab, not base_lower)):
            xs = [r["tokens"] / 1e6 for r in rows]
            ys = [r["val_loss"] for r in rows]
            ax.plot(xs, ys, color=color, marker="o", markersize=4, markeredgecolor=SURFACE, label=name)
            end_label(ax, xs[-1], ys[-1], f"{name} {ys[-1]:.3f}", dy=-7 if lower else 7)
        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.margins(x=0.3)
    all_vals = [r["val_loss"] for r in base_curve[1:]]
    if all_vals:
        axs[0, 0].set_ylim(min(all_vals) - 0.15, max(all_vals) + 0.25)
    for ax in axs[1]:
        ax.set_xlabel("tokens seen (millions)")
    for ax in axs[:, 0]:
        ax.set_ylabel("validation loss")
    fig.suptitle("Ablation validation curves (baseline = RMSNorm + RoPE + SwiGLU + GQA)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, "ablation_curves.png")

    # Throughput and VRAM per variant: two panels, one measure each.
    order = [n for n in ["baseline", "layernorm", "learned_pos", "gelu", "mha"] if n in res]
    nice = {"baseline": "baseline", "layernorm": "LayerNorm", "learned_pos": "learned PosEmb", "gelu": "GELU", "mha": "MHA"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    yy = list(range(len(order)))[::-1]
    for ax, key, scale, title, fmt in (
        (axs[0], "tokens_per_sec", 1e3, "Training throughput (k tokens/s)", "{:.1f}k"),
        (axs[1], "peak_vram_mb", 1.0, "Peak VRAM allocated (MB)", "{:.0f}"),
    ):
        vals = [res[n][key] / scale for n in order]
        ax.barh(yy, vals, color=BLUE, height=0.6)
        for yi, v in zip(yy, vals):
            ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.2)
    axs[0].set_yticks(yy, [nice[n] for n in order])
    fig.tight_layout()
    save(fig, "ablation_systems.png")


# --------------------------------------------------------------------------- systems profile
def plot_profile() -> None:
    p = RUNS / "profile" / "profile.json"
    if not p.exists():
        return
    prof = json.loads(p.read_text(encoding="utf-8"))
    rows = prof.get("train_throughput", [])
    if rows:
        lab = [("torch.compile" if r["compile"] else "eager") + (" + act. ckpt" if r["activation_checkpointing"] else "") for r in rows]
        yy = list(range(len(rows)))[::-1]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
        for ax, vals, title, fmt in (
            (axs[0], [r["tokens_per_sec"] / 1e3 for r in rows], "Training throughput (k tokens/s)", "{:.1f}k"),
            (axs[1], [r["peak_vram_mb"] for r in rows], "Peak VRAM allocated (MB, 4096 MB card)", "{:.0f}"),
        ):
            ax.barh(yy, vals, color=BLUE, height=0.6)
            for yi, v in zip(yy, vals):
                ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
            ax.set_title(title)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, max(vals) * 1.25)
        axs[0].set_yticks(yy, lab)
        mb = rows[0]["micro_batch_size"]
        fig.suptitle(f"Flagship training step on {prof['device']} (bf16, micro-batch {mb} × 512 tokens)",
                     x=0.01, ha="left", fontweight="bold", color=TEXT)
        fig.tight_layout()
        save(fig, "train_throughput_vram.png")

    gen = prof.get("generation", [])
    if gen:
        def name(g: dict) -> str:
            prec = {"fp32": "FP32", "int8_dynamic": "INT8 dynamic", "int8_weight_only": "INT8 weight-only"}[g["precision"]]
            if not g["use_cache"]:
                how = "no cache"
            elif g.get("decode") == "cuda_graph":
                how = "KV cache + CUDA Graph"
            else:
                how = "KV cache"
            return f"{g['device'].upper()} {prec}, {how}"
        yy = list(range(len(gen)))[::-1]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        for ax, vals, title, fmt in (
            (axs[0], [g["decode_tokens_per_sec"] for g in gen], "Decode speed (tokens/s, batch 1)", "{:.0f}"),
            (axs[1], [g["ttft_ms"] for g in gen], "Time to first token (ms)", "{:.1f}"),
        ):
            ax.barh(yy, vals, color=BLUE, height=0.6)
            for yi, v in zip(yy, vals):
                ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
            ax.set_title(title)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, max(vals) * 1.25)
        axs[0].set_yticks(yy, [name(g) for g in gen])
        p0 = gen[0]["prompt_tokens"]
        fig.suptitle(f"Inference: {p0}-token prompt, {gen[0]['new_tokens']} new tokens, greedy",
                     x=0.01, ha="left", fontweight="bold", color=TEXT)
        fig.tight_layout()
        save(fig, "inference_speed.png")


# --------------------------------------------------------------------------- scaling study
ORDINAL_BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # sequential ramp, steps 250-650


def plot_scaling() -> None:
    p = RUNS / "scaling" / "scaling.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    res = sorted(data["results"], key=lambda r: r["params_non_embedding"])
    colors = ORDINAL_BLUES[-len(res):] if len(res) <= len(ORDINAL_BLUES) else ORDINAL_BLUES
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axs[0]
    for r, c in zip(res, colors):
        xs = [pt["flops"] for pt in r["curve"]]
        ys = [pt["val_loss"] for pt in r["curve"]]
        ax.plot(xs, ys, color=c, marker="o", markersize=4, markeredgecolor=SURFACE,
                label=f"{r['params'] / 1e6:.1f}M")
    ax.set_xscale("log")
    ax.set_xlabel("training compute C = 6·N·D (FLOPs, log scale)")
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("Loss vs. compute")
    ax.legend(title="params", loc="upper right")
    ymax = max(pt["val_loss"] for r in res for pt in r["curve"][1:]) if res[0]["curve"][1:] else None
    if ymax:
        ax.set_ylim(top=ymax + 0.05)
    ax.margins(x=0.08)

    ax = axs[1]
    n = [r["params_non_embedding"] for r in res]
    loss = [r["final_val_loss"] for r in res]
    for x, y, c, r in zip(n, loss, colors, res):
        ax.plot(x, y, "o", color=c, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.annotate(f"{y:.3f}", (x, y), xytext=(8, 4), textcoords="offset points", fontsize=9, color=TEXT)
    fit = data.get("fit") or {}
    if fit:
        import numpy as np

        grid = np.geomspace(min(n) / 1.5, max(n) * 4, 100)
        ax.plot(grid, fit["E"] + fit["A"] * grid ** (-fit["alpha"]), color=TEXT2, linewidth=1.5, linestyle="--",
                zorder=2)
        ax.text(0.97, 0.95, f"fit: L = {fit['E']:.2f} + {fit['A']:.3g}·N$^{{-{fit['alpha']:.2f}}}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xlabel("non-embedding parameters N (log scale)")
    ax.set_ylabel("final validation loss")
    ax.set_title(f"Loss vs. model size ({data['tokens_per_model'] / 1e6:.0f}M tokens each)")
    fig.tight_layout()
    save(fig, "scaling.png")


def main() -> int:
    plot_main_loss()
    plot_ablations()
    plot_profile()
    plot_scaling()
    return 0


if __name__ == "__main__":
    sys.exit(main())
