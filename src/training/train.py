"""Training loop: AMP, gradient accumulation, clipping, activation checkpointing, resumable
checkpoints, Ctrl+C-safe save, and CSV/JSON metrics logging.

Usage:
    python -m src.training.train --config configs/main_4gb.yaml
    python -m src.training.train --config configs/main_4gb.yaml --resume
    python -m src.training.train --config configs/tiny_smoke.yaml --set train.max_steps=50
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.dataset import Batch, build_batchers
from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.optim import build_optimizer, cosine_lr


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "checkpoints"
    run_name: str | None = None  # logs go to runs/<run_name>/ (default: out_dir name)
    log_dir: str | None = None
    seed: int = 1337  # model init
    data_seed: int | None = None  # data order (None -> seed); fix it to vary init only
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 3000
    warmup_steps: int = 150
    lr: float = 1.5e-3
    min_lr: float = 1.5e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    amp_dtype: str = "bf16"  # bf16 | fp16 | fp32
    activation_checkpointing: bool = False
    compile: bool = False
    eval_interval: int = 250
    eval_iters: int = 40
    log_interval: int = 25
    save_interval: int = 500
    save_checkpoints: bool = True
    device: str | None = None  # None -> cuda if available else cpu

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**d)

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps


# --------------------------------------------------------------------------- config helpers
def load_config(path: str | Path, overrides: list[str] | None = None) -> tuple[ModelConfig, TrainConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        section, _, name = key.partition(".")
        raw.setdefault(section, {})[name] = yaml.safe_load(val)
    return ModelConfig.from_dict(raw["model"]), TrainConfig.from_dict(raw.get("train", {}))


def resolve_device(tcfg: TrainConfig) -> torch.device:
    if tcfg.device:
        return torch.device(tcfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_context(device: torch.device, amp_dtype: str):
    if amp_dtype == "fp32" or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(
    path: str | Path,
    model: Transformer,
    step: int,
    tcfg: TrainConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    best_val_loss: float | None = None,
    tokenizer_json: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Atomic save (write temp file, then rename) so an interrupt never corrupts a checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt: dict[str, Any] = {
        "model": model.state_dict(),
        "model_config": model.cfg.to_dict(),
        "train_config": asdict(tcfg) if tcfg else None,
        "step": step,
        "best_val_loss": best_val_loss,
        "tokenizer": tokenizer_json,
        "extra": extra or {},
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[Transformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Transformer(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    return model, ckpt


# --------------------------------------------------------------------------- logging
class CSVLogger:
    def __init__(self, path: Path, columns: list[str], resume_step: int | None = None) -> None:
        self.path = path
        self.columns = columns
        path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, str]] = []
        if resume_step is not None and path.exists():  # drop rows past the resume point
            with open(path, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if int(r["step"]) <= resume_step]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)

    def log(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.columns).writerow(
                {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            )


TRAIN_COLS = ["step", "tokens", "lr", "train_loss", "grad_norm", "tokens_per_sec", "peak_vram_mb", "elapsed_s"]
VAL_COLS = ["step", "tokens", "val_loss", "val_ppl", "train_loss", "elapsed_s"]


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model: torch.nn.Module, batches: list[Batch], ctx) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    for b in batches:
        with ctx:
            out = model(b.x, b.y, b.doc_ids)
        total += float(out.ce_loss)
    if was_training:
        model.train()
    return total / max(1, len(batches))


# --------------------------------------------------------------------------- main loop
def train(mcfg: ModelConfig, tcfg: TrainConfig, resume: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Train and return a summary dict (also written to ``<log_dir>/summary.json``)."""
    device = resolve_device(tcfg)
    torch.manual_seed(tcfg.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)
    amp = tcfg.amp_dtype if device.type == "cuda" else "fp32"
    if amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp = "fp16"

    out_dir = Path(tcfg.out_dir)
    run_name = tcfg.run_name or out_dir.name
    log_dir = Path(tcfg.log_dir) if tcfg.log_dir else Path("runs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    train_b, val_b, meta = build_batchers(
        tcfg.data_dir, mcfg.block_size, tcfg.micro_batch_size,
        tcfg.seed if tcfg.data_seed is None else tcfg.data_seed, pin_memory=device.type == "cuda"
    )
    if int(meta["vocab_size"]) > mcfg.vocab_size:
        raise ValueError(f"tokenizer vocab {meta['vocab_size']} > model vocab {mcfg.vocab_size}")
    tok_path = Path(tcfg.data_dir) / "tokenizer.json"
    tokenizer_json = tok_path.read_text(encoding="utf-8") if tok_path.exists() else None

    model = Transformer(mcfg).to(device)
    model.gradient_checkpointing = tcfg.activation_checkpointing
    optimizer = build_optimizer(
        model, tcfg.lr, tcfg.weight_decay, (tcfg.beta1, tcfg.beta2), device_type=device.type
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))

    step, best_val = 0, math.inf
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        best_val = float(ckpt["best_val_loss"]) if ckpt.get("best_val_loss") is not None else math.inf
        if verbose:
            print(f"resumed from {last_path} at step {step}")

    train_log = CSVLogger(log_dir / "train_log.csv", TRAIN_COLS, resume_step=step if resume else None)
    val_log = CSVLogger(log_dir / "val_log.csv", VAL_COLS, resume_step=step if resume else None)

    fwd: torch.nn.Module = torch.compile(model) if tcfg.compile else model  # type: ignore[assignment]
    ctx = amp_context(device, amp)
    val_batches = [val_b.get_batch(k).to(device) for k in range(tcfg.eval_iters)]
    tokens_per_step = tcfg.tokens_per_step * mcfg.block_size
    n_params = model.num_params()
    if verbose:
        print(
            f"device={device} amp={amp} params={n_params/1e6:.2f}M tokens/step={tokens_per_step} "
            f"steps={tcfg.max_steps} train_windows={len(train_b.ds)} ckpt={tcfg.activation_checkpointing}"
        )

    def save(path: Path, with_optim: bool) -> None:
        if not tcfg.save_checkpoints:
            return
        save_checkpoint(
            path, model, step, tcfg,
            optimizer if with_optim else None, scaler if with_optim else None,
            best_val, tokenizer_json, extra={"meta": meta},
        )

    model.train()
    t_start = time.time()
    t_last = time.time()
    loss_acc: torch.Tensor | float = 0.0
    loss_n, last_train_loss, last_gn = 0, float("nan"), float("nan")
    timed_steps = 0  # optimizer steps since t_last (reset with the timer, unlike loss_n)
    gn_t: torch.Tensor | float = float("nan")
    tok_s_hist: list[float] = []
    interrupted = False
    val_loss = float("nan")
    try:
        while step < tcfg.max_steps:
            if step % tcfg.eval_interval == 0 and step > 0:
                val_loss = evaluate(fwd, val_batches, ctx)
                val_log.log({"step": step, "tokens": step * tokens_per_step, "val_loss": val_loss,
                             "val_ppl": math.exp(val_loss), "train_loss": last_train_loss,
                             "elapsed_s": time.time() - t_start})
                if verbose:
                    print(f"step {step:5d} | val {val_loss:.4f} | ppl {math.exp(val_loss):.2f}")
                if val_loss < best_val:
                    best_val = val_loss
                    save(best_path, with_optim=False)
                t_last = time.time()  # exclude eval time from throughput
                timed_steps = 0

            lr = cosine_lr(step, tcfg.warmup_steps, tcfg.max_steps, tcfg.lr, tcfg.min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

            for micro in range(tcfg.grad_accum_steps):
                batch = train_b.get_batch(step * tcfg.grad_accum_steps + micro).to(device)
                with ctx:
                    out = fwd(batch.x, batch.y, batch.doc_ids)
                    loss = out.loss / tcfg.grad_accum_steps
                scaler.scale(loss).backward()
                loss_acc = loss_acc + out.ce_loss.detach() / tcfg.grad_accum_steps  # tensor: no sync
            loss_n += 1
            timed_steps += 1
            scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            gn_t = gn

            if step % tcfg.log_interval == 0 or step == tcfg.max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t_last
                t_last = time.time()
                last_train_loss = float(loss_acc) / max(1, loss_n)
                last_gn = float(gn_t)
                tok_s = timed_steps * tokens_per_step / max(dt, 1e-9)
                timed_steps = 0
                tok_s_hist.append(tok_s)
                loss_acc, loss_n = 0.0, 0
                peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
                train_log.log({"step": step, "tokens": step * tokens_per_step, "lr": lr,
                               "train_loss": last_train_loss, "grad_norm": last_gn, "tokens_per_sec": tok_s,
                               "peak_vram_mb": peak, "elapsed_s": time.time() - t_start})
                if verbose:
                    print(f"step {step:5d} | loss {last_train_loss:.4f} | lr {lr:.2e} | gnorm {last_gn:.2f} "
                          f"| {tok_s/1e3:.1f}k tok/s | peak {peak:.0f} MB")
            if step % tcfg.save_interval == 0:
                save(last_path, with_optim=True)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nKeyboardInterrupt: saving {last_path} at step {step} ...")
        save(last_path, with_optim=True)

    if not interrupted:
        val_loss = evaluate(fwd, val_batches, ctx)
        val_log.log({"step": step, "tokens": step * tokens_per_step, "val_loss": val_loss,
                     "val_ppl": math.exp(val_loss), "train_loss": last_train_loss,
                     "elapsed_s": time.time() - t_start})
        if val_loss < best_val:
            best_val = val_loss
            save(best_path, with_optim=False)
        save(last_path, with_optim=True)
        if verbose:
            print(f"final step {step} | val {val_loss:.4f} | best {best_val:.4f}")

    steady = tok_s_hist[1:] or tok_s_hist  # drop the first interval (warmup / allocator)
    summary = {
        "run_name": run_name,
        "steps": step,
        "tokens_seen": step * tokens_per_step,
        "params": n_params,
        "params_non_embedding": model.num_params(non_embedding=True),
        "final_val_loss": val_loss,
        "final_val_ppl": math.exp(val_loss) if math.isfinite(val_loss) else None,
        "best_val_loss": best_val,
        "final_train_loss": last_train_loss,
        "mean_tokens_per_sec": sum(steady) / max(1, len(steady)),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "wall_time_s": time.time() - t_start,
        "interrupted": interrupted,
        "device": str(device) + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""),
        "amp": amp,
        "model_config": mcfg.to_dict(),
        "train_config": asdict(tcfg),
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.max_steps=100 model.n_layer=4")
    args = ap.parse_args()
    mcfg, tcfg = load_config(args.config, args.set)
    summary = train(mcfg, tcfg, resume=args.resume)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_config")}, indent=2))


if __name__ == "__main__":
    main()
