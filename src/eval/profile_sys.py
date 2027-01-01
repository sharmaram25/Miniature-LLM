"""System profiling: training throughput (eager vs torch.compile, activation checkpointing),
KV-cache TTFT / decode tokens/sec, FP32 vs INT8 size + latency + quality, peak VRAM, and a
PyTorch Profiler operator summary.

Usage:
    python -m src.eval.profile_sys --ckpt checkpoints/best.pt
Outputs: runs/profile/profile.json, runs/profile/profiler_summary.txt
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from src.data.dataset import build_batchers
from src.inference.generate import (
    GenerationStats,
    generate_stream,
    get_cuda_graph_decoder,
    load_for_inference,
    quantize_int8,
    serialized_size_mb,
)
from src.model.config import ModelConfig
from src.model.transformer import Transformer
from src.training.optim import build_optimizer
from src.training.train import amp_context, load_config

OUT = Path("runs/profile")


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- training throughput
def bench_train_step(
    mcfg: ModelConfig,
    data_dir: str,
    micro_bs: int,
    compile_model: bool,
    act_ckpt: bool,
    warmup: int = 15,
    iters: int = 40,
) -> dict[str, Any]:
    device = torch.device("cuda")
    torch.manual_seed(0)
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Transformer(mcfg).to(device)
    model.gradient_checkpointing = act_ckpt
    opt = build_optimizer(model, 1e-3, 0.1, device_type="cuda")
    fwd = torch.compile(model) if compile_model else model
    train_b, _, _ = build_batchers(data_dir, mcfg.block_size, micro_bs, seed=0, pin_memory=True)
    ctx = amp_context(device, "bf16")

    def step(k: int) -> None:
        b = train_b.get_batch(k).to(device)
        with ctx:
            loss = fwd(b.x, b.y, b.doc_ids).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    step(0)
    _sync()
    first_step_s = time.perf_counter() - t0  # includes compilation when enabled
    for k in range(1, warmup):
        step(k)
    _sync()
    t0 = time.perf_counter()
    for k in range(warmup, warmup + iters):
        step(k)
    _sync()
    dt = time.perf_counter() - t0
    res = {
        "compile": compile_model,
        "activation_checkpointing": act_ckpt,
        "micro_batch_size": micro_bs,
        "tokens_per_sec": iters * micro_bs * mcfg.block_size / dt,
        "ms_per_micro_step": dt / iters * 1e3,
        "first_step_s": first_step_s,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    del model, opt, fwd
    torch.cuda.empty_cache()
    return res


def profiler_summary(mcfg: ModelConfig, data_dir: str, micro_bs: int) -> str:
    device = torch.device("cuda")
    torch._dynamo.reset()
    model = Transformer(mcfg).to(device)
    opt = build_optimizer(model, 1e-3, 0.1, device_type="cuda")
    train_b, _, _ = build_batchers(data_dir, mcfg.block_size, micro_bs, seed=0, pin_memory=True)
    ctx = amp_context(device, "bf16")

    def step(k: int) -> None:
        b = train_b.get_batch(k).to(device)
        with ctx:
            loss = model(b.x, b.y, b.doc_ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for k in range(5):
        step(k)
    _sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for k in range(5, 15):
            step(k)
        _sync()
    prof.export_chrome_trace(str(OUT / "trace_train_eager.json"))
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=20)
    del model, opt
    torch.cuda.empty_cache()
    return table


# --------------------------------------------------------------------------- inference
def bench_generation(
    model: Transformer, prompt: list[int], new_tokens: int, use_cache: bool, reps: int = 3, decode: str = "eager"
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ttfts, tps = [], []
    for r in range(reps + 1):
        st = GenerationStats()
        for _ in generate_stream(model, prompt, new_tokens, temperature=0.0, use_cache=use_cache, stats=st,
                                 decode=decode if use_cache else "eager"):
            pass
        if r > 0:  # first rep is warmup
            ttfts.append(st.ttft_s)
            tps.append(st.decode_tokens_per_sec)
    out = {
        "use_cache": use_cache,
        "decode": decode if use_cache else "eager",
        "prompt_tokens": len(prompt),
        "new_tokens": new_tokens,
        "ttft_ms": statistics.median(ttfts) * 1e3,
        "decode_tokens_per_sec": statistics.median(tps),
    }
    if device.type == "cuda":
        out["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return out


@torch.no_grad()
def gpu_decode_breakdown(model: Transformer, n: int = 50) -> dict[str, float]:
    """Wall time vs GPU-busy time of one KV-cached decode step (batch 1) on CUDA."""
    m = model.cuda().eval()
    cache = m.new_kv_cache(1)
    x = torch.tensor([[1]], device="cuda")
    for _ in range(5):
        m(x, kv_cache=cache)
    _sync()
    t0 = time.perf_counter()
    for _ in range(n):
        m(x, kv_cache=cache)
    _sync()
    wall_ms = (time.perf_counter() - t0) / n * 1e3
    # Same decode step captured once as a CUDA Graph; timed before the profiler runs, since the
    # profiler's CUPTI tracing leaves overhead behind that would distort later timings.
    dec = get_cuda_graph_decoder(m)
    tok = torch.tensor([1], device="cuda")
    for i in range(5):
        dec.step(tok, i)
    _sync()
    t0 = time.perf_counter()
    for i in range(n):
        dec.step(tok, 5 + i)
    _sync()
    graph_ms = (time.perf_counter() - t0) / n * 1e3
    cache.reset()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            m(x, kv_cache=cache)
        _sync()
    ev = prof.key_averages()
    busy_ms = sum(e.self_device_time_total for e in ev) / 20 / 1e3
    kernels = sum(e.count for e in ev if e.self_device_time_total > 0 and e.device_type.name == "CUDA") / 20
    return {"wall_ms_per_token": wall_ms, "gpu_busy_ms_per_token": busy_ms, "kernels_per_token": kernels,
            "overhead_fraction": 1 - busy_ms / wall_ms, "cuda_graph_ms_per_token": graph_ms,
            "cuda_graph_speedup": wall_ms / graph_ms}


@torch.no_grad()
def forward_latency_ms(model: torch.nn.Module, t: int, vocab: int, reps: int = 20) -> float:
    idx = torch.randint(0, vocab, (1, t))
    for _ in range(3):
        model(idx)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model(idx)
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


@torch.no_grad()
def val_loss_cpu(model: torch.nn.Module, data_dir: str, block: int, n_batches: int = 25) -> float:
    _, val_b, _ = build_batchers(data_dir, block, 8, seed=0)
    tot = 0.0
    for k in range(n_batches):
        b = val_b.get_batch(k)
        tot += float(model(b.x, b.y, b.doc_ids).ce_loss)
    return tot / n_batches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--config", default="configs/main_4gb.yaml")
    ap.add_argument("--new_tokens", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mcfg, tcfg = load_config(args.config)
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
    }

    if torch.cuda.is_available():
        print("[1/4] training step throughput ...")
        rows = []
        for comp, ck in [(False, False), (True, False), (False, True), (True, True)]:
            r = bench_train_step(mcfg, tcfg.data_dir, tcfg.micro_batch_size, comp, ck)
            print(f"   compile={comp!s:5} act_ckpt={ck!s:5} {r['tokens_per_sec']/1e3:6.1f}k tok/s "
                  f"peak {r['peak_vram_mb']:.0f} MB first step {r['first_step_s']:.1f}s")
            rows.append(r)
        report["train_throughput"] = rows
        eager = rows[0]["tokens_per_sec"]
        report["compile_speedup"] = rows[1]["tokens_per_sec"] / eager

    print("[3/4] KV-cache generation benchmarks ...")
    model, tok, ckpt = load_for_inference(args.ckpt, "cpu")
    prompt = [tok.eot_id] + tok.encode(
        "Once upon a time, there was a little girl named Lily. She loved to play in the park with her "
        "friends. One day, she saw a big red ball under a tree."
    )
    gen_rows = []
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for dev in devices:
        m = model.to(dev)
        modes = [(True, "cuda_graph"), (True, "eager"), (False, "eager")] if dev == "cuda" else [(True, "eager"), (False, "eager")]
        for cache, mode in modes:
            r = bench_generation(m, prompt, args.new_tokens, cache, decode=mode)
            r["device"] = dev
            r["precision"] = "fp32"
            gen_rows.append(r)
            print(f"   {dev} cache={cache!s:5} decode={mode:10} TTFT {r['ttft_ms']:.1f} ms  "
                  f"decode {r['decode_tokens_per_sec']:.1f} tok/s")
        if dev == "cuda":
            report["cuda_graph_capture_s"] = getattr(m, "_cuda_graph_decoder").capture_s
    model = model.cpu()

    if torch.cuda.is_available():
        report["gpu_decode_breakdown"] = gpu_decode_breakdown(model)
        print(f"   GPU decode step: {report['gpu_decode_breakdown']}")
        model = model.cpu()

    print("[4/4] FP32 vs INT8 (CPU) ...")
    fp32_cpu = next(g for g in gen_rows if g["device"] == "cpu" and g["use_cache"] and g["precision"] == "fp32")
    fp32 = {
        "size_mb": serialized_size_mb(model),
        "forward_ms_full_context": forward_latency_ms(model, mcfg.block_size, mcfg.vocab_size),
        "decode_tok_s": fp32_cpu["decode_tokens_per_sec"],
        "val_loss": val_loss_cpu(model, tcfg.data_dir, mcfg.block_size),
    }
    quant: dict[str, Any] = {"fp32": fp32}
    for backend, label in (("dynamic", "int8_dynamic"), ("weight_only", "int8_weight_only")):
        q = quantize_int8(model, backend=backend)
        r = bench_generation(q, prompt, args.new_tokens, True)  # type: ignore[arg-type]
        r.update(device="cpu", precision=label)
        gen_rows.append(r)
        row = {
            "size_mb": serialized_size_mb(q),
            "forward_ms_full_context": forward_latency_ms(q, mcfg.block_size, mcfg.vocab_size),
            "decode_tok_s": r["decode_tokens_per_sec"],
            "val_loss": val_loss_cpu(q, tcfg.data_dir, mcfg.block_size),
        }
        row["size_reduction"] = fp32["size_mb"] / row["size_mb"]
        row["forward_speedup"] = fp32["forward_ms_full_context"] / row["forward_ms_full_context"]
        row["decode_speedup"] = row["decode_tok_s"] / fp32["decode_tok_s"]
        row["val_loss_delta"] = row["val_loss"] - fp32["val_loss"]
        quant[label] = row
    report["generation"] = gen_rows
    report["quantization"] = quant
    report["checkpoint_step"] = ckpt.get("step")
    for name, row in quant.items():
        print(f"   {name}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items()))
    if torch.cuda.is_available():  # last: CUPTI tracing would distort any timing measured after it
        print("[5/5] PyTorch profiler (eager training steps) ...")
        table = profiler_summary(mcfg, tcfg.data_dir, tcfg.micro_batch_size)
        (OUT / "profiler_summary.txt").write_text(table, encoding="utf-8")
        print(table[:2000])
    (OUT / "profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'profile.json'}")


if __name__ == "__main__":
    main()
