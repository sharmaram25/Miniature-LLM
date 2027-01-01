"""KV-cached autoregressive sampling (temperature / top-k / top-p / repetition penalty) and an
INT8 dynamic weight-quantization helper.

Usage:
    python -m src.inference.generate --ckpt checkpoints/best.pt --prompt "Once upon a time"
"""
from __future__ import annotations

import argparse
import copy
import io
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import KVCache
from src.model.transformer import Transformer
from src.tokenizer.bpe import BPETokenizer


# --------------------------------------------------------------------------- sampling
def apply_repetition_penalty(logits: torch.Tensor, prev: torch.Tensor, penalty: float) -> torch.Tensor:
    """CTRL-style penalty. ``logits: [B, V]``, ``prev: [B, S]`` ids already in the context."""
    if penalty == 1.0 or prev.numel() == 0:
        return logits
    scores = torch.gather(logits, 1, prev)
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits.scatter(1, prev, scores)


def sample_next(
    logits: torch.Tensor,
    prev: torch.Tensor | None = None,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``logits: [B, V] -> next ids [B]``. ``temperature <= 0`` means greedy decoding."""
    logits = logits.float()
    if prev is not None:
        logits = apply_repetition_penalty(logits, prev, repetition_penalty)
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum - torch.softmax(sorted_logits, dim=-1) > top_p  # keep the token crossing top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    ttft_s: float = 0.0  # prefill + first sampled token
    decode_s: float = 0.0  # time for tokens after the first
    total_s: float = 0.0
    tokens: list[int] = field(default_factory=list)

    @property
    def decode_tokens_per_sec(self) -> float:
        return (self.new_tokens - 1) / self.decode_s if self.new_tokens > 1 and self.decode_s > 0 else 0.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class CUDAGraphDecoder:
    """One KV-cached decode step captured as a CUDA Graph.

    Eager batch-1 decoding on a small model is launch-bound (hundreds of tiny kernels per token).
    Here :meth:`Transformer.decode_static` (fixed shapes, position passed as a device tensor) is
    captured once; each token then costs two tiny input copies plus a single ``graph.replay()``.
    The graph owns a static KV cache that eager prefill writes into.
    """

    def __init__(self, model: Transformer) -> None:
        device = next(model.parameters()).device
        if device.type != "cuda":
            raise RuntimeError("CUDAGraphDecoder requires a CUDA model")
        self.device = device
        self.cache = model.new_kv_cache(1)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        t0 = time.perf_counter()
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):  # warm up allocator / cuBLAS handles outside the capture
                model.decode_static(self.tok, self.pos, self.cache)
        torch.cuda.current_stream(device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.logits = model.decode_static(self.tok, self.pos, self.cache)  # [1, V] static output
        torch.cuda.synchronize(device)
        self.capture_s = time.perf_counter() - t0
        self.cache.reset()

    def step(self, token: torch.Tensor, pos: int) -> torch.Tensor:
        """Decode ``token`` at position ``pos``; returns the (reused) logits buffer [1, V]."""
        self.tok.copy_(token.view(1, 1))
        self.pos.fill_(pos)
        self.graph.replay()
        return self.logits


def get_cuda_graph_decoder(model: Transformer) -> CUDAGraphDecoder:
    """Build (once) and cache a graph decoder on the model instance."""
    dec = getattr(model, "_cuda_graph_decoder", None)
    device = next(model.parameters()).device
    if dec is None or dec.device != device:
        dec = CUDAGraphDecoder(model)
        object.__setattr__(model, "_cuda_graph_decoder", dec)
    return dec


@torch.no_grad()
def generate_stream(
    model: Transformer,
    prompt_ids: list[int],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
    use_cache: bool = True,
    seed: int | None = None,
    stats: GenerationStats | None = None,
    decode: str = "auto",
) -> Iterator[int]:
    """Yield new token ids one at a time (batch size 1).

    With ``use_cache`` the prompt is prefilled once into a static KV cache and every later step
    feeds a single token. When the cache fills up (``block_size``), the last half of the context
    is re-prefilled (sliding window).

    ``decode`` selects the per-token step: ``"eager"`` (cache sliced to the current length),
    ``"static"`` (fixed-shape :meth:`Transformer.decode_static`), or ``"cuda_graph"`` (the static
    step captured once and replayed). ``"auto"`` = ``cuda_graph`` on CUDA, else ``eager``.
    """
    model.eval()
    device = next(model.parameters()).device
    block = model.cfg.block_size
    if decode == "auto":
        decode = "cuda_graph" if device.type == "cuda" and use_cache else "eager"
    if decode != "eager" and not use_cache:
        raise ValueError(f"decode={decode!r} requires use_cache=True")
    graph = get_cuda_graph_decoder(model) if decode == "cuda_graph" else None
    gen = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    ctx_ids = list(prompt_ids)[-block:] or ([eos_id] if eos_id is not None else [0])
    st = stats if stats is not None else GenerationStats()
    st.prompt_tokens = len(ctx_ids)
    all_ids = list(ctx_ids)

    t0 = time.perf_counter()
    cache: KVCache | None = None
    if use_cache:
        cache = graph.cache if graph is not None else model.new_kv_cache(1)
        cache.reset()
    logits = model(torch.tensor([ctx_ids], device=device), kv_cache=cache).logits[:, -1]
    t_first = 0.0
    for i in range(max_new_tokens):
        prev = torch.tensor([all_ids[-block:]], device=device) if repetition_penalty != 1.0 else None
        nxt = sample_next(logits, prev, temperature, top_k, top_p, repetition_penalty, gen)
        tok = int(nxt.item())
        if i == 0:
            _sync(device)
            t_first = time.perf_counter()
            st.ttft_s = t_first - t0
        all_ids.append(tok)
        st.tokens.append(tok)
        st.new_tokens += 1
        if eos_id is not None and tok == eos_id:
            break
        yield tok
        if i == max_new_tokens - 1:
            break
        if cache is not None:
            if cache.pos >= block:  # slide: re-prefill the most recent half-window
                cache.reset()
                window = all_ids[-(block // 2):]
                logits = model(torch.tensor([window], device=device), kv_cache=cache).logits[:, -1]
            elif graph is not None:
                logits = graph.step(nxt, cache.pos)
                cache.pos += 1
            elif decode == "static":
                pos = torch.tensor([cache.pos], device=device)
                logits = model.decode_static(nxt.view(1, 1), pos, cache)
                cache.pos += 1
            else:
                logits = model(nxt.view(1, 1), kv_cache=cache).logits[:, -1]
        else:
            logits = model(torch.tensor([all_ids[-block:]], device=device)).logits[:, -1]
    _sync(device)
    end = time.perf_counter()
    st.decode_s = end - t_first if t_first else 0.0
    st.total_s = end - t0


def generate(
    model: Transformer,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    on_token: Callable[[str], None] | None = None,
    **kwargs,
) -> tuple[str, GenerationStats]:
    """Encode ``prompt`` (prefixed with EOT as BOS), sample, and return ``(text, stats)``."""
    ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
    stats = GenerationStats()
    out: list[int] = []
    for tok in generate_stream(model, ids, max_new_tokens, eos_id=tokenizer.eot_id, stats=stats, **kwargs):
        out.append(tok)
        if on_token is not None:
            on_token(tokenizer.decode([tok]))
    return prompt + tokenizer.decode(out), stats


# --------------------------------------------------------------------------- INT8 quantization
class Int8WeightOnlyLinear(nn.Module):
    """Fallback INT8 linear: per-output-channel symmetric int8 weights, dequantized on the fly."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w = linear.weight.detach().float()  # [out, in]
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # [out, 1]
        self.register_buffer("w_int8", torch.round(w / scale).clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, (self.w_int8.float() * self.scale).to(x.dtype), self.bias)


def quantize_int8(model: Transformer, backend: str = "auto") -> nn.Module:
    """Return a CPU copy of ``model`` with every ``nn.Linear`` weight stored in INT8.

    ``auto`` uses PyTorch dynamic quantization (int8 weights + per-batch dynamically quantized
    activations, int8 GEMM via fbgemm/oneDNN); if unavailable it falls back to weight-only INT8.
    Embeddings and norms stay fp32.
    """
    graph = model.__dict__.pop("_cuda_graph_decoder", None)  # CUDA Graphs cannot be deep-copied
    try:
        m = copy.deepcopy(model).cpu().eval()
    finally:
        if graph is not None:
            object.__setattr__(model, "_cuda_graph_decoder", graph)
    m.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone())  # untie before quantizing
    if backend in ("auto", "dynamic"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from torch.ao.quantization import quantize_dynamic

                engines = torch.backends.quantized.supported_engines
                for eng in ("x86", "fbgemm", "onednn"):
                    if eng in engines:
                        torch.backends.quantized.engine = eng
                        break
                return quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        except Exception:
            if backend == "dynamic":
                raise

    def swap(mod: nn.Module) -> None:
        for name, child in mod.named_children():
            if isinstance(child, nn.Linear):
                setattr(mod, name, Int8WeightOnlyLinear(child))
            else:
                swap(child)

    swap(m)
    return m


def serialized_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


# --------------------------------------------------------------------------- CLI
def load_for_inference(ckpt_path: str, device: str = "cpu") -> tuple[Transformer, BPETokenizer, dict]:
    """Load a checkpoint plus its embedded tokenizer (falls back to ``<data_dir>/tokenizer.json``)."""
    from pathlib import Path

    from src.training.train import load_checkpoint

    model, ckpt = load_checkpoint(ckpt_path, device)
    model.eval()
    if ckpt.get("tokenizer"):
        tok = BPETokenizer.from_json(ckpt["tokenizer"])
    else:
        data_dir = Path((ckpt.get("train_config") or {}).get("data_dir", "data/tinystories"))
        tok = BPETokenizer.load(data_dir / "tokenizer.json")
    return model, tok, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=1, help="number of samples")
    ap.add_argument("--int8", action="store_true", help="run an INT8-quantized CPU copy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = "cpu" if args.int8 else args.device
    model, tok, _ = load_for_inference(args.ckpt, device)
    if args.int8:
        model = quantize_int8(model)  # type: ignore[assignment]
    for i in range(args.n):
        text, st = generate(
            model, tok, args.prompt, args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=None if args.seed is None else args.seed + i,
        )
        print(f"--- sample {i + 1} ---\n{text}\n")
        print(f"[{st.new_tokens} tokens | TTFT {st.ttft_s*1e3:.1f} ms | {st.decode_tokens_per_sec:.1f} tok/s]")


if __name__ == "__main__":
    main()
