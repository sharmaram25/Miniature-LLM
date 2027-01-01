"""Export a fixed-shape, KV-cached decode step to ONNX (for ONNX Runtime Web / mobile / CPU).

The exported graph takes one token and returns next-token logits plus the updated caches:

    inputs   token   int64   [1, 1]
             pos     int64   [1]                       position of `token` (0 .. S-1)
             k_cache float32 [L, 1, Hkv, S, D]
             v_cache float32 [L, 1, Hkv, S, D]
    outputs  logits  float32 [1, V]
             k_out   float32 [L, 1, Hkv, S, D]         caches with `token` written at `pos`
             v_out   float32 [L, 1, Hkv, S, D]

All shapes are static (S = block_size), which keeps the graph simple and portable: the runtime
just feeds the returned caches back in. A prompt is "prefilled" by stepping through its tokens.

    python -m src.inference.onnx_export --ckpt checkpoints/best.pt --out exports/model.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.model.rope import apply_rope
from src.model.transformer import Transformer


class DecodeStep(nn.Module):
    """ONNX-friendly single-token decode over a static cache (no in-place ops, no data-dependent shapes)."""

    def __init__(self, model: Transformer) -> None:
        super().__init__()
        self.m = model.eval()
        cfg = model.cfg
        self.S, self.H, self.Hkv, self.D = cfg.block_size, cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.rep = self.H // self.Hkv

    def forward(
        self, token: torch.Tensor, pos: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, S, H, Hkv, D = self.m, self.S, self.H, self.Hkv, self.D
        ar = torch.arange(S, device=token.device)
        write = (ar == pos).view(1, 1, S, 1)  # [1, 1, S, 1]: slot to overwrite
        visible = (ar <= pos).view(1, 1, 1, S)  # [1, 1, 1, S]: keys the query may see
        x = m.tok_emb(token)  # [1, 1, C]
        if m.pos_emb is not None:
            x = x + m.pos_emb.weight[pos].view(1, 1, -1)
        cos = sin = None
        if m.rope is not None:
            cos, sin = m.rope.cos[pos], m.rope.sin[pos]  # [1, D]
        ks, vs = [], []
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = blk.norm1(x)
            q = a.q_proj(h).view(1, 1, H, D).transpose(1, 2)  # [1, H, 1, D]
            k = a.k_proj(h).view(1, 1, Hkv, D).transpose(1, 2)  # [1, Hkv, 1, D]
            v = a.v_proj(h).view(1, 1, Hkv, D).transpose(1, 2)
            if a.q_norm is not None and a.k_norm is not None:
                q, k = a.q_norm(q), a.k_norm(k)
            if cos is not None:
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            kc = torch.where(write, k, k_cache[i])  # [1, Hkv, S, D]
            vc = torch.where(write, v, v_cache[i])
            ks.append(kc)
            vs.append(vc)
            kk = kc.repeat_interleave(self.rep, dim=1) if self.rep > 1 else kc  # [1, H, S, D]
            vv = vc.repeat_interleave(self.rep, dim=1) if self.rep > 1 else vc
            att = (q @ kk.transpose(-2, -1)) * (1.0 / math.sqrt(D))  # [1, H, 1, S]
            att = att.masked_fill(~visible, -1e9).softmax(dim=-1)
            y = (att @ vv).transpose(1, 2).reshape(1, 1, H * D)
            x = x + a.o_proj(y)
            x = x + blk.mlp(blk.norm2(x))
        logits = m.lm_head(m.norm_f(x))[:, -1]  # [1, V]
        return logits, torch.stack(ks), torch.stack(vs)


def export(model: Transformer, out: Path, opset: int = 17) -> Path:
    step = DecodeStep(model.cpu().eval())
    L, S, Hkv, D = model.cfg.n_layer, model.cfg.block_size, model.cfg.n_kv_head, model.cfg.head_dim
    args = (
        torch.zeros(1, 1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(L, 1, Hkv, S, D),
        torch.zeros(L, 1, Hkv, S, D),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        step, args, str(out), input_names=["token", "pos", "k_cache", "v_cache"],
        output_names=["logits", "k_out", "v_out"], opset_version=opset, dynamo=False,
    )
    return out


def verify(model: Transformer, onnx_path: Path, n_steps: int = 120, seed: int = 0) -> dict[str, float]:
    """Step the ONNX graph and PyTorch's decode_static side by side on the same random tokens."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    cfg = model.cfg
    shape = (cfg.n_layer, 1, cfg.n_kv_head, cfg.block_size, cfg.head_dim)
    kc, vc = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    cache = model.new_kv_cache(1)
    g = torch.Generator().manual_seed(seed)
    toks = torch.randint(0, cfg.vocab_size, (n_steps,), generator=g)
    max_err, agree, times = 0.0, 0, []
    with torch.no_grad():
        for i, t in enumerate(toks.tolist()):
            ref = model.decode_static(torch.tensor([[t]]), torch.tensor([i]), cache)[0].numpy()
            t0 = time.perf_counter()
            logits, kc, vc = sess.run(None, {"token": np.array([[t]], np.int64), "pos": np.array([i], np.int64),
                                             "k_cache": kc, "v_cache": vc})
            times.append(time.perf_counter() - t0)
            max_err = max(max_err, float(np.abs(logits[0] - ref).max()))
            agree += int(logits[0].argmax() == ref.argmax())
    return {"steps": n_steps, "max_abs_logit_err": max_err, "top1_agreement": agree / n_steps,
            "ort_cpu_ms_per_step": 1e3 * float(np.median(times[5:]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--out", default="exports/model.onnx")
    args = ap.parse_args()
    from src.inference.generate import load_for_inference

    model, tok, ckpt = load_for_inference(args.ckpt, "cpu")
    out = export(model, Path(args.out))
    report = verify(model, out)
    report["size_mb"] = out.stat().st_size / 2**20
    meta = {
        "n_layer": model.cfg.n_layer, "n_kv_head": model.cfg.n_kv_head, "block_size": model.cfg.block_size,
        "head_dim": model.cfg.head_dim, "vocab_size": model.cfg.vocab_size, "eot_id": tok.eot_id,
        "params": model.num_params(), "train_step": ckpt.get("step"), "best_val_loss": ckpt.get("best_val_loss"),
        "verify": report,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
