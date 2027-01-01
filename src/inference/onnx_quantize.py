"""Weight-only quantization of the exported ONNX decode step, judged on real text.

Each variant replaces every MatMul weight with an N-bit block-quantized copy (ONNX Runtime's
``MatMulNBits``: symmetric, per-block-of-32 scales, dequantized inside the kernel). Quality is
measured as the mean next-token loss on held-out validation stories, teacher-forced through the
same stepwise decode loop the browser uses.

    python -m src.inference.onnx_quantize --onnx exports/model.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx

from src.eval.bpc import validation_stories
from src.tokenizer.bpe import BPETokenizer


def quantize(src: Path, dst: Path, bits: int, block_size: int = 32) -> Path:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    q = MatMulNBitsQuantizer(onnx.load(str(src)), bits=bits, block_size=block_size, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(str(dst), use_external_data_format=False)
    return dst


def stepwise_loss(onnx_path: Path, sequences: list[list[int]], meta: dict) -> dict[str, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shape = (meta["n_layer"], 1, meta["n_kv_head"], meta["block_size"], meta["head_dim"])
    nll, n, times = 0.0, 0, []
    for seq in sequences:
        kc, vc = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for i in range(len(seq) - 1):
            t0 = time.perf_counter()
            logits, kc, vc = sess.run(None, {"token": np.array([[seq[i]]], np.int64), "pos": np.array([i], np.int64),
                                             "k_cache": kc, "v_cache": vc})
            times.append(time.perf_counter() - t0)
            z = logits[0].astype(np.float64)
            z -= z.max()
            nll += math.log(np.exp(z).sum()) - z[seq[i + 1]]
            n += 1
    return {"nats_per_token": nll / n, "tokens": n, "cpu_ms_per_step": 1e3 * float(np.median(times))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="exports/model.onnx")
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--stories", type=int, default=40)
    args = ap.parse_args()
    src = Path(args.onnx)
    meta = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    tok = BPETokenizer.load(Path(args.data_dir) / "tokenizer.json")
    stories = validation_stories(args.data_dir)[::500][: args.stories]  # spread over the split
    seqs = [([tok.eot_id] + tok.encode(s) + [tok.eot_id])[: meta["block_size"]] for s in stories]

    rows = {"fp32": {"path": str(src), **stepwise_loss(src, seqs, meta)}}
    for bits in (8, 4):
        dst = src.with_name(f"{src.stem}_int{bits}.onnx")
        quantize(src, dst, bits)
        rows[f"int{bits}"] = {"path": str(dst), **stepwise_loss(dst, seqs, meta)}
    for r in rows.values():
        r["size_mb"] = Path(r["path"]).stat().st_size / 2**20
        r["delta_nats_vs_fp32"] = r["nats_per_token"] - rows["fp32"]["nats_per_token"]
    report = {"stories": len(seqs), "variants": rows}
    src.with_name("quantization.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k, r in rows.items():
        print(f"{k:5} {r['size_mb']:6.1f} MB  loss {r['nats_per_token']:.4f} (Δ {r['delta_nats_vs_fp32']:+.4f})  "
              f"{r['cpu_ms_per_step']:.2f} ms/step  [{r['tokens']} tokens]")


if __name__ == "__main__":
    main()
