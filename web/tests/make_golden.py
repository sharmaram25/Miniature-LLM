"""Write golden outputs from the Python implementation for the JavaScript parity test.

    python web/tests/make_golden.py        -> web/tests/golden.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tokenizer.bpe import BPETokenizer  # noqa: E402

STRINGS = [
    "Once upon a time, there was a little girl named Lily.",
    'Tom said, "Let\'s play!" and they\'ll share 3 apples and 42 pears.',
    "don't can't I'm we've they're you'll he'd",
    "  leading and trailing spaces   ",
    "tabs\tand\nnewlines\r\n\n  mixed  \t",
    "numbers 0 1 12 123 1234 12345 3.14159 -7",
    "ASCII punctuation: !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "snake_case __dunder__ CamelCase ALLCAPS",
    "unicode: caf\u00e9 na\u00efve \u6771\u4eac \U0001f600 \u041f\u0440\u0438\u0432\u0435\u0442",
    "<|endoftext|> is plain text here",
    "",
    "a",
]


def greedy_onnx(onnx_path: Path, meta: dict, prompt_ids: list[int], n: int) -> list[int]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shape = (meta["n_layer"], 1, meta["n_kv_head"], meta["block_size"], meta["head_dim"])
    kc, vc = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    logits = None
    pos = 0
    out: list[int] = []
    seq = list(prompt_ids)
    for t in seq:
        logits, kc, vc = sess.run(None, {"token": np.array([[t]], np.int64), "pos": np.array([pos], np.int64),
                                         "k_cache": kc, "v_cache": vc})
        pos += 1
    for _ in range(n):
        nxt = int(logits[0].argmax())
        out.append(nxt)
        logits, kc, vc = sess.run(None, {"token": np.array([[nxt]], np.int64), "pos": np.array([pos], np.int64),
                                         "k_cache": kc, "v_cache": vc})
        pos += 1
    return out


def main() -> None:
    tok = BPETokenizer.load(ROOT / "checkpoints" / "tokenizer.json")
    exports = ROOT / "exports"
    meta = json.loads((exports / "model.json").read_text(encoding="utf-8"))
    prompt = "Once upon a time, there was a little girl named"
    prompt_ids = [tok.eot_id] + tok.encode(prompt)
    golden = {
        "encode": [{"text": s, "ids": tok.encode(s)} for s in STRINGS],
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "greedy": {},
    }
    for name in ("model", "model_int8", "model_int4"):
        p = exports / f"{name}.onnx"
        if p.exists():
            golden["greedy"][name] = greedy_onnx(p, meta, prompt_ids, 60)
    out = Path(__file__).with_name("golden.json")
    out.write_text(json.dumps(golden, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    for k, v in golden["greedy"].items():
        print(k, repr(tok.decode(v)[:120]))


if __name__ == "__main__":
    main()
