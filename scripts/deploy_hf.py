"""Publish the model and the demo to Hugging Face.

    hf auth login                              # once (or set HF_TOKEN)
    python -m src.inference.onnx_export        # exports/model.onnx (+ model.json)
    python -m src.inference.onnx_quantize      # exports/model_int8.onnx, model_int4.onnx
    python scripts/deploy_hf.py                # model repo + static Space under your account
    python scripts/deploy_hf.py --dry-run      # only build the upload folders in build/hf/

Creates (or updates):
  * Model repo  <user>/<model-repo>: best.pt, tokenizer.json, config.json, model.onnx,
                                     model_int8.onnx, model.json, README.md (model card)
  * Space       <user>/<space>:      static page (free tier) that runs the ONNX model in the
                                     visitor's browser with ONNX Runtime Web (web/)
With --gradio the Space is the Python Gradio app in space/ instead (Hugging Face requires a PRO
subscription for Gradio Spaces on CPU hardware).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "hf"
SPACE_SRC_FILES = [
    "src/__init__.py",
    "src/model/__init__.py", "src/model/config.py", "src/model/norm.py", "src/model/rope.py",
    "src/model/attention.py", "src/model/mlp.py", "src/model/transformer.py",
    "src/tokenizer/__init__.py", "src/tokenizer/bpe.py",
    "src/inference/__init__.py", "src/inference/generate.py",
]


def _load_json(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def model_card(ckpt: dict[str, Any], repo_id: str, space_id: str) -> str:
    cfg = ckpt["model_config"]
    summary = _load_json(ROOT / "runs" / "main" / "summary.json") or {}
    bpc = _load_json(ROOT / "runs" / "main" / "bpc.json") or {}
    flagship = next((r for r in bpc.get("results", []) if Path(r["checkpoint"]).as_posix().endswith("checkpoints/best.pt")), None)
    n_params = sum(t.numel() for k, t in ckpt["model"].items() if k != "lm_head.weight")  # tied
    rows = [
        ("Parameters", f"{n_params / 1e6:.2f}M"),
        ("Architecture", f"{cfg['n_layer']} layers × d_model {cfg['d_model']}, {cfg['n_head']} query / "
                         f"{cfg['n_kv_head']} KV heads (GQA), RoPE, SwiGLU, RMSNorm, QK-Norm, tied embeddings"),
        ("Context", f"{cfg['block_size']} tokens"),
        ("Tokenizer", f"byte-level BPE, {cfg['vocab_size']} tokens, trained from scratch"),
    ]
    if summary:
        rows += [
            ("Training tokens", f"{summary['tokens_seen'] / 1e6:.1f}M"),
            ("Training time", f"{summary['wall_time_s'] / 60:.1f} min on "
                              f"{summary.get('device', 'GPU').replace('cuda (', '').rstrip(')')}"),
            ("Peak VRAM", f"{summary['peak_vram_mb']:.0f} MB"),
        ]
    if flagship:
        rows.append(("Validation loss (full TinyStories-valid split)",
                     f"{flagship['nats_per_token']:.3f} nats/token · perplexity {math.exp(flagship['nats_per_token']):.2f} · "
                     f"{flagship['bits_per_char']:.3f} bits/char"))
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    quant = _load_json(ROOT / "exports" / "quantization.json")
    quant_table = ""
    if quant:
        lines = ["| file | size | loss on held-out stories (stepwise, ONNX Runtime CPU) |", "|---|---|---|"]
        for name, v in quant["variants"].items():
            if Path(v["path"]).name not in ONNX_FILES:
                continue
            lines.append(f"| `{Path(v['path']).name}` | {v['size_mb']:.1f} MB | "
                         f"{v['nats_per_token']:.4f} nats/token ({v['delta_nats_vs_fp32']:+.4f} vs fp32) |")
        quant_table = "\n".join(lines) + f"\n\nMeasured on {quant['stories']} validation stories."
    return f"""---
license: mit
language: en
library_name: pytorch
pipeline_tag: text-generation
datasets:
- roneneldan/TinyStories
tags:
- from-scratch
- decoder-only
- tinystories
- pytorch
---

# Miniature LLM

A small decoder-only Transformer language model written from scratch in PyTorch (no `transformers`),
trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It writes short
children's stories.

**Try it:** [huggingface.co/spaces/{space_id}](https://huggingface.co/spaces/{space_id}) ·
**Code:** [github.com/sharmaram25/Miniature-LLM](https://github.com/sharmaram25/Miniature-LLM)

| | |
|---|---|
{table}

## Usage

This checkpoint uses the custom model code from the GitHub repository, not `transformers`.

```python
from huggingface_hub import hf_hub_download
from src.inference.generate import load_for_inference, generate  # from the GitHub repo

path = hf_hub_download("{repo_id}", "best.pt")
model, tokenizer, _ = load_for_inference(path, "cpu")
text, stats = generate(model, tokenizer, "Once upon a time", max_new_tokens=200, temperature=0.8)
print(text)
```

## ONNX: browser, mobile and CPU

`model.onnx` (fp32) and `model_int8.onnx` (8-bit weight-only, `MatMulNBits`) contain one fixed-shape,
KV-cached decode step. They power the in-browser demo via ONNX Runtime Web.

| tensor | dtype | shape |
|---|---|---|
| in `token` | int64 | `[1, 1]` |
| in `pos` | int64 | `[1]` (position of `token`, 0 … {cfg['block_size'] - 1}) |
| in `k_cache`, `v_cache` | float32 | `[{cfg['n_layer']}, 1, {cfg['n_kv_head']}, {cfg['block_size']}, {cfg['d_model'] // cfg['n_head']}]` (start as zeros) |
| out `logits` | float32 | `[1, {cfg['vocab_size']}]` |
| out `k_out`, `v_out` | float32 | same as the caches: feed them back in on the next step |

{quant_table}

## Limitations

A {n_params / 1e6:.1f}M-parameter model trained only on synthetic children's stories: it has no world
knowledge, follows no instructions, and its entity tracking over long stories is weak.
"""


def space_readme(space_title: str) -> str:
    import gradio

    return f"""---
title: {space_title}
emoji: 📖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio.__version__}
app_file: app.py
pinned: false
license: mit
short_description: A from-scratch decoder-only Transformer trained on TinyStories
---

Interactive demo of a small decoder-only Transformer implemented from scratch in PyTorch.
Source code: https://github.com/sharmaram25/Miniature-LLM
"""


ONNX_FILES = ["model.onnx", "model_int8.onnx", "model.json", "quantization.json"]
WEB_FILES = ["index.html", "style.css", "js/app.js", "js/config.js", "js/engine.js", "js/sampler.js", "js/tokenizer.js"]


def static_space_readme(title: str) -> str:
    return f"""---
title: {title}
emoji: 📖
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: A from-scratch Transformer LM running in your browser (ONNX)
---

A 14.6M-parameter decoder-only Transformer, built from scratch in PyTorch and trained on TinyStories,
running entirely client-side with ONNX Runtime Web.
Source code: https://github.com/sharmaram25/Miniature-LLM
"""


def stage_static_space(repo_id: str) -> Path:
    space_dir = BUILD / "space"
    space_dir.mkdir(parents=True)
    for rel in WEB_FILES:
        dst = space_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "web" / rel, dst)
    cfg = (space_dir / "js" / "config.js").read_text(encoding="utf-8")
    import re

    cfg = re.sub(r'export const MODEL_REPO = ".*?";', f'export const MODEL_REPO = "{repo_id}";', cfg)
    (space_dir / "js" / "config.js").write_text(cfg, encoding="utf-8")
    (space_dir / "README.md").write_text(static_space_readme("Miniature LLM"), encoding="utf-8")
    return space_dir


def stage(ckpt_path: Path, repo_id: str, space_id: str, gradio: bool = False) -> tuple[Path, Path]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ckpt.get("tokenizer"):
        raise SystemExit(f"{ckpt_path} has no embedded tokenizer")
    if BUILD.exists():
        shutil.rmtree(BUILD)
    model_dir, space_dir = BUILD / "model", BUILD / ("space_gradio" if gradio else "space")
    model_dir.mkdir(parents=True)

    shutil.copy2(ckpt_path, model_dir / "best.pt")
    (model_dir / "tokenizer.json").write_text(ckpt["tokenizer"], encoding="utf-8")
    (model_dir / "config.json").write_text(
        json.dumps({"model_config": ckpt["model_config"], "step": ckpt.get("step"),
                    "best_val_loss": ckpt.get("best_val_loss")}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "README.md").write_text(model_card(ckpt, repo_id, space_id), encoding="utf-8")
    for name in ONNX_FILES:
        if (ROOT / "exports" / name).exists():
            shutil.copy2(ROOT / "exports" / name, model_dir / name)
        elif not gradio and name != "quantization.json":
            raise SystemExit(f"exports/{name} missing: run python -m src.inference.onnx_export (and onnx_quantize)")
    if not gradio:
        return model_dir, stage_static_space(repo_id)

    space_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "space" / "app.py", space_dir / "app.py")
    shutil.copy2(ROOT / "space" / "requirements.txt", space_dir / "requirements.txt")
    for rel in SPACE_SRC_FILES:
        dst = space_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    (space_dir / "space_config.json").write_text(json.dumps({"model_repo": repo_id}), encoding="utf-8")
    (space_dir / "README.md").write_text(space_readme("Miniature LLM"), encoding="utf-8")
    return model_dir, space_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    ap.add_argument("--user", default=None, help="HF username or org (default: the logged-in user)")
    ap.add_argument("--model-repo", default="miniature-llm")
    ap.add_argument("--space", default="miniature-llm-demo")
    ap.add_argument("--private", action="store_true", help="create the repos as private")
    ap.add_argument("--token", default=None, help="HF token (default: HF_TOKEN env var or cached login)")
    ap.add_argument("--dry-run", action="store_true", help="build the upload folders without uploading")
    ap.add_argument("--gradio", action="store_true", help="deploy the Python Gradio app (needs HF PRO) instead")
    args = ap.parse_args()

    user = args.user or "USER"
    if not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi(token=args.token)
        user = args.user or api.whoami()["name"]
    repo_id, space_id = f"{user}/{args.model_repo}", f"{user}/{args.space}"
    model_dir, space_dir = stage(Path(args.ckpt), repo_id, space_id, gradio=args.gradio)
    print(f"staged model -> {model_dir}\nstaged space -> {space_dir}")
    if args.dry_run:
        return

    api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=repo_id, repo_type="model",
                      commit_message="Upload Miniature LLM checkpoint and model card")
    api.create_repo(space_id, repo_type="space", space_sdk="gradio" if args.gradio else "static",
                    private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(space_dir), repo_id=space_id, repo_type="space",
                      commit_message="Deploy Miniature LLM demo")
    print(f"model: https://huggingface.co/{repo_id}\nspace: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    sys.exit(main())
