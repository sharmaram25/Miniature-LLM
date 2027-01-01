"""Gradio demo for the from-scratch Miniature LLM (runs on CPU).

Local:   python space/app.py                 (uses checkpoints/best.pt)
Space:   the checkpoint is downloaded from the Hugging Face model repo named in space_config.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):  # Space bundle (src/ next to app.py) or local repo (src/ one level up)
    if (p / "src").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.inference.generate import GenerationStats, generate_stream  # noqa: E402
from src.model.config import ModelConfig  # noqa: E402
from src.model.transformer import Transformer  # noqa: E402
from src.tokenizer.bpe import BPETokenizer  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 1))


# --------------------------------------------------------------------------- loading
def resolve_checkpoint() -> Path:
    env = os.environ.get("MODEL_PATH")
    if env and Path(env).exists():
        return Path(env)
    for cand in (HERE / "best.pt", HERE.parent / "checkpoints" / "best.pt"):
        if cand.exists():
            return cand
    cfg_file = HERE / "space_config.json"
    repo = os.environ.get("MODEL_REPO") or (
        json.loads(cfg_file.read_text())["model_repo"] if cfg_file.exists() else None
    )
    if not repo:
        raise FileNotFoundError("No checkpoint found: set MODEL_PATH or MODEL_REPO, or add checkpoints/best.pt")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename="best.pt"))


def load_model(path: Path) -> tuple[Transformer, BPETokenizer, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Transformer(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.from_json(ckpt["tokenizer"])
    return model, tok, ckpt


CKPT_PATH = resolve_checkpoint()
MODEL, TOK, CKPT = load_model(CKPT_PATH)
CFG = MODEL.cfg


# --------------------------------------------------------------------------- handlers
def generate(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    seed: int,
) -> Iterator[tuple[str, str]]:
    """Stream the story and live decoding stats."""
    prompt = (prompt or "").strip()
    ids = [TOK.eot_id] + TOK.encode(prompt)
    st = GenerationStats()
    out: list[int] = []
    t0 = time.perf_counter()
    stream = generate_stream(
        MODEL, ids, int(max_new_tokens), temperature=float(temperature), top_k=int(top_k) or None,
        top_p=float(top_p), repetition_penalty=float(repetition_penalty), eos_id=TOK.eot_id,
        seed=int(seed) if seed is not None and int(seed) >= 0 else None, stats=st,
    )
    for tok_id in stream:
        out.append(tok_id)
        dt = time.perf_counter() - t0
        if len(out) % 4 == 0:
            yield prompt + TOK.decode(out), f"{len(out)} tokens · {len(out) / max(dt, 1e-9):.0f} tok/s"
    ended = "end-of-story token" if st.tokens and st.tokens[-1] == TOK.eot_id else "token limit"
    stats = (
        f"**{st.new_tokens} tokens** · TTFT **{st.ttft_s * 1e3:.0f} ms** · decode "
        f"**{st.decode_tokens_per_sec:.0f} tok/s** (CPU, KV cache, batch 1) · stopped at {ended}"
    )
    yield prompt + TOK.decode(out), stats


@torch.no_grad()
def inspect(text: str, top_n: int = 10) -> tuple[list[tuple[str, float | None]], dict[str, float], str]:
    """Per-token probability under the model, and the next-token distribution."""
    text = (text or "").strip()
    ids = ([TOK.eot_id] + TOK.encode(text))[-CFG.block_size:]
    logits = MODEL(torch.tensor([ids])).logits[0].float()  # [T, V]
    logp = F.log_softmax(logits, dim=-1)
    tokens: list[tuple[str, float | None]] = []
    nll = []
    for i in range(1, len(ids)):
        lp = float(logp[i - 1, ids[i]])
        nll.append(-lp)
        # HighlightedText score in [-1, 1]: +1 = confident (p≈1), -1 = surprised (p≈0)
        tokens.append((TOK.decode([ids[i]]), 2 * math.exp(lp) - 1))
    probs = torch.softmax(logits[-1], dim=-1)
    top = torch.topk(probs, int(top_n))
    nxt = {repr(TOK.decode([int(i)])): float(p) for p, i in zip(top.values, top.indices)}
    if nll:
        mean = sum(nll) / len(nll)
        summary = (
            f"{len(ids) - 1} tokens ({len(text)} chars, {len(text) / max(1, len(ids) - 1):.2f} chars/token) · "
            f"mean loss **{mean:.3f} nats/token** · perplexity **{math.exp(mean):.2f}**"
        )
    else:
        summary = "Type some text to inspect."
    return tokens, nxt, summary


def model_card() -> str:
    extra = CKPT.get("extra") or {}
    meta = extra.get("meta") or {}
    tc = CKPT.get("train_config") or {}
    bd = MODEL.param_breakdown()
    rows = [
        ("Parameters", f"{bd['total']:,} ({MODEL.num_params(non_embedding=True):,} non-embedding)"),
        ("Layers × width", f"{CFG.n_layer} × {CFG.d_model} (head dim {CFG.head_dim})"),
        ("Attention", f"{CFG.attention_type.upper()}: {CFG.n_head} query heads / {CFG.n_kv_head} KV heads"
                      + (", QK-Norm" if CFG.qk_norm else "")),
        ("Positions", "RoPE" if CFG.pos_type == "rope" else "learned absolute"),
        ("MLP / norm", f"{CFG.mlp_type} / {CFG.norm_type}"),
        ("Context", f"{CFG.block_size} tokens"),
        ("Tokenizer", f"byte-level BPE, {TOK.vocab_size} tokens (trained from scratch)"),
        ("Training steps", f"{CKPT.get('step', '?'):,}" if isinstance(CKPT.get("step"), int) else "?"),
        ("Tokens / step", f"{tc.get('micro_batch_size', 0) * tc.get('grad_accum_steps', 0) * CFG.block_size:,}"),
        ("Training data", f"TinyStories, {meta.get('train_docs', '?'):,} stories" if meta else "TinyStories"),
        ("Best val loss", f"{CKPT['best_val_loss']:.4f} nats/token" if CKPT.get("best_val_loss") else "?"),
    ]
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return (
        "### Architecture & training\n\n| | |\n|---|---|\n" + table + "\n\n"
        "Everything (tokenizer, model, training loop, KV-cached sampler) is implemented from scratch in "
        "PyTorch, with no `transformers` library. Source: "
        "[github.com/sharmaram25/Miniature-LLM](https://github.com/sharmaram25/Miniature-LLM)."
    )


# --------------------------------------------------------------------------- UI
EXAMPLES = [
    "Once upon a time, there was a little dragon who",
    "Lily and Ben found a big red box in the garden.",
    "The old owl looked at the sad little bunny and said,",
    "Tom wanted to build the tallest tower in the world, so",
]

with gr.Blocks(title="Miniature LLM") as demo:
    gr.Markdown(
        f"# Miniature LLM\nA **{MODEL.num_params() / 1e6:.1f}M-parameter** decoder-only Transformer built "
        "from scratch (BPE tokenizer → GQA + RoPE + SwiGLU → KV-cached sampling) and trained on TinyStories "
        "on a 4 GB laptop GPU. It writes short children's stories."
    )
    with gr.Tab("Generate"):
        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(label="Story opening", value=EXAMPLES[0], lines=3)
                output = gr.Textbox(label="Story", lines=14, interactive=False)
                stats = gr.Markdown()
            with gr.Column(scale=2):
                max_new = gr.Slider(16, 400, value=220, step=8, label="Max new tokens")
                temperature = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)")
                top_k = gr.Slider(0, 200, value=50, step=1, label="Top-k (0 = off)")
                top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="Top-p (nucleus)")
                rep = gr.Slider(1.0, 2.0, value=1.1, step=0.05, label="Repetition penalty")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
                run = gr.Button("Generate", variant="primary")
        gr.Examples(EXAMPLES, inputs=prompt)
        inputs = [prompt, max_new, temperature, top_k, top_p, rep, seed]
        run.click(generate, inputs, [output, stats], api_name="generate")
        prompt.submit(generate, inputs, [output, stats], api_name=False)

    with gr.Tab("Inside the model"):
        gr.Markdown(
            "Each token is coloured by the probability the model assigned to it given everything before it "
            "(**green = expected, red = surprising**). On the right is the model's distribution over the "
            "*next* token."
        )
        with gr.Row():
            with gr.Column(scale=3):
                text_in = gr.Textbox(label="Text", value="Once upon a time, there was a little girl named Lily. "
                                     "She loved to play with her", lines=4)
                tokens_out = gr.HighlightedText(label="Tokens (byte-level BPE) and model confidence",
                                                combine_adjacent=False, show_legend=False)
                inspect_summary = gr.Markdown()
            with gr.Column(scale=2):
                next_out = gr.Label(num_top_classes=10, label="Next-token distribution")
        btn = gr.Button("Inspect", variant="primary")
        btn.click(inspect, text_in, [tokens_out, next_out, inspect_summary], api_name="inspect")
        text_in.submit(inspect, text_in, [tokens_out, next_out, inspect_summary], api_name=False)
        demo.load(inspect, text_in, [tokens_out, next_out, inspect_summary], api_name=False)

    with gr.Tab("Model card"):
        gr.Markdown(model_card())


if __name__ == "__main__":
    demo.queue(max_size=16).launch(server_name=os.environ.get("HOST", "127.0.0.1"),
                                   server_port=int(os.environ.get("PORT", "7860")))
