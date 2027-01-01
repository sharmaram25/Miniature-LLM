<div align="center">

# Miniature LLM

**A GPT-style language model built from first principles in PyTorch,<br>trained on a 4 GB laptop GPU, and shipped to run entirely in your browser.**

[![Live demo](https://img.shields.io/badge/%E2%96%B6%20Live%20demo-runs%20in%20your%20browser-ff9d00?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/sharmaram25/miniature-llm-demo)
[![Model](https://img.shields.io/badge/weights-14.6M%20params-ffcc4d?logo=huggingface&logoColor=black)](https://huggingface.co/sharmaram25/miniature-llm)
[![tests](https://github.com/sharmaram25/Miniature-LLM/actions/workflows/tests.yml/badge.svg)](https://github.com/sharmaram25/Miniature-LLM/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![pytorch](https://img.shields.io/badge/pytorch-2.11-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)

[**Try the demo**](https://huggingface.co/spaces/sharmaram25/miniature-llm-demo) ·
[How it works](#how-it-works-the-llm-pipeline-end-to-end) ·
[Results](#results) ·
[Engineering notes](#engineering-notes-problems-found-and-fixed) ·
[Reproduce](#reproduce) ·
[Engineering log](EXPERIMENTS.md)

<a href="https://huggingface.co/spaces/sharmaram25/miniature-llm-demo"><img src="assets/demo_write.png" width="820" alt="The live demo: a story generated in the browser by the 14.6M-parameter model, with sampling controls"></a>

| **14.6M** | **229M** | **58 min** | **0.516** | **5.6×** | **22 MB** |
|:---:|:---:|:---:|:---:|:---:|:---:|
| parameters | training tokens | on a 4 GB laptop GPU | bits/char on held-out text | faster GPU decoding with CUDA Graphs | model in the browser (lossless INT8) |

</div>

Every part of the stack is implemented here, with no `transformers`, no external tokenizer library,
and no training framework:

- a byte-level **BPE tokenizer**,
- a **packed-sequence data pipeline** with document masking,
- a **decoder-only Transformer** (GQA, RoPE, SwiGLU, RMSNorm, QK-Norm),
- a **mixed-precision training loop**,
- a **KV-cached sampler with CUDA Graph decoding**,
- a **Triton** kernel.

Around the model there is the experimental work that decides what to build: a **scaling study**,
**controlled ablations** with a measured noise floor, and **systems profiling** of every speed and
memory trade-off.

The flagship model reaches **1.411 nats/token (0.516 bits/char)** on the full TinyStories validation
split and writes coherent short stories. For the public demo it is exported to ONNX and runs
**client-side in the browser** at 32–67 tokens/s. The JavaScript port of the tokenizer and sampler is
verified token-for-token against the Python implementation.

---

## Highlights

| | |
|---|---|
| 🧱 **Built from scratch** | Tokenizer, model, optimizer parameter groups, LR schedule, training loop, checkpointing, KV cache, samplers, INT8 quantization, and a fused RMSNorm **Triton kernel** (forward + backward). |
| 📈 **Model size chosen by a scaling study** | 5 model sizes (1.3M to 25.7M params), with loss fitted as `L(N) = 1.51 + 41.3·N^-0.31` and jointly as `L(N, D)`. The fit picked the flagship for a 1-hour compute budget. |
| 🔬 **Controlled ablations** | RoPE vs learned positions, SwiGLU vs GELU, RMSNorm vs LayerNorm, GQA vs MHA, each judged against a **3-seed noise floor (σ = 0.0026)**. |
| ⚡ **GPU systems work** | `torch.compile` trains **2.04× faster** with 46% less memory. **CUDA Graph decoding runs 5.6× faster** than eager (101 → 517 tok/s). Activation checkpointing cuts peak VRAM by 76%. |
| 🔁 **v1 → v2 iteration** | Diagnosed and fixed data corruption, a biased eval set, a throughput-logging bug, and launch-bound decoding. Bits/char improved **13.7%** (0.598 → 0.516). |
| 🌐 **Shipped to the browser** | KV-cached decode step exported to ONNX (logits within 2e-5 of PyTorch), 8-bit weight-only quantization (62 → 22 MB, lossless), JS tokenizer and sampler, and a static page on Hugging Face Spaces. Tested end to end in headless Chrome. |
| ✅ **Tested** | **136 pytest tests**, plus JavaScript parity and browser tests. CI runs 130 of them plus the JavaScript tokenizer parity test on every push; the other 6 need a GPU and run locally. They prove causal masking, document isolation, KV-cache ≡ full forward, CUDA Graph ≡ eager, ONNX ≡ PyTorch, exact resume, exact tokenizer round-trips, and kernel parity. |

---

## How it works: the LLM pipeline end to end

```mermaid
flowchart LR
    T["Raw story text"] --> C["clean.py<br/>mojibake repair"]
    C --> BPE["Byte-level BPE<br/>4,096 tokens"]
    BPE --> P["Pack documents<br/>EOT-prefixed, uint16 memmap"]
    P --> M["Transformer<br/>8 × (RMSNorm → GQA attention → RMSNorm → SwiGLU)"]
    M --> L["Next-token cross-entropy<br/>+ z-loss"]
    M --> G["Inference: prefill → KV cache<br/>→ CUDA Graph decode → sampling"]
    G --> W["ONNX export<br/>→ browser (WebAssembly)"]
```

### 1. Tokenization · [`src/tokenizer/bpe.py`](src/tokenizer/bpe.py)

- **Pre-split:** text is split by a GPT-2-style regex, so merges never cross word or whitespace
  boundaries.
- **Training:** BPE greedily merges the most frequent adjacent byte pair, 3,839 times. An inverted
  pair→word index plus a lazy max-heap makes each merge touch only the words that contain it, so
  training on 100k stories takes **5 s** in pure Python.
- **Lossless:** everything is bytes underneath, so `decode(encode(s)) == s` holds for any Unicode
  string (tested on emoji, CJK, tabs and newlines). The result averages **3.94 characters per token**.

### 2. Data · [`src/data/`](src/data/)

- **Cleaning:** about 6% of TinyStories contains **mojibake**, UTF-8 punctuation that was decoded as
  cp1252 upstream (`“` became `â€œ`). It is repaired before tokenizing ([`clean.py`](src/data/clean.py)).
- **Packing:** stories are EOT-prefixed and **packed back-to-back**, so no compute is spent on padding.
- **Document masking:** the loader recovers document IDs on the fly as `cumsum(x == EOT)`, which lets
  attention be masked at story boundaries.
- **Exact resume:** batch *k* is a pure function of `(seed, k)`, so resuming after a crash replays
  exactly the same data.

### 3. The model · [`src/model/`](src/model/)

Shapes use `B` batch, `T` time, `C = 384`, `H = 8` query heads, `Hkv = 4` KV heads, `D = 48` head dim.

| Stage | Computation | Shape |
|---|---|---|
| Embed | token lookup (weight-tied with the output layer) | `[B, T] → [B, T, C]` |
| Attention | `q = W_q x`, `k = W_k x`, `v = W_v x`, then **QK-Norm**, then **RoPE** rotates q, k by position | q `[B, H, T, D]`, k/v `[B, Hkv, T, D]` |
| | **GQA**: each K/V head serves 2 query heads (halves the KV cache) | |
| | `softmax(q·kᵀ/√D + causal ∧ same-document mask) · v` via SDPA | `[B, T, C]` |
| MLP | **SwiGLU**: `W_down(silu(W_gate x) ⊙ W_up x)`, hidden 1,024 | `[B, T, C]` |
| Block | pre-norm residual: `x += Attn(RMSNorm(x)); x += MLP(RMSNorm(x))`, × 8 | |
| Head | final RMSNorm, then tied `lm_head` | `[B, T, 4096]` logits |

### 4. Training · [`src/training/`](src/training/)

- **Objective:** next-token cross-entropy, plus a small **z-loss** (`1e-4·logsumexp²`) that keeps the
  logits from drifting.
- **Optimizer:** fused AdamW with decoupled weight decay on matrices only (never on norms or
  biases), with linear warmup into cosine decay.
- **Memory and precision:** bf16 autocast and gradient accumulation (16 × 2 × 512 = 16,384 tokens
  per step), gradient clipping, `torch.compile`, and optional activation checkpointing.
- **Fault tolerance:** atomic checkpoints, a Ctrl+C-safe save, and bit-exact resume.

### 5. Inference · [`src/inference/generate.py`](src/inference/generate.py)

- **Prefill:** the prompt is processed in one parallel forward pass that fills a **static KV cache**.
- **Decode:** each new token then costs one single-token forward pass over the cached K/V.
- **The GPU bottleneck:** at batch 1 that step is **launch-bound**. It issues 460 tiny CUDA kernels
  but keeps the GPU busy only 20% of the time.
- **The fix:** a fixed-shape decode step (position passed as a device tensor, attention over the
  full cache with a mask) is **captured once as a CUDA Graph** and replayed per token.
- **Sampling:** temperature, top-k, nucleus (top-p), and repetition penalty. There is also an INT8
  quantization path for CPU.

### 6. Deployment · [`src/inference/onnx_export.py`](src/inference/onnx_export.py), [`web/`](web/)

- **Export:** the same fixed-shape decode step is exported to ONNX, with the KV cache as explicit
  inputs and outputs: `(token [1,1], pos [1], k/v_cache [8,1,4,512,48]) → (logits [1,4096], k/v_out)`.
- **Quantize:** weights are 8-bit quantized with `MatMulNBits`.
- **Run in the browser:** the demo page runs the graph with ONNX Runtime Web (WebAssembly). It uses
  a JavaScript BPE tokenizer and sampler that reproduce the Python ones exactly, so no server is
  involved.

---

## Results

### Flagship model · [`configs/main_4gb.yaml`](configs/main_4gb.yaml), [`runs/main/`](runs/main/)

| Metric | Value |
|---|---|
| Parameters | 14,556,288 (12,983,424 non-embedding) |
| Architecture | 8 layers × d_model 384 · 8 query / 4 KV heads · RoPE · SwiGLU · RMSNorm · QK-Norm · tied embeddings |
| Context | 512 tokens |
| Training data | 1,000,000 cleaned TinyStories stories = 229.4M tokens (1 epoch) |
| Training time | **57.8 min** at 67.3k tokens/s on an RTX 3050 Laptop GPU (4 GB) |
| Peak VRAM | 1,526 MB |
| **Validation loss (full split, 4.87M tokens)** | **1.411 nats/token · perplexity 4.10 · 0.516 bits/char** |
| Final train loss | 1.402 (train ≈ val: no overfitting at 1 epoch) |

<p align="center"><img src="assets/loss_curves.png" width="720" alt="Training and validation loss of the flagship model over 229M tokens"></p>

<details>
<summary>Training throughput and learning-rate schedule</summary>

![Throughput and learning rate](assets/training_dynamics.png)

</details>

### v1 → v2: what changed and why

v1 was the first complete version (tag [`v1-text-llm`](https://github.com/sharmaram25/Miniature-LLM/tree/v1-text-llm)).
Its evaluation exposed four problems, and v2 fixed each one. Both models are scored in **bits per
character** on the same cleaned validation text ([`src/eval/bpc.py`](src/eval/bpc.py)), because
per-token loss is not comparable across different tokenizers.

| | v1 | v2 |
|---|---|---|
| Training data | 300k stories, **raw text with mojibake** | 1M stories, **repaired** |
| Context | 256 | 512 (whole stories fit) |
| Model size | 14.6M (chosen ad hoc) | 14.6M (**chosen by scaling study**) |
| Tokens trained | 65.5M | 229.4M |
| Validation set | started as a biased sample (fixed in v1) | fixed random sample + full-split eval |
| **Validation bits/char** (same text) | 0.598 | **0.516 (−13.7%)** |
| GPU decode, batch 1 | 91 tok/s (launch-bound) | **517 tok/s (CUDA Graph)** |

### Scaling study · [`src/eval/scaling.py`](src/eval/scaling.py), [`runs/scaling/`](runs/scaling/)

Five sizes share one recipe and the same 30M tokens in the same data order. Each validation point
is logged against training compute `C = 6·N·D`.

| Params (non-embedding) | 0.79M | 2.44M | 5.90M | 12.98M | 23.60M |
|---|---|---|---|---|---|
| Val loss @ 30M tokens | 2.109 | 1.932 | 1.832 | 1.752 | 1.721 |
| Training throughput | 371k tok/s | 177k | 101k | 67k | 48k |

![Scaling study](assets/scaling.png)

- **Power law:** final loss follows `L(N) = 1.51 + 41.3·N^-0.31`.
- **Joint fit:** `L(N, D) = 0.51 + 30.5·N^-0.29 + 205·D^-0.31` across all 45 logged points (RMSE 0.012).
- **The decision:** for a one-hour budget, the joint fit predicted that the **14.6M model on about
  230M tokens beats the 25.7M model on about 167M tokens** (1.28 vs 1.31). That is why the flagship
  is not the largest model that fits in memory.
- **Check against reality:** the fit predicted 1.295 for the actual run, and the measured value was
  1.411. Extrapolating 7.6× past the largest data point, using intermediate points of cosine runs,
  was optimistic. The fit ranked the options; it did not predict the loss precisely.

### Controlled ablations · [`src/eval/ablations.py`](src/eval/ablations.py), [`runs/ablations/`](runs/ablations/)

All runs use a 6-layer, d = 256 model and the same 6.14M tokens, data order, schedule, and
validation windows. **Exactly one component changes per run.** Three baseline seeds give the noise
floor: σ = 0.0026.

| Change vs baseline (RMSNorm + RoPE + SwiGLU + GQA) | Params | Val loss | Δ | Δ / σ |
|---|---|---|---|---|
| Baseline | 5.28M | 2.3437 | — | — |
| RoPE → **learned absolute positions** | 5.34M | 2.5453 | **+0.202** | 78σ worse |
| SwiGLU → **GELU** (parameter-matched) | 5.18M | 2.4189 | **+0.075** | 29σ worse |
| RMSNorm → **LayerNorm** | 5.28M | 2.3504 | +0.007 | 2.6σ worse (marginal) |
| GQA (2 KV heads) → **MHA** (8 KV heads) | 5.87M | 2.3333 | −0.010 | 4σ better, but +11% params |

> **Takeaway:** RoPE and SwiGLU are decisively better. RMSNorm is at least as good as LayerNorm, and
> cheaper. MHA's small edge comes with 11% more parameters and a 4× larger KV cache, so the flagship
> keeps GQA.

![Ablation deltas](assets/ablation_delta.png)

<details>
<summary>Validation curves for each ablation</summary>

![Ablation curves](assets/ablation_curves.png)

</details>

### Systems performance · [`src/eval/profile_sys.py`](src/eval/profile_sys.py), [`runs/profile/`](runs/profile/)

#### Training step (flagship, bf16, micro-batch 16 × 512 tokens)

| Mode | Tokens/s | Peak VRAM |
|---|---|---|
| Eager | 33.4k | 2,569 MB |
| **`torch.compile`** | **68.0k (2.04×)** | 1,375 MB |
| Eager + activation checkpointing | 26.5k | 954 MB |
| `torch.compile` + activation checkpointing | 56.4k | **619 MB (−76%)** |

Profiling the eager step shows why compilation pays off. Element-wise multiplies (23.1% of CUDA
time) and dtype casts (13.4%) outweigh the matrix multiplies (21.5%) at this width. Inductor fuses
those element-wise chains.

![Training performance](assets/train_throughput_vram.png)

#### Inference (38-token prompt, 200 new tokens, greedy, batch 1)

| Device and method | Decode speed | Time to first token |
|---|---|---|
| **GPU, KV cache + CUDA Graph** | **517 tok/s** | 11.2 ms |
| GPU, KV cache (eager) | 101 tok/s | 10.3 ms |
| CPU, KV cache | 122 tok/s | 14.1 ms |
| CPU, no cache | 43 tok/s | 13.6 ms |

- **Eager GPU decoding is launch-bound.** A single cached decode step takes 11.6 ms of wall time:
  460 kernel launches, with only 2.4 ms of real GPU work.
- **CUDA Graphs fix it.** Replaying the captured step takes **2.07 ms per token (5.6×)**. Capture is
  a one-time 0.14 s cost.
- **On the CPU, the KV cache gives 2.9×.**

![Inference performance](assets/inference_speed.png)

#### In the browser (ONNX Runtime Web 1.31, single-threaded WebAssembly, Chrome, measured on the live Space)

Source: [`exports/`](exports/).

| Weights | Download | Loss on held-out stories | Decode speed | First token (12-token prompt) |
|---|---|---|---|---|
| **INT8 weight-only** (default) | **22.0 MB** | 1.3179 (−0.0001 vs fp32) | 32 tok/s | 338 ms |
| FP32 | 61.8 MB | 1.3180 | 67 tok/s | 128 ms |
| INT4 weight-only (not deployed) | 15.0 MB | 1.3429 (+0.025) | 30 tok/s* | — |

\*INT4 was measured in ONNX Runtime Web under Node, not in the browser. In WebAssembly, the quantized
kernels dequantize on every step, so the smaller files are *slower*. The page therefore loads the
small lossless INT8 file first and offers FP32 as the faster option. A first visit downloads the
model in about 5 s, and the browser caches it after that.

<details>
<summary>INT8 on CPU with PyTorch: a size win, not a speed win</summary>

| | Size | Full-context forward | Decode | Val loss |
|---|---|---|---|---|
| FP32 | 55.6 MB | 63.9 ms | 122 tok/s | 1.426 |
| INT8 dynamic (int8 weights + activations) | 20.0 MB (2.8× smaller) | 53.0 ms (1.21×) | 65 tok/s | 1.562 (+0.136) |
| INT8 weight-only, per-channel (hand-written) | 20.1 MB (2.8× smaller) | 69.6 ms | 81 tok/s | 1.426 (lossless) |

</details>

---

## Engineering notes: problems found and fixed

Each of these was caught by measuring something that didn't add up. The full story is in
[EXPERIMENTS.md](EXPERIMENTS.md).

| Problem | How it showed up | Fix |
|---|---|---|
| **Biased validation set** | v1 reported validation loss 0.17 nats *below* training loss | The eval windows were the first stories in the file, which are easier than average. Now a fixed random sample, plus full-split evaluation. |
| **Corrupted training text** | Generated stories contained `â€œ` | The source was the dataset itself. A targeted cp1252 repair, with tests that reproduce the corruption. |
| **Throughput over-reporting** | A 1.3M-parameter model claimed 1.6M tokens/s | The step counter wasn't reset alongside the timer after evaluation. Now a separate counter. |
| **Launch-bound decoding** | The GPU was slower than the CPU at batch 1 | Profiling showed 80% of each step was overhead. CUDA Graph capture over a fixed-shape decode path. |
| **Repository hygiene** | `src/data/` was missing from version control | An unanchored `data/` rule in `.gitignore` had silently excluded it. |

---

## Sample output

From `checkpoints/best.pt` on CPU (temperature 0.8, top-k 50, top-p 0.95, repetition penalty 1.1,
seed 7). The prompt is in bold, and the text is verbatim from [`runs/main/samples.txt`](runs/main/samples.txt).

> **The little bird was sad because** it had no home. It sat in the park all alone. All of a sudden,
> a kind man came and gave the little bird a cozy nest. The bird was so happy that it sang a happy song.
>
> The man was so glad that he had given the little bird a nest. He also gave it a small, lighter nest
> to sleep in. The little bird was so grateful. […]
>
> The bird and the man were the best of friends. They were always together and shared everything with
> each other. The man and the little bird were so glad that the man had given it the nest. They were
> glad that they had made it together. *(stopped by emitting the end-of-story token)*

<details>
<summary>Another sample</summary>

> **Once upon a time, there was a little dragon who** was always very scared of people. He would roar
> very loud and he would never stop. One day, a brave little girl saw the dragon in trouble. She knew
> she had to save him.
>
> The little girl ran to the dragon and asked, "What do you want?". The dragon replied, "I need help
> with that." […]
>
> The dragon thanked the little girl and flew away. The little girl was so proud of herself for being
> brave and saveing her friends. She never forgot the lesson she learned that day.

</details>

The model writes fluent, grammatical stories with a beginning and an end, and it decides when a story
is finished. Its failures are those of a 14.6M-parameter model: occasional repetition, misspellings
("saveing"), and weak long-range logic.

---

## Interactive demo

**[huggingface.co/spaces/sharmaram25/miniature-llm-demo](https://huggingface.co/spaces/sharmaram25/miniature-llm-demo)**
is a static page ([`web/`](web/)), so the model runs on the visitor's machine and speed depends on
their CPU. It has two tabs:

- **Write a story:** streams a story with controls for temperature, top-k, top-p, repetition penalty
  and seed, and shows live tokens/s and time to first token.
- **Look inside the model:** shows the BPE tokens of any text, each shaded by how surprising the model
  found it, plus the model's top-10 predictions for the next token.

<p align="center"><img src="assets/demo_inspect.png" width="820" alt="The 'Look inside the model' tab: tokens shaded by surprise and the top-10 next-token predictions"></p>

In the example above, "spaceship" is rare, so the tokenizer splits it into four pieces (`sp`·`ac`·`es`·`hip`)
and the model finds it surprising. Yet after "She loved to play with her", its top prediction is ` sp`
(66.6%). Having seen the word once, it copies it from context: the in-context copying behaviour
associated with induction heads.

<details>
<summary>Testing and deploying the demo</summary>

| Command | What it does |
|---|---|
| `node web/tests/parity.test.mjs <onnxruntime-web dir>` | Checks that the JS tokenizer and WASM generation match Python |
| `node web/tests/browser.test.mjs …` | Drives the real page in headless Chrome |
| `node web/tests/screenshots.mjs …` | Regenerates the demo screenshots in this README |
| `python space/app.py` | Runs a Python/Gradio version of the demo locally (hosting a Gradio Space requires Hugging Face PRO) |
| `hf auth login`, then `python scripts/deploy_hf.py` | Publishes the model repo and the static Space |

</details>

---

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install triton-windows          # optional, for the fused RMSNorm kernel (Linux: triton)

python scripts/reproduce.py         # tests → data → scaling → train → eval → ablations → profiling → plots
python scripts/reproduce.py --quick # 2-minute pipeline check in isolated directories
```

<details>
<summary>Individual steps</summary>

```bash
python -m pytest tests/                                          # 136 tests
python -m src.data.prepare                                       # 1M stories → clean → BPE → shards (~80 s)
python -m src.eval.scaling                                       # 5-size scaling study (~33 min)
python -m src.training.train --config configs/main_4gb.yaml      # flagship (~58 min); --resume to continue
python -m src.eval.bpc --ckpt checkpoints/best.pt                # full-split bits/char
python -m src.eval.ablations                                     # 7 controlled runs (~10 min)
python -m src.eval.profile_sys                                   # training + inference + INT8 profiling
python scripts/plot_metrics.py                                   # regenerate assets/*.png
python -m src.inference.generate --prompt "Once upon a time" --seed 7
python -m src.inference.onnx_export                              # exports/model.onnx + parity check vs PyTorch
python -m src.inference.onnx_quantize                            # int8 / int4 variants, judged on real text
python scripts/deploy_hf.py                                      # publish model + static Space
```

</details>

The trained checkpoint, `checkpoints/best.pt`, is stored with Git LFS (`git lfs pull`). It embeds the
model config and the tokenizer.

## Repository layout

```
src/tokenizer/   byte-level BPE: train / encode / decode / save / load
src/data/        clean.py (mojibake repair) · prepare.py (download → shards) · dataset.py (packing, doc IDs, resumable batches)
src/model/       config · attention (MHA/GQA, KV cache, doc mask, fixed-shape decode) · rope · mlp · norm (+ Triton kernel) · transformer
src/training/    optim.py (AdamW groups, warmup + cosine) · train.py (AMP, accumulation, compile, checkpointing, logging)
src/inference/   generate.py (samplers, KV cache, CUDA Graph decoder, INT8) · onnx_export.py · onnx_quantize.py
src/eval/        scaling · ablations · bpc · profile_sys
web/             in-browser demo: tokenizer.js · sampler.js · engine.js (ONNX Runtime Web) · app.js · tests/
space/           Gradio demo       scripts/   plotting, deploy, smoke test, reproduce
tests/           136 tests         runs/      every log behind every number above
```

## Limitations and next steps

**Limitations**

- **Narrow domain.** It writes children's stories: no world knowledge and no instruction following.
- **Short-range logic.** Repetition and entity confusion appear in longer stories.
- **Limited context.** The context is 512 tokens, so longer generations slide over the last 256.
- **Single-run decisions.** Ablations use a short horizon (6M tokens), and the flagship's size
  decision rests on a single scaling sweep.

**Next steps**

1. Speculative decoding, using the 1.3M-parameter model as the draft and the 14.6M model as the target.
2. Batched serving with a paged KV cache.
3. Instruction tuning on a small synthetic instruction set.
4. μP-style hyperparameter transfer, so the scaling sweep doesn't depend on a hand-set learning rate per size.
5. Int8 or int4 kernels with fused dequantization, to turn the INT8 size win into a speed win.

## License

MIT
