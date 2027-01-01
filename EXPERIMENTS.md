# EXPERIMENTS.md: engineering log

This log explains the design decisions, what was measured, and what went wrong along the way. Every
number links back to a file in [`runs/`](runs/). v1 results are archived under `runs/v1_*`, and the
complete v1 code is at tag `v1-text-llm`.

Hardware for everything: RTX 3050 Laptop GPU (4 GB, Ampere, Windows WDDM driver), i5-12500H
(12 threads), PyTorch 2.11.0+cu128, triton-windows 3.9.

---

## 1. Design decisions

### 1.1 Byte-level BPE, trained from scratch

- **Vocabulary:** 4,096 tokens, made of 256 bytes, 3,839 merges and one `<|endoftext|>`. TinyStories
  uses a small vocabulary, so a larger one mostly adds rare tokens and embedding parameters. At 4k
  the embedding is already 1.57M of the 14.6M parameters.
- **Pre-split regex:** GPT-2-style splitting into contractions, letters, 1–3 digits, punctuation and
  whitespace runs. Merges therefore stay inside "words", and every character matches some branch,
  so the split is lossless.
- **Fast training:** BPE training counts unique chunks once and keeps an inverted index
  (pair → chunks containing it) plus a lazy max-heap. A merge only rewrites the chunks that contain
  it, so 3,839 merges on 100k stories take 5 s in pure Python. Ties break toward the smaller pair,
  which makes training deterministic.
- **Fast encoding:** uses a per-chunk cache, spread over 14 worker processes. Encoding 1M stories
  (229M tokens) takes 11 s.

### 1.2 Packed sequences with document masking

Stories are prefixed with EOT and concatenated into one `uint16` stream. Training windows are cut
from that stream with no padding. Because a window spans 2–3 stories, naive packing would let a story
attend to an unrelated one. Document IDs are instead recovered inside each window as
`cumsum(x == EOT)`, with no extra storage, and attention uses `causal AND same_doc`.

- Rewriting story A changes story B's logits by ≤ 1e-6 with masking, and by > 1e-4 without it
  (`tests/test_doc_mask.py`).
- RoPE is relative, so a story packed at offset 180 produces the same logits as the story run alone,
  to within 1e-4.
- A model trained with the mask **depends on it**. Evaluating v1 without the mask raised the loss on
  the same windows from 1.439 to 1.587 ([`runs/diagnostics/val_bias_check.json`](runs/diagnostics/val_bias_check.json)).

### 1.3 Architecture choices, backed by ablations

Both ablation rounds use a 6-layer, d = 256 model trained on 6.14M tokens. Exactly one component
changes per run, and the seed, data order and validation windows are held fixed. v2 numbers come
from [`runs/ablations/`](runs/ablations/): three baseline seeds give **σ = 0.0026**.

| Choice | Δ val loss if reverted | Verdict |
|---|---|---|
| **RoPE** vs learned absolute positions | +0.202 (78σ) | Largest effect measured. RoPE has no position parameters to learn, is relative (which helps packing), and applies to K before caching, so cached keys never need re-rotation. |
| **SwiGLU** vs parameter-matched GELU (hidden 8C/3 vs 4C) | +0.075 (29σ) | The multiplicative gate is worth far more than GELU's roughly 4–11% throughput edge. |
| **RMSNorm** vs LayerNorm | +0.007 (2.6σ) | Marginal. RMSNorm is at least as good and cheaper (no mean, no bias). |
| **GQA** (2 KV heads) vs MHA (8 KV heads) | −0.010 (MHA better, 4σ) | MHA wins slightly but has 11% more parameters and a 4× larger KV cache. The flagship uses 4 KV heads as a middle ground. |

The v1 round ([`runs/v1_ablations/`](runs/v1_ablations/)) reached the same conclusions, with
RoPE +0.206, GELU +0.068, LayerNorm −0.001 and MHA −0.030. But it had only two seeds, giving a crude
noise estimate of 0.016, and its tokens/s figures were inflated by the logging bug in §2.6.

### 1.4 Stabilizers

- **QK-Norm:** RMSNorm on each head's q and k before RoPE.
- **z-loss:** `1e-4·logsumexp(logits)²`.
- **Scaled residual init:** std `0.02/√(2·n_layer)`.

None of these was ablated. They are cheap insurance standard in current LLM recipes, and no run ever
showed a loss spike (gradient norms stayed around 0.3–0.5 after warmup; see `runs/main/train_log.csv`).

### 1.5 Fitting into 4 GB of VRAM

The Windows desktop already holds about 1.2 GB, which leaves roughly 2.8 GB. Measured on the v2
flagship step (micro-batch 16 × 512 tokens, [`runs/profile/profile.json`](runs/profile/profile.json)):

| Lever | Effect |
|---|---|
| bf16 autocast (native on Ampere; no GradScaler needed) | fp32 master weights; fused AdamW |
| Gradient accumulation (16 × 2 × 512) | 16,384-token steps with only 8,192 tokens resident |
| `torch.compile` | peak **2,569 → 1,375 MB** *and* 2.04× throughput |
| Activation checkpointing | 954 MB eager; **619 MB with compile** (−76%) at −17% throughput vs compile alone |
| Weight tying | saves 1.57M parameters (11% of the model) |

The flagship trained at a 1,526 MB peak. The 25.7M model from the scaling study peaked at about
2.0 GB at micro-batch 16, which was the largest configuration run.

---

## 2. Log

### 2.1 v1: the first complete model

The v1 model was 14.6M parameters, with context 256, trained on 300k stories (69.4M tokens) for
65.5M tokens in 17.8 min. It reached **1.665 nats/token** on its own validation split
([`runs/v1_main/`](runs/v1_main/)). Everything in the stack worked end to end, and evaluating it
carefully exposed the problems below.

### 2.2 v1 bug: a biased validation set

The first v1 run ended with **val 1.439 against train 1.611**. Validation beating training by 0.17
nats at the end of a sub-epoch run, with no dropout, means something is wrong, so it was measured
([`runs/diagnostics/val_bias_check.json`](runs/diagnostics/val_bias_check.json)).

- Training windows scored 1.57–1.62.
- The eval set was the **first 400 sequential validation windows**. Random batches spread across the
  split scored **1.613** with the same checkpoint.
- The split's difficulty is uneven: its four quarters scored 1.665, 1.679, 1.592 and 1.731, and the
  first 400 windows, about 5% of the split, were easier still.

The fix was to draw validation windows in a fixed random order from their own seed, so every run is
scored on the same representative sample, and to add full-split evaluation. v1 was retrained with the fix.

### 2.3 v1 problem: corrupted training text

v1 samples contained `â€œ`. This was not a console encoding issue. A scan of the raw dataset
showed that **2,781 of the first 50,000 stories (5.6%)** contain cp1252-decoded UTF-8 punctuation.

| Sequence | What it should be | Count in 50k stories |
|---|---|---|
| `â€œ` | “ | 5,555 |
| `â€™` | ’ | 4,166 |
| `â€` (byte 0x9D dropped) | ” | ≈5,550 |
| `â€“` / `â€”` / `â€˜` / `â€¦` | – — ‘ … | 477 |

[`src/data/clean.py`](src/data/clean.py) repairs these, longest sequence first, with the bare `â€`
last. It also fixes two-byte Latin-1 mojibake (`Ã©` → é) and normalizes typographic quotes to ASCII,
since the corpus is overwhelmingly ASCII-quoted and one quote character should map to one token.

The tests in [`tests/test_clean.py`](tests/test_clean.py) re-create the corruption with
`s.encode("utf-8").decode("cp1252")` and check that the repair round-trips it. After cleaning, the
first 5M tokens of both shards contain **zero** mojibake sequences and 14–19 non-ASCII characters.
In total, 66,175 of the 1M training stories (6.6%) were changed by cleaning.

### 2.4 v1 problem: GPU decoding slower than CPU

For v1 at batch 1, decoding ran at 91 tok/s on the GPU and 126 tok/s on the CPU. The profiler
explained why:

- One cached decode step issued **460 CUDA kernels** and took 11.9 ms of wall time.
- The GPU was busy for only 2.6 ms of that.
- WDDM's per-launch latency made the overhead worse.

The fix needed **fixed shapes**. The eager path slices the KV cache to `[:pos]`, so every token has a
different shape, and the step can't be captured as a graph. `Transformer.decode_static` fixes that:

- The position is a device tensor, so there's no host sync.
- K/V are written with `index_copy_`.
- Attention runs over the **whole** static cache, with a mask `arange(S) <= pos`.

`CUDAGraphDecoder` warms up on a side stream, captures that step once (0.14 s), and then each token
costs two tiny input copies plus one `graph.replay()`. It agrees with eager decoding to within 1e-4
and produces identical greedy outputs (`tests/test_static_decode.py`).

**Result (v2 model):** 11.6 ms → **2.07 ms per step (5.6×)**, or 101 → **517 tok/s** end to end.
Attending over all 512 cached positions instead of the used prefix wastes some FLOPs, but at this
size the GPU work was never the bottleneck.

### 2.5 v2 data and context

- **Data:** 1,000,000 cleaned training stories (229.4M tokens) and the **full** validation split
  (21,990 stories, 4.87M tokens). The BPE was retrained on 100k clean stories and still averages
  3.94 chars/token. The whole preparation step takes 78 s.
- **Context:** raised from 256 to 512 tokens. The average story is about 230 tokens, but a long tail
  had been cut in half at 256.

### 2.6 A logging bug caught by an impossible number

During the scaling study, the smallest model (1.3M parameters) reported a mean of **1.63M tokens/s**.
Its wall-clock rate was about 207k tokens/s, so that number was impossible.

The cause: after each evaluation the timer was reset, but the "steps since last log" counter was not.
Any logging interval that contained an eval therefore divided a full interval's tokens by a partial
interval's time.

- **Who was affected:** the v1 flagship's eval interval (500) was a multiple of its log interval (50),
  so its numbers were unaffected. The v1 ablations and the scaling study were affected.
- **The fix:** a separate `timed_steps` counter.
- **The scaling data:** the affected intervals are a minority, so the study reports the median logged
  rate (unaffected) alongside the wall-clock rate.
- **v2 ablations** were run after the fix.

### 2.7 Scaling study: choosing the flagship size

Five sizes, from d = 128 and 4 layers up to d = 512 and 8 layers, were each trained on the same 30M
tokens with the same data order and a learning rate that tapers mildly with width. Results are in
[`runs/scaling/scaling.json`](runs/scaling/scaling.json).

| Non-embedding params | 0.79M | 2.44M | 5.90M | 12.98M | 23.60M |
|---|---|---|---|---|---|
| Val loss | 2.109 | 1.932 | 1.832 | 1.752 | 1.721 |

- **Fixed-data fit:** `L(N) = 1.51 + 41.3·N^-0.31`.
- **Joint fit:** `L(N, D) = E + A·N^-α + B·D^-β` over all 45 validation points with D ≥ 6M, giving
  `0.51 + 30.5·N^-0.29 + 205·D^-0.31` (RMSE 0.012).
- **The comparison that mattered:** measured throughputs of 67k and 48k tok/s give each size a
  one-hour token budget. The fit then predicted 1.283 for 14.6M params on 247M tokens, and 1.308 for
  25.7M params on 167M tokens.

**Decision:** keep 14.6M parameters and spend the compute on data (one epoch, 229M tokens).

**Check:** the fit predicted 1.295 for the run actually made, and it measured **1.411**. The fit is
optimistic when extrapolated 7.6× beyond its largest D. It was also fitted on intermediate points of
cosine-schedule runs, which sit above a fully annealed run at the same D. That biases the fitted D
exponent, though not in an obviously single direction. Treat it as a ranking tool here, not a loss
predictor. The larger model was not trained to one hour, so the ranking itself is not verified.

### 2.8 v2 flagship

14,000 steps × 16,384 tokens = 229.4M tokens (one epoch), at lr 1.5e-3 with 500 warmup steps and
cosine decay to 1.5e-4. It took **57.8 min** at 67.3k tok/s with a **1,526 MB** peak.

- **Full-split validation:** **1.411 nats/token**, perplexity 4.10.
- **Training loss:** 1.402 over the last 50 steps. Train ≈ val, so there is no overfitting after one
  epoch, and more data or a larger model would still help.
- **Against v1**, on identical cleaned validation text ([`runs/main/bpc.json`](runs/main/bpc.json)):
  **0.516 vs 0.598 bits/char (−13.7%)**. BPC is used because per-token loss depends on the tokenizer.

### 2.9 Quantization: an honest negative result

On CPU, v2 model, with validation loss on 25 fixed random batches
([`runs/profile/profile.json`](runs/profile/profile.json)):

- **Dynamic INT8** (`torch.ao`, int8 weights plus dynamically quantized activations): 2.78× smaller
  and 1.21× faster on a full 512-token forward pass, but **2× slower at batch-1 decoding** and
  **+0.136 nats** of loss. An earlier probe on v1 isolated the cause. Keeping `lm_head` in fp32, or
  using per-channel weight scales, barely helped, which points to per-tensor activation quantization
  as the source of the error.
- **Weight-only INT8** (hand-written, per-output-channel scales, dequantized on the fly): **lossless**
  (1.4265 vs 1.4264) and 2.77× smaller, but slower, because dequantization costs more than it saves.
- **Raw int8 GEMM:** a `torch._int_mm` probe on CPU was unusable, taking 2.2 ms for a 17×384·384×1024
  product.

Conclusion: at d = 384 the matrices are too small for int8 arithmetic to pay off, so INT8 is a
**size** optimization here.

### 2.10 Measurement hygiene

- **CPU decode speed varies** by up to ±30% between identical runs on this laptop (power and
  thermal state). Treat single CPU numbers accordingly.
- **Profiler overhead distorts later timings.** Timings taken after a `torch.profiler` session in the
  same process came out noticeably slower (a graph step measured 4.1 ms instead of 2.1 ms). The
  profiler now runs last.
- **Throughput noise:** the three identical baseline ablation runs measured 119–124k tok/s, so
  throughput differences under about 4% are noise.

### 2.11 Shipping the model to the browser

**Constraint.** Hugging Face now requires a paid plan for Gradio Spaces on CPU hardware. Static
Spaces are free, so the demo had to run with no Python server, entirely client-side.

**Export** ([`src/inference/onnx_export.py`](src/inference/onnx_export.py)). The design reuses the
CUDA-Graph idea from §2.4: one fixed-shape decode step, the position as an input, and attention over
the full static cache with a mask. This time the caches are explicit graph inputs and outputs
(`k/v_cache [8, 1, 4, 512, 48]`). Static shapes keep the graph small and portable, and the runtime
just feeds the returned caches back in.

- The cache write is `where(arange(S) == pos, k_new, cache)` rather than an in-place `index_copy_`,
  because ONNX graphs are functional.
- Against PyTorch's `decode_static`: the largest logit error is **1.7e-5** and top-1 agreement is
  **100%** over 120 steps (tested in `tests/test_onnx_export.py`).

**Quantization** ([`exports/quantization.json`](exports/quantization.json)). Variants were judged by
stepwise teacher-forced loss on 40 validation stories (9,611 tokens), the same loop the browser runs.

| Variant | Size | Loss change vs fp32 |
|---|---|---|
| fp32 | 61.8 MB | — |
| 8-bit `MatMulNBits` | 22.0 MB | −0.0001 (lossless) |
| 4-bit | 15.0 MB | +0.025 |

One surprise: in WebAssembly the quantized kernels are **slower** than fp32. Single-threaded in
Chrome, int8 ran at 32 tok/s against 67 for fp32, because each step dequantizes every weight. The
page therefore loads the lossless 22 MB int8 file first, for a fast first visit, and offers fp32 as
the faster option. Multi-threaded WASM would need cross-origin isolation headers, which would break
loading the runtime from a CDN.

**Porting the Python pieces.** The tokenizer and sampler are ported to JavaScript
([`web/js/`](web/js/)).

- The Python pre-split regex relies on `re`'s Unicode classes. The port translates them to property
  escapes: `[^\W\d_]` becomes `[\p{L}\p{Nl}\p{No}]`, and `\d` becomes `\p{Nd}`.
- [`web/tests/parity.test.mjs`](web/tests/parity.test.mjs) runs the actual `onnxruntime-web` WASM
  build under Node. Against golden outputs from Python it checks exact token IDs and round-trips on 12
  tricky strings (Unicode, emoji, tabs, numbers, contractions), and 60-token greedy generations for
  every ONNX variant. All were identical.
- [`web/tests/browser.test.mjs`](web/tests/browser.test.mjs) drives the real page in headless Chrome:
  load, greedy story, seeded reproducibility, the inspector, and switching weights. It passed against
  the local bundle and against the live Space.

---

## 3. Reproducibility

- **Fixed data order:** batch *k* is a pure function of `(data_seed, k)`. Running 6 steps straight
  gives bit-identical weights to 3 steps plus a resume for 3 more (`tests/test_checkpoint.py`).
- **Safe checkpoints:** writes are atomic (temp file + rename), Ctrl+C saves `last.pt`, and
  checkpoints embed the tokenizer.
- **Fixed evaluation sample:** validation windows come from their own seed, so every run is scored
  on the same sample.
- **Not bit-exact:** GPU runs use bf16 and non-deterministic kernels, so reruns reproduce the metrics
  to within noise, not bit for bit.
