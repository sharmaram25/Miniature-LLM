# EXPERIMENTS.md: engineering log

This log explains the design decisions, what was measured, and what went wrong along the way. Every
number links back to a file in [`runs/`](runs/). Hardware for everything below: RTX 3050 Laptop GPU
(4 GB, Ampere, Windows WDDM driver), i5-12500H, PyTorch 2.11.0+cu128.

---

## 1. Design trade-offs

### 1.1 RoPE instead of learned absolute positions

RoPE rotates each query/key pair by an angle proportional to its position. The dot product
⟨rope(q, m), rope(k, n)⟩ then depends only on *m − n*, a property checked directly in
`tests/test_shapes.py::test_rope_is_relative`. RoPE has three practical consequences here:

- **No position parameters to learn.** This matters most when the token budget is small. In the
  6.1M-token ablation, learned absolute embeddings finished **+0.206 nats** worse than RoPE, about 13×
  the ±0.016 seed noise. This was the largest effect measured ([`runs/ablations/`](runs/ablations/)).
- **Packed documents behave like isolated ones.** With document masking, a story that starts at
  position 180 of a packed window sees only relative offsets, so its logits match those of the same
  story run alone at position 0 (to 1e-4; `test_doc_mask.py::test_rope_packed_doc_matches_isolated_doc`).
  With learned absolute positions, a packed story sees positions it would never have at generation time.
- **The cache stays simple.** RoPE is applied to K *before* caching, so a cached key never needs
  re-rotation. The sliding-window re-prefill in `generate.py` simply recomputes from absolute
  positions 0…127.

The cost is a little fp32 element-wise math per layer (`apply_rope` upcasts for accuracy under
bf16). The eager profiler shows that math, not matmuls, dominating CUDA time, and `torch.compile`
fuses it away (§2.3).

### 1.2 GQA (grouped-query attention)

The query heads are split into groups that share a single K/V head. The flagship uses 8 query
heads and 4 KV heads. The K/V projections shrink by 2×, and so does the KV cache, which is the
memory that grows with context and batch size during decoding.

- **Quality:** in the ablation (8 query heads, 2 vs 8 KV heads), full MHA was **−0.030 nats**
  better. That gap is about 2× the seed noise, and MHA pays **11% more parameters** (5.87M vs 5.28M)
  and **4.5% lower training throughput** (223k vs 234k tok/s) for it. The comparison is therefore
  not parameter-matched, and part of MHA's edge is plausibly just the extra K/V capacity.
- **Inference:** the KV cache is 4× smaller at 2 KV heads (computed: 0.75 MiB vs 3.0 MiB per
  256-token sequence for the ablation model). At batch 1 and 256 tokens that is irrelevant on a
  4 GB card. It starts to matter for batched serving and long contexts.
- **Decision:** the flagship uses 4 KV heads, a middle ground that halves the cache while keeping
  most of the capacity. GQA is implemented by `repeat_interleave` on K/V before SDPA. That is
  portable, but it materialises the expanded tensors. A fused GQA kernel (or SDPA's `enable_gqa`)
  would avoid the copy.

### 1.3 SwiGLU instead of a GELU MLP

SwiGLU computes `down(silu(gate(x)) * up(x))`, three matrices instead of two. To keep the
comparison fair, the hidden size is 8C/3 rounded up to a multiple of 64, so parameter counts
match GELU's 4C hidden within 2% (5.28M vs 5.18M in the ablation; asserted in
`test_shapes.py::test_mlp_shapes_and_param_match`).

- **Result:** GELU was **+0.068 nats** worse (about 4× noise) and trained 4% faster (243k vs 234k tok/s).
  The gap is consistent over the whole curve ([`assets/ablation_curves.png`](assets/ablation_curves.png)).
  The multiplicative gate buys sample efficiency that is worth far more than the 4% throughput.

### 1.4 RMSNorm vs LayerNorm (and the Triton kernel)

- **Result:** RMSNorm and LayerNorm differ by −0.001 nats, well inside the noise, so the two are
  equivalent on quality. RMSNorm was about 2% faster, with no mean subtraction and no bias.
- RMSNorm statistics are computed in fp32 even under bf16 autocast. The optional Triton kernel
  (`src/model/norm.py`) fuses the forward pass and the dX backward into one row-wise kernel each,
  with dW reduced in PyTorch. It matches the PyTorch reference to 1e-5 (forward) and 1e-4 (dX) at
  widths 64/384/1000, and falls back automatically when Triton or CUDA is missing. With
  `torch.compile` enabled, Inductor already generates a fused norm, so the flagship leaves
  `fused_norm: false`. The hand-written kernel is mainly useful in eager mode and as a reference.

### 1.5 Packed sequences with document masking

Every story is prefixed with `<|endoftext|>` and the stories are concatenated into one `uint16`
stream. The loader cuts non-overlapping 257-token windows, so **no padding is ever wasted**: 100%
of the tokens in each batch are real text. With an average story length of 231 tokens, a typical
256-token window spans two or three stories.

The catch with naive packing is that a story can attend to the unrelated story before it. The fix
costs no extra storage: the document ID of each token is recovered on the fly as
`cumsum(x == EOT)` inside the window. The attention mask is then `causal AND same_doc`. The EOT
belongs to the *new* document and acts as its BOS, while the last token of the previous story
learns to predict EOT.

- **Verified:** rewriting story A changes story B's logits by ≤ 1e-6 with masking, and by > 1e-4
  without it (`tests/test_doc_mask.py`).
- **Cost:** a dense boolean mask `[B, 1, T, T]` replaces SDPA's `is_causal` fast path. At T = 256
  that is 512 KB per micro-batch, negligible here, though it would matter at long context.
- **Consistency matters:** evaluating the trained model *without* the document mask raised the loss
  on the same windows from 1.439 to 1.587 (+0.15; [`runs/diagnostics/val_bias_check.json`](runs/diagnostics/val_bias_check.json)).
  Once trained with document masking, the model has learned to ignore prior-document context and is
  confused when it sees it.

### 1.6 Fitting into 4 GB of VRAM

The target was to fit comfortably under 4 GB, because Windows plus the desktop already take
about 1.2 GB. The budget levers, with measured effects on the flagship training step
([`runs/profile/profile.json`](runs/profile/profile.json)):

| Lever | Effect |
|---|---|
| bf16 autocast (Ampere supports it natively; no GradScaler needed) | activations and matmuls in half precision; fp32 master weights plus fused AdamW |
| Micro-batch 8 × grad-accumulation 4 | 8,192-token optimizer steps with only 8 × 256 tokens resident |
| `torch.compile` | peak VRAM 808 → **512 MB** (fewer saved intermediates) *and* 2.03× throughput |
| Activation checkpointing | 808 → 379 MB eager (−20% throughput); **303 MB** with compile |
| Weight tying (embedding = LM head) | saves 1.57M params (11% of the model) |
| fp32 logits only inside the loss | cross-entropy and z-loss are computed from an upcast copy |

The flagship peaked at **599 MB** during training, about 15% of the card. The headroom means a
roughly 30M-parameter model or 512-token context would still fit with compile plus checkpointing.
That configuration was measured for the current model only (303 MB), and larger models were not run.

---

## 2. Chronological log

### 2.1 Environment (Phase 1)

- The system Python 3.14 had a CPU-only torch 2.10, so I built a Python 3.11 venv with
  `torch 2.11.0+cu128`. The GPU reports 4.0 GiB, compute capability 8.6, with bf16 supported.
- triton-windows 3.9 compiles and runs kernels, but only from `.py` files (`@triton.jit` refuses
  `python -c` source). `TRITON_DEFAULT_FP_FUSION=1` is set to silence a deprecation warning.

### 2.2 Tokenizer and data (Phase 3)

- **BPE training** uses a GPT-2-style regex pre-split (letters, digits, punctuation, whitespace
  runs), unique-chunk counting, an inverted pair→chunk index, and a lazy max-heap. Learning all
  3,839 merges on 60k stories takes **4 s** in pure Python. Tie-breaking on the smaller pair makes
  training deterministic.
- **Data sizing:** 300k training stories (69.4M tokens, 139 MB `uint16`) and 10k validation stories
  (2.1M tokens). The budget for 8,000 steps × 8,192 tokens = 65.5M tokens, so the flagship sees
  about 0.94 epoch and no data repeats. Compression is **3.92 characters/token**. The longest
  learned tokens are whole words such as " compassionate" and " uncomfortable".
- Encoding runs in 14 worker processes with a per-chunk cache and takes 4 s. The full prepare step
  (streaming download included) takes 38 s.

### 2.3 Throughput tuning (Phase 4)

- The first flagship benchmark (eager, bf16) ran at **31.6k tok/s** with an 890 MB peak.
- `torch.compile` worked out of the box on Windows with triton-windows: **64k tok/s** and a 582 MB
  peak, with about 20 s of compile on a cold cache and 3 s warm. I turned it on for the flagship
  and for all ablation variants.
- Eager profiler summary (10 steps): `aten::mm` takes 23.7% of CUDA time, `aten::mul` 22.7%, and
  casts (`copy_`) 14.8%. The model is small enough (`d_model = 384`) that element-wise fp32 norm and
  RoPE math rivals the GEMMs, which is exactly the overhead Inductor fuses away.
- Loss and grad-norm logging accumulates on the GPU and calls `float()` only every 50 steps, to
  avoid a host sync each micro-step.

### 2.4 Bug caught: a biased validation set (Phase 4)

The first flagship run ended with **val 1.439 against train 1.611**. Validation beating train by 0.17
nats at the end of a sub-epoch run with no dropout is a red flag, so I investigated
([`runs/diagnostics/val_bias_check.json`](runs/diagnostics/val_bias_check.json)).

- Train windows scored 1.57–1.62, so the model was not the problem.
- **The eval set was the first 400 sequential validation windows.** Scored on 100 random batches
  spread across the split, the same checkpoint reached **1.613**, matching train. The opening stories
  of the validation file are simply easier.
- **Fix:** the validation batcher now draws windows in a fixed random order from its own seed
  (`VAL_SEED = 0`, independent of the training seed). The eval sample therefore spans the split and
  is identical for every run. `eval_iters` also went from 50 to 100 batches (205k tokens). The test
  `test_dataset.py::test_build_batchers` asserts both properties.
- I retrained the flagship from scratch so its logged curve uses the corrected set. The new final
  eval-sample loss is **1.680**. On the **entire** validation split (2.09M tokens,
  [`runs/main/full_val.json`](runs/main/full_val.json)) it is **1.665**. The quarter-by-quarter losses of
  the split (1.665 / 1.679 / 1.592 / 1.731) confirm how uneven the split's difficulty is.

### 2.5 Flagship result

8,000 steps and 65.5M tokens took **1,066 s**, at **64.2k tok/s**, with a **599 MB** peak. The
full-split validation loss is **1.665** (perplexity 5.28), and the training loss over the last 50
steps is 1.611. Validation loss was still dropping at the end (1.687 at step 7,500, 1.680 at step
8,000), so the model is under-trained, not over-fit.

### 2.6 Ablations

There were six runs at 1,500 steps × 4,096 tokens each. Wall times ranged from 55 to 104 s per run,
including compile and eval. Summary: RoPE ≫ learned (+0.206), SwiGLU > GELU (+0.068),
RMSNorm ≈ LayerNorm (−0.001), and MHA slightly better than GQA (−0.030) at +11% params and −4.5%
speed. The seed-noise run (different init, identical data order) differed by 0.016. That one number
is the only basis for calling an effect real, and with one extra seed it is a rough floor, not a
confidence interval.

### 2.7 Inference and quantization

- **KV cache on CPU:** 126 tok/s with the cache vs 43 tok/s without (2.9×), and about 10 ms TTFT
  for a 38-token prompt.
- **KV cache on the GPU has no effect** (91 vs 96 tok/s). A profiled cached decode step issues **460
  kernels**, takes 11.9 ms of wall time, and keeps the GPU busy for only **2.6 ms**, so 79% is launch
  and Python overhead (WDDM adds latency per launch). At batch 1, this 14.6M-model is too small to
  keep the GPU busy. The cure is to capture the decode step in a CUDA Graph, which needs fixed shapes
  (attend over the whole static cache with a position mask instead of slicing `[:pos]`).
- I removed one avoidable host→device copy per step: the repetition-penalty context tensor is now
  built only when the penalty is not 1.0.
- **INT8, first attempt** (`torch.ao` dynamic quantization, oneDNN backend): 2.78× smaller, but val
  loss rose from 1.646 to 1.730. Keeping `lm_head` in fp32 barely helped (1.725), and per-channel
  weight scales gave 1.728. That isolates the **dynamic per-tensor activation quantization** as the
  source of the error.
- **INT8, weight-only** (hand-written `Int8WeightOnlyLinear`, per-output-channel scales, dequantized
  on the fly): **lossless** (1.6465 vs 1.6464) and 2.77× smaller, but slower (0.93× forward, 0.66×
  decode) because of the dequantization work.
- **Conclusion:** at `d_model = 384` the GEMMs are too small for int8 arithmetic to pay for the
  quantization overhead on this CPU. Raw `torch._int_mm` on CPU was unusable: a 17×384 · 384×1024 int8 GEMM took 2.2 ms in a
  probe, while a 1×384 · 384×1024 fp32 matmul took 14 µs. INT8 is a **size** optimisation here, not a speed one.
- **Measurement noise:** two identical profiling runs measured 184 and 126 tok/s for cached FP32 CPU
  decoding. The laptop's power and thermal state dominates, so CPU numbers should be read as ±30%.

### 2.8 Known data issue: mojibake

Sample generations contain `â€œ`/`â€™`. I first suspected console encoding, but the raw training
stream itself contains **5,653** `â€` sequences against **75** genuine curly quotes in the first 3M
tokens. Part of TinyStories was double-encoded (UTF-8 bytes decoded as cp1252), and the model learned
it faithfully. The fix is a repair pass in `prepare.py` followed by retraining. It was not done in
this iteration and is listed under Next Steps in the README.

---

## 3. Reproducibility guarantees

- **Fixed data order:** batch *k* is a pure function of `(data_seed, k)`, so a resumed run sees
  exactly the batches an uninterrupted run would. `test_checkpoint.py::test_resume_is_exact` checks
  that 6 straight steps and 3 + 3 resumed steps give bit-identical weights on CPU.
- **Checkpoints are written atomically** (temp file + rename), and Ctrl+C saves `last.pt` at the
  last completed optimizer step.
- **Checkpoints embed the tokenizer**, so `best.pt` alone is enough for inference.
- GPU runs use bf16 and non-deterministic CUDA kernels, so re-running the flagship reproduces its
  metrics to within noise, not bit-for-bit.
