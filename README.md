# Miniature LLM: a decoder-only Transformer built from scratch for a 4 GB GPU

A complete small-language-model stack written from first principles in typed PyTorch: **byte-level BPE
tokenizer, packed-sequence data pipeline with cross-document masking, GQA + RoPE + SwiGLU + RMSNorm
Transformer with a static KV cache, a Triton-fused RMSNorm kernel, a mixed-precision training loop,
controlled ablations, and system profiling**. It does not use `transformers`, `PreTrainedModel`,
`Trainer`, or any external tokenizer library.

The flagship model (**14.6M parameters**) was trained on **65.5M tokens** of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) in **17.8 minutes** on a laptop
RTX 3050 (4 GB). It reaches a **validation loss of 1.665 nats/token (perplexity 5.28)** on the full
held-out split, with a **peak of 599 MB** of GPU memory.

> Every number in this README comes from a file committed under [`runs/`](runs/) and was produced by the
> code in this repo on the hardware listed below. Nothing here is estimated unless it says so.

| | |
|---|---|
| Hardware | NVIDIA RTX 3050 Laptop GPU (4 GB, Ampere, WDDM) · Intel i5-12500H (12 threads) · Windows 11 |
| Software | Python 3.11.9 · PyTorch 2.11.0+cu128 · triton-windows 3.9 |
| Tests | **114 passing** (`pytest tests/`) |

---

## Architecture

```mermaid
flowchart TD
    A["Token ids [B, T]"] --> B["Token embedding [B, T, C]<br/>(weight-tied with LM head)"]
    B --> L
    subgraph L["Decoder block × 8 (pre-norm)"]
        direction TB
        N1["RMSNorm"] --> ATT["Causal GQA self-attention<br/>8 query heads / 4 KV heads · QK-Norm · RoPE<br/>SDPA kernel · doc-boundary mask"]
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"] --> MLP["SwiGLU MLP<br/>C → 1024 → C"]
        MLP --> R2(("+"))
    end
    ATT -. "decode: static KV cache<br/>[B, 4, S, 48] per layer" .-> KV[("KV cache")]
    L --> NF["Final RMSNorm"] --> H["LM head (tied) → logits [B, T, 4096]"]
    H --> LOSS["Cross-entropy + 1e-4 · z-loss"]
```

| Component | Flagship setting | Alternatives implemented (config switch) |
|---|---|---|
| Width / depth / heads | `d_model=384`, 8 layers, 8 query heads (`head_dim=48`) | any |
| Attention | **GQA**, 4 KV heads (2 query heads share each KV head) | MHA (`n_kv_head=n_head`), MQA (`n_kv_head=1`) |
| Attention kernel | `F.scaled_dot_product_attention` | manual softmax attention (`use_sdpa: false`) |
| Positions | **RoPE** (θ = 10 000) | learned absolute embeddings |
| MLP | **SwiGLU**, hidden 1024 (≈ 8C/3, parameter-matched to GELU 4C) | GELU MLP |
| Norm | **RMSNorm** (fp32 statistics) plus optional **Triton fused RMSNorm** (fwd + bwd) | LayerNorm |
| Stabilisers | QK-Norm, logit z-loss (1e-4), scaled residual init | toggles |
| Context / vocab | 256 tokens / 4096 byte-level BPE | — |
| Packing | EOT-prefixed documents packed back-to-back, **attention masked at document boundaries** | `doc_mask: false` |

---

## Results

### Flagship training run ([`configs/main_4gb.yaml`](configs/main_4gb.yaml), [`runs/main/`](runs/main/))

| Metric | Value |
|---|---|
| Parameters | 14,556,288 total · 12,983,424 non-embedding |
| Tokens seen | 65,536,000 (8,000 steps × 8,192 tokens; ≈ 0.94 epoch of the 69.4M-token subset) |
| Wall time | 1,066 s (17.8 min) including evaluation |
| Training throughput | 64.2k tokens/s (bf16 autocast + `torch.compile`) |
| Peak VRAM allocated | 599 MB of 4,096 MB |
| Final train loss (last 50 steps) | 1.611 |
| Validation loss, eval sample (100 × 8 × 256 tokens) | 1.680 (perplexity 5.36) |
| **Validation loss, full held-out split (2.09M tokens)** | **1.665 (perplexity 5.28)** |

![Flagship loss curves](assets/loss_curves.png)

![Throughput and learning rate](assets/training_dynamics.png)

### Ablation summary ([`src/eval/ablations.py`](src/eval/ablations.py), [`runs/ablations/`](runs/ablations/))

These are five architectures plus a second-seed baseline. They share a 6-layer, `d_model=256` model, one
init seed, the **same 6.14M-token budget (1,500 steps × 4,096 tokens)**, the **same data order**, the
same LR schedule, and the same fixed validation windows. Each ablation changes exactly one component.
The second baseline seed (different init, identical data) measures run-to-run noise: **±0.016**.

| Variant (one change vs baseline) | Params | Final val loss | Δ vs baseline | Val ppl | Train tok/s | Peak VRAM |
|---|---|---|---|---|---|---|
| **Baseline**: RMSNorm + RoPE + SwiGLU + GQA (8q/2kv) | 5.28M | **2.3857** | — | 10.87 | 234.0k | 300 MB |
| RMSNorm → LayerNorm | 5.28M | 2.3845 | −0.0011 (within noise) | 10.85 | 229.4k (−1.9%) | 299 MB |
| RoPE → learned absolute PosEmb | 5.34M | 2.5919 | **+0.2062** | 13.36 | 236.1k | 302 MB |
| SwiGLU → GELU (param-matched) | 5.18M | 2.4541 | **+0.0684** | 11.64 | 243.4k (+4.0%) | 294 MB |
| GQA (2 KV heads) → MHA (8 KV heads) | 5.87M | 2.3559 | −0.0298 | 10.55 | 223.4k (−4.5%) | 314 MB |
| Baseline, second init seed | 5.28M | 2.3698 | −0.0159 (noise floor) | 10.69 | 232.6k | 300 MB |

What the numbers show at this scale and budget:

- **RoPE is the largest win** (0.21 nats, about 13× the seed noise). The learned-position model is
  visibly behind for the whole run.
- **SwiGLU beats a parameter-matched GELU MLP** by 0.068 nats (about 4× noise), at a 4% throughput cost.
- **RMSNorm and LayerNorm tie on quality.** RMSNorm is kept because it is simpler and about 2% faster.
- **MHA is slightly better than GQA** (−0.030, about 2× noise) but has 11% more parameters and trains
  4.5% slower. GQA's real payoff is a 4× smaller KV cache at inference (computed, not measured: 6 layers ×
  K+V × 256 positions × 32 dims × 4 B × {2 vs 8} KV heads = 0.75 MiB vs 3.0 MiB per sequence). The flagship keeps GQA
  with 4 KV heads as a middle ground.

![Ablation deltas](assets/ablation_delta.png)

![Ablation validation curves](assets/ablation_curves.png)

![Ablation throughput and VRAM](assets/ablation_systems.png)

### System profiling ([`src/eval/profile_sys.py`](src/eval/profile_sys.py), [`runs/profile/profile.json`](runs/profile/profile.json))

**Training step** (flagship model, bf16, micro-batch 8 × 256 tokens, 40 timed steps after 15 warm-up steps):

| Mode | Tokens/s | Peak VRAM | Notes |
|---|---|---|---|
| Eager | 31.1k | 808 MB | baseline |
| `torch.compile` | **63.1k (2.03×)** | 512 MB (−37%) | Inductor fuses the fp32 RMSNorm/RoPE/SwiGLU element-wise chains |
| Eager + activation checkpointing | 24.9k | 379 MB (−53%) | recompute forward in backward |
| `torch.compile` + activation checkpointing | 53.3k | **303 MB (−62%)** | the config to use if the model is scaled up toward 4 GB |

The PyTorch Profiler trace of eager steps ([`runs/profile/profiler_summary.txt`](runs/profile/profiler_summary.txt))
shows why compilation helps. Matmuls (`aten::mm`) take only 23.7% of CUDA time. Element-wise `aten::mul`
(22.7%) and dtype casts `aten::copy_`/`_to_copy` (14.8%) come from the fp32 norm and RoPE math under bf16
autocast, and these are exactly what the compiler fuses.

**Inference** (38-token prompt, 200 new tokens, greedy, batch 1, median of 3 runs after warm-up):

| Device / precision | KV cache | TTFT | Decode speed |
|---|---|---|---|
| CUDA FP32 | yes | 10.7 ms | 90.6 tok/s |
| CUDA FP32 | no | 10.4 ms | 96.0 tok/s |
| CPU FP32 | yes | 10.2 ms | **126.1 tok/s** |
| CPU FP32 | no | 13.4 ms | 43.0 tok/s |
| CPU INT8 dynamic (int8 weights + activations) | yes | 19.4 ms | 65.3 tok/s |
| CPU INT8 weight-only (per-channel) | yes | 18.7 ms | 83.3 tok/s |

- **The KV cache makes CPU decoding 2.9× faster** (126 vs 43 tok/s), because each step is one
  token instead of a full-context re-forward.
- **On the laptop GPU, batch-1 decoding is launch-bound, so the cache brings no gain.** One cached
  decode step issues 460 CUDA kernels and takes 11.9 ms of wall time, but the GPU is busy for only
  2.6 ms. The other 79% is Python and kernel-launch overhead, which WDDM makes worse. CUDA Graphs are
  the fix (see Next Steps).
- CPU timings vary between runs on this laptop. A previous identical profiling run measured 184 tok/s
  for cached FP32 CPU decoding, so treat single CPU numbers as ±30%.

**FP32 vs INT8** (CPU; val loss is measured on 25 fixed random val batches):

| | Size | Full-sequence forward (T=256) | Decode (batch 1) | Val loss |
|---|---|---|---|---|
| FP32 | 55.6 MB | 35.9 ms | 126.1 tok/s | 1.6464 |
| INT8 dynamic (`torch.ao` quantize_dynamic) | 20.0 MB (**2.78× smaller**) | 33.2 ms (**1.08× faster**) | 65.3 tok/s (0.52×) | 1.7304 (**+0.084**) |
| INT8 weight-only (hand-written, per-channel) | 20.1 MB (2.77× smaller) | 38.7 ms (0.93×) | 83.3 tok/s (0.66×) | 1.6465 (+0.0001) |

This is an honest negative result. At this model size, INT8 buys **size, not speed**: the
quantize/dequantize overhead outweighs the int8 GEMM gains for the small 384-wide matrices. Quantizing
activations dynamically costs 0.08 nats, while per-channel weight-only INT8 is lossless.

![Training throughput and VRAM](assets/train_throughput_vram.png)

![Inference speed](assets/inference_speed.png)

### Sample generations (`checkpoints/best.pt`, CPU, temperature 0.8, top-k 50, top-p 0.95, repetition penalty 1.1, seed 7)

These are reproduced verbatim from [`runs/main/samples.txt`](runs/main/samples.txt). Prompts are in bold.

> **Tom and his sister found a big box in the garden.** Inside the box was a new toy. Tom and his sister
> were very happy. They wanted to play with the toy together.
>
> Tom said, "I wish we could find a new toy." Sam said, "I don't know how to use this. We need to find a
> way to get it back."
>
> They looked around the garden, but they could not find the toy. They started to feel sad. Tom said,
> "We can't find the toy, we are sad." Sam said, "Let's ask the park ranger. Maybe he will help us."
>
> They went to the park ranger, who was a tall man with a long beard and a hat. He saw the two children
> playing with the toy. He asked them, "Where did

> **Once upon a time, there was a little dragon who** lived in a cave. Every night, the dragon would go
> out and look for food. He would wander through the forest and eat delicious honey. One day, he came
> across an old bear who was very hungry.
>
> The dragon asked the dragon, â€œWhat are you doing?â€
>
> The dragon replied, â€œI am eating some honey. Would you like some?" …

The grammar is fluent and the stories have TinyStories-style structure. Entity tracking is weak: "Sam"
appears from nowhere and "the dragon asked the dragon". The `â€œ` sequences are **mojibake the model
learned from the dataset**: the raw TinyStories text used here contains 5,653 such sequences against 75
real curly quotes in the first 3M tokens. See Limitations.

---

## Reproduce

```powershell
# 1. Environment (Python 3.11, CUDA 12.8 wheels; CPU-only works too)
python -m venv .venv
.\.venv\Scripts\Activate.ps1                          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install triton-windows                             # optional: fused RMSNorm kernel (Linux: triton)

# 2. Everything in this README (tests → data → train → ablations → profiling → plots → samples)
python scripts/reproduce.py                            # ~35 min on an RTX 3050 Laptop GPU
python scripts/reproduce.py --quick                    # ~2 min pipeline check in isolated dirs
```

Individual steps:

```powershell
python -m pytest tests/                                             # 114 tests
python -m src.data.prepare                                          # 300k stories -> BPE + uint16 shards (~40 s)
python -m src.training.train --config configs/tiny_smoke.yaml       # 1.3M-param smoke run (~5 s on GPU)
python -m src.training.train --config configs/main_4gb.yaml         # flagship (~18 min); add --resume to continue
python -m src.eval.ablations                                        # 6 runs (~10 min)
python -m src.eval.profile_sys --ckpt checkpoints/best.pt
python scripts/plot_metrics.py
python -m src.inference.generate --ckpt checkpoints/best.pt --prompt "Once upon a time" --seed 7
```

The trained checkpoint `checkpoints/best.pt` (model weights, config, and embedded tokenizer) is stored
with Git LFS. Run `git lfs pull` after cloning.

## Repository layout

```
configs/            tiny_smoke.yaml (1.3M params) · main_4gb.yaml (14.6M params)
src/model/          config · norm (RMSNorm, LayerNorm, Triton fused RMSNorm) · rope · attention (MHA/GQA, KV cache, doc mask) · mlp · transformer
src/tokenizer/      bpe.py: byte-level BPE (train / encode / decode / save / load)
src/data/           prepare.py (download + tokenize + shard) · dataset.py (memmap packing, doc IDs, deterministic batches)
src/training/       optim.py (AdamW decay groups, warmup + cosine) · train.py (AMP, accumulation, clipping, checkpointing, resume, logging)
src/inference/      generate.py (KV-cached sampling: temperature / top-k / top-p / repetition penalty; INT8 quantization)
src/eval/           ablations.py · profile_sys.py
scripts/            plot_metrics.py · reproduce.py
tests/              shapes · causal mask · doc mask · KV cache · gradients · Triton norm · tokenizer · dataset · checkpoint/resume · generation
runs/               every log, summary, and profile behind the numbers above
assets/             plots
```

**What the tests guarantee:**

- Editing any future token leaves earlier logits unchanged (≤ 1e-6).
- Packed documents cannot see each other.
- KV-cached decoding matches the full forward within 1e-4 (fp32) across MHA/GQA/MQA × RoPE/learned × SDPA/manual.
- Every parameter receives a finite, non-zero gradient.
- One batch overfits in 50 steps.
- The Triton RMSNorm matches PyTorch in forward and backward.
- BPE round-trips exactly, including Unicode and emoji.
- Save → load gives bit-identical logits.
- 3 + 3 resumed steps give bit-identical weights to 6 uninterrupted steps.

## Limitations and next steps

**Limitations**

- **Tiny, narrow model.** It writes simple children's stories. It has no world knowledge and no
  instruction following, and its entity tracking is weak (see the samples).
- **Dataset mojibake.** Part of the raw TinyStories text used here has double-encoded UTF-8 quotes and
  apostrophes (`â€œ`, `â€™`): 5,653 such sequences against 63,885 ASCII double quotes in the first 3M
  training tokens. The model reproduces them. Fixing this means cleaning the text in
  `prepare.py` (a cp1252 → UTF-8 repair) and retraining.
- **Short training.** The run is under one epoch of a 300k-story subset (about 14% of TinyStories),
  and validation loss was still falling at the end.
- **Single-seed ablations on a short horizon.** 6.1M tokens per run is enough to separate effects
  larger than about 0.03 nats, but not enough to call the MHA-vs-GQA gap or anything near the ±0.016
  noise floor. The rankings may change at longer horizons.
- **GPU decoding is launch-bound** at batch size 1, so the laptop GPU is slower than the CPU for
  interactive generation.
- **INT8 did not speed up decoding** on this CPU; it only shrinks the model.
- Context length is 256 tokens. Longer generations use a sliding re-prefill of the last 128 tokens.

**Next steps**

1. CUDA-Graph decoding: attend over the full static cache with a position mask so shapes stay fixed,
   then capture the step (`torch.compile(mode="reduce-overhead")`). About 79% of per-token time is overhead today.
2. Clean the mojibake, train on the full 2.1M stories, and scale to about 30M parameters using compile
   + activation checkpointing (measured at 303 MB for the current model, so there is headroom).
3. Multi-seed ablations (3+ seeds) with confidence intervals and longer horizons.
4. Integer-GEMM-friendly quantization (int8 with per-token activation scales, or int4 weight-only
   with fused dequant kernels) to turn the size win into a speed win.
5. Extend packing to reset RoPE positions per document, and measure the effect.

See [`EXPERIMENTS.md`](EXPERIMENTS.md) for the engineering log and design rationale.
