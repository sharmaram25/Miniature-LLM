// KV-cached autoregressive inference with ONNX Runtime (web or node).
//
// The ONNX graph is one fixed-shape decode step (src/inference/onnx_export.py):
//   (token[1,1], pos[1], k_cache[L,1,Hkv,S,D], v_cache) -> (logits[1,V], k_out, v_out)
// A prompt is prefilled by stepping through it; each new token is then one more step.

import { makeRng, sampleNext, softmax } from "./sampler.js";

export class LanguageModel {
  constructor(ort, session, meta) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.S = meta.block_size;
    this.cacheShape = [meta.n_layer, 1, meta.n_kv_head, meta.block_size, meta.head_dim];
    this.cacheSize = this.cacheShape.reduce((a, b) => a * b, 1);
    this.reset();
  }

  static async create(ort, modelBytes, meta, sessionOptions = {}) {
    const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"], ...sessionOptions });
    return new LanguageModel(ort, session, meta);
  }

  reset() {
    this.k = new Float32Array(this.cacheSize);
    this.v = new Float32Array(this.cacheSize);
    this.pos = 0;
  }

  /** Run one decode step for `token` at the current position; returns logits (Float32Array [V]). */
  async step(token) {
    const T = this.ort.Tensor;
    const out = await this.session.run({
      token: new T("int64", BigInt64Array.of(BigInt(token)), [1, 1]),
      pos: new T("int64", BigInt64Array.of(BigInt(this.pos)), [1]),
      k_cache: new T("float32", this.k, this.cacheShape),
      v_cache: new T("float32", this.v, this.cacheShape),
    });
    this.k = out.k_out.data;
    this.v = out.v_out.data;
    this.pos += 1;
    return out.logits.data;
  }

  async prefill(ids) {
    this.reset();
    let logits = null;
    for (const t of ids) logits = await this.step(t);
    return logits;
  }

  /**
   * Stream new tokens. Yields {token, done}. `stats` is filled with prompt length, TTFT and speed.
   * When the cache is full, the most recent half-window is re-prefilled (sliding window).
   */
  async *generate(promptIds, opts, stats = {}) {
    const rand = makeRng(opts.seed ?? (Math.random() * 2 ** 32) >>> 0);
    const ctx = promptIds.slice(-this.S);
    const t0 = performance.now();
    let logits = await this.prefill(ctx);
    stats.promptTokens = ctx.length;
    stats.newTokens = 0;
    let tFirst = 0;
    for (let i = 0; i < opts.maxNewTokens; i++) {
      const next = sampleNext(logits, ctx.slice(-this.S), opts, rand);
      if (i === 0) { tFirst = performance.now(); stats.ttftMs = tFirst - t0; }
      ctx.push(next);
      stats.newTokens += 1;
      stats.decodeTokPerSec = i > 0 ? i / ((performance.now() - tFirst) / 1000) : 0;
      const done = next === opts.eosId || i === opts.maxNewTokens - 1;
      yield { token: next, done };
      if (done) return;
      if (this.pos >= this.S) logits = await this.prefill(ctx.slice(-(this.S >> 1)));
      else logits = await this.step(next);
    }
  }

  /** Teacher-force `ids`; returns per-token probabilities and the final next-token distribution. */
  async score(ids, topN = 10) {
    const x = ids.slice(0, this.S);
    this.reset();
    const probs = [];
    let logits = null;
    for (let i = 0; i < x.length; i++) {
      logits = await this.step(x[i]);
      if (i + 1 < x.length) probs.push(softmax(logits)[x[i + 1]]);
    }
    const p = softmax(logits);
    const top = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, topN).map((id) => ({ id, p: p[id] }));
    return { probs, top };
  }
}
