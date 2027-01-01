// Next-token sampling: a JavaScript port of sample_next() in src/inference/generate.py.

/** Seeded PRNG (mulberry32) so generations are reproducible from a seed. */
export function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function argmax(x) {
  let best = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
  return best;
}

export function softmax(logits) {
  let m = -Infinity;
  for (const v of logits) if (v > m) m = v;
  const p = new Float64Array(logits.length);
  let s = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] - m); s += p[i]; }
  for (let i = 0; i < p.length; i++) p[i] /= s;
  return p;
}

/**
 * @param {Float32Array} logits  [V]
 * @param {number[]} prev        ids already in the context (for the repetition penalty)
 * @param {{temperature:number, topK:number, topP:number, repetitionPenalty:number}} o
 * @param {() => number} rand    uniform [0, 1)
 */
export function sampleNext(logits, prev, o, rand) {
  const z = Float64Array.from(logits);
  if (o.repetitionPenalty !== 1) {
    for (const id of new Set(prev)) z[id] = z[id] > 0 ? z[id] / o.repetitionPenalty : z[id] * o.repetitionPenalty;
  }
  if (o.temperature <= 0) return argmax(z);
  for (let i = 0; i < z.length; i++) z[i] /= o.temperature;
  if (o.topK > 0 && o.topK < z.length) {
    const kth = Array.from(z).sort((a, b) => b - a)[o.topK - 1];
    for (let i = 0; i < z.length; i++) if (z[i] < kth) z[i] = -Infinity;
  }
  if (o.topP > 0 && o.topP < 1) {
    const order = Array.from(z.keys()).sort((a, b) => z[b] - z[a]);
    const p = softmax(order.map((i) => z[i]));
    let cum = 0;
    for (let r = 0; r < order.length; r++) {
      if (cum > o.topP) z[order[r]] = -Infinity; // keep the token that crosses top_p
      cum += p[r];
    }
  }
  const p = softmax(z);
  let u = rand(), i = 0;
  for (; i < p.length - 1; i++) { u -= p[i]; if (u <= 0) break; }
  return i;
}
