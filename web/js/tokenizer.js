// Byte-level BPE tokenizer: a JavaScript port of src/tokenizer/bpe.py (same tokenizer.json).
//
// Vocabulary: ids 0..255 are raw bytes, 256..256+M-1 are merges in rank order, then special tokens.
// Text is pre-split with the Python pattern translated to Unicode property escapes:
//   Python [^\W\d_]  (alphabetic + non-decimal numerics) -> [\p{L}\p{Nl}\p{No}]
//   Python \d        (Unicode decimal digits)            -> \p{Nd}
//   Python [^\s\w]                                       -> [^\s\p{L}\p{N}_]

const SPLIT = /'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{Nl}\p{No}]+| ?\p{Nd}{1,3}| ?_+| ?[^\s\p{L}\p{N}_]+|\s+(?!\S)|\s+/gu;

export class BPETokenizer {
  /** @param {{merges: number[][], special_tokens: string[]}} spec */
  constructor(spec) {
    this.merges = spec.merges;
    this.ranks = new Map(); // (a << 16 | b) -> merged id
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    spec.merges.forEach(([a, b], i) => {
      const id = 256 + i;
      this.ranks.set(a * 65536 + b, id);
      const va = this.vocab[a], vb = this.vocab[b];
      const bytes = new Uint8Array(va.length + vb.length);
      bytes.set(va, 0);
      bytes.set(vb, va.length);
      this.vocab.push(bytes);
    });
    this.special = new Map();
    const enc = new TextEncoder();
    for (const s of spec.special_tokens) {
      const id = 256 + spec.merges.length + this.special.size;
      this.special.set(id, s);
      this.vocab.push(enc.encode(s));
    }
    this.eotId = 256 + spec.merges.length; // "<|endoftext|>" is the first special token
    this.cache = new Map();
    this.encoder = enc;
  }

  get vocabSize() {
    return this.vocab.length;
  }

  encodeChunk(chunk) {
    const hit = this.cache.get(chunk);
    if (hit) return hit;
    let ids = Array.from(this.encoder.encode(chunk));
    while (ids.length >= 2) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1];
      const out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(bestRank); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    if (this.cache.size < 50000) this.cache.set(chunk, ids);
    return ids;
  }

  /** Encode text (special-token strings are treated as plain text, like Python's encode_ordinary). */
  encode(text) {
    const out = [];
    for (const m of text.matchAll(SPLIT)) out.push(...this.encodeChunk(m[0]));
    return out;
  }

  decodeBytes(ids) {
    let n = 0;
    for (const id of ids) n += this.vocab[id].length;
    const buf = new Uint8Array(n);
    let o = 0;
    for (const id of ids) { buf.set(this.vocab[id], o); o += this.vocab[id].length; }
    return buf;
  }

  decode(ids) {
    return new TextDecoder("utf-8").decode(this.decodeBytes(ids));
  }
}
