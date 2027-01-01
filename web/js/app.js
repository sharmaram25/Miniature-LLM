// UI for the in-browser demo: downloads the ONNX model (cached), then streams generations.
import { MODEL_REPO, ORT_VERSION } from "./config.js";
import { BPETokenizer } from "./tokenizer.js";
import { LanguageModel } from "./engine.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const BASE = params.get("base") || `https://huggingface.co/${MODEL_REPO}/resolve/main/`;
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const CACHE_PREFIX = "miniature-llm-";
const EXAMPLES = [
  "Once upon a time, there was a little dragon who",
  "Lily and Ben found a big red box in the garden.",
  "The old owl looked at the sad little bunny and said,",
  "Tom wanted to build the tallest tower in the world, so",
];

let ort, tok, meta, lm = null, busy = false, stopRequested = false;
let cacheName = null; // versioned by checkpoint, so new weights are never served from a stale cache
$("model-link").href = `https://huggingface.co/${MODEL_REPO}`;

function showError(el, msg) {
  el.replaceChildren();
  const s = document.createElement("span");
  s.className = "error";
  s.textContent = msg;
  el.append(s);
}

// ------------------------------------------------------------------ loading
async function fetchJSON(url) {
  const res = await fetch(url, { cache: "no-cache" }); // small; always revalidated
  if (!res.ok) throw new Error(`${res.status} fetching ${url}`);
  return res.json();
}

async function fetchCached(url, onProgress) {
  const cache = "caches" in self && cacheName ? await caches.open(cacheName) : null;
  const hit = cache && (await cache.match(url));
  if (hit) { onProgress?.(1); return new Uint8Array(await hit.arrayBuffer()); }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} fetching ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) onProgress?.(got / total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (cache) await cache.put(url, new Response(buf, { headers: { "content-type": "application/octet-stream" } }));
  return buf;
}

function setProgress(f, text) {
  $("bar-fill").style.width = `${Math.round(f * 100)}%`;
  document.querySelector(".bar").setAttribute("aria-valuenow", String(Math.round(f * 100)));
  if (text) $("load-status").textContent = text;
}

async function loadModel(variant) {
  busy = true;
  setButtons();
  lm = null;
  try {
    if (!ort) {
      setProgress(0, "Loading ONNX Runtime…");
      ort = await import(`${ORT_CDN}ort.wasm.min.mjs`);
      ort.env.wasm.wasmPaths = ORT_CDN;
      ort.env.wasm.numThreads = 1;
    }
    if (!tok) {
      meta = await fetchJSON(`${BASE}model.json`);
      cacheName = `${CACHE_PREFIX}step${meta.train_step}-${meta.params}`;
      if ("caches" in self) {  // drop caches left by older checkpoints
        for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== cacheName) await caches.delete(k);
      }
      tok = new BPETokenizer(JSON.parse(new TextDecoder().decode(await fetchCached(`${BASE}tokenizer.json`))));
    }
    const t0 = performance.now();
    const bytes = await fetchCached(`${BASE}${variant}.onnx`, (f) =>
      setProgress(f, `Downloading weights… ${Math.round(f * 100)}%`));
    setProgress(1, "Initializing…");
    lm = await LanguageModel.create(ort, bytes, meta);
    const mb = (bytes.length / 2 ** 20).toFixed(1);
    setProgress(1, `Ready · ${mb} MB · ${meta.params.toLocaleString()} parameters · loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  } catch (e) {
    showError($("load-status"), `Could not load the model: ${String(e.message || e)}`);
    console.error(e);
  } finally {
    busy = false;
    setButtons();
  }
}

function setButtons() {
  const ready = !!lm && !busy;
  $("generate").disabled = !ready;
  $("analyze").disabled = !ready;
  $("variant").disabled = busy;
  $("stop").disabled = !busy || !lm;
}

// ------------------------------------------------------------------ generate
function settings() {
  const seed = $("seed").value.trim();
  return {
    maxNewTokens: Number($("max").value),
    temperature: Number($("temp").value),
    topK: Number($("topk").value),
    topP: Number($("topp").value),
    repetitionPenalty: Number($("rep").value),
    seed: seed === "" ? undefined : Number(seed),
    eosId: tok.eotId,
  };
}

const nextFrame = () => new Promise((r) => setTimeout(r, 0));

async function generate() {
  if (!lm || busy) return;
  busy = true;
  stopRequested = false;
  setButtons();
  const prompt = $("prompt").value.trim();
  const out = $("output");
  out.innerHTML = "";
  const p = document.createElement("span");
  p.className = "prompt";
  p.textContent = prompt;
  const gen = document.createElement("span");
  gen.className = "cursor";
  out.append(p, gen);
  const ids = [tok.eotId, ...tok.encode(prompt)];
  const stats = {};
  const newIds = [];
  let ended = "token limit";
  try {
    for await (const { token } of lm.generate(ids, settings(), stats)) {
      if (token === tok.eotId) { ended = "end-of-story token"; break; }
      newIds.push(token);
      gen.textContent = tok.decode(newIds);
      $("gen-stats").textContent = `${stats.newTokens} tokens · ${stats.decodeTokPerSec.toFixed(0)} tok/s`;
      await nextFrame();
      if (stopRequested) { ended = "stopped"; break; }
    }
    $("gen-stats").textContent =
      `${stats.newTokens ?? 0} tokens · first token ${(stats.ttftMs ?? 0).toFixed(0)} ms ` +
      `(${stats.promptTokens ?? 0}-token prompt) · ${(stats.decodeTokPerSec ?? 0).toFixed(0)} tok/s · ended: ${ended}`;
  } catch (e) {
    console.error(e);
    showError($("gen-stats"), `Generation failed: ${String(e.message || e)}`);
  } finally {
    gen.className = "";
    busy = false;
    setButtons();
  }
}

// ------------------------------------------------------------------ inspect
function visible(s) {
  return s.replace(/\n/g, "\u21b5\n").replace(/ /g, "\u00b7");
}

async function analyze() {
  if (!lm || busy) return;
  busy = true;
  setButtons();
  try {
    await renderAnalysis();
  } catch (e) {
    console.error(e);
    showError($("inspect-stats"), `Analysis failed: ${String(e.message || e)}`);
  } finally {
    busy = false;
    setButtons();
  }
}

async function renderAnalysis() {
  const text = $("inspect-text").value;
  const all = [tok.eotId, ...tok.encode(text)];
  const ids = all.slice(0, meta.block_size);
  const truncated = all.length > ids.length;
  const t0 = performance.now();
  const { probs, top } = await lm.score(ids, 10);
  const box = $("tokens");
  box.innerHTML = "";
  let nll = 0;
  probs.forEach((p, i) => {
    const s = document.createElement("span");
    s.className = "tok";
    s.tabIndex = 0;
    s.textContent = visible(tok.decode([ids[i + 1]]));
    const surprise = Math.min(1, -Math.log(Math.max(p, 1e-9)) / 8); // 0 = certain, 1 = ~e^-8
    s.style.setProperty("--a", (0.08 + 0.8 * surprise).toFixed(3));
    s.title = `p = ${(p * 100).toFixed(p < 0.01 ? 3 : 1)}%`;
    s.setAttribute("aria-label", `${JSON.stringify(tok.decode([ids[i + 1]]))}, probability ${(p * 100).toFixed(1)} percent`);
    box.append(s);
    nll -= Math.log(Math.max(p, 1e-12));
  });
  const n = probs.length;
  const chars = tok.decode(ids.slice(1)).length;
  $("inspect-stats").textContent = n
    ? `${n} tokens · ${(chars / n).toFixed(2)} chars/token · mean loss ${(nll / n).toFixed(3)} nats/token ` +
      `(perplexity ${Math.exp(nll / n).toFixed(2)}) · ${(performance.now() - t0).toFixed(0)} ms` +
      (truncated ? ` · only the first ${meta.block_size} tokens (the context length) were analyzed` : "")
    : "Type some text to analyze.";
  const list = $("next");
  list.innerHTML = "";
  const pmax = top[0]?.p || 1;
  for (const { id, p } of top) {
    const li = document.createElement("li");
    const code = document.createElement("code");
    code.textContent = JSON.stringify(tok.decode([id]));
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${(100 * p) / pmax}%`;
    track.append(fill);
    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = `${(p * 100).toFixed(1)}%`;
    li.append(code, track, pct);
    list.append(li);
  }
}

// ------------------------------------------------------------------ wiring
for (const [id, fmt] of [["max", (v) => v], ["temp", (v) => Number(v).toFixed(2)], ["topk", (v) => (v === "0" ? "off" : v)],
  ["topp", (v) => Number(v).toFixed(2)], ["rep", (v) => Number(v).toFixed(2)]]) {
  const show = () => { $(`${id}-v`).textContent = fmt($(id).value); };
  $(id).addEventListener("input", show);
  show();
}
for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.textContent = ex.length > 38 ? ex.slice(0, 36) + "…" : ex;
  b.title = ex;
  b.addEventListener("click", () => { $("prompt").value = ex; });
  $("examples").append(b);
}
for (const [tab, panel] of [["tab-write", "panel-write"], ["tab-inspect", "panel-inspect"]]) {
  $(tab).addEventListener("click", () => {
    for (const t of ["tab-write", "tab-inspect"]) $(t).setAttribute("aria-selected", String(t === tab));
    for (const p of ["panel-write", "panel-inspect"]) $(p).hidden = p !== panel;
  });
}
$("generate").addEventListener("click", generate);
$("stop").addEventListener("click", () => { stopRequested = true; });
$("analyze").addEventListener("click", analyze);
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) generate(); });
$("variant").addEventListener("change", () => loadModel($("variant").value));

loadModel($("variant").value);
