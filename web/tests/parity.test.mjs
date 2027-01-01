// Parity test for the in-browser engine, run under Node with the same onnxruntime-web (WASM) build
// the Space loads:   node web/tests/parity.test.mjs <path-to-node_modules/onnxruntime-web>
//
// Checks: (1) JS tokenizer == Python tokenizer on tricky strings; (2) decode round-trip;
// (3) greedy generation through onnxruntime-web == onnxruntime (Python) for each ONNX variant;
// (4) WASM speed per decode step.

import { readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { BPETokenizer } from "../js/tokenizer.js";
import { LanguageModel } from "../js/engine.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");
const ortPath = process.argv[2];
const ort = await import(pathToFileURL(join(ortPath, "dist", "ort.node.min.mjs")).href).catch(
  () => import(pathToFileURL(join(ortPath, "dist", "ort.min.mjs")).href),
);
ort.env.wasm.numThreads = Number(process.env.THREADS || 1);

const golden = JSON.parse(readFileSync(join(here, "golden.json"), "utf8"));
const tok = new BPETokenizer(JSON.parse(readFileSync(join(root, "checkpoints", "tokenizer.json"), "utf8")));
const meta = JSON.parse(readFileSync(join(root, "exports", "model.json"), "utf8"));
let failures = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failures++; };

check(tok.eotId === meta.eot_id && tok.vocabSize === meta.vocab_size, `vocab ${tok.vocabSize}, eot ${tok.eotId}`);
for (const { text, ids } of golden.encode) {
  const got = tok.encode(text);
  const same = got.length === ids.length && got.every((v, i) => v === ids[i]);
  check(same, `encode ${JSON.stringify(text).slice(0, 50)} (${ids.length} tokens)`);
  check(tok.decode(got) === text, `  round-trip`);
}
const pids = [tok.eotId, ...tok.encode(golden.prompt)];
check(pids.every((v, i) => v === golden.prompt_ids[i]), "prompt ids");

const results = {};
for (const [name, want] of Object.entries(golden.greedy)) {
  const path = join(root, "exports", `${name}.onnx`);
  if (!existsSync(path)) continue;
  const lm = await LanguageModel.create(ort, readFileSync(path), meta);
  const stats = {};
  const got = [];
  const t0 = performance.now();
  for await (const { token } of lm.generate(pids, { maxNewTokens: want.length, temperature: 0, topK: 0, topP: 1,
    repetitionPenalty: 1, eosId: -1, seed: 1 }, stats)) got.push(token);
  const ms = (performance.now() - t0) / (pids.length + got.length);
  let agree = 0;
  while (agree < want.length && got[agree] === want[agree]) agree++;
  check(agree === want.length, `${name}: greedy ${agree}/${want.length} tokens identical to Python ORT`);
  results[name] = { msPerStep: +ms.toFixed(2), decodeTokPerSec: +stats.decodeTokPerSec.toFixed(1),
    ttftMs: +stats.ttftMs.toFixed(1), sizeMB: +(readFileSync(path).length / 2 ** 20).toFixed(1) };
  console.log(`     ${JSON.stringify(results[name])}`);
  console.log(`     "${tok.decode(got).slice(0, 100).replace(/\n/g, " ")}..."`);
}
console.log(JSON.stringify({ threads: ort.env.wasm.numThreads, results }));
process.exit(failures ? 1 : 0);
