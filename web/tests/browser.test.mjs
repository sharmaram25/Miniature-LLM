// End-to-end browser test of the static demo with a real Chrome (headless), via playwright-core.
//   node web/tests/browser.test.mjs <playwright-core dir> <url> <screenshot dir>
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const [pwDir, url, shots] = process.argv.slice(2);
const { chromium } = await import(pathToFileURL(join(pwDir, "index.mjs")).href);
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
let failures = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failures++; };

const t0 = Date.now();
await page.goto(url);
await page.waitForFunction(() => /Ready|Could not/.test(document.getElementById("load-status").textContent), null, { timeout: 180000 });
const status = await page.textContent("#load-status");
check(status.startsWith("Ready"), `load: ${status.trim()} (${((Date.now() - t0) / 1000).toFixed(1)} s)`);

// Weights are cached under a checkpoint-versioned name, and a reload is served from that cache.
const keys = await page.evaluate(() => caches.keys());
check(keys.length === 1 && /^miniature-llm-step\d+-\d+$/.test(keys[0]), `versioned cache: ${JSON.stringify(keys)}`);
const t1 = Date.now();
await page.reload();
await page.waitForFunction(() => /Ready|Could not/.test(document.getElementById("load-status").textContent), null, { timeout: 60000 });
check((await page.textContent("#load-status")).startsWith("Ready"), `reload from cache: ${((Date.now() - t1) / 1000).toFixed(1)} s`);

// Greedy generation with a fixed prompt.
await page.fill("#prompt", "Once upon a time, there was a little girl named");
await page.fill("#seed", "7");
await page.$eval("#temp", (el) => { el.value = "0"; el.dispatchEvent(new Event("input")); });
await page.click("#generate");
await page.waitForFunction(() => document.getElementById("gen-stats").textContent.includes("ended:"), null, { timeout: 180000 });
const stats = await page.textContent("#gen-stats");
const story = await page.textContent("#output");
check(story.startsWith("Once upon a time, there was a little girl named Lily. She loved to play outside in the park."),
  `greedy story matches the Python reference: "${story.slice(0, 110).replace(/\n/g, " ")}..."`);
console.log(`     ${stats}`);
await page.screenshot({ path: join(shots, "write.png"), fullPage: true });

// Sampled generation with a seed is reproducible.
await page.$eval("#temp", (el) => { el.value = "0.8"; el.dispatchEvent(new Event("input")); });
await page.$eval("#max", (el) => { el.value = "64"; el.dispatchEvent(new Event("input")); });
const runOnce = async () => {
  await page.click("#generate");
  await page.waitForFunction(() => !document.getElementById("generate").disabled &&
    document.getElementById("gen-stats").textContent.includes("ended:"), null, { timeout: 180000 });
  return page.textContent("#output");
};
const a = await runOnce(), b = await runOnce();
check(a === b && a.length > 60, "seeded sampling is reproducible");

// Inspect tab.
await page.click("#tab-inspect");
await page.click("#analyze");
await page.waitForFunction(() => document.querySelectorAll("#next li").length === 10, null, { timeout: 60000 });
const nTok = await page.$$eval(".tok", (els) => els.length);
const top = await page.$$eval("#next li", (els) => els.slice(0, 3).map((e) => e.textContent.replace(/\s+/g, " ").trim()));
check(nTok > 10, `inspect: ${nTok} token chips, top next tokens ${JSON.stringify(top)}`);
console.log(`     ${await page.textContent("#inspect-stats")}`);
await page.screenshot({ path: join(shots, "inspect.png"), fullPage: true });

// Switch to FP32 weights.
await page.click("#tab-write");
await page.selectOption("#variant", "model");
await page.waitForFunction(() => /Ready · 6/.test(document.getElementById("load-status").textContent), null, { timeout: 180000 });
await page.$eval("#temp", (el) => { el.value = "0"; el.dispatchEvent(new Event("input")); });
await page.$eval("#max", (el) => { el.value = "200"; el.dispatchEvent(new Event("input")); });
const fp = await runOnce();
check(fp.startsWith("Once upon a time, there was a little girl named Lily. She loved to play outside in the park."), "fp32 weights: same greedy story");
console.log(`     ${await page.textContent("#gen-stats")}`);

check(errors.length === 0, `no page errors${errors.length ? ": " + errors.join(" | ") : ""}`);
await browser.close();
process.exit(failures ? 1 : 0);
