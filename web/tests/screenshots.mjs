// Capture README screenshots of the live demo (headless Chrome via playwright-core).
//   node web/tests/screenshots.mjs <playwright-core dir> <url> <out dir>
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [pwDir, url, out] = process.argv.slice(2);
const { chromium } = await import(pathToFileURL(join(pwDir, "index.mjs")).href);
const browser = await chromium.launch({ channel: "chrome", headless: true });
// Tall viewport so each panel fits without scrolling; 1.5x for crisp text on high-DPI screens.
const page = await browser.newPage({ viewport: { width: 1180, height: 1800 }, deviceScaleFactor: 1.5, colorScheme: "light" });
await page.goto(url);
await page.waitForFunction(() => document.getElementById("load-status").textContent.startsWith("Ready"), null, { timeout: 180000 });

const setRange = (id, v) => page.$eval(`#${id}`, (el, v) => { el.value = v; el.dispatchEvent(new Event("input")); }, v);
async function shot(panelId, file) {
  const top = await (await page.$("#loader")).boundingBox();
  const bottom = await (await page.$(`#${panelId}`)).boundingBox();
  const pad = 12;
  await page.screenshot({
    path: join(out, file),
    clip: { x: top.x - pad, y: top.y - pad, width: top.width + 2 * pad, height: bottom.y + bottom.height - top.y + 2 * pad },
  });
}

// Story tab: a sampled story from a fixed seed.
await page.fill("#prompt", "Once upon a time, there was a little dragon who");
await page.fill("#seed", "7");
await setRange("max", "200");
await page.click("#generate");
await page.waitForFunction(() => document.getElementById("gen-stats").textContent.includes("ended:"), null, { timeout: 180000 });
await shot("panel-write", "demo_write.png");

// Inspect tab: one deliberately out-of-place word shows what "surprising" looks like.
await page.click("#tab-inspect");
await page.fill("#inspect-text", "Lily went to the park with her mom. She saw a big dog and a tiny spaceship. She loved to play with her");
await page.click("#analyze");
await page.waitForFunction(() => document.querySelectorAll("#next li").length === 10, null, { timeout: 60000 });
await shot("panel-inspect", "demo_inspect.png");
await browser.close();
console.log("wrote demo_write.png, demo_inspect.png");
