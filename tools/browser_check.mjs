
import { chromium } from "/workspace/iris5-hackathon/tools/node_modules/playwright-core/index.mjs";
import fs from "node:fs";
const base = process.argv[2] || "http://localhost:4173";
const outDir = "/workspace/petfinder-pawpledge/tools/shots";
fs.mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", headless: true });
const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
const page = await ctx.newPage();
const errors = [];
page.on("console", (m) => { if (m.type() === "error" || m.type() === "warning") errors.push(m.type() + ": " + m.text()); });
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
const transferred = {};
page.on("response", async (r) => {
  try { const h = r.headers(); const len = Number(h["content-length"] || 0); transferred[new URL(r.url()).pathname] = { len, enc: h["content-encoding"] || "" }; } catch {}
});
const log = (...a) => console.log(...a);

await page.goto(base + "/", { waitUntil: "networkidle" });
await page.waitForSelector("[data-testid=fresh-risk]");
await page.waitForTimeout(800);
log("home risk", await page.textContent("[data-testid=fresh-risk]"), "|", await page.textContent("[data-testid=fresh-latency]"));
log("kpis", (await page.$$eval(".kpi .v", (e) => e.map((x) => x.textContent))).join(" | "));
log("first queue rows", (await page.$$eval(".pet-row", (e) => e.slice(0, 3).map((x) => x.innerText.replace(/\s+/g, " ").slice(0, 160)))).join("\n"));
await page.screenshot({ path: outDir + "/01_home.png", fullPage: false });
// change photos to 6
const before = await page.textContent("[data-testid=fresh-risk]");
// sponsor
await page.click(".pet-row >> text=Sponsor");
await page.waitForSelector(".modal");
await page.click(".amount-grid button >> nth=1");
await page.click(".modal >> text=Confirm simulated pledge");
await page.waitForSelector("text=Simulated pledge recorded");
await page.click(".modal >> text=Close");
log("after sponsor kpi", (await page.$$eval(".kpi .v", (e) => e.map((x) => x.textContent))).join(" | "));
// language toggle
await page.click(".lang-toggle >> text=BM");
log("BM h1", await page.textContent("h1"));
await page.screenshot({ path: outDir + "/02_home_bm.png" });
await page.click(".lang-toggle >> text=EN");
// details
await page.click(".pet-row >> text=Details");
await page.waitForTimeout(300);
await page.screenshot({ path: outDir + "/03_home_details.png", fullPage: true });

// pledge paws
await page.evaluate(() => localStorage.removeItem("pawpledge_lang"));
await page.evaluate(() => localStorage.setItem("pawpledge_lang", "en"));
await page.goto(base + "/pledge-paws/", { waitUntil: "networkidle" });
await page.click("text=Fresh sharp photo");
await page.waitForSelector("img.preview");
await page.click("text=Submit care log");
await page.waitForSelector("[data-testid=log-outcome]");
log("log1", (await page.textContent("[data-testid=log-outcome]")).replace(/\s+/g, " ").slice(0, 300));
await page.click("text=Exact Replay Attack");
await page.waitForTimeout(700);
await page.click("text=Exact Replay Attack");
await page.waitForTimeout(700);
log("exact replay", (await page.textContent("[data-testid=log-outcome]")).replace(/\s+/g, " ").slice(0, 300));
await page.screenshot({ path: outDir + "/04_pledge_replay.png", fullPage: true });
await page.click("text=Reset my care history");
await page.click("text=Fresh sharp photo");
await page.click("text=Submit care log");
await page.waitForTimeout(500);
await page.click("text=Cropped Near-Replay");
await page.waitForTimeout(700);
await page.click("text=Cropped Near-Replay");
await page.waitForTimeout(700);
await page.click("text=Cropped Near-Replay");
await page.waitForTimeout(700);
log("near replay", (await page.textContent("[data-testid=log-outcome]")).replace(/\s+/g, " ").slice(0, 300));
await page.click("text=Burst-Farm Bot");
await page.waitForTimeout(2500);
log("burst", (await page.textContent("[data-testid=log-outcome]")).replace(/\s+/g, " ").slice(0, 300));
for (const s of ["Honest human logger", "Exact-replay bot", "Near-replay bot", "Burst-farm bot", "Cron bot (every 6 h)"]) {
  await page.click("text=" + s);
  await page.waitForSelector("[data-testid=bot-scenario]");
  log("scenario", s, "->", (await page.textContent("[data-testid=bot-scenario]")).replace(/\s+/g, " ").slice(0, 120));
}
await page.screenshot({ path: outDir + "/05_pledge_bot.png", fullPage: true });

// photo coach
await page.goto(base + "/photo-coach/", { waitUntil: "networkidle" });
await page.click("text=Sharp demo");
await page.waitForSelector("[data-testid=coach-result]");
log("coach sharp", await page.textContent("[data-testid=tech-score]"), (await page.$$eval(".tip", (e) => e.map((x) => x.innerText.replace(/\s+/g, " ")))).join(" || "));
await page.click("text=Blurry demo");
await page.waitForTimeout(600);
log("coach blur", await page.textContent("[data-testid=tech-score]"), (await page.$$eval(".tip", (e) => e.map((x) => x.innerText.replace(/\s+/g, " ")))).join(" || "));
await page.click("text=Unlock Premium Rescue Pack");
await page.screenshot({ path: outDir + "/06_photo_coach.png", fullPage: true });

await page.goto(base + "/dashboard/", { waitUntil: "networkidle" });
await page.waitForTimeout(800);
log("dash kpis", (await page.$$eval(".kpi .v", (e) => e.map((x) => x.textContent))).join(" | "));
await page.screenshot({ path: outDir + "/07_dashboard.png", fullPage: true });

await page.goto(base + "/benchmarks/", { waitUntil: "networkidle" });
await page.waitForTimeout(2000);
log("bench latency", (await page.$$eval(".kpi .v", (e) => e.slice(0, 4).map((x) => x.textContent))).join(" | "));
await page.screenshot({ path: outDir + "/08_benchmarks.png", fullPage: true });

// mobile
const m = await ctx.newPage();
await m.setViewportSize({ width: 390, height: 844 });
await m.goto(base + "/", { waitUntil: "networkidle" });
await m.waitForTimeout(1000);
await m.screenshot({ path: outDir + "/09_mobile_home.png", fullPage: false });

log("errors", JSON.stringify(errors, null, 1));
await browser.close();
