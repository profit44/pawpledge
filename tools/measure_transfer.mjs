
// Measures the ACTUAL first-visit transfer of each route from the production static build.
// Serves web/out with gzip (as Vercel does). Wire bytes come from CDP Network.loadingFinished encodedDataLength.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { chromium } from "/workspace/iris5-hackathon/tools/node_modules/playwright-core/index.mjs";

const OUT = "/workspace/petfinder-pawpledge/web/out";
const types = { ".html": "text/html", ".js": "application/javascript", ".css": "text/css", ".json": "application/json", ".png": "image/png", ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json", ".txt": "text/plain", ".csv": "text/csv" };
const server = http.createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  let f = path.join(OUT, p);
  if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, "index.html");
  if (!fs.existsSync(f)) { res.writeHead(404); res.end(); return; }
  const ext = path.extname(f);
  const body = fs.readFileSync(f);
  const compressible = [".html", ".js", ".css", ".json", ".svg", ".webmanifest", ".txt", ".csv"].includes(ext);
  if (compressible && (req.headers["accept-encoding"] || "").includes("gzip")) {
    const gz = zlib.gzipSync(body, { level: 6 });
    res.writeHead(200, { "content-type": types[ext] || "application/octet-stream", "content-encoding": "gzip", "content-length": gz.length, "cache-control": "no-store" });
    res.end(gz);
  } else {
    res.writeHead(200, { "content-type": types[ext] || "application/octet-stream", "content-length": body.length, "cache-control": "no-store" });
    res.end(body);
  }
});
await new Promise((r) => server.listen(4180, r));
const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", headless: true });
const result = {};
for (const route of ["/", "/pledge-paws/", "/photo-coach/", "/dashboard/", "/benchmarks/"]) {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  const cdp = await ctx.newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.setCacheDisabled", { cacheDisabled: true });
  const reqs = new Map();
  cdp.on("Network.responseReceived", (e) => reqs.set(e.requestId, { url: e.response.url, enc: e.response.headers["content-encoding"] || e.response.headers["Content-Encoding"] || "identity", status: e.response.status }));
  cdp.on("Network.loadingFinished", (e) => { const r = reqs.get(e.requestId); if (r) r.encoded = e.encodedDataLength; });
  await page.goto("http://localhost:4180" + route, { waitUntil: "networkidle" });
  await page.waitForTimeout(2000);
  const files = [...reqs.values()].filter((r) => r.encoded != null).map((r) => ({ path: new URL(r.url).pathname, wire: r.encoded, enc: r.enc }));
  const total = files.reduce((a, b) => a + b.wire, 0);
  const prefetched = files.filter((f) => f.path.endsWith(".txt") || (f.path.endsWith("/") && f.path !== route)).reduce((a, b) => a + b.wire, 0);
  result[route] = { first_visit_wire_bytes: total, link_prefetch_bytes: prefetched, files };
  console.log(route, "wire", total, "prefetch", prefetched, "files", files.length);
  for (const f of files) console.log("   ", f.path, f.wire, f.enc);
  await ctx.close();
}
await browser.close();
server.close();
fs.writeFileSync("/workspace/petfinder-pawpledge/tools/transfer_measured.json", JSON.stringify({ measured_at: new Date().toISOString(), method: "Headless Chrome (CDP encodedDataLength) loading the Next.js static export served with gzip; cold cache, includes Next.js link prefetch of other routes.", routes: result }, null, 2));
