import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { analyzePixels, coach, hammingHex, pawpularityScore, type PixelImage, type PhotoCoachModel } from "../src/lib/ml/photoCoachEngine";

const ROOT = path.resolve(__dirname, "../..");
const model = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts/photo_coach_model.json"), "utf8")) as PhotoCoachModel;

function synth(w: number, h: number, fn: (x: number, y: number) => [number, number, number]): PixelImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const [r, g, b] = fn(x, y);
    const i = (y * w + x) * 4;
    data[i] = r; data[i + 1] = g; data[i + 2] = b; data[i + 3] = 255;
  }
  return { width: w, height: h, data };
}

function boxBlur(img: PixelImage, r: number): PixelImage {
  const { width: w, height: h } = img;
  return synth(w, h, (x, y) => {
    const acc = [0, 0, 0]; let n = 0;
    for (let yy = Math.max(0, y - r); yy <= Math.min(h - 1, y + r); yy++) for (let xx = Math.max(0, x - r); xx <= Math.min(w - 1, x + r); xx++) {
      const i = (yy * w + xx) * 4;
      acc[0] += img.data[i]; acc[1] += img.data[i + 1]; acc[2] += img.data[i + 2]; n++;
    }
    return [acc[0] / n, acc[1] / n, acc[2] / n];
  });
}

// "pet-like" synthetic scene: textured centre blob on a smooth gradient background
const scene = synth(192, 160, (x, y) => {
  const dx = x - 96, dy = y - 80;
  const inside = dx * dx / 1600 + dy * dy / 1200 < 1;
  if (inside) { const t = ((x * 7 + y * 13) % 23) * 6; return [150 + (t % 60), 100 + (t % 40), 60 + (t % 30)]; }
  const g = 110 + (x / 192) * 30;
  return [g, g + 10, g + 5];
});

test("sharp photo scores higher sharpness than blurred copy and blur flag behaves", () => {
  const sharp = analyzePixels(scene);
  const blurred = analyzePixels(boxBlur(boxBlur(scene, 4), 4));
  console.log("sharpness sharp", sharp.sharpness.toFixed(1), "blurred", blurred.sharpness.toFixed(1));
  assert.ok(sharp.sharpness > blurred.sharpness * 5);
  assert.equal(coach(model, sharp).blurFlag, 0);
  assert.equal(coach(model, blurred).blurFlag, 1);
  assert.ok(coach(model, blurred).tips.some((t) => t.id === "blur"));
});

test("dark photo is detected as too dark; bright as overexposed", () => {
  const dark = analyzePixels(synth(120, 120, (x, y) => { const v = 15 + ((x + y) % 10); return [v, v, v]; }));
  const bright = analyzePixels(synth(120, 120, (x, y) => { const v = 235 + ((x + y) % 10); return [v, v, v]; }));
  assert.ok(coach(model, dark).tips.some((t) => t.id === "dark"));
  assert.ok(coach(model, bright).tips.some((t) => t.id === "bright"));
});

test("dHash: identical image -> distance 0; re-encoded/brightness-shifted copy stays near; different scene far", () => {
  const a = analyzePixels(scene).dhash;
  const brighter = analyzePixels(synth(192, 160, (x, y) => {
    const i = (y * 192 + x) * 4;
    return [Math.min(255, scene.data[i] + 12), Math.min(255, scene.data[i + 1] + 12), Math.min(255, scene.data[i + 2] + 12)];
  })).dhash;
  const other = analyzePixels(synth(192, 160, (x) => (x < 96 ? [30, 30, 30] : [220, 220, 220]))).dhash;
  console.log("dhash", a, "near", hammingHex(a, brighter), "other", hammingHex(a, other));
  assert.equal(hammingHex(a, a), 0);
  assert.ok(hammingHex(a, brighter) <= 6);
  assert.ok(hammingHex(a, other) > 6);
  assert.match(a, /^[0-9a-f]{16}$/);
});

test("Pawpularity ridge formula matches intercept + coefficients and clips to [1, 100]", () => {
  const zeros = Object.fromEntries(model.attributes.map((a) => [a, 0]));
  assert.ok(Math.abs(pawpularityScore(model, zeros) - model.intercept) < 1e-12);
  const blur = { ...zeros, Blur: 1 };
  assert.ok(Math.abs(pawpularityScore(model, blur) - (model.intercept + model.coefficients["Blur"])) < 1e-12);
  const c = coach(model, analyzePixels(scene));
  assert.ok(c.pawpularityEstimate >= 1 && c.pawpularityEstimate <= 100);
  assert.ok(c.technicalScore >= 0 && c.technicalScore <= 100);
});
