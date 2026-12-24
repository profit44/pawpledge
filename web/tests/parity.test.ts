import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { predict } from "../src/lib/ml/longWaitEngine";

const ROOT = path.resolve(__dirname, "../..");
const art = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts/long_wait_model.json"), "utf8"));

test("TS long-wait engine matches LightGBM reference on all 500 fixture rows (<1e-5)", () => {
  const fx = JSON.parse(fs.readFileSync(path.join(ROOT, "tests/fixtures/long_wait_parity_reference.json"), "utf8"));
  assert.equal(fx.inputs.length, 500);
  let wp = 0, wr = 0;
  fx.inputs.forEach((p: Record<string, unknown>, i: number) => {
    const o = predict(art, p as never);
    wp = Math.max(wp, Math.abs(o.risk_uncalibrated - fx.reference[i].lgbm_prob));
    wr = Math.max(wr, Math.abs(o.raw_score - fx.reference[i].lgbm_raw));
  });
  console.log(`parity 500 rows: max abs diff prob=${wp} raw=${wr}`);
  assert.ok(wp < 1e-5, `prob diff ${wp}`);
});

test("TS engine matches sample_pets reference calibrated risks", () => {
  const s = JSON.parse(fs.readFileSync(path.join(ROOT, "artifacts/sample_pets.json"), "utf8"));
  let w = 0;
  for (const x of s.samples) w = Math.max(w, Math.abs(predict(art, x).risk_calibrated - x.reference_risk_calibrated));
  console.log(`sample pets ${s.samples.length}: max abs diff calibrated=${w}`);
  assert.ok(w < 1e-5);
});
