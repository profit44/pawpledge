import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { scoreHistory, buildScenario, type ScenarioId } from "../src/lib/ml/antiBotEngine";
import { dhashGray } from "../src/lib/ml/photoCoachEngine";
const ROOT = path.resolve(__dirname, "../..");
const fx = JSON.parse(fs.readFileSync(path.join(ROOT, "tests/fixtures/antibot_parity_reference.json"), "utf8"));

test("anti-bot TS scorer matches Python score_history on 300 random histories", () => {
  let w = 0;
  for (const c of fx.cases) {
    const o = scoreHistory(c.events, fx.cfg);
    w = Math.max(w, Math.abs(o.risk - c.risk));
    assert.deepEqual(o.signals_fired, c.signals_fired);
  }
  console.log(`antibot parity: ${fx.cases.length} histories, max abs risk diff=${w}`);
  assert.ok(w < 1e-12);
});

test("dHash matches Python dhash_from_gray", () => {
  for (const im of fx.imgs) {
    const h = dhashGray(Float64Array.from(im.gray), im.w, im.h);
    assert.equal(h, im.dhash, `${im.w}x${im.h}`);
  }
});

test("judge scenarios: bots flagged, human not", () => {
  const res: Record<string, number> = {};
  for (const id of ["human", "exact_replay", "near_replay", "burst_farm", "cron_bot"] as ScenarioId[]) {
    const o = scoreHistory(buildScenario(id), fx.cfg);
    res[id] = o.risk;
  }
  console.log("scenarios", res, "threshold", fx.cfg.flag_threshold);
  assert.ok(res.human < fx.cfg.flag_threshold);
  for (const id of ["exact_replay", "near_replay", "burst_farm", "cron_bot"]) assert.ok(res[id] >= fx.cfg.flag_threshold, id);
});

const sfx = JSON.parse(fs.readFileSync(path.join(ROOT, "tests/fixtures/antibot_submission_parity_reference.json"), "utf8"));

test("submission scoring (first exact replay rejected) matches Python score_submission on 300 cases", async () => {
  const { scoreSubmission } = await import("../src/lib/ml/antiBotEngine");
  let w = 0; let exact = 0;
  for (const c of sfx.cases) {
    const { event } = scoreSubmission(c.history, c.candidate, sfx.cfg);
    w = Math.max(w, Math.abs(event.risk - c.risk));
    assert.equal(event.flagged, c.flagged);
    assert.equal(event.minHamming, c.min_hamming);
    for (const k of Object.keys(c.signals)) assert.ok(Math.abs(event.signals[k as keyof typeof event.signals] - c.signals[k]) < 1e-12);
    if (c.min_hamming === 0) { exact++; assert.equal(event.flagged, true); }
  }
  console.log(`submission parity: ${sfx.cases.length} cases (${exact} first exact replays), max abs risk diff=${w}`);
  assert.ok(w < 1e-12);
});

test("the very first exact replay is rejected; a fresh photo is not", async () => {
  const { scoreSubmission } = await import("../src/lib/ml/antiBotEngine");
  const h = [{ t: 0, dhash: "2a4ecf958f8f0e55", session: 0 }];
  const replay = scoreSubmission(h, { t: 60, dhash: "2a4ecf958f8f0e55", session: 0 }, sfx.cfg).event;
  assert.equal(replay.flagged, true);
  assert.ok(replay.risk >= sfx.cfg.flag_threshold);
  const fresh = scoreSubmission(h, { t: 60, dhash: "9f0135aa41c07be2", session: 0 }, sfx.cfg).event;
  assert.equal(fresh.flagged, false);
});
