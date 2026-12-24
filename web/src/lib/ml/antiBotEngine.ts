/**
 * PawPledge anti-bot engine - exact TypeScript port of ml/antibot.py score_history.
 *
 * Signals (all computed on-device from the care-log history):
 *  1. exact dHash replay (history-level repeat counts within the 72 h replay window)
 *  2. near-duplicate dHash replay (Hamming distance <= dhash_near_bits: cropped / jittered / re-encoded)
 *  3. burst velocity (submissions inside a sliding window)
 *  4. inter-arrival regularity (low coefficient of variation = cron-like schedule)
 *  5. daily cap (rolling 24 h)
 *  6. session anomaly (many distinct sessions on one device in a day)
 * Combined with a noisy-OR; flagged when risk >= flag_threshold (0.12, chosen on the synthetic dev benchmark).
 */

export interface AntiBotConfig {
  dhash_near_bits: number;
  replay_window_hours: number;
  burst_window_minutes: number;
  burst_count_threshold: number;
  regularity_min_events: number;
  regularity_cv_threshold: number;
  daily_cap: number;
  sessions_per_day_threshold: number;
  replay_exact_min_repeats: number;
  replay_exact_min_fraction: number;
  replay_near_min_repeats: number;
  replay_near_min_fraction: number;
  weights: Record<SignalKey, number>;
  flag_threshold: number;
}

export type SignalKey = "replay_exact" | "replay_near" | "burst" | "regularity" | "daily_cap" | "session_anomaly";

export interface CareEvent {
  t: number; // seconds
  dhash: string; // 16 hex chars (64-bit)
  session?: number;
}

export interface EventScore {
  index: number;
  t: number;
  risk: number;
  flagged: boolean;
  signals: Record<SignalKey, number>;
  minHamming: number | null;
  burstCount: number;
  dayCount: number;
}

export interface HistoryScore {
  risk: number;
  flagged: boolean;
  signals_fired: Record<SignalKey, number>;
  n_events: number;
  events: EventScore[];
}

const KEYS: SignalKey[] = ["replay_exact", "replay_near", "burst", "regularity", "daily_cap", "session_anomaly"];

export function hammingHex(a: string, b: string): number {
  let d = 0;
  for (let i = 0; i < 16; i++) {
    let x = parseInt(a[i] ?? "0", 16) ^ parseInt(b[i] ?? "0", 16);
    while (x) { d += x & 1; x >>= 1; }
  }
  return d;
}

export function scoreHistory(events: CareEvent[], cfg: AntiBotConfig): HistoryScore {
  const ev = [...events].sort((a, b) => a.t - b.t);
  const w = cfg.weights;
  let maxRisk = 0;
  const fired = Object.fromEntries(KEYS.map((k) => [k, 0])) as Record<SignalKey, number>;
  let exactRepeats = 0;
  let nearRepeats = 0;
  const out: EventScore[] = [];
  for (let i = 0; i < ev.length; i++) {
    const e = ev[i];
    const sig = Object.fromEntries(KEYS.map((k) => [k, 0])) as Record<SignalKey, number>;
    let dmin: number | null = null;
    const win: CareEvent[] = [];
    for (let j = 0; j < i; j++) if (e.t - ev[j].t <= cfg.replay_window_hours * 3600) win.push(ev[j]);
    if (win.length) {
      dmin = Math.min(...win.map((r) => hammingHex(e.dhash, r.dhash)));
      if (dmin === 0) exactRepeats += 1;
      else if (dmin <= cfg.dhash_near_bits) nearRepeats += 1;
    }
    const prior = Math.max(i, 1);
    if (exactRepeats >= cfg.replay_exact_min_repeats && exactRepeats / prior >= cfg.replay_exact_min_fraction) sig.replay_exact = 1;
    if (exactRepeats + nearRepeats >= cfg.replay_near_min_repeats && (exactRepeats + nearRepeats) / prior >= cfg.replay_near_min_fraction) sig.replay_near = 1;

    let burst = 0;
    for (let j = 0; j <= i; j++) if (e.t - ev[j].t >= 0 && e.t - ev[j].t <= cfg.burst_window_minutes * 60) burst++;
    if (burst >= cfg.burst_count_threshold) sig.burst = Math.min(1, (burst - cfg.burst_count_threshold + 1) / 3);

    if (i >= cfg.regularity_min_events) {
      const ts = ev.slice(i - cfg.regularity_min_events, i + 1).map((r) => r.t);
      const ia: number[] = [];
      for (let j = 1; j < ts.length; j++) ia.push(ts[j] - ts[j - 1]);
      const m = ia.reduce((a, b) => a + b, 0) / ia.length;
      const sd = Math.sqrt(ia.reduce((a, b) => a + (b - m) ** 2, 0) / ia.length); // numpy std ddof=0
      const cv = sd / Math.max(m, 1e-9);
      if (cv < cfg.regularity_cv_threshold) sig.regularity = 1 - cv / cfg.regularity_cv_threshold;
    }

    let day = 0;
    for (let j = 0; j <= i; j++) if (e.t - ev[j].t >= 0 && e.t - ev[j].t <= 86400) day++;
    if (day > cfg.daily_cap) sig.daily_cap = Math.min(1, (day - cfg.daily_cap) / cfg.daily_cap);

    const sessions = new Set<number>();
    for (let j = 0; j <= i; j++) if (e.t - ev[j].t >= 0 && e.t - ev[j].t <= 86400) sessions.add(ev[j].session ?? 0);
    if (sessions.size >= cfg.sessions_per_day_threshold) sig.session_anomaly = 1;

    let prod = 1;
    for (const k of KEYS) prod *= 1 - w[k] * sig[k];
    const risk = 1 - prod;
    for (const k of KEYS) fired[k] += sig[k] > 0 ? 1 : 0;
    maxRisk = Math.max(maxRisk, risk);
    out.push({ index: i, t: e.t, risk, flagged: risk >= cfg.flag_threshold, signals: sig, minHamming: dmin, burstCount: burst, dayCount: day });
  }
  return { risk: maxRisk, flagged: maxRisk >= cfg.flag_threshold, signals_fired: fired, n_events: ev.length, events: out };
}

/** Score a candidate new submission appended to the existing history; returns the candidate's event score. */
export function scoreSubmission(history: CareEvent[], candidate: CareEvent, cfg: AntiBotConfig): { event: EventScore; history: HistoryScore } {
  const all = [...history, candidate];
  const hs = scoreHistory(all, cfg);
  // find candidate: last event with same t and hash (stable sort keeps insertion order for ties)
  let idx = -1;
  const sorted = [...all].sort((a, b) => a.t - b.t);
  for (let i = sorted.length - 1; i >= 0; i--) if (sorted[i] === candidate) { idx = i; break; }
  const event: EventScore = { ...hs.events[idx], signals: { ...hs.events[idx].signals } };
  // Submission-level rule: the FIRST exact replay (identical 64-bit dHash to an earlier photo of this
  // device within the replay window) is rejected immediately, so a replayed photo never earns a
  // sponsor match. Device-level scoring (scoreHistory) is unchanged: it still needs repeated
  // duplicates before a device is labelled a bot, so one honest re-share does not flag the logger.
  if (event.minHamming === 0) {
    event.signals.replay_exact = 1;
    event.risk = Math.max(event.risk, cfg.weights.replay_exact);
    event.flagged = true;
  }
  return { event, history: hs };
}

export const SIGNAL_LABELS: Record<SignalKey, { en: string; ms: string }> = {
  replay_exact: { en: "Exact photo replay", ms: "Ulangan foto tepat" },
  replay_near: { en: "Near-duplicate photo (cropped / edited replay)", ms: "Foto hampir sama (ulangan dipangkas / disunting)" },
  burst: { en: "Burst of submissions", ms: "Lonjakan penghantaran" },
  regularity: { en: "Machine-regular timing", ms: "Masa tetap seperti mesin" },
  daily_cap: { en: "Daily cap exceeded", ms: "Had harian dilebihi" },
  session_anomaly: { en: "Many sessions on one device", ms: "Banyak sesi pada satu peranti" },
};

// ---------------------------------------------------------------------------------------------
// Deterministic judge scenarios (clearly labelled SIMULATED bot attacks)
// ---------------------------------------------------------------------------------------------
export type ScenarioId = "human" | "exact_replay" | "near_replay" | "burst_farm" | "cron_bot";

function seeded(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
function randHash(r: () => number): string {
  let h = "";
  for (let i = 0; i < 16; i++) h += Math.floor(r() * 16).toString(16);
  return h;
}
function flipBits(hex: string, k: number, r: () => number): string {
  const bits: number[] = [];
  for (let i = 0; i < 16; i++) { const v = parseInt(hex[i], 16); for (let b = 3; b >= 0; b--) bits.push((v >> b) & 1); }
  const idx = Array.from({ length: 64 }, (_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  for (let i = 0; i < k; i++) bits[idx[i]] ^= 1;
  let out = "";
  for (let i = 0; i < 64; i += 4) out += ((bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3]).toString(16);
  return out;
}

export function buildScenario(id: ScenarioId, seed = 7): CareEvent[] {
  const r = seeded(seed);
  const ev: CareEvent[] = [];
  const day = 86400;
  if (id === "human") {
    for (let d = 0; d < 10; d++) {
      if (r() < 0.25) continue;
      const hour = r() < 0.6 ? 19 + r() * 3 : 7 + r() * 2.5;
      ev.push({ t: d * day + hour * 3600, dhash: randHash(r), session: 0 });
    }
    return ev;
  }
  if (id === "exact_replay") {
    const photo = randHash(r);
    for (let d = 0; d < 7; d++) ev.push({ t: d * day + (8 + r() * 12) * 3600, dhash: d === 2 ? randHash(r) : photo, session: 0 });
    return ev;
  }
  if (id === "near_replay") {
    const photo = randHash(r);
    for (let d = 0; d < 7; d++) ev.push({ t: d * day + (8 + r() * 12) * 3600, dhash: d === 0 ? photo : flipBits(photo, 1 + Math.floor(r() * 5), r), session: 0 });
    return ev;
  }
  if (id === "burst_farm") {
    for (let d = 0; d < 3; d++) {
      let t = d * day + 10 * 3600;
      const n = 6 + Math.floor(r() * 6);
      for (let i = 0; i < n; i++) { ev.push({ t, dhash: randHash(r), session: d % 2 }); t += 5 + r() * 50; }
    }
    return ev;
  }
  // cron bot: every 6 h with tiny jitter
  const base = randHash(r);
  for (let i = 0; i < 16; i++) ev.push({ t: i * 6 * 3600 + (r() - 0.5) * 120, dhash: flipBits(base, Math.floor(r() * 30), r), session: 0 });
  return ev;
}
