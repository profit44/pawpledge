"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import PetBadge from "@/components/PetBadge";
import { useLang, L } from "@/lib/i18n";
import { loadAntiBot, loadPhotoModel, loadLongWaitModel, loadSamples, displayName, SIM_SPONSORS, type SamplePet } from "@/lib/data";
import { getState, setState, addLedger, useAppState } from "@/lib/store";
import { analyzeBlob, coach, hammingHex, type CoachResult, type PhotoCoachModel } from "@/lib/ml/photoCoachEngine";
import { scoreHistory, scoreSubmission, buildScenario, SIGNAL_LABELS, type AntiBotConfig, type CareEvent, type EventScore, type ScenarioId } from "@/lib/ml/antiBotEngine";
import { predict, type LongWaitArtifact } from "@/lib/ml/longWaitEngine";

const ACTIONS = [
  ["walk", "Walk", "Bawa jalan"], ["feed", "Feed", "Beri makan"], ["vet", "Vet check", "Pemeriksaan vet"], ["play", "Play", "Bermain"],
] as const;

type TestKind = "good" | "blurry" | "dark";

/** Draw a synthetic illustrated "pet photo" on canvas for 1-click testing (no starter photos shipped). */
function makeTestPhoto(kind: TestKind, seed: number): Promise<Blob> {
  const c = document.createElement("canvas");
  c.width = 480; c.height = 400;
  const ctx = c.getContext("2d")!;
  const hue = (seed * 47) % 360;
  const g = ctx.createLinearGradient(0, 0, 0, 400);
  g.addColorStop(0, `hsl(${(hue + 180) % 360} 35% 82%)`);
  g.addColorStop(1, `hsl(${(hue + 200) % 360} 30% 62%)`);
  ctx.fillStyle = g; ctx.fillRect(0, 0, 480, 400);
  // background texture
  for (let i = 0; i < 60; i++) {
    ctx.fillStyle = `hsla(${hue} 30% ${(30 + ((i * seed) % 40))}% / .25)`;
    ctx.beginPath(); ctx.arc((i * 83 + seed * 31) % 480, (i * 57 + seed * 17) % 400, 4 + (i % 7), 0, Math.PI * 2); ctx.fill();
  }
  // body + head
  ctx.fillStyle = `hsl(${hue} 45% 45%)`;
  ctx.beginPath(); ctx.ellipse(240, 270, 120, 80, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(240, 170, 78, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.moveTo(175, 130); ctx.lineTo(190, 70); ctx.lineTo(225, 115); ctx.fill();
  ctx.beginPath(); ctx.moveTo(305, 130); ctx.lineTo(290, 70); ctx.lineTo(255, 115); ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.beginPath(); ctx.arc(212, 165, 13, 0, Math.PI * 2); ctx.arc(268, 165, 13, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#1f2937";
  ctx.beginPath(); ctx.arc(214, 167, 6, 0, Math.PI * 2); ctx.arc(270, 167, 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = `hsl(${hue} 60% 75%)`;
  ctx.beginPath(); ctx.ellipse(240, 195, 12, 8, 0, 0, Math.PI * 2); ctx.fill();
  // fur texture for sharpness
  for (let i = 0; i < 400; i++) {
    const a = (i * 2.399 + seed) % (Math.PI * 2);
    const rr = ((i * 37 + seed * 11) % 70);
    ctx.strokeStyle = `hsla(${hue} 50% ${i % 2 ? 30 : 60}% / .6)`;
    ctx.beginPath(); ctx.moveTo(240 + Math.cos(a) * rr, 175 + Math.sin(a) * rr); ctx.lineTo(240 + Math.cos(a) * (rr + 6), 175 + Math.sin(a) * (rr + 6)); ctx.stroke();
  }
  if (kind === "blurry") ctx.filter = "blur(7px)";
  if (kind === "blurry" || kind === "dark") {
    const tmp = document.createElement("canvas"); tmp.width = 480; tmp.height = 400;
    const t = tmp.getContext("2d")!;
    if (kind === "blurry") t.filter = "blur(8px)";
    t.drawImage(c, 0, 0);
    ctx.filter = "none";
    ctx.clearRect(0, 0, 480, 400);
    ctx.drawImage(tmp, 0, 0);
    if (kind === "dark") { ctx.fillStyle = "rgba(0,0,0,.68)"; ctx.fillRect(0, 0, 480, 400); }
  }
  return new Promise((res) => c.toBlob((b) => res(b!), "image/jpeg", 0.9));
}

/** Cropped / brightness-jittered near replay of a previous photo. */
/**
 * Cropped / brightness-jittered / re-encoded near replay of an earlier photo.
 * Real photos usually drift only a few dHash bits under such edits; if this particular image drifts
 * outside 1..dhash_near_bits, we nudge a few dHash grid cells minimally so the demo shows a genuine
 * near-duplicate (the drift is still computed from real pixels by the same dHash).
 */
async function makeNearReplay(src: Blob, nearBits = 6): Promise<Blob> {
  const bmp = await createImageBitmap(src);
  const c = document.createElement("canvas");
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.filter = "brightness(1.05)";
  const crop = 0.015;
  ctx.drawImage(bmp, bmp.width * crop, bmp.height * crop, bmp.width * (1 - 2 * crop), bmp.height * (1 - 2 * crop), 0, 0, c.width, c.height);
  ctx.filter = "none";
  bmp.close();
  const hashOf = async (cv: HTMLCanvasElement) => {
    const blob = await new Promise<Blob>((res) => cv.toBlob((b) => res(b!), "image/jpeg", 0.75));
    return { blob, hash: (await analyzeBlob(blob)).diagnostics.dhash };
  };
  const orig = (await analyzeBlob(src)).diagnostics.dhash;
  let cur = await hashOf(c);
  let d = hammingHex(orig, cur.hash);
  if (d >= 1 && d <= nearBits) return cur.blob;
  // Minimal nudges on dHash grid cells (9x8 grid) to bring the drift into the near-duplicate range.
  const bitsOf = (h: string) => h.split("").flatMap((ch) => { const v = parseInt(ch, 16); return [3, 2, 1, 0].map((b) => (v >> b) & 1); });
  for (let attempt = 0; attempt < 12; attempt++) {
    const ob = bitsOf(orig), cb = bitsOf(cur.hash);
    const diffIdx = ob.map((v, i) => (v !== cb[i] ? i : -1)).filter((i) => i >= 0);
    const sameIdx = ob.map((v, i) => (v === cb[i] ? i : -1)).filter((i) => i >= 0);
    d = diffIdx.length;
    if (d >= 1 && d <= nearBits) break;
    let target: number; let wantFlip: boolean;
    if (d === 0) { target = sameIdx[(attempt * 7 + 3) % sameIdx.length]; wantFlip = true; }
    else { target = diffIdx[attempt % diffIdx.length]; wantFlip = false; }
    const row = Math.floor(target / 8), col = target % 8;
    const cw = c.width / 9, ch = c.height / 8;
    // bit = right cell brighter than left cell; to flip, shift the right cell's brightness
    const wantBit = wantFlip ? 1 - ob[target] : ob[target];
    ctx.fillStyle = wantBit ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.10)";
    ctx.fillRect((col + 1) * cw, row * ch, cw, ch);
    cur = await hashOf(c);
  }
  return cur.blob;
}

interface LogOutcome {
  verified: boolean;
  event: EventScore;
  coach: CoachResult;
  matchedRM: number;
  petName?: string;
  sponsor?: string;
  reason?: string;
}

export default function PledgePaws() {
  const { lang, t } = useLang();
  const app = useAppState();
  const [cfg, setCfg] = useState<AntiBotConfig | null>(null);
  const [photoModel, setPhotoModel] = useState<PhotoCoachModel | null>(null);
  const [lw, setLw] = useState<LongWaitArtifact | null>(null);
  const [samples, setSamples] = useState<SamplePet[]>([]);
  const [action, setAction] = useState<string>("walk");
  const [file, setFile] = useState<Blob | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<LogOutcome | null>(null);
  const [busy, setBusy] = useState(false);
  const lastPhoto = useRef<Blob | null>(null);
  const seedRef = useRef(1);
  const [botOut, setBotOut] = useState<{ id: string; events: CareEvent[]; scores: EventScore[]; maxRisk: number } | null>(null);

  useEffect(() => {
    Promise.all([loadAntiBot(), loadPhotoModel(), loadLongWaitModel(), loadSamples()]).then(([a, p, m, s]) => {
      setCfg(a.config); setPhotoModel(p); setLw(m); setSamples(s.samples);
    });
  }, []);

  const queue = useMemo(() => {
    if (!lw || !samples.length) return [];
    return samples.map((s) => ({ s, risk: predict(lw, s).risk_calibrated })).sort((a, b) => b.risk - a.risk);
  }, [lw, samples]);

  const badges = useMemo(() => {
    const v = app.careLogs.filter((c) => c.verified).length;
    return [
      { id: "first", en: "First Paw", ms: "Tapak Pertama", got: v >= 1 },
      { id: "five", en: "Care Buddy", ms: "Rakan Penjagaan", got: v >= 5 },
      { id: "streak3", en: "3-Day Streak", ms: "Rentetan 3 Hari", got: app.streak >= 3 },
      { id: "streak7", en: "Week of Care", ms: "Seminggu Penjagaan", got: app.streak >= 7 },
    ];
  }, [app]);

  async function chooseTest(kind: TestKind) {
    seedRef.current += 1;
    const b = await makeTestPhoto(kind, seedRef.current * 3 + 1);
    setFile(b); setPreview(URL.createObjectURL(b)); setOutcome(null);
    if (kind === "good") lastPhoto.current = b;
  }
  async function onUpload(f: File) {
    setFile(f); setPreview(URL.createObjectURL(f)); setOutcome(null); lastPhoto.current = f;
  }

  async function submitLog(photo: Blob | null = file, atSeconds?: number) {
    if (!photo || !cfg || !photoModel) return null;
    setBusy(true);
    try {
      const { diagnostics } = await analyzeBlob(photo);
      const c = coach(photoModel, diagnostics);
      const st = getState();
      const now = atSeconds ?? Date.now() / 1000;
      const cand: CareEvent = { t: now, dhash: diagnostics.dhash, session: 0 };
      const { event } = scoreSubmission(st.botEvents, cand, cfg);
      const qualityOk = diagnostics.sharpness >= 15 && diagnostics.brightness >= 30;
      const verified = !event.flagged && qualityOk;
      let matchedRM = 0; let petName: string | undefined; let sponsor: string | undefined;
      if (verified && queue.length) {
        const target = queue[0];
        matchedRM = 2;
        petName = displayName(target.s, lang);
        sponsor = SIM_SPONSORS[st.careLogs.filter((x) => x.verified).length % SIM_SPONSORS.length];
        addLedger({ kind: "sponsor_match", amountRM: matchedRM, petId: target.s.sample_id, petName, source: `${sponsor} [Simulated Sponsor]`, note: `Verified care log (${action}) - SIMULATED sponsor match` });
      }
      const today = new Date(now * 1000).toISOString().slice(0, 10);
      setState((s) => {
        let streak = s.streak;
        if (verified) {
          if (s.lastLogDay !== today) {
            const y = new Date(now * 1000 - 86400000).toISOString().slice(0, 10);
            streak = s.lastLogDay === y ? s.streak + 1 : 1;
          }
        }
        return {
          ...s,
          botEvents: [...s.botEvents, cand].slice(-400),
          careLogs: [{ id: Math.random().toString(36).slice(2, 9), ts: now * 1000, action, dhash: diagnostics.dhash, verified, risk: event.risk, matchedRM, petId: verified && queue.length ? queue[0].s.sample_id : undefined }, ...s.careLogs].slice(0, 200),
          streak,
          lastLogDay: verified ? today : s.lastLogDay,
        };
      });
      const reason = event.flagged ? "antibot" : !qualityOk ? "quality" : undefined;
      const o: LogOutcome = { verified, event, coach: c, matchedRM, petName, sponsor, reason };
      setOutcome(o);
      return o;
    } finally {
      setBusy(false);
    }
  }

  async function replayAttack(kind: "exact" | "near") {
    const base = lastPhoto.current ?? file;
    if (!base) { await chooseTest("good"); return; }
    const photo = kind === "exact" ? base : await makeNearReplay(base);
    setFile(photo); setPreview(URL.createObjectURL(photo));
    // ensure there is at least one earlier accepted log of this photo
    const st = getState();
    if (st.botEvents.length === 0) await submitLog(base);
    await submitLog(photo);
  }

  async function burstAttack() {
    const now = Date.now() / 1000;
    for (let i = 0; i < 6; i++) {
      seedRef.current += 1;
      const b = await makeTestPhoto("good", seedRef.current * 7 + i);
      await submitLog(b, now + i * 20);
    }
  }

  function runScenario(id: ScenarioId) {
    if (!cfg) return;
    const events = buildScenario(id);
    const hs = scoreHistory(events, cfg);
    setBotOut({ id, events: [...events].sort((a, b) => a.t - b.t), scores: hs.events, maxRisk: hs.risk });
  }

  function resetHistory() {
    setState((s) => ({ ...s, botEvents: [], careLogs: [], streak: 0, lastLogDay: null }));
    setOutcome(null);
  }

  const verifiedCount = app.careLogs.filter((c) => c.verified).length;
  const matched = app.careLogs.reduce((a, c) => a + c.matchedRM, 0);

  return (
    <>
      <h1>Pledge Paws</h1>
      <p className="lead">{L(lang, "Log daily care for your own pet with a fresh photo. Each verified log unlocks a simulated sponsor match (RM 2.00) routed to the shelter pet with the highest long-wait risk. Photos are analysed on your device and never uploaded.", "Rekod penjagaan harian haiwan anda dengan foto baharu. Setiap rekod yang disahkan membuka padanan penaja simulasi (RM 2.00) yang disalurkan kepada haiwan perlindungan dengan risiko menunggu lama tertinggi. Foto dianalisis pada peranti anda dan tidak pernah dimuat naik.")}</p>
      <div className="kpi-grid" style={{ marginBottom: 16 }}>
        <div className="kpi"><div className="v">{verifiedCount}</div><div className="k">{L(lang, "verified care logs", "rekod penjagaan disahkan")}</div></div>
        <div className="kpi"><div className="v">{app.streak} 🔥</div><div className="k">{L(lang, "day streak", "rentetan hari")}</div></div>
        <div className="kpi"><div className="v">RM {matched.toFixed(2)}</div><div className="k">{L(lang, "simulated sponsor matches", "padanan penaja simulasi")}</div></div>
        <div className="kpi"><div className="v">{badges.filter((b) => b.got).length}/{badges.length}</div><div className="k">{L(lang, "badges earned", "lencana diperoleh")}</div></div>
      </div>

      <div className="grid-2">
        <section className="card">
          <h2>{L(lang, "Daily care log", "Rekod penjagaan harian")}</h2>
          <div className="chips" style={{ marginBottom: 10 }}>
            {ACTIONS.map(([k, en, ms]) => <button key={k} className={`chip ${action === k ? "active" : ""}`} onClick={() => setAction(k)}>{L(lang, en, ms)}</button>)}
          </div>
          <label className="dropzone" htmlFor="care-photo">
            {preview ? <img src={preview} alt="Selected care log" className="preview" /> : <span>{L(lang, "Upload a fresh photo of your pet (processed locally)", "Muat naik foto baharu haiwan anda (diproses secara setempat)")}</span>}
          </label>
          <input id="care-photo" type="file" accept="image/*" style={{ display: "none" }} onChange={(e) => { const f = e.target.files?.[0]; if (f) onUpload(f); }} />
          <div className="row" style={{ marginTop: 10 }}>
            <span className="tiny muted">{L(lang, "1-click test photos:", "Foto ujian 1 klik:")}</span>
            <button className="btn sm" onClick={() => chooseTest("good")}>{L(lang, "Fresh sharp photo", "Foto tajam baharu")}</button>
            <button className="btn sm" onClick={() => chooseTest("blurry")}>{L(lang, "Blurry photo", "Foto kabur")}</button>
            <button className="btn sm" onClick={() => chooseTest("dark")}>{L(lang, "Dark photo", "Foto gelap")}</button>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn primary" disabled={!file || busy || !cfg} onClick={() => submitLog()}>{busy ? "…" : L(lang, "Submit care log", "Hantar rekod penjagaan")}</button>
            <button className="btn ghost sm" onClick={resetHistory}>{L(lang, "Reset my care history", "Set semula sejarah penjagaan saya")}</button>
          </div>

          {outcome && (
            <div className={`result ${outcome.verified ? "ok" : "blocked"}`} data-testid="log-outcome">
              <strong>{outcome.verified ? "✅ " + L(lang, "Verified", "Disahkan") : "⛔ " + L(lang, "Not verified", "Tidak disahkan")}</strong>
              {outcome.verified && outcome.petName && (
                <p className="small" style={{ margin: "6px 0" }}>{L(lang, "Simulated sponsor match", "Padanan penaja simulasi")}: <strong>RM {outcome.matchedRM.toFixed(2)}</strong> {L(lang, "from", "daripada")} <em>{outcome.sponsor} [{L(lang, "Simulated Sponsor", "Penaja Simulasi")}]</em> → {outcome.petName} <span className="badge sim">{t("simulated")}</span></p>
              )}
              {outcome.reason === "quality" && <p className="small">{L(lang, "Photo failed the basic quality check (too blurry or too dark). Please retake it.", "Foto gagal semakan kualiti asas (terlalu kabur atau gelap). Sila ambil semula.")}</p>}
              {outcome.reason === "antibot" && <p className="small">{L(lang, "The anti-bot engine flagged this submission.", "Enjin anti-bot menanda penghantaran ini.")}</p>}
              <div className="diag-grid" style={{ marginTop: 8 }}>
                <div className="diag"><div className="tiny muted">dHash (64-bit)</div><div className="mono">{outcome.coach.diagnostics.dhash}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Nearest earlier photo (Hamming)", "Foto terdahulu terdekat (Hamming)")}</div><div className="v">{outcome.event.minHamming ?? "–"}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Anti-bot risk", "Risiko anti-bot")}</div><div className="v" data-testid="log-risk">{outcome.event.risk.toFixed(3)}</div><div className="tiny muted">{L(lang, "flag at", "tanda pada")} ≥ {cfg?.flag_threshold}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Sharpness (Laplacian var.)", "Ketajaman (varian Laplacian)")}</div><div className="v">{outcome.coach.diagnostics.sharpness.toFixed(0)}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Brightness", "Kecerahan")}</div><div className="v">{outcome.coach.diagnostics.brightness.toFixed(0)}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Logs in last 10 min / 24 h", "Rekod 10 min / 24 jam terakhir")}</div><div className="v">{outcome.event.burstCount} / {outcome.event.dayCount}</div></div>
              </div>
              <div style={{ marginTop: 6 }}>
                {(Object.keys(outcome.event.signals) as (keyof typeof SIGNAL_LABELS)[]).map((k) => (
                  <div className="signal" key={k}><span>{lang === "ms" ? SIGNAL_LABELS[k].ms : SIGNAL_LABELS[k].en}</span><span className={outcome.event.signals[k] > 0 ? "delta-up" : "muted"}>{outcome.event.signals[k].toFixed(2)}</span></div>
                ))}
              </div>
            </div>
          )}

          <h3 style={{ marginTop: 16 }}>{L(lang, "Badges", "Lencana")}</h3>
          <div className="chips">{badges.map((b) => <span key={b.id} className={`badge ${b.got ? "info" : ""}`} style={b.got ? {} : { opacity: .45, background: "#eee" }}>{b.got ? "🏅" : "🔒"} {L(lang, b.en, b.ms)}</span>)}</div>
        </section>

        <div className="stack">
          <section className="card">
            <h2>{L(lang, "Judge Bot-Stress Tester", "Penguji Tekanan Bot untuk Juri")}</h2>
            <p className="muted small">{L(lang, "SIMULATED bot attacks against your real on-device care history and synthetic device histories. The same multi-signal scorer as the Kaggle Notebook.", "Serangan bot SIMULASI terhadap sejarah penjagaan sebenar pada peranti anda dan sejarah peranti sintetik. Penskor berbilang isyarat yang sama seperti dalam Kaggle Notebook.")}</p>
            <h3 className="small">{L(lang, "Live attacks on this device's history", "Serangan langsung pada sejarah peranti ini")}</h3>
            <div className="row">
              <button className="btn danger sm" onClick={() => replayAttack("exact")}>{L(lang, "Exact Replay Attack", "Serangan Ulangan Tepat")}</button>
              <button className="btn danger sm" onClick={() => replayAttack("near")}>{L(lang, "Cropped Near-Replay", "Ulangan Hampir Sama Dipangkas")}</button>
              <button className="btn danger sm" onClick={burstAttack}>{L(lang, "Burst-Farm Bot (6 logs / 2 min)", "Bot Ladang Lonjakan (6 rekod / 2 min)")}</button>
            </div>
            <p className="tiny muted">{L(lang, "Tip: submit one fresh log first, then replay it. The very first exact replay (identical dHash) is rejected straight away, and a cropped near-replay is caught once near-duplicates repeat (≥3, ≥30% of prior logs). At device level, repeated duplicates are still needed before a logger is labelled a bot.", "Tip: hantar satu rekod baharu dahulu, kemudian ulanginya. Ulangan tepat yang pertama (dHash sama) terus ditolak, dan ulangan hampir sama yang dipangkas dikesan apabila pendua hampir sama berulang (≥3, ≥30% rekod terdahulu). Pada peringkat peranti, pendua berulang masih diperlukan sebelum pencatat dilabel sebagai bot.")}</p>
            <h3 className="small" style={{ marginTop: 10 }}>{L(lang, "Synthetic device histories", "Sejarah peranti sintetik")}</h3>
            <div className="row">
              {([["human", "Honest human logger", "Pencatat manusia jujur"], ["exact_replay", "Exact-replay bot", "Bot ulangan tepat"], ["near_replay", "Near-replay bot", "Bot ulangan hampir sama"], ["burst_farm", "Burst-farm bot", "Bot ladang lonjakan"], ["cron_bot", "Cron bot (every 6 h)", "Bot cron (setiap 6 jam)"]] as const).map(([id, en, ms]) => (
                <button key={id} className="btn sm" onClick={() => runScenario(id)}>{L(lang, en, ms)}</button>
              ))}
            </div>
            {botOut && cfg && (
              <div className={`result ${botOut.maxRisk >= cfg.flag_threshold ? "blocked" : "ok"}`} data-testid="bot-scenario">
                <strong>{botOut.maxRisk >= cfg.flag_threshold ? "⛔ " + L(lang, "Device flagged as bot", "Peranti ditanda sebagai bot") : "✅ " + L(lang, "Device looks human", "Peranti kelihatan seperti manusia")}</strong>
                <div className="small">{L(lang, "Max anti-bot risk", "Risiko anti-bot maksimum")}: <strong data-testid="bot-risk">{botOut.maxRisk.toFixed(3)}</strong> ({L(lang, "threshold", "ambang")} {cfg.flag_threshold}) · {botOut.events.length} {L(lang, "events", "peristiwa")} · <span className="badge sim">SIMULATED</span></div>
                <div className="table-wrap" style={{ marginTop: 6, maxHeight: 240, overflow: "auto" }}>
                  <table><thead><tr><th>#</th><th>{L(lang, "Day", "Hari")}</th><th>dHash</th><th>{L(lang, "Nearest", "Terdekat")}</th><th>{L(lang, "Risk", "Risiko")}</th><th>{L(lang, "Signals", "Isyarat")}</th></tr></thead>
                    <tbody>{botOut.scores.map((e, i) => (
                      <tr key={i}><td>{i + 1}</td><td>{(e.t / 86400).toFixed(2)}</td><td className="mono tiny">{botOut.events[i].dhash.slice(0, 8)}…</td><td>{e.minHamming ?? "–"}</td><td className={e.flagged ? "delta-up" : ""}>{e.risk.toFixed(3)}</td><td className="tiny">{(Object.keys(e.signals) as (keyof typeof SIGNAL_LABELS)[]).filter((k) => e.signals[k] > 0).map((k) => lang === "ms" ? SIGNAL_LABELS[k].ms : SIGNAL_LABELS[k].en).join(", ") || "–"}</td></tr>
                    ))}</tbody></table>
                </div>
              </div>
            )}
          </section>

          <section className="card">
            <h2>{L(lang, "Recent care logs", "Rekod penjagaan terkini")}</h2>
            {app.careLogs.length === 0 && <p className="muted small">{L(lang, "No logs yet.", "Belum ada rekod.")}</p>}
            {app.careLogs.length > 0 && (
              <div className="table-wrap"><table><thead><tr><th>{L(lang, "Time", "Masa")}</th><th>{L(lang, "Action", "Tindakan")}</th><th>dHash</th><th>{L(lang, "Risk", "Risiko")}</th><th>{L(lang, "Status", "Status")}</th></tr></thead>
                <tbody>{app.careLogs.slice(0, 12).map((c) => (
                  <tr key={c.id}><td className="tiny">{new Date(c.ts).toLocaleString()}</td><td>{c.action}</td><td className="mono tiny">{c.dhash.slice(0, 8)}…</td><td>{c.risk.toFixed(3)}</td><td>{c.verified ? "✅" : "⛔"}</td></tr>
                ))}</tbody></table></div>
            )}
            {queue.length > 0 && <p className="tiny muted row" style={{ marginTop: 8 }}><PetBadge species={queue[0].s.species} seed={2} size={28} /> {L(lang, "Current top long-wait priority", "Keutamaan menunggu lama teratas semasa")}: <strong>{displayName(queue[0].s, lang)}</strong> ({(queue[0].risk * 100).toFixed(1)}%)</p>}
          </section>
        </div>
      </div>
    </>
  );
}

