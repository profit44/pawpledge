"use client";
import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import PetBadge from "@/components/PetBadge";
import SponsorModal from "@/components/SponsorModal";
import { RiskBadge, RiskMeter } from "@/components/RiskBits";
import { useLang, L } from "@/lib/i18n";
import { loadLongWaitModel, loadSamples, displayName, type SamplePet } from "@/lib/data";
import { useAppState, fundsByPet } from "@/lib/store";
import { predict, whatIf, riskDrivers, prepareModel, type LongWaitArtifact, type PetProfile, type WhatIf, type Driver } from "@/lib/ml/longWaitEngine";

type Scored = SamplePet & { risk: number; deployedRisk: number; drivers: Driver[] };

const AGE_BINS = ["Quantile 0-12%", "Quantile 12-25%", "Quantile 25-38%", "Quantile 38-50%", "Quantile 50-62%", "Quantile 62-75%", "Quantile 75-88%", "Quantile 88-100%"];
const AGE_LABELS_EN = ["Youngest 0-12%", "12-25%", "25-38%", "38-50%", "50-62%", "62-75%", "75-88%", "Oldest 88-100%"];

const DEFAULT_FRESH: PetProfile = {
  Type: 1, Name: "", Breed1: "Mixed Breed", Breed2: null, Gender: 1, Color1: "Black", Color2: null, Color3: null,
  MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 3, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0,
  State: "Selangor", VideoAmt: 0, PhotoAmt: 1, AGE_BIN: "Quantile 50-62%", Description: "Found near the market.",
};

export default function Home() {
  const { lang, t } = useLang();
  const app = useAppState();
  const [model, setModel] = useState<LongWaitArtifact | null>(null);
  const [samples, setSamples] = useState<SamplePet[]>([]);
  const [attribution, setAttribution] = useState("");
  const [queueMs, setQueueMs] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "Dog" | "Cat">("all");
  const [open, setOpen] = useState<string | null>(null);
  const [sponsor, setSponsor] = useState<{ id: string; name: string; risk: number } | null>(null);
  const [fresh, setFresh] = useState<PetProfile>(DEFAULT_FRESH);
  const [showAll, setShowAll] = useState(false);
  const [freshMs, setFreshMs] = useState<number | null>(null);

  useEffect(() => {
    Promise.all([loadLongWaitModel(), loadSamples()])
      .then(([m, s]) => { prepareModel(m); setModel(m); setSamples(s.samples); setAttribution(s.attribution); })
      .catch((e) => setError(String(e)));
  }, []);

  const scored: Scored[] = useMemo(() => {
    if (!model || !samples.length) return [];
    // Starter profiles were in the training set, so the deployed model's score on them is in-sample
    // (in-sample AUC 0.993 vs 0.803 out-of-fold). Rank and display the held-out score instead.
    const out = samples.map((s) => ({ ...s, risk: s.held_out_risk_calibrated, deployedRisk: predict(model, s).risk_calibrated, drivers: riskDrivers(model, s) }));
    return out.sort((a, b) => b.risk - a.risk);
  }, [model, samples]);

  useEffect(() => {
    if (!model || !samples.length) return;
    const id = setTimeout(() => {
      const t0 = performance.now();
      samples.forEach((s) => { predict(model, s); riskDrivers(model, s); });
      setQueueMs(performance.now() - t0);
    }, 0);
    return () => clearTimeout(id);
  }, [model, samples]);

  const funds = fundsByPet(app.ledger);
  const totalFunds = app.ledger.reduce((a, b) => a + b.amountRM, 0);
  const visible = scored.filter((s) => filter === "all" || s.species === filter);
  const shown = showAll ? visible : visible.slice(0, 15);

  const freshResult = useMemo(() => {
    if (!model) return null;
    const p = predict(model, fresh);
    const wi = whatIf(model, fresh);
    const dr = riskDrivers(model, fresh);
    return { risk: p.risk_calibrated, wi, dr };
  }, [model, fresh]);

  useEffect(() => {
    if (!model) return;
    // Real measured browser latency: median of 9 full recomputes (prediction + what-if + drivers).
    const id = setTimeout(() => {
      const times: number[] = [];
      for (let i = 0; i < 9; i++) {
        const t0 = performance.now();
        predict(model, fresh); whatIf(model, fresh); riskDrivers(model, fresh);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      setFreshMs(times[4]);
    }, 0);
    return () => clearTimeout(id);
  }, [model, fresh]);

  const setF = (k: string, v: string | number | null) => setFresh((f) => ({ ...f, [k]: v }));
  const breeds = model ? Object.keys(model.feature_builder.code_maps.Breed1).filter((b) => b !== "Missing") : [];
  const states = model ? Object.keys(model.feature_builder.freq_maps.State).filter((b) => b !== "Missing") : [];
  const colors = model ? Object.keys(model.feature_builder.code_maps.Color1).filter((b) => b !== "Missing") : [];

  return (
    <>
      <section style={{ marginBottom: 16 }}>
        <h1>{L(lang, "Sponsor a Long-Waiter", "Taja Penunggu Lama")}</h1>
        <p className="lead">{L(lang,
          "Some shelter pets wait more than 100 days for a home. PawPledge estimates that risk from the listing itself, ranks the queue so sponsors see who needs help first, and shows rescuers which profile changes the model associates with faster adoption. The estimates come from 2019 starter listings and have not been validated on current shelter outcomes.",
          "Sesetengah haiwan di pusat perlindungan menunggu lebih 100 hari untuk mendapat rumah. PawPledge menganggar risiko itu daripada penyenaraian, menyusun barisan supaya penaja melihat siapa yang paling perlukan bantuan, dan menunjukkan kepada penyelamat perubahan profil yang dikaitkan model dengan pengambilan lebih cepat. Anggaran ini datang daripada penyenaraian permulaan 2019 dan belum disahkan pada hasil perlindungan semasa.")}</p>
        <div className="kpi-grid">
          <div className="kpi"><div className="v">{scored.length || "–"}</div><div className="k">{L(lang, "starter profiles scored live", "profil permulaan diskor langsung")}</div></div>
          <div className="kpi"><div className="v">{scored.filter((s) => s.risk >= 0.35).length || "–"}</div><div className="k">{L(lang, "high / critical long-wait risk", "risiko menunggu lama tinggi / kritikal")}</div></div>
          <div className="kpi"><div className="v">{queueMs == null ? "–" : `${queueMs.toFixed(1)} ms`}</div><div className="k">{L(lang, "to score the whole queue in your browser", "untuk skor seluruh barisan dalam pelayar")}</div></div>
          <div className="kpi"><div className="v">RM {totalFunds.toFixed(2)}</div><div className="k">{L(lang, "simulated funds in ledger", "dana simulasi dalam lejar")} · <Link href="/dashboard/">{L(lang, "view", "lihat")}</Link></div></div>
        </div>
      </section>

      {error && <div className="result blocked">{error}</div>}

      <div className="grid-2">
        <section className="card" aria-labelledby="queue-h">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2 id="queue-h">{t("queue_title")}</h2>
            <div className="chips">
              {([["all", L(lang, "All", "Semua")], ["Dog", L(lang, "Dogs", "Anjing")], ["Cat", L(lang, "Cats", "Kucing")]] as const).map(([k, lab]) => (
                <button key={k} className={`chip ${filter === k ? "active" : ""}`} onClick={() => setFilter(k)}>{lab}</button>
              ))}
            </div>
          </div>
          <p className="muted small">{t("queue_sub")}</p>
          {!model && <p className="muted">{t("loading_model")}</p>}
          <div>
            {shown.map((s, i) => {
              const name = displayName(s, lang);
              const isOpen = open === s.sample_id;
              return (
                <div key={s.sample_id}>
                  <div className="pet-row">
                    <PetBadge species={s.species} seed={i + s.sample_id.length} size={56} />
                    <div>
                      <div className="row" style={{ gap: 6 }}>
                        <span className="muted tiny">#{i + 1}</span>
                        <span className="pet-name">{name}</span>
                        <RiskBadge p={s.risk} />
                        {funds[s.sample_id] ? <span className="badge info">RM {funds[s.sample_id].toFixed(2)} {L(lang, "pledged", "diikrar")} ({t("simulated")})</span> : null}
                      </div>
                      <div className="muted small">{s.species === "Cat" ? L(lang, "Cat", "Kucing") : L(lang, "Dog", "Anjing")} · {String(s.Breed1 ?? "–")} · {String(s.State ?? "–")} · {Number(s.PhotoAmt ?? 0)} {L(lang, "photos", "foto")} · {String(s.AGE_BIN ?? "").replace("Quantile ", L(lang, "age ", "umur "))}</div>
                      <RiskMeter p={s.risk} />
                      {s.drivers.length > 0 && <div className="tiny muted" style={{ marginTop: 4 }}>{t("drivers")}: {s.drivers.slice(0, 3).map((d) => `${lang === "ms" ? d.labelMs : d.label} (+${(d.impact * 100).toFixed(1)} pts)`).join(" · ")}</div>}
                    </div>
                    <div className="stack" style={{ gap: 6 }}>
                      <button className="btn primary sm" onClick={() => setSponsor({ id: s.sample_id, name, risk: s.risk })}>{t("sponsor")}</button>
                      <button className="btn sm" onClick={() => setOpen(isOpen ? null : s.sample_id)} aria-expanded={isOpen}>{isOpen ? L(lang, "Hide", "Tutup") : L(lang, "Details", "Butiran")}</button>
                    </div>
                  </div>
                  {isOpen && model && <PetDetails pet={s} model={model} />}
                </div>
              );
            })}
          </div>
          {visible.length > 15 && <button className="btn" style={{ marginTop: 10 }} onClick={() => setShowAll(!showAll)}>{showAll ? L(lang, "Show top 15", "Tunjuk 15 teratas") : L(lang, `Show all ${visible.length}`, `Tunjuk semua ${visible.length}`)}</button>}
          <p className="tiny muted" style={{ marginTop: 12 }}>{t("attribution")} {attribution && <span className="mono">{/* source */}(Kaggle 2019 starter)</span>}</p>
        </section>

        <section className="card" aria-labelledby="fresh-h">
          <h2 id="fresh-h">{t("fresh_title")}</h2>
          <p className="muted small">{t("fresh_sub")}</p>
          <div className="form-grid">
            <div><label>{L(lang, "Species", "Spesies")}<select value={Number(fresh.Type)} onChange={(e) => setF("Type", Number(e.target.value))}><option value={1}>{L(lang, "Dog", "Anjing")}</option><option value={2}>{L(lang, "Cat", "Kucing")}</option></select></label></div>
            <div><label>{L(lang, "Name (optional)", "Nama (pilihan)")}<input value={String(fresh.Name ?? "")} onChange={(e) => setF("Name", e.target.value)} /></label></div>
            <div><label>{L(lang, "Breed", "Baka")}<select value={String(fresh.Breed1 ?? "")} onChange={(e) => setF("Breed1", e.target.value)}>{breeds.map((b) => <option key={b}>{b}</option>)}</select></label></div>
            <div><label>{L(lang, "State", "Negeri")}<select value={String(fresh.State ?? "")} onChange={(e) => setF("State", e.target.value)}>{states.map((b) => <option key={b}>{b}</option>)}</select></label></div>
            <div><label>{L(lang, "Age group", "Kumpulan umur")}<select value={String(fresh.AGE_BIN ?? "")} onChange={(e) => setF("AGE_BIN", e.target.value)}>{AGE_BINS.map((b, i) => <option key={b} value={b}>{AGE_LABELS_EN[i]}</option>)}</select></label></div>
            <div><label>{L(lang, "Primary colour", "Warna utama")}<select value={String(fresh.Color1 ?? "")} onChange={(e) => setF("Color1", e.target.value)}>{colors.map((b) => <option key={b}>{b}</option>)}</select></label></div>
            <div><label>{L(lang, "Gender", "Jantina")}<select value={Number(fresh.Gender)} onChange={(e) => setF("Gender", Number(e.target.value))}><option value={1}>{L(lang, "Male", "Jantan")}</option><option value={2}>{L(lang, "Female", "Betina")}</option><option value={3}>{L(lang, "Mixed group", "Kumpulan campur")}</option></select></label></div>
            <div><label>{L(lang, "Size", "Saiz")}<select value={Number(fresh.MaturitySize)} onChange={(e) => setF("MaturitySize", Number(e.target.value))}><option value={1}>{L(lang, "Small", "Kecil")}</option><option value={2}>{L(lang, "Medium", "Sederhana")}</option><option value={3}>{L(lang, "Large", "Besar")}</option><option value={4}>{L(lang, "Extra large", "Sangat besar")}</option></select></label></div>
            {([["Vaccinated", L(lang, "Vaccinated", "Divaksin")], ["Dewormed", L(lang, "Dewormed", "Dinyahcacing")], ["Sterilized", L(lang, "Sterilised", "Dimandulkan")]] as const).map(([k, lab]) => (
              <div key={k}><label>{lab}<select value={Number(fresh[k])} onChange={(e) => setF(k, Number(e.target.value))}><option value={1}>{L(lang, "Yes", "Ya")}</option><option value={2}>{L(lang, "No", "Tidak")}</option><option value={3}>{L(lang, "Not sure", "Tidak pasti")}</option></select></label></div>
            ))}
            <div><label>{L(lang, "Health", "Kesihatan")}<select value={Number(fresh.Health)} onChange={(e) => setF("Health", Number(e.target.value))}><option value={1}>{L(lang, "Healthy", "Sihat")}</option><option value={2}>{L(lang, "Minor injury", "Kecederaan kecil")}</option><option value={3}>{L(lang, "Serious injury", "Kecederaan serius")}</option></select></label></div>
            <div><label>{L(lang, "Photos", "Foto")}<input type="number" min={0} max={30} value={Number(fresh.PhotoAmt ?? 0)} onChange={(e) => setF("PhotoAmt", Math.max(0, Number(e.target.value) || 0))} /></label></div>
            <div><label>{L(lang, "Videos", "Video")}<input type="number" min={0} max={10} value={Number(fresh.VideoAmt ?? 0)} onChange={(e) => setF("VideoAmt", Math.max(0, Number(e.target.value) || 0))} /></label></div>
            <div><label>{L(lang, "Quantity in listing", "Kuantiti dalam penyenaraian")}<input type="number" min={1} max={20} value={Number(fresh.Quantity ?? 1)} onChange={(e) => setF("Quantity", Math.max(1, Number(e.target.value) || 1))} /></label></div>
            <div><label>{L(lang, "Adoption fee (RM)", "Yuran pengambilan (RM)")}<input type="number" min={0} value={Number(fresh.Fee ?? 0)} onChange={(e) => setF("Fee", Math.max(0, Number(e.target.value) || 0))} /></label></div>
            <div className="full"><label>{L(lang, "Description", "Penerangan")}<textarea value={String(fresh.Description ?? "")} onChange={(e) => setF("Description", e.target.value)} /></label></div>
          </div>

          {freshResult && (
            <div style={{ marginTop: 14 }} data-testid="fresh-result">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <div>
                  <div className="tiny muted">{t("risk")}</div>
                  <div className="risk-big" data-testid="fresh-risk">{(freshResult.risk * 100).toFixed(1)}%</div>
                </div>
                <div style={{ textAlign: "right" }}>
                  <RiskBadge p={freshResult.risk} />
                  <div className="tiny muted" data-testid="fresh-latency">{t("latency")}: {freshMs == null ? "…" : freshMs.toFixed(2) + " ms"}</div>
                </div>
              </div>
              <RiskMeter p={freshResult.risk} />
              {freshResult.dr.length > 0 && <p className="small" style={{ marginTop: 8 }}><strong>{t("drivers")}:</strong> {freshResult.dr.slice(0, 3).map((d) => `${lang === "ms" ? d.labelMs : d.label} (+${(d.impact * 100).toFixed(1)} pts)`).join(" · ")}</p>}
              <h3 style={{ marginTop: 12 }}>{t("whatif")}</h3>
              <WhatIfList list={freshResult.wi} onApply={(c) => setFresh((f) => ({ ...f, ...c }))} />
              <p className="tiny muted">{L(lang, "Each what-if re-scores the edited profile with the same model, so the change shown is the exact model difference. Associations, not guaranteed causal effects.", "Setiap bagaimana-jika menilai semula profil yang diedit dengan model yang sama, jadi perubahan yang dipapar ialah perbezaan model yang tepat. Perkaitan, bukan kesan sebab yang dijamin.")}</p>
            </div>
          )}
        </section>
      </div>
      {sponsor && <SponsorModal petId={sponsor.id} petName={sponsor.name} risk={sponsor.risk} onClose={() => setSponsor(null)} />}
    </>
  );
}

function WhatIfList({ list, onApply }: { list: WhatIf[]; onApply?: (c: Partial<PetProfile>) => void }) {
  const { lang } = useLang();
  if (!list.length) return <p className="small muted">{L(lang, "This profile already has the improvements the simulator checks.", "Profil ini sudah mempunyai penambahbaikan yang disemak simulator.")}</p>;
  return (
    <div>
      {list.map((w) => (
        <div className="whatif" key={w.id}>
          <div>
            <div className="small">{lang === "ms" ? w.labelMs : w.label}</div>
            <div className="tiny muted">{(w.risk_before * 100).toFixed(1)}% → {(w.risk_after * 100).toFixed(1)}%</div>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <span className={w.delta <= 0 ? "delta-down" : "delta-up"}>{w.delta <= 0 ? "▼" : "▲"} {Math.abs(w.delta * 100).toFixed(1)} pts</span>
            {onApply && <button className="btn sm" onClick={() => onApply(w.changes)}>{L(lang, "Apply", "Guna")}</button>}
          </div>
        </div>
      ))}
    </div>
  );
}

function PetDetails({ pet, model }: { pet: Scored; model: LongWaitArtifact }) {
  const { lang } = useLang();
  const wi = useMemo(() => whatIf(model, pet), [model, pet]);
  return (
    <div className="card" style={{ background: "#FDFBF8", margin: "4px 0 10px" }}>
      <p className="small" style={{ whiteSpace: "pre-wrap" }}>{String(pet.Description ?? "")}</p>
      <p className="tiny muted">{L(lang, "Historical outcome in starter data", "Hasil sejarah dalam data permulaan")}: {pet.historical_adoption_speed} · {L(lang, "Vaccinated", "Vaksin")}: {pet.Vaccinated === 1 ? "✓" : "✗"} · {L(lang, "Sterilised", "Mandul")}: {pet.Sterilized === 1 ? "✓" : "✗"}</p>
      <p className="tiny muted">{L(lang, `Held-out risk shown in the queue: ${(pet.risk * 100).toFixed(1)}% (fold ${pet.held_out_fold + 1} out-of-fold). Deployed-model score on this training profile: ${(pet.deployedRisk * 100).toFixed(1)}%. The deployed model saw these starter profiles during training, so its score on them is in-sample and usually sharper than the held-out score. What-if changes below are deployed-model differences.`, `Risiko tertahan yang dipapar dalam barisan: ${(pet.risk * 100).toFixed(1)}% (luar lipatan ${pet.held_out_fold + 1}). Skor model digunakan pada profil latihan ini: ${(pet.deployedRisk * 100).toFixed(1)}%. Model digunakan melihat profil permulaan ini semasa latihan, jadi skornya di sini ialah skor dalam sampel dan biasanya lebih tajam daripada skor tertahan. Perubahan bagaimana-jika di bawah ialah perbezaan model digunakan.`)}</p>
      <h3>{L(lang, "What-if profile improvements", "Penambahbaikan profil bagaimana-jika")}</h3>
      <WhatIfList list={wi} />
    </div>
  );
}
