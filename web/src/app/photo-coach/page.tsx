"use client";
import { useEffect, useRef, useState } from "react";
import PetBadge from "@/components/PetBadge";
import { useLang, L } from "@/lib/i18n";
import { loadPhotoModel } from "@/lib/data";
import { addLedger } from "@/lib/store";
import { analyzeBlob, coach, type CoachResult, type PhotoCoachModel } from "@/lib/ml/photoCoachEngine";

const CHECKS = [
  ["Face", "Face clearly visible", "Muka jelas kelihatan"],
  ["Eyes", "Eyes NOT clearly visible", "Mata TIDAK jelas kelihatan"],
  ["Group", "Several pets in photo", "Beberapa haiwan dalam foto"],
  ["Human", "A person is in photo", "Ada orang dalam foto"],
  ["Info", "Text / watermark overlay", "Tindanan teks / tera air"],
  ["Collage", "Collage", "Kolaj"],
] as const;

function demoPhoto(kind: "sharp" | "blur"): Promise<Blob> {
  const c = document.createElement("canvas"); c.width = 480; c.height = 400;
  const ctx = c.getContext("2d")!;
  const g = ctx.createLinearGradient(0, 0, 0, 400); g.addColorStop(0, "#dbeafe"); g.addColorStop(1, "#bfdbfe");
  ctx.fillStyle = g; ctx.fillRect(0, 0, 480, 400);
  ctx.fillStyle = "#b45309";
  ctx.beginPath(); ctx.ellipse(240, 270, 120, 80, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(240, 170, 78, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.moveTo(175, 130); ctx.lineTo(190, 70); ctx.lineTo(225, 115); ctx.fill();
  ctx.beginPath(); ctx.moveTo(305, 130); ctx.lineTo(290, 70); ctx.lineTo(255, 115); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(212, 165, 13, 0, Math.PI * 2); ctx.arc(268, 165, 13, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#1f2937"; ctx.beginPath(); ctx.arc(214, 167, 6, 0, Math.PI * 2); ctx.arc(270, 167, 6, 0, Math.PI * 2); ctx.fill();
  for (let i = 0; i < 400; i++) {
    const a = (i * 2.399) % (Math.PI * 2); const rr = (i * 37) % 70;
    ctx.strokeStyle = i % 2 ? "rgba(80,40,10,.6)" : "rgba(250,200,120,.6)";
    ctx.beginPath(); ctx.moveTo(240 + Math.cos(a) * rr, 175 + Math.sin(a) * rr); ctx.lineTo(240 + Math.cos(a) * (rr + 6), 175 + Math.sin(a) * (rr + 6)); ctx.stroke();
  }
  if (kind === "blur") {
    const tmp = document.createElement("canvas"); tmp.width = 480; tmp.height = 400;
    const t = tmp.getContext("2d")!; t.filter = "blur(9px)"; t.drawImage(c, 0, 0);
    ctx.clearRect(0, 0, 480, 400); ctx.drawImage(tmp, 0, 0);
  }
  return new Promise((res) => c.toBlob((b) => res(b!), "image/jpeg", 0.9));
}

export default function PhotoCoachPage() {
  const { lang } = useLang();
  const [model, setModel] = useState<PhotoCoachModel | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [diag, setDiag] = useState<CoachResult["diagnostics"] | null>(null);
  const [checks, setChecks] = useState<Record<string, boolean>>({});
  const [over, setOver] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [origSize, setOrigSize] = useState<string>("");
  const inputRef = useRef<HTMLInputElement>(null);

  // builder
  const [petName, setPetName] = useState("Comel");
  const [species, setSpecies] = useState("Cat");
  const [story, setStory] = useState("Comel is a gentle, playful rescue who loves sunny windows and chin scratches. Vaccinated and litter-trained.");
  const [contact, setContact] = useState("Rescuer: Aisyah · WhatsApp via shelter");
  const [premium, setPremium] = useState(false);

  useEffect(() => { loadPhotoModel().then(setModel).catch((e) => setErr(String(e))); }, []);

  async function handle(f: Blob) {
    setErr(null);
    try {
      const r = await analyzeBlob(f);
      setPreview(r.previewUrl); setDiag(r.diagnostics); setOrigSize(`${r.originalWidth}×${r.originalHeight}`);
    } catch {
      setErr(L(lang, "Could not read this image. Please try a JPG, PNG or WebP photo.", "Tidak dapat membaca imej ini. Sila cuba foto JPG, PNG atau WebP."));
    }
  }

  const result = model && diag ? coach(model, diag, checks) : null;

  return (
    <>
      <h1>{L(lang, "Photo Coach & Adoption Page Builder", "Jurulatih Foto & Pembina Halaman Pengambilan")}</h1>
      <p className="lead">{L(lang, "Upload any photo. Sharpness, exposure, contrast, framing and a 64-bit perceptual fingerprint are computed on your device with HTML5 Canvas — the photo never leaves your browser.", "Muat naik mana-mana foto. Ketajaman, dedahan, kontras, pembingkaian dan cap jari persepsi 64-bit dikira pada peranti anda dengan HTML5 Canvas — foto tidak pernah meninggalkan pelayar anda.")}</p>
      <div className="grid-2 grid-even">
        <section className="card">
          <h2>{L(lang, "Photo Coach", "Jurulatih Foto")}</h2>
          <div className={`dropzone ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) handle(f); }} onClick={() => inputRef.current?.click()} role="button" tabIndex={0}>
            {preview ? <img src={preview} alt="Uploaded pet" className="preview" /> : <span>{L(lang, "Drag & drop a photo here, or click to choose", "Seret & lepas foto di sini, atau klik untuk pilih")}</span>}
          </div>
          <input ref={inputRef} type="file" accept="image/*" aria-label="Upload a pet photo" style={{ display: "none" }} onChange={(e) => { const f = e.target.files?.[0]; if (f) handle(f); }} />
          <div className="row" style={{ marginTop: 8 }}>
            <span className="tiny muted">{L(lang, "Or try an illustrated demo:", "Atau cuba demo ilustrasi:")}</span>
            <button className="btn sm" onClick={async () => handle(await demoPhoto("sharp"))}>{L(lang, "Sharp demo", "Demo tajam")}</button>
            <button className="btn sm" onClick={async () => handle(await demoPhoto("blur"))}>{L(lang, "Blurry demo", "Demo kabur")}</button>
          </div>
          {err && <div className="result blocked">{err}</div>}
          {result && diag && (
            <div style={{ marginTop: 12 }} data-testid="coach-result">
              <div className="kpi-grid">
                <div className="kpi"><div className="v" data-testid="tech-score">{result.technicalScore}</div><div className="k">{L(lang, "technical photo quality (0-100)", "kualiti teknikal foto (0-100)")}</div></div>
                <div className="kpi"><div className="v">{result.pawpularityEstimate.toFixed(1)}</div><div className="k">{L(lang, "Pawpularity-attribute estimate (1-100)", "anggaran atribut Pawpularity (1-100)")}</div></div>
              </div>
              <div className="diag-grid" style={{ marginTop: 8 }}>
                <div className="diag"><div className="tiny muted">{L(lang, "Sharpness (Laplacian var.)", "Ketajaman (varian Laplacian)")}</div><div className="v">{diag.sharpness.toFixed(0)}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Brightness (0-255)", "Kecerahan (0-255)")}</div><div className="v">{diag.brightness.toFixed(0)}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Contrast (RMS)", "Kontras (RMS)")}</div><div className="v">{diag.contrast.toFixed(1)}</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Saturation", "Ketepuan")}</div><div className="v">{(diag.saturation * 100).toFixed(0)}%</div></div>
                <div className="diag"><div className="tiny muted">{L(lang, "Centre detail share", "Bahagian perincian tengah")}</div><div className="v">{(diag.centerEdgeShare * 100).toFixed(0)}%</div></div>
                <div className="diag"><div className="tiny muted">dHash · {origSize}</div><div className="mono">{diag.dhash}</div></div>
              </div>
              <p className="tiny muted">{L(lang, "Analysed in", "Dianalisis dalam")} {diag.analysisMs.toFixed(1)} ms {L(lang, "on this device.", "pada peranti ini.")}</p>
              <h3 style={{ marginTop: 10 }}>{L(lang, "Coaching tips", "Tip bimbingan")}</h3>
              {result.tips.map((tp) => (
                <div key={tp.id} className={`tip ${tp.status}`}><span>{tp.status === "good" ? "✅" : tp.status === "warn" ? "⚠️" : "⛔"}</span><span><strong>{L(lang, tp.title, tp.titleMs)}.</strong> {L(lang, tp.tip, tp.tipMs)}</span></div>
              ))}
              <h3 style={{ marginTop: 12 }}>{L(lang, "Optional content checklist", "Senarai semak kandungan pilihan")}</h3>
              <div className="row">{CHECKS.map(([k, en, ms]) => (
                <label key={k} className="checkline"><input type="checkbox" checked={!!checks[k]} onChange={(e) => setChecks({ ...checks, [k]: e.target.checked })} />{L(lang, en, ms)}</label>
              ))}</div>
              <p className="tiny muted" style={{ marginTop: 8 }}>{L(lang, "Honest note: on the 9,912-photo Pawpularity starter data, Blur is the only binary attribute whose association with Pawpularity is statistically significant (95% CI excludes zero). The Pawpularity-attribute model does not beat a mean baseline (5-fold RMSE ≈ 20.6), so it is used for directional tips only; the technical score comes from measured pixels.", "Nota jujur: pada data permulaan Pawpularity 9,912 foto, Blur ialah satu-satunya atribut binari yang perkaitannya dengan Pawpularity signifikan secara statistik (CI 95% tidak termasuk sifar). Model atribut Pawpularity tidak mengatasi garis dasar min (RMSE 5 lipatan ≈ 20.6), jadi ia digunakan untuk tip arah sahaja; skor teknikal datang daripada piksel yang diukur.")}</p>
            </div>
          )}
        </section>

        <section className="card">
          <h2>{L(lang, "Rescuer Adoption Page Builder", "Pembina Halaman Pengambilan Penyelamat")}</h2>
          <div className="form-grid no-print">
            <div><label>{L(lang, "Pet name", "Nama haiwan")}<input value={petName} onChange={(e) => setPetName(e.target.value)} /></label></div>
            <div><label>{L(lang, "Species", "Spesies")}<select value={species} onChange={(e) => setSpecies(e.target.value)}><option value="Cat">{L(lang, "Cat", "Kucing")}</option><option value="Dog">{L(lang, "Dog", "Anjing")}</option></select></label></div>
            <div className="full"><label>{L(lang, "Story", "Cerita")}<textarea value={story} onChange={(e) => setStory(e.target.value)} /></label></div>
            <div className="full"><label>{L(lang, "Contact line", "Baris hubungan")}<input value={contact} onChange={(e) => setContact(e.target.value)} /></label></div>
          </div>
          <div className="adoption-card" style={{ marginTop: 12 }} data-testid="adoption-card">
            <div className="cover">{preview ? <img src={preview} alt={petName} /> : <PetBadge species={species} seed={1} size={140} />}</div>
            <div className="body">
              <div className="row"><h2 style={{ margin: 0 }}>{petName || "–"}</h2><span className="badge info">{species === "Cat" ? L(lang, "Cat", "Kucing") : L(lang, "Dog", "Anjing")}</span>{result && <span className="badge moderate">{L(lang, "Photo quality", "Kualiti foto")} {result.technicalScore}/100</span>}</div>
              <p className="small" style={{ whiteSpace: "pre-wrap" }}>{story}</p>
              <p className="tiny muted">{contact}</p>
              <span className="btn primary sm">{L(lang, "Adopt me", "Ambil saya")}</span> <span className="btn amber sm">{L(lang, "Sponsor my care", "Taja penjagaan saya")}</span>
            </div>
          </div>

          <h3 style={{ marginTop: 16 }}>{L(lang, "Printable Pet Care Card", "Kad Penjagaan Haiwan Boleh Cetak")}</h3>
          <div className="care-card">
            <div className="row"><PetBadge species={species} seed={3} size={44} /><strong>{petName} · {L(lang, "Care Card", "Kad Penjagaan")}</strong></div>
            <ul className="small">
              <li>{L(lang, "Fresh water daily; measured meals twice a day.", "Air bersih setiap hari; makanan bersukat dua kali sehari.")}</li>
              <li>{L(lang, "Keep vaccination and deworming schedule with your vet.", "Kekalkan jadual vaksin dan nyahcacing dengan vet anda.")}</li>
              <li>{L(lang, "Daily play and a quiet resting spot.", "Bermain setiap hari dan tempat rehat yang tenang.")}</li>
              {premium && <><li>{L(lang, "Premium: weekly weight & appetite tracker.", "Premium: penjejak berat & selera mingguan.")}</li><li>{L(lang, "Premium: emergency vet checklist & first-week settling guide.", "Premium: senarai semak vet kecemasan & panduan penyesuaian minggu pertama.")}</li></>}
            </ul>
          </div>
          <div className="row no-print" style={{ marginTop: 10 }}>
            <button className="btn" onClick={() => window.print()}>{L(lang, "Print care card", "Cetak kad penjagaan")}</button>
            {!premium ? <button className="btn amber" onClick={() => { setPremium(true); addLedger({ kind: "premium_pack", amountRM: 9, petId: "builder", petName: petName || "–", source: L(lang, "Rescuer (you)", "Penyelamat (anda)"), note: "SIMULATED Premium Rescue Pack RM 9 - no real payment" }); }}>{L(lang, "Unlock Premium Rescue Pack · RM 9 (simulated)", "Buka Pek Penyelamat Premium · RM 9 (simulasi)")}</button> : <span className="badge sim">{L(lang, "Premium Rescue Pack unlocked (SIMULATED RM 9)", "Pek Penyelamat Premium dibuka (SIMULASI RM 9)")}</span>}
          </div>
        </section>
      </div>
    </>
  );
}
