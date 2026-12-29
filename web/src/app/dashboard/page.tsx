"use client";
import { useEffect, useMemo, useState } from "react";
import PetBadge from "@/components/PetBadge";
import { RiskBadge } from "@/components/RiskBits";
import { useLang, L } from "@/lib/i18n";
import { loadLongWaitModel, loadSamples, displayName, type SamplePet } from "@/lib/data";
import { useAppState, fundsByPet, resetState, type LedgerEntry } from "@/lib/store";
import { whatIf, type LongWaitArtifact } from "@/lib/ml/longWaitEngine";

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csvEscape(v: unknown) { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }

export default function Dashboard() {
  const { lang } = useLang();
  const app = useAppState();
  const [model, setModel] = useState<LongWaitArtifact | null>(null);
  const [samples, setSamples] = useState<SamplePet[]>([]);
  useEffect(() => { Promise.all([loadLongWaitModel(), loadSamples()]).then(([m, s]) => { setModel(m); setSamples(s.samples); }); }, []);

  const rows = useMemo(() => {
    if (!model) return [];
    const funds = fundsByPet(app.ledger);
    return samples.map((s) => {
      const risk = s.held_out_risk_calibrated;
      const wi = whatIf(model, s).filter((w) => w.delta < -0.002);
      return { s, risk, funds: funds[s.sample_id] ?? 0, best: wi[0] ?? null };
    }).sort((a, b) => b.risk - a.risk);
  }, [model, samples, app.ledger]);

  const total = app.ledger.reduce((a, b) => a + b.amountRM, 0);
  const byKind = (k: LedgerEntry["kind"]) => app.ledger.filter((e) => e.kind === k).reduce((a, b) => a + b.amountRM, 0);

  const exportCsv = () => {
    const head = ["id", "timestamp_iso", "kind", "amount_rm", "pet_id", "pet_name", "source", "note", "simulated"];
    const lines = [head.join(",")].concat(app.ledger.map((e) => [e.id, new Date(e.ts).toISOString(), e.kind, e.amountRM.toFixed(2), e.petId, e.petName, e.source, e.note, "true"].map(csvEscape).join(",")));
    download("pawpledge_ledger_simulated.csv", lines.join("\n"), "text/csv");
  };
  const exportJson = () => download("pawpledge_ledger_simulated.json", JSON.stringify({ simulated: true, note: "All entries are SIMULATED demo transactions", entries: app.ledger }, null, 2), "application/json");

  return (
    <>
      <h1>{L(lang, "Rescuer Dashboard & Transparent Ledger", "Papan Pemuka Penyelamat & Lejar Telus")}</h1>
      <p className="lead">{L(lang, "Shelter view: where simulated funds went, which pets the model ranks as long-wait priorities, and the best profile improvement for each. Ledger data stays in this browser (localStorage).", "Paparan pusat perlindungan: ke mana dana simulasi pergi, haiwan mana yang disenaraikan model sebagai keutamaan menunggu lama, dan penambahbaikan profil terbaik bagi setiap satu. Data lejar kekal dalam pelayar ini (localStorage).")}</p>
      <div className="kpi-grid" style={{ marginBottom: 16 }}>
        <div className="kpi"><div className="v">RM {total.toFixed(2)}</div><div className="k">{L(lang, "total simulated funds", "jumlah dana simulasi")}</div></div>
        <div className="kpi"><div className="v">RM {byKind("sponsor_pledge").toFixed(2)}</div><div className="k">{L(lang, "sponsor pledges", "ikrar penaja")}</div></div>
        <div className="kpi"><div className="v">RM {byKind("sponsor_match").toFixed(2)}</div><div className="k">{L(lang, "Pledge Paws sponsor matches", "padanan penaja Pledge Paws")}</div></div>
        <div className="kpi"><div className="v">RM {byKind("premium_pack").toFixed(2)}</div><div className="k">{L(lang, "Premium Rescue Pack", "Pek Penyelamat Premium")}</div></div>
      </div>

      <section className="card">
        <h2>{L(lang, "Long-wait priority queue & what-if uplift", "Barisan keutamaan menunggu lama & peningkatan bagaimana-jika")}</h2>
        <p className="tiny muted">{L(lang, "Risk is the 5-fold held-out score for each starter profile. The deployed model was trained on these profiles, so its own score on them is in-sample. What-if changes are deployed-model differences, not proven causal effects.", "Risiko ialah skor tertahan 5 lipatan bagi setiap profil permulaan. Model yang digunakan dilatih pada profil ini, jadi skornya sendiri di sini ialah skor dalam sampel. Perubahan bagaimana-jika ialah perbezaan model, bukan kesan sebab yang terbukti.")}</p>
        <div className="table-wrap">
          <table>
            <thead><tr><th>#</th><th></th><th>{L(lang, "Pet", "Haiwan")}</th><th>{L(lang, "State", "Negeri")}</th><th>{L(lang, "Risk", "Risiko")}</th><th>{L(lang, "Simulated funds", "Dana simulasi")}</th><th>{L(lang, "Best what-if", "Bagaimana-jika terbaik")}</th></tr></thead>
            <tbody>{rows.slice(0, 20).map((r, i) => (
              <tr key={r.s.sample_id}>
                <td>{i + 1}</td><td><PetBadge species={r.s.species} seed={i} size={32} /></td>
                <td>{displayName(r.s, lang)}</td><td>{String(r.s.State ?? "–")}</td>
                <td><RiskBadge p={r.risk} /></td>
                <td>RM {r.funds.toFixed(2)}</td>
                <td className="small">{r.best ? <>{lang === "ms" ? r.best.labelMs : r.best.label} <span className="delta-down">▼ {Math.abs(r.best.delta * 100).toFixed(1)} pts</span></> : <span className="muted">–</span>}</td>
              </tr>))}</tbody>
          </table>
        </div>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2>{L(lang, "Transparent ledger", "Lejar telus")} <span className="badge sim">SIMULATED</span></h2>
          <div className="row">
            <button className="btn sm" onClick={exportCsv} disabled={!app.ledger.length}>{L(lang, "Export CSV", "Eksport CSV")}</button>
            <button className="btn sm" onClick={exportJson} disabled={!app.ledger.length}>{L(lang, "Export JSON", "Eksport JSON")}</button>
            <button className="btn sm danger" onClick={() => { if (confirm(L(lang, "Clear all local demo data?", "Kosongkan semua data demo setempat?"))) resetState(); }}>{L(lang, "Clear demo data", "Kosongkan data demo")}</button>
          </div>
        </div>
        {app.ledger.length === 0 ? <p className="muted small">{L(lang, "No simulated transactions yet. Sponsor a pet or submit a verified care log.", "Belum ada transaksi simulasi. Taja haiwan atau hantar rekod penjagaan yang disahkan.")}</p> : (
          <div className="table-wrap"><table>
            <thead><tr><th>{L(lang, "Time", "Masa")}</th><th>{L(lang, "Type", "Jenis")}</th><th>{L(lang, "From", "Daripada")}</th><th>{L(lang, "To pet", "Kepada haiwan")}</th><th>{L(lang, "Amount", "Jumlah")}</th></tr></thead>
            <tbody>{app.ledger.map((e) => (
              <tr key={e.id}><td className="tiny">{new Date(e.ts).toLocaleString()}</td><td>{e.kind.replace("_", " ")}</td><td>{e.source}</td><td>{e.petName}</td><td>RM {e.amountRM.toFixed(2)}</td></tr>
            ))}</tbody></table></div>
        )}
        <p className="tiny muted" style={{ marginTop: 8 }}>{L(lang, "Money flow (proposed, simulated here): sponsor pays via a licensed payment gateway → funds are held for the named shelter/rescuer → released against care receipts → every movement is listed in this ledger. In production, shelters would confirm receipt; no real payments are processed in this demo.", "Aliran wang (dicadangkan, disimulasi di sini): penaja membayar melalui gerbang pembayaran berlesen → dana disimpan untuk pusat perlindungan/penyelamat yang dinamakan → dilepaskan berdasarkan resit penjagaan → setiap pergerakan disenaraikan dalam lejar ini. Dalam produksi, pusat perlindungan akan mengesahkan penerimaan; tiada bayaran sebenar diproses dalam demo ini.")}</p>
      </section>
    </>
  );
}
