"use client";
import { useEffect, useState } from "react";
import { useLang, L } from "@/lib/i18n";
import { loadJson, loadLongWaitModel, loadSamples } from "@/lib/data";
import { predict, prepareModel, type LongWaitArtifact } from "@/lib/ml/longWaitEngine";

interface Metrics { cv: Record<string, { pooled_oof: Record<string, number>; fold_std: Record<string, number> }>; n_rows: number; long_wait_rate: number }
interface Cost { architecture_a_static_browser_ml: Record<string, { transfer_gb_per_1000_mau: number; monthly_hosting_cost_usd: number }>; architecture_a_static_browser_ml_phase2_measured?: Record<string, { transfer_gb_per_1000_mau: number; monthly_hosting_cost_usd: number }>; architecture_b_api_vlm: Record<string, Record<string, number | string>>; funding: Record<string, { net_funds_usd_per_1000_mau: number; gross_usd_per_1000_mau: number; processor_fees_usd: number }>; phase2_measured_bundle?: { first_visit_transfer_gz_bytes: number; measured_at: string; note: string } }
interface AntiBot { benchmark: { test: Record<string, number>; test_per_class: Record<string, { n: number; flag_rate_at_threshold: number; mean_risk: number }>; label: string } }

function parseCsv(text: string): Record<string, string>[] {
  const [h, ...lines] = text.trim().split(/\r?\n/);
  const cols = h.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}

const MODEL_LABEL: Record<string, [string, string]> = {
  majority: ["Majority baseline", "Garis dasar majoriti"],
  logreg: ["Logistic regression", "Regresi logistik"],
  lgbm_tabular: ["LightGBM (tabular only)", "LightGBM (tabular sahaja)"],
  upgraded_selected: ["PawPledge LightGBM + TF-IDF/SVD text (calibrated)", "LightGBM PawPledge + teks TF-IDF/SVD (ditentukur)"],
};

export default function Benchmarks() {
  const { lang } = useLang();
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [folds, setFolds] = useState<Record<string, string>[]>([]);
  const [errors, setErrors] = useState<Record<string, string>[]>([]);
  const [cost, setCost] = useState<Cost | null>(null);
  const [ab, setAb] = useState<AntiBot | null>(null);
  const [lat, setLat] = useState<{ median: number; p95: number; n: number; loadMs: number } | null>(null);

  useEffect(() => {
    loadJson<Metrics>("/data/long_wait_metrics.json").then(setMetrics);
    fetch("/data/long_wait_fold_metrics.csv").then((r) => r.text()).then((t) => setFolds(parseCsv(t)));
    fetch("/data/long_wait_error_analysis.csv").then((r) => r.text()).then((t) => setErrors(parseCsv(t)));
    loadJson<Cost>("/data/cost_margin.json").then(setCost);
    loadJson<AntiBot>("/data/antibot_config.json").then(setAb);
  }, []);

  const measure = async () => {
    const t0 = performance.now();
    const [m, s] = await Promise.all([loadLongWaitModel(), loadSamples()]);
    prepareModel(m as LongWaitArtifact);
    const loadMs = performance.now() - t0;
    const times: number[] = [];
    for (let rep = 0; rep < 6; rep++) for (const p of s.samples) { const a = performance.now(); predict(m, p); times.push(performance.now() - a); }
    times.sort((a, b) => a - b);
    setLat({ median: times[Math.floor(times.length / 2)], p95: times[Math.floor(times.length * 0.95)], n: times.length, loadMs });
  };
  useEffect(() => { const id = setTimeout(() => { measure(); }, 0); return () => clearTimeout(id); }, []);

  const f4 = (x: number | undefined) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(4));
  const pct = (x: number | undefined) => (x == null || Number.isNaN(x) ? "–" : (x * 100).toFixed(1) + "%");

  return (
    <>
      <h1>{L(lang, "Model Benchmarks & $0 / 1,000 MAU Cost Estimate", "Penanda Aras Model & Bukti Kos $0 / 1,000 MAU")}</h1>
      <p className="lead">{L(lang, "Every number here comes from the public Kaggle Notebook (5-fold cross-validation) or is measured live in your browser.", "Setiap nombor di sini datang daripada Kaggle Notebook awam (pengesahan silang 5 lipatan) atau diukur secara langsung dalam pelayar anda.")}</p>

      <section className="card">
        <div className="row" style={{ justifyContent: "space-between" }}><h2>{L(lang, "Live measured browser inference latency", "Kependaman inferens pelayar diukur langsung")}</h2><button className="btn sm" onClick={measure}>{L(lang, "Re-measure", "Ukur semula")}</button></div>
        <div className="kpi-grid">
          <div className="kpi"><div className="v" data-testid="lat-median">{lat ? `${lat.median.toFixed(2)} ms` : "…"}</div><div className="k">{L(lang, "median per profile (features + 400 trees + calibration)", "median setiap profil (ciri + 400 pokok + penentukuran)")}</div></div>
          <div className="kpi"><div className="v">{lat ? `${lat.p95.toFixed(2)} ms` : "…"}</div><div className="k">p95 ({lat?.n ?? 0} {L(lang, "runs", "larian")})</div></div>
          <div className="kpi"><div className="v">{lat ? `${lat.loadMs.toFixed(0)} ms` : "…"}</div><div className="k">{L(lang, "model download + parse (cached after first visit)", "muat turun + hurai model (dicache selepas lawatan pertama)")}</div></div>
          <div className="kpi"><div className="v">$0.00</div><div className="k">{L(lang, "server inference cost", "kos inferens pelayan")}</div></div>
        </div>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>{L(lang, "Long-wait model: 5-fold cross-validation", "Model menunggu lama: pengesahan silang 5 lipatan")} {metrics && <span className="muted small">({metrics.n_rows.toLocaleString()} {L(lang, "profiles", "profil")}, {pct(metrics.long_wait_rate)} {L(lang, "long-wait rate", "kadar menunggu lama")})</span>}</h2>
        {metrics && (
          <div className="table-wrap"><table>
            <thead><tr><th>{L(lang, "Model", "Model")}</th><th>ROC AUC</th><th>PR AUC</th><th>Brier</th><th>Log loss</th><th>{L(lang, "Top-10% long-wait rate (lift)", "Kadar menunggu lama 10% teratas (lif)")}</th></tr></thead>
            <tbody>{Object.keys(MODEL_LABEL).map((k) => { const v = metrics.cv[k]?.pooled_oof; if (!v) return null; return (
              <tr key={k}><td>{L(lang, ...MODEL_LABEL[k])}</td><td>{f4(v.roc_auc)} <span className="muted tiny">±{metrics.cv[k].fold_std.roc_auc.toFixed(3)}</span></td><td>{f4(v.pr_auc)}</td><td>{f4(v.brier)}</td><td>{f4(v.log_loss)}</td><td>{pct(v.top10_rate)} ({v.lift_top10.toFixed(2)}×)</td></tr>); })}</tbody>
          </table></div>
        )}
        <details style={{ marginTop: 8 }}><summary className="small">{L(lang, "Per-fold metrics", "Metrik setiap lipatan")}</summary>
          <div className="table-wrap"><table><thead><tr><th>fold</th><th>model</th><th>ROC AUC</th><th>PR AUC</th><th>Brier</th><th>lift top10</th></tr></thead>
            <tbody>{folds.map((r, i) => <tr key={i}><td>{r.fold}</td><td>{r.model}</td><td>{Number(r.roc_auc).toFixed(4)}</td><td>{Number(r.pr_auc).toFixed(4)}</td><td>{Number(r.brier).toFixed(4)}</td><td>{Number(r.lift_top10).toFixed(2)}</td></tr>)}</tbody></table></div>
        </details>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>{L(lang, "Error analysis by species, age group and Malaysian state", "Analisis ralat mengikut spesies, kumpulan umur dan negeri")}</h2>
        <div className="table-wrap"><table>
          <thead><tr><th>{L(lang, "Group", "Kumpulan")}</th><th>{L(lang, "Value", "Nilai")}</th><th>n</th><th>{L(lang, "Observed long-wait", "Menunggu lama diperhatikan")}</th><th>{L(lang, "Mean predicted", "Purata diramal")}</th><th>ROC AUC</th><th>Brier</th><th>{L(lang, "Calibration gap", "Jurang penentukuran")}</th></tr></thead>
          <tbody>{errors.map((r, i) => <tr key={i}><td>{r.group}</td><td>{r.value}</td><td>{r.n}</td><td>{pct(Number(r.long_wait_rate))}</td><td>{pct(Number(r.mean_pred))}</td><td>{r.roc_auc ? Number(r.roc_auc).toFixed(3) : "–"}</td><td>{r.brier ? Number(r.brier).toFixed(3) : "–"}</td><td>{r.calibration_gap ? Number(r.calibration_gap).toFixed(3) : "–"}</td></tr>)}</tbody>
        </table></div>
        <p className="tiny muted">{L(lang, "Small states (Sabah n=22, Sarawak n=13, Labuan n=3, Kelantan n=14) have wide uncertainty; cats are harder to rank than dogs (AUC 0.76 vs 0.82).", "Negeri kecil (Sabah n=22, Sarawak n=13, Labuan n=3, Kelantan n=14) mempunyai ketidakpastian luas; kucing lebih sukar disusun berbanding anjing (AUC 0.76 vs 0.82).")}</p>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>{L(lang, "Anti-bot synthetic adversarial benchmark", "Penanda aras adversarial sintetik anti-bot")} <span className="badge sim">SYNTHETIC</span></h2>
        {ab && (
          <>
            <div className="kpi-grid">
              <div className="kpi"><div className="v">{ab.benchmark.test.f1.toFixed(4)}</div><div className="k">F1 ({L(lang, "held-out synthetic test", "ujian sintetik tertahan")})</div></div>
              <div className="kpi"><div className="v">{ab.benchmark.test.roc_auc.toFixed(4)}</div><div className="k">ROC AUC</div></div>
              <div className="kpi"><div className="v">{pct(ab.benchmark.test.precision)}</div><div className="k">{L(lang, "precision", "ketepatan")}</div></div>
              <div className="kpi"><div className="v">{pct(ab.benchmark.test.false_positive_rate)}</div><div className="k">{L(lang, "false-positive rate on humans", "kadar positif palsu pada manusia")}</div></div>
            </div>
            <div className="table-wrap" style={{ marginTop: 8 }}><table><thead><tr><th>{L(lang, "Class", "Kelas")}</th><th>n</th><th>{L(lang, "Flag rate", "Kadar ditanda")}</th><th>{L(lang, "Mean risk", "Purata risiko")}</th></tr></thead>
              <tbody>{Object.entries(ab.benchmark.test_per_class).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.n}</td><td>{pct(v.flag_rate_at_threshold)}</td><td>{v.mean_risk.toFixed(3)}</td></tr>)}</tbody></table></div>
            <p className="tiny muted">{ab.benchmark.label}</p>
          </>
        )}
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>{L(lang, "Cost per 1,000 monthly active users vs expected funds", "Kos setiap 1,000 pengguna aktif bulanan vs dana dijangka")}</h2>
        {cost && (
          <div className="table-wrap"><table>
            <thead><tr><th>{L(lang, "Scenario", "Senario")}</th><th>{L(lang, "Net funds / 1k MAU", "Dana bersih / 1k MAU")}</th><th>{L(lang, "PawPledge static browser ML", "ML pelayar statik PawPledge")}</th><th>{L(lang, "Transfer / 1k MAU", "Pemindahan / 1k MAU")}</th>{Object.keys(cost.architecture_b_api_vlm).map((k) => <th key={k}>API: {k}</th>)}</tr></thead>
            <tbody>{["low", "base", "high"].map((s) => (
              <tr key={s}><td>{s}</td><td>${cost.funding[s].net_funds_usd_per_1000_mau.toFixed(2)}</td><td><strong>${cost.architecture_a_static_browser_ml[s].monthly_hosting_cost_usd.toFixed(2)}</strong></td><td>{(cost.architecture_a_static_browser_ml_phase2_measured ?? cost.architecture_a_static_browser_ml)[s].transfer_gb_per_1000_mau.toFixed(3)} GB</td>
                {Object.entries(cost.architecture_b_api_vlm).map(([k, v]) => <td key={k}>${Number(v[`monthly_cost_per_1000_mau_${s}`]).toFixed(3)}</td>)}</tr>))}</tbody>
          </table></div>
        )}
        {cost?.phase2_measured_bundle && <p className="small">{L(lang, "Measured first-visit transfer of the production build (gzip)", "Pemindahan lawatan pertama binaan produksi yang diukur (gzip)")}: <strong>{(cost.phase2_measured_bundle.first_visit_transfer_gz_bytes / 1024).toFixed(1)} KB</strong> — {cost.phase2_measured_bundle.note}</p>}
        <p className="tiny muted">{L(lang, "Static hosting on a free tier (e.g. Vercel Hobby, 100 GB transfer) covers far more than 1,000 MAU; funds and usage are scenario assumptions, not observed revenue. API prices are public list prices at the time of modelling.", "Pengehosan statik pada peringkat percuma (cth. Vercel Hobby, 100 GB pemindahan) menampung jauh lebih daripada 1,000 MAU; dana dan penggunaan ialah andaian senario, bukan hasil yang diperhatikan. Harga API ialah harga senarai awam semasa pemodelan.")}</p>
      </section>

      <section className="card" style={{ marginTop: 16 }}>
        <h2>{L(lang, "Charts from the Kaggle Notebook", "Carta daripada Kaggle Notebook")}</h2>
        <div className="grid-2 grid-even">
          {[["01_long_wait_model_comparison.png", "Long-wait model comparison"], ["02_calibration_and_lift.png", "Calibration and lift"], ["03_error_analysis_species_age_state.png", "Error analysis"], ["04_antibot_and_cost_margin.png", "Anti-bot and cost margin"]].map(([f, alt]) => (
            <figure key={f} style={{ margin: 0 }}><img className="chart" src={`/charts/${f}`} alt={alt} loading="lazy" /><figcaption className="tiny muted">{alt}</figcaption></figure>
          ))}
        </div>
      </section>
    </>
  );
}
