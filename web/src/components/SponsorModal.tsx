"use client";
import { useState } from "react";
import { useLang, L } from "@/lib/i18n";
import { addLedger } from "@/lib/store";

export default function SponsorModal({ petId, petName, risk, onClose }: { petId: string; petName: string; risk: number; onClose: () => void }) {
  const { lang } = useLang();
  const [amount, setAmount] = useState(15);
  const [custom, setCustom] = useState("");
  const [done, setDone] = useState(false);
  const value = custom ? Math.max(0, Number(custom) || 0) : amount;
  const confirm = () => {
    if (value <= 0) return;
    addLedger({ kind: "sponsor_pledge", amountRM: value, petId, petName, source: L(lang, "Community sponsor (you)", "Penaja komuniti (anda)"), note: "SIMULATED CHECKOUT - no real payment" });
    setDone(true);
  };
  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Simulated sponsor checkout">
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <span className="badge sim">SIMULATED CHECKOUT — No real payment</span>
        {!done ? (
          <>
            <h2 style={{ marginTop: 10 }}>{L(lang, "Sponsor", "Taja")} {petName}</h2>
            <p className="muted small">{L(lang, "Predicted long-wait risk", "Risiko menunggu lama diramal")}: <strong>{(risk * 100).toFixed(1)}%</strong>. {L(lang, "Your pledge is earmarked for this pet's care (food, vet, vaccinations) and recorded in the transparent Rescuer Ledger on this device.", "Ikrar anda diperuntukkan untuk penjagaan haiwan ini (makanan, vet, vaksin) dan direkod dalam Lejar Penyelamat telus pada peranti ini.")}</p>
            <div className="amount-grid">
              {[5, 15, 30].map((a) => (
                <button key={a} className={!custom && amount === a ? "active" : ""} onClick={() => { setAmount(a); setCustom(""); }}>RM {a}</button>
              ))}
            </div>
            <label htmlFor="custom-amt">{L(lang, "Or custom amount (RM)", "Atau jumlah lain (RM)")}</label>
            <input id="custom-amt" inputMode="decimal" value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="e.g. 50" />
            <div className="row" style={{ marginTop: 14, justifyContent: "flex-end" }}>
              <button className="btn" onClick={onClose}>{L(lang, "Cancel", "Batal")}</button>
              <button className="btn primary" onClick={confirm} disabled={value <= 0}>{L(lang, "Confirm simulated pledge", "Sahkan ikrar simulasi")} · RM {value.toFixed(2)}</button>
            </div>
          </>
        ) : (
          <>
            <h2 style={{ marginTop: 10 }}>✅ {L(lang, "Simulated pledge recorded", "Ikrar simulasi direkodkan")}</h2>
            <p>RM {value.toFixed(2)} → {petName}. {L(lang, "See the Rescuer Dashboard for the ledger.", "Lihat Papan Pemuka Penyelamat untuk lejar.")}</p>
            <div className="row" style={{ justifyContent: "flex-end" }}><button className="btn primary" onClick={onClose}>{L(lang, "Close", "Tutup")}</button></div>
          </>
        )}
      </div>
    </div>
  );
}
