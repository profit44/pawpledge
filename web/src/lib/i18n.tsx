"use client";
import { createContext, useCallback, useContext, useSyncExternalStore, type ReactNode } from "react";

export type Lang = "en" | "ms";
type Dict = Record<string, { en: string; ms: string }>;

export const T: Dict = {
  brand_tag: { en: "Sponsor the pets who wait the longest", ms: "Taja haiwan yang paling lama menunggu" },
  nav_home: { en: "Sponsor a Long-Waiter", ms: "Taja Penunggu Lama" },
  nav_pledge: { en: "Pledge Paws", ms: "Pledge Paws" },
  nav_coach: { en: "Photo Coach & Page Builder", ms: "Jurulatih Foto & Pembina Halaman" },
  nav_dash: { en: "Rescuer Dashboard", ms: "Papan Pemuka Penyelamat" },
  nav_bench: { en: "Benchmarks & Cost", ms: "Penanda Aras & Kos" },
  sim_banner: { en: "Demo for the Kaggle PetFinder.my – AI Fur Good competition. All payments, pledges and sponsor matches are SIMULATED — no real money moves. No data is sent to any server.", ms: "Demo untuk pertandingan Kaggle PetFinder.my – AI Fur Good. Semua bayaran, ikrar dan padanan penaja adalah SIMULASI — tiada wang sebenar bergerak. Tiada data dihantar ke mana-mana pelayan." },
  loading_model: { en: "Loading browser model…", ms: "Memuatkan model pelayar…" },
  queue_title: { en: "Shelter adoption queue, ranked by predicted long-wait risk", ms: "Barisan pengambilan di pusat perlindungan, disusun ikut risiko menunggu lama" },
  queue_sub: { en: "Ranked by the 5-fold held-out risk of each starter profile, because the deployed 400-tree LightGBM model was trained on these same profiles and its in-sample scores are overconfident. Risk = estimated probability the profile is not adopted within 100 days, from 2019 data.", ms: "Disusun mengikut risiko tertahan 5 lipatan bagi setiap profil permulaan, kerana model LightGBM 400 pokok yang digunakan dilatih pada profil yang sama dan skor dalam sampelnya terlalu yakin. Risiko = anggaran kebarangkalian profil tidak diambil dalam 100 hari, daripada data 2019." },
  fresh_title: { en: "Test a fresh profile", ms: "Uji profil baharu" },
  fresh_sub: { en: "Enter any pet profile. The model and the what-if simulator recompute instantly in your browser.", ms: "Masukkan mana-mana profil haiwan. Model dan simulator bagaimana-jika dikira semula serta-merta dalam pelayar anda." },
  sponsor: { en: "Sponsor", ms: "Taja" },
  whatif: { en: "What-if profile improvements", ms: "Penambahbaikan profil bagaimana-jika" },
  drivers: { en: "Top risk drivers", ms: "Penyebab risiko utama" },
  risk: { en: "Long-wait risk", ms: "Risiko menunggu lama" },
  tier_low: { en: "Low", ms: "Rendah" },
  tier_moderate: { en: "Moderate", ms: "Sederhana" },
  tier_high: { en: "High", ms: "Tinggi" },
  tier_critical: { en: "Critical", ms: "Kritikal" },
  latency: { en: "Measured browser inference", ms: "Inferens pelayar diukur" },
  ledger: { en: "Rescuer Ledger", ms: "Lejar Penyelamat" },
  simulated: { en: "SIMULATED", ms: "SIMULASI" },
  attribution: { en: "Starter profiles: PetFinder.my Adoption Prediction dataset (Kaggle, 2019) via public mirror. Photos are not included; illustrated badges are used instead.", ms: "Profil permulaan: set data PetFinder.my Adoption Prediction (Kaggle, 2019) melalui cermin awam. Foto tidak disertakan; lencana ilustrasi digunakan." },
  footer: { en: "PawPledge · MIT License · Runs fully in your browser · No PetFinder.my scraping or queries", ms: "PawPledge · Lesen MIT · Berjalan sepenuhnya dalam pelayar anda · Tiada pengikisan atau pertanyaan PetFinder.my" },
};

const Ctx = createContext<{ lang: Lang; setLang: (l: Lang) => void; t: (k: keyof typeof T | string) => string }>({ lang: "en", setLang: () => {}, t: (k) => String(k) });

let currentLang: Lang = "en";
let langLoaded = false;
const langListeners = new Set<() => void>();
function getLang(): Lang {
  if (!langLoaded && typeof window !== "undefined") {
    langLoaded = true;
    try { const s = localStorage.getItem("pawpledge_lang"); if (s === "ms" || s === "en") currentLang = s; } catch {}
  }
  return currentLang;
}
function subscribeLang(cb: () => void) { langListeners.add(cb); return () => { langListeners.delete(cb); }; }

export function LangProvider({ children }: { children: ReactNode }) {
  const lang = useSyncExternalStore(subscribeLang, getLang, () => "en" as Lang);
  const setLang = useCallback((l: Lang) => {
    currentLang = l;
    langLoaded = true;
    try { localStorage.setItem("pawpledge_lang", l); } catch {}
    document.documentElement.lang = l === "ms" ? "ms" : "en";
    langListeners.forEach((f) => f());
  }, []);
  const t = useCallback((k: string) => (T[k] ? T[k][lang] : k), [lang]);
  return <Ctx.Provider value={{ lang, setLang, t }}>{children}</Ctx.Provider>;
}

export function useLang() {
  return useContext(Ctx);
}

/** Pick the right language from a pair. */
export function L(lang: Lang, en: string, ms: string) {
  return lang === "ms" ? ms : en;
}
