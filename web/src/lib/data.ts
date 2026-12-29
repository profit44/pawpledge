"use client";
import type { LongWaitArtifact, PetProfile } from "./ml/longWaitEngine";
import type { PhotoCoachModel } from "./ml/photoCoachEngine";
import type { AntiBotConfig } from "./ml/antiBotEngine";

export interface SamplePet extends PetProfile {
  sample_id: string;
  species: string;
  historical_adoption_speed: string;
  historical_long_wait: number;
  reference_risk_calibrated: number;
  /** 5-fold out-of-fold calibrated risk. Honest score for starter profiles, which the deployed model was trained on. */
  held_out_risk_calibrated: number;
  held_out_fold: number;
}
export interface SampleFile { attribution: string; n: number; samples: SamplePet[] }

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error("Failed to load " + url);
  return (await r.json()) as T;
}

let modelP: Promise<LongWaitArtifact> | null = null;
export function loadLongWaitModel() {
  modelP ??= getJson<LongWaitArtifact>("/data/long_wait_model.json");
  return modelP;
}
let samplesP: Promise<SampleFile> | null = null;
export function loadSamples() {
  samplesP ??= getJson<SampleFile>("/data/sample_pets.json");
  return samplesP;
}
let photoP: Promise<PhotoCoachModel> | null = null;
export function loadPhotoModel() {
  photoP ??= getJson<PhotoCoachModel>("/data/photo_coach_model.json");
  return photoP;
}
let abP: Promise<{ config: AntiBotConfig; benchmark: Record<string, unknown> }> | null = null;
export function loadAntiBot() {
  abP ??= getJson("/data/antibot_config.json");
  return abP;
}
export function loadJson<T>(url: string) {
  return getJson<T>(url);
}

/** Fix mojibake / empty names from the 2019 starter data for display. */
export function displayName(p: { Name?: unknown; species?: string; Type?: unknown }, lang: "en" | "ms" = "en"): string {
  const raw = p.Name == null ? "" : String(p.Name);
  const cleaned = raw.replace(/[\u0080-\u00ffðŸ]+/g, " ").replace(/\s+/g, " ").trim();
  if (!cleaned || cleaned.toLowerCase() === "none" || cleaned === ".") {
    const cat = p.species === "Cat" || p.Type === 2;
    return lang === "ms" ? (cat ? "Kucing tanpa nama" : "Anjing tanpa nama") : (cat ? "Unnamed cat" : "Unnamed dog");
  }
  return cleaned;
}

export const SIM_SPONSORS = ["KopiKucing Roasters", "Selangor Vet Care Fund", "Bintang Pet Foods"];
