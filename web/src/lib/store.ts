"use client";
import { useSyncExternalStore } from "react";
import type { CareEvent } from "./ml/antiBotEngine";

export interface LedgerEntry {
  id: string;
  ts: number;
  kind: "sponsor_pledge" | "sponsor_match" | "premium_pack";
  amountRM: number;
  petId: string;
  petName: string;
  source: string; // payer / simulated sponsor
  note: string;
}

export interface CareLog {
  id: string;
  ts: number; // ms
  action: string;
  dhash: string;
  verified: boolean;
  risk: number;
  matchedRM: number;
  petId?: string;
}

export interface AppState {
  ledger: LedgerEntry[];
  careLogs: CareLog[];
  botEvents: CareEvent[]; // anti-bot history for this device (seconds)
  streak: number;
  lastLogDay: string | null;
}

const KEY = "pawpledge_state_v1";
const EMPTY: AppState = { ledger: [], careLogs: [], botEvents: [], streak: 0, lastLogDay: null };
let state: AppState = EMPTY;
let loaded = false;
const listeners = new Set<() => void>();

function load() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) state = { ...EMPTY, ...JSON.parse(raw) };
  } catch {}
}

function persist() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {}
  listeners.forEach((l) => l());
}

export function getState(): AppState {
  load();
  return state;
}

export function setState(updater: (s: AppState) => AppState) {
  load();
  state = updater(state);
  persist();
}

export function resetState() {
  state = EMPTY;
  persist();
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function useAppState(): AppState {
  return useSyncExternalStore(subscribe, getState, () => EMPTY);
}

export function addLedger(e: Omit<LedgerEntry, "id" | "ts">) {
  setState((s) => ({ ...s, ledger: [{ ...e, id: Math.random().toString(36).slice(2, 10), ts: Date.now() }, ...s.ledger] }));
}

export function fundsByPet(ledger: LedgerEntry[]): Record<string, number> {
  const m: Record<string, number> = {};
  for (const e of ledger) m[e.petId] = (m[e.petId] ?? 0) + e.amountRM;
  return m;
}
