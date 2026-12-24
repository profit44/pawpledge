/**
 * PawPledge long-wait engine - pure TypeScript, zero dependencies, runs fully in the browser.
 *
 * Exact port of ml/reference_eval.py:
 *  - pandas/numpy feature semantics (NaN propagation, missing categories -> "Missing"),
 *  - scikit-learn TfidfVectorizer(strip_accents='unicode', lowercase, token_pattern='(?u)\\b[a-z]{2,}\\b',
 *    ngram_range=(1,2), sublinear_tf=True, norm='l2') + TruncatedSVD with 8-bit quantized components,
 *  - 400-tree flat LightGBM traversal (x <= threshold -> left, NaN -> left),
 *  - isotonic calibration (linear interpolation, clipped).
 *
 * Target: P(AdoptionSpeed == 4) = probability the profile is not adopted within 100 days.
 */
import {
  isAlpha, isDigit, isSpace, isUpper, isWord, pyLen, pyLower, pySplit, pyStrip, pyStripAccentsUnicode,
} from "./pyUnicode";

export type ProfileValue = string | number | null | undefined;
export interface PetProfile {
  Type?: ProfileValue;
  Name?: ProfileValue;
  Breed1?: ProfileValue;
  Breed2?: ProfileValue;
  Gender?: ProfileValue;
  Color1?: ProfileValue;
  Color2?: ProfileValue;
  Color3?: ProfileValue;
  MaturitySize?: ProfileValue;
  FurLength?: ProfileValue;
  Vaccinated?: ProfileValue;
  Dewormed?: ProfileValue;
  Sterilized?: ProfileValue;
  Health?: ProfileValue;
  Quantity?: ProfileValue;
  Fee?: ProfileValue;
  State?: ProfileValue;
  VideoAmt?: ProfileValue;
  Description?: ProfileValue;
  PhotoAmt?: ProfileValue;
  AGE_BIN?: ProfileValue;
}

type FlatTree = [number[], number[], number[], number[], number[]];

export interface LongWaitArtifact {
  feature_builder: {
    freq_maps: Record<string, Record<string, number>>;
    code_maps: Record<string, Record<string, number>>;
    age_order: string[];
    mixed_breeds: string[];
    use_text?: boolean;
    tfidf: { terms: string[]; idf: number[] };
    svd_components: number[][];
    svd_scale?: number[];
  };
  feature_order: string[];
  model: { format: string; trees: FlatTree[] | unknown[] };
  calibration?: { method: string; x?: number[]; y?: number[]; a?: number; b?: number } | null;
}

export interface Prediction {
  raw_score: number;
  risk_uncalibrated: number;
  risk_calibrated: number;
  features: Float64Array;
}

const RAW_NUMERIC = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
  "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"];

const CONTACT_RE = /\d{3}[- ]?\d{3,4}|whatsapp|call|contact|sms/;
const FEE_RE = /fee|rm\s?\d|donation/;
const MED_RE = /vaccin|deworm|steril|neuter|spay|vet|medical|sick|injur|wound|disab|blind|special/;
const URG_RE = /urgent|asap|immediate|forever home|please adopt/;

function isNA(v: ProfileValue): boolean {
  return v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));
}
function cat(v: ProfileValue): string {
  return isNA(v) ? "Missing" : pyStr(v!);
}
function pyStr(v: string | number): string {
  // pandas astype(str) on mixed columns; numbers are rendered like Python str()
  return typeof v === "number" ? pyNumStr(v) : v;
}
function pyNumStr(n: number): string {
  if (Number.isInteger(n)) return String(n);
  return String(n);
}
function num(v: ProfileValue): number {
  if (isNA(v)) return NaN;
  if (typeof v === "number") return v;
  const s = pyStrip(v as string);
  if (s === "") return NaN;
  const x = Number(s);
  return Number.isNaN(x) ? NaN : x;
}

/** Tokens of runs of [a-z] with length >= 2 bounded by Python \b (word / non-word transitions). */
function tokensBounded(s: string): string[] {
  const out: string[] = [];
  const cps = Array.from(s);
  let i = 0;
  const n = cps.length;
  while (i < n) {
    const c = cps[i];
    if (c >= "a" && c <= "z") {
      let j = i;
      while (j < n && cps[j] >= "a" && cps[j] <= "z") j++;
      const leftOk = i === 0 || !isWord(cps[i - 1].codePointAt(0)!, cps[i - 1]);
      const rightOk = j === n || !isWord(cps[j].codePointAt(0)!, cps[j]);
      if (j - i >= 2 && leftOk && rightOk) out.push(cps.slice(i, j).join(""));
      i = j;
    } else i++;
  }
  return out;
}

/** Runs of [a-z] with length >= 2 (Python re.findall(r"[a-z]{2,}")). */
function tokensUnbounded(lower: string): string[] {
  return lower.match(/[a-z]{2,}/g) ?? [];
}

interface Prepared {
  art: LongWaitArtifact;
  vocab: Map<string, number>;
  featureIndex: Map<string, number>;
  trees: { F: Int32Array; T: Float64Array; L: Int32Array; R: Int32Array; V: Float64Array }[];
}

const preparedCache = new WeakMap<object, Prepared>();

export function prepareModel(art: LongWaitArtifact): Prepared {
  const cached = preparedCache.get(art);
  if (cached) return cached;
  const vocab = new Map<string, number>();
  art.feature_builder.tfidf.terms.forEach((t, i) => vocab.set(t, i));
  const featureIndex = new Map<string, number>();
  art.feature_order.forEach((f, i) => featureIndex.set(f, i));
  if (art.model.format !== "flat") throw new Error("Unsupported model format: " + art.model.format);
  const trees = (art.model.trees as FlatTree[]).map(([F, T, L, R, V]) => ({
    F: Int32Array.from(F), T: Float64Array.from(T), L: Int32Array.from(L), R: Int32Array.from(R), V: Float64Array.from(V),
  }));
  const p = { art, vocab, featureIndex, trees };
  preparedCache.set(art, p);
  return p;
}

function tfidfVector(desc: ProfileValue, p: Prepared): Map<number, number> {
  const s = pyLower(pyStripAccentsUnicode(isNA(desc) ? "" : pyStr(desc!)));
  const toks = tokensBounded(s);
  const idf = p.art.feature_builder.tfidf.idf;
  const counts = new Map<number, number>();
  for (const t of toks) {
    const j = p.vocab.get(t);
    if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1);
  }
  for (let k = 0; k + 1 < toks.length; k++) {
    const j = p.vocab.get(toks[k] + " " + toks[k + 1]);
    if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1);
  }
  const vec = new Map<number, number>();
  let sq = 0;
  for (const [j, c] of counts) {
    const v = (1 + Math.log(c)) * idf[j];
    vec.set(j, v);
    sq += v * v;
  }
  const norm = Math.sqrt(sq);
  if (norm > 0) for (const [j, v] of vec) vec.set(j, v / norm);
  return vec;
}

export function buildFeatures(profile: PetProfile, art: LongWaitArtifact): Float64Array {
  const p = prepareModel(art);
  const fb = art.feature_builder;
  const f = new Float64Array(art.feature_order.length).fill(NaN);
  const set = (name: string, v: number) => {
    const i = p.featureIndex.get(name);
    if (i !== undefined) f[i] = v;
  };
  const n: Record<string, number> = {};
  for (const c of RAW_NUMERIC) {
    n[c] = num((profile as Record<string, ProfileValue>)[c]);
    set(c, n[c]);
  }
  for (const c of ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]) {
    const m = fb.code_maps[c];
    const key = cat((profile as Record<string, ProfileValue>)[c]);
    set(c + "_code", Object.prototype.hasOwnProperty.call(m, key) ? m[key] : -1);
  }
  for (const c of ["State", "Breed1", "Breed2", "Color1"]) {
    const m = fb.freq_maps[c];
    const key = cat((profile as Record<string, ProfileValue>)[c]);
    set(c + "_freq", Object.prototype.hasOwnProperty.call(m, key) ? m[key] : 0);
  }
  const age = cat(profile.AGE_BIN);
  const ai = fb.age_order.indexOf(age);
  set("age_bin_ord", ai >= 0 ? ai : -1);
  const am = fb.freq_maps["AGE_BIN"];
  set("age_bin_freq", Object.prototype.hasOwnProperty.call(am, age) ? am[age] : 0);

  const nameRaw = profile.Name;
  const name = isNA(nameRaw) ? "" : pyStr(nameRaw!);
  const stripped = pyStrip(name);
  set("has_name", pyLen(stripped) > 0 ? 1 : 0);
  set("name_len", pyLen(stripped));
  set("name_words", pySplit(name).length);

  const qty = n.Quantity >= 1 ? n.Quantity : 1;
  set("photo_per_pet", n.PhotoAmt / qty);
  set("video_per_pet", n.VideoAmt / qty);
  set("media_total", n.PhotoAmt + n.VideoAmt);
  set("has_video", n.VideoAmt > 0 ? 1 : 0);
  set("single_photo", n.PhotoAmt <= 1 ? 1 : 0);
  set("log_photo", Math.log1p(n.PhotoAmt));

  const b1 = cat(profile.Breed1);
  const b2 = profile.Breed2;
  const b2s = cat(b2);
  const hasB2 = !isNA(b2) && b2s !== "Missing" && b2s !== "";
  const mixedName = fb.mixed_breeds.includes(b1);
  set("has_breed2", hasB2 ? 1 : 0);
  set("breed1_mixed_or_domestic", mixedName ? 1 : 0);
  set("is_mixed", mixedName || hasB2 ? 1 : 0);
  set("is_purebred", !mixedName && !hasB2 ? 1 : 0);
  const c2 = !isNA(profile.Color2);
  const c3 = !isNA(profile.Color3);
  set("n_colors", 1 + (c2 ? 1 : 0) + (c3 ? 1 : 0));

  const v = n.Vaccinated, d = n.Dewormed, s = n.Sterilized, h = n.Health;
  set("n_care_yes", (v === 1 ? 1 : 0) + (d === 1 ? 1 : 0) + (s === 1 ? 1 : 0));
  set("n_care_unsure", (v === 3 ? 1 : 0) + (d === 3 ? 1 : 0) + (s === 3 ? 1 : 0));
  set("n_care_no", (v === 2 ? 1 : 0) + (d === 2 ? 1 : 0) + (s === 2 ? 1 : 0));
  set("care_complete", v === 1 && d === 1 && s === 1 ? 1 : 0);
  set("healthy", h === 1 ? 1 : 0);
  set("minor_injury", h === 2 ? 1 : 0);
  set("serious_injury", h === 3 ? 1 : 0);

  const fee = n.Fee;
  set("fee_free", fee === 0 ? 1 : 0);
  set("log_fee", Math.log1p(fee));
  set("fee_tier", fee === 0 ? 0 : fee <= 50 ? 1 : fee <= 150 ? 2 : fee <= 300 ? 3 : 4);
  set("fee_per_pet", fee / qty);
  set("is_group", n.Quantity > 1 ? 1 : 0);
  set("log_quantity", Math.log1p(n.Quantity));
  set("gender_mixed_group", n.Gender === 3 ? 1 : 0);

  const draw = profile.Description;
  const dd = isNA(draw) ? "" : pyStr(draw!);
  const lower = pyLower(dd);
  const toks = tokensUnbounded(lower);
  const nWords = toks.length;
  const uniq = new Set(toks).size;
  const chars = isNA(draw) ? NaN : pyLen(pyStr(draw!));
  let letters = 0, upper = 0, digits = 0;
  for (const ch of dd) {
    const cp = ch.codePointAt(0)!;
    if (isAlpha(cp, ch)) letters++;
    if (isUpper(cp, ch)) upper++;
    if (isDigit(cp, ch)) digits++;
  }
  const sents = Math.max(1, dd.split(/[.!?]+/).filter((x) => pyStrip(x) !== "").length);
  set("desc_chars", chars);
  set("desc_words", nWords);
  set("desc_unique_ratio", uniq / Math.max(nWords, 1));
  set("desc_sentences", sents);
  set("desc_avg_word_len", chars / Math.max(nWords, 1));
  set("desc_upper_ratio", upper / Math.max(letters, 1));
  set("desc_digit_ratio", digits / Math.max(chars, 1));
  let ex = 0, qu = 0;
  for (const ch of dd) {
    if (ch === "!") ex++;
    else if (ch === "?") qu++;
  }
  set("desc_exclaim", ex);
  set("desc_question", qu);
  set("desc_has_contact", CONTACT_RE.test(lower) ? 1 : 0);
  set("desc_mentions_fee", FEE_RE.test(lower) ? 1 : 0);
  set("desc_mentions_medical", MED_RE.test(lower) ? 1 : 0);
  set("desc_mentions_urgent", URG_RE.test(lower) ? 1 : 0);
  set("desc_empty", chars <= 3 ? 1 : 0);

  if (fb.use_text ?? true) {
    const vec = tfidfVector(draw, p);
    const scale = fb.svd_scale;
    fb.svd_components.forEach((comp, k) => {
      let acc = 0;
      if (!scale) {
        for (const [j, val] of vec) acc += val * comp[j];
        set("svd_" + k, acc);
      } else {
        let q = 0;
        for (const [j, val] of vec) q += val * comp[j];
        set("svd_" + k, q * scale[k]);
      }
    });
  }
  return f;
}

export function rawScore(art: LongWaitArtifact, x: Float64Array): number {
  const p = prepareModel(art);
  let s = 0;
  for (const t of p.trees) {
    let i = 0;
    while (i >= 0) {
      const val = x[t.F[i]];
      const goLeft = val !== val ? true : val <= t.T[i];
      i = goLeft ? t.L[i] : t.R[i];
    }
    s += t.V[-i - 1];
  }
  return s;
}

export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export function calibrate(calib: LongWaitArtifact["calibration"], raw: number): number {
  if (!calib || calib.method === "none") return sigmoid(raw);
  if (calib.method === "platt") return sigmoid(calib.a! * raw + calib.b!);
  const xs = calib.x!, ys = calib.y!;
  const pr = sigmoid(raw);
  if (pr <= xs[0]) return ys[0];
  if (pr >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= pr) lo = mid;
    else hi = mid;
  }
  if (xs[hi] === xs[lo]) return ys[hi];
  const w = (pr - xs[lo]) / (xs[hi] - xs[lo]);
  return ys[lo] + w * (ys[hi] - ys[lo]);
}

export function predict(art: LongWaitArtifact, profile: PetProfile): Prediction {
  const x = buildFeatures(profile, art);
  const raw = rawScore(art, x);
  return { raw_score: raw, risk_uncalibrated: sigmoid(raw), risk_calibrated: calibrate(art.calibration, raw), features: x };
}

export type RiskTier = "low" | "moderate" | "high" | "critical";
export function riskTier(p: number): RiskTier {
  if (p >= 0.5) return "critical";
  if (p >= 0.35) return "high";
  if (p >= 0.2) return "moderate";
  return "low";
}

// ---------------------------------------------------------------------------------------------
// What-if profile improvement counterfactuals: each candidate is re-scored by the SAME model,
// so the reported risk drop is the exact model delta, not a heuristic.
// ---------------------------------------------------------------------------------------------
export interface WhatIf {
  id: string;
  label: string;
  labelMs: string;
  changes: Partial<PetProfile>;
  risk_before: number;
  risk_after: number;
  delta: number; // negative = risk reduced
}

function descWordCount(d: ProfileValue): number {
  return tokensUnbounded(pyLower(isNA(d) ? "" : String(d))).length;
}

export function whatIfCandidates(profile: PetProfile): { id: string; label: string; labelMs: string; changes: Partial<PetProfile> }[] {
  const out: { id: string; label: string; labelMs: string; changes: Partial<PetProfile> }[] = [];
  const care: [string, string, string][] = [
    ["Vaccinated", "Mark as vaccinated", "Tandakan telah divaksin"],
    ["Dewormed", "Mark as dewormed", "Tandakan telah dinyahcacing"],
    ["Sterilized", "Mark as sterilised", "Tandakan telah dimandulkan"],
  ];
  for (const [k, label, labelMs] of care) {
    if (num((profile as Record<string, ProfileValue>)[k]) !== 1) out.push({ id: k.toLowerCase(), label, labelMs, changes: { [k]: 1 } as Partial<PetProfile> });
  }
  const allCare: Partial<PetProfile> = {};
  for (const [k] of care) if (num((profile as Record<string, ProfileValue>)[k]) !== 1) (allCare as Record<string, ProfileValue>)[k] = 1;
  if (Object.keys(allCare).length >= 2) out.push({ id: "care_all", label: "Complete all vaccination / deworming / sterilisation records", labelMs: "Lengkapkan semua rekod vaksin / nyahcacing / mandul", changes: allCare });

  const photos = num(profile.PhotoAmt);
  const p0 = Number.isNaN(photos) ? 0 : photos;
  if (p0 < 3) out.push({ id: "photos3", label: "Add photos (reach 3 photos)", labelMs: "Tambah foto (capai 3 foto)", changes: { PhotoAmt: 3 } });
  if (p0 < 6) out.push({ id: "photos6", label: "Add photos (reach 6 photos)", labelMs: "Tambah foto (capai 6 foto)", changes: { PhotoAmt: 6 } });
  if (!(num(profile.VideoAmt) > 0)) out.push({ id: "video", label: "Add a short video", labelMs: "Tambah video pendek", changes: { VideoAmt: 1 } });

  const desc = isNA(profile.Description) ? "" : String(profile.Description);
  const wc = descWordCount(desc);
  if (wc < 60) {
    const extra = " Friendly, playful and affectionate companion looking for a loving forever home. Good with people, enjoys playtime and cuddles. Vaccinated and healthy, ready to meet adopters for a visit.";
    out.push({ id: "desc_rich", label: "Write a richer description (temperament, health, routine)", labelMs: "Tulis penerangan lebih lengkap (sifat, kesihatan, rutin)", changes: { Description: (desc + extra).trim() } });
  }
  if (isNA(profile.Name) || pyStrip(String(profile.Name)) === "") {
    out.push({ id: "name", label: "Give the pet a name", labelMs: "Beri nama kepada haiwan", changes: { Name: "Buddy" } });
  }
  return out;
}

export function whatIf(art: LongWaitArtifact, profile: PetProfile): WhatIf[] {
  const before = predict(art, profile).risk_calibrated;
  return whatIfCandidates(profile)
    .map((c) => {
      const after = predict(art, { ...profile, ...c.changes }).risk_calibrated;
      return { ...c, risk_before: before, risk_after: after, delta: after - before };
    })
    .sort((a, b) => a.delta - b.delta);
}

// ---------------------------------------------------------------------------------------------
// Plain-language risk drivers: single-feature substitutions toward a "favourable" reference,
// re-scored by the model (local counterfactual attribution; sums are not additive).
// ---------------------------------------------------------------------------------------------
export interface Driver {
  id: string;
  label: string;
  labelMs: string;
  impact: number; // risk(current) - risk(with favourable value); positive = this factor raises risk
}

export function riskDrivers(art: LongWaitArtifact, profile: PetProfile): Driver[] {
  const base = predict(art, profile).risk_calibrated;
  const cands: { id: string; label: string; labelMs: string; changes: Partial<PetProfile>; applies: boolean }[] = [
    { id: "age", label: "Older age group", labelMs: "Kumpulan umur lebih tua", applies: true, changes: { AGE_BIN: "Quantile 0-12%" } },
    { id: "photos", label: "Few photos", labelMs: "Sedikit foto", applies: !(num(profile.PhotoAmt) >= 6), changes: { PhotoAmt: Math.max(6, Number.isNaN(num(profile.PhotoAmt)) ? 0 : num(profile.PhotoAmt)) } },
    { id: "video", label: "No video", labelMs: "Tiada video", applies: !(num(profile.VideoAmt) > 0), changes: { VideoAmt: 1 } },
    { id: "care", label: "Vaccination / deworming / sterilisation not recorded as done", labelMs: "Vaksin / nyahcacing / mandul tidak direkod siap", applies: !(num(profile.Vaccinated) === 1 && num(profile.Dewormed) === 1 && num(profile.Sterilized) === 1), changes: { Vaccinated: 1, Dewormed: 1, Sterilized: 1 } },
    { id: "health", label: "Health issue recorded", labelMs: "Masalah kesihatan direkod", applies: num(profile.Health) > 1, changes: { Health: 1 } },
    { id: "desc", label: "Short description", labelMs: "Penerangan ringkas", applies: descWordCount(profile.Description) < 60, changes: { Description: ((isNA(profile.Description) ? "" : String(profile.Description)) + " Friendly, playful and affectionate companion looking for a loving forever home. Good with people, enjoys playtime and cuddles. Vaccinated and healthy, ready to meet adopters for a visit.").trim() } },
    { id: "name", label: "No name", labelMs: "Tiada nama", applies: isNA(profile.Name) || pyStrip(String(profile.Name)) === "", changes: { Name: "Buddy" } },
    { id: "fee", label: "Adoption fee", labelMs: "Yuran pengambilan", applies: num(profile.Fee) > 0, changes: { Fee: 0 } },
  ];
  return cands
    .filter((c) => c.applies)
    .map((c) => ({ id: c.id, label: c.label, labelMs: c.labelMs, impact: base - predict(art, { ...profile, ...c.changes }).risk_calibrated }))
    .filter((d) => d.impact > 0.002)
    .sort((a, b) => b.impact - a.impact);
}

// silence unused import warning guards
void isSpace;
