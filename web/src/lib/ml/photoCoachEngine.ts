/**
 * PawPledge Photo Coach - real client-side pixel diagnostics (no upload, 100% private) combined
 * with the honest 12-attribute Pawpularity ridge model (artifacts/photo_coach_model.json).
 *
 * Diagnostics computed on a downscaled copy of the photo (max side 256 px):
 *  - sharpness: variance of the 3x3 Laplacian of luminance (higher = sharper)
 *  - brightness: mean luminance (0-255), plus share of crushed shadows / blown highlights
 *  - contrast: RMS contrast (std of luminance)
 *  - saturation: mean HSV saturation
 *  - framing: share of edge energy (gradient magnitude) located in the central 50% x 50% area
 *  - 64-bit perceptual dHash, mirroring ml/antibot.py dhash_from_gray (9x8 area-average grid)
 *
 * Honesty: on the Pawpularity starter data only the binary "Blur" flag has a statistically
 * significant association with Pawpularity. Canvas diagnostics are therefore presented as
 * technical photo-quality checks; the Pawpularity estimate uses Blur from the sharpness check
 * and optional user checklist answers, imputing unknown attributes with training prevalence.
 */

export interface PixelImage {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array | number[]; // RGBA
}

export interface PhotoDiagnostics {
  width: number;
  height: number;
  sharpness: number;
  brightness: number;
  shadowClip: number;
  highlightClip: number;
  contrast: number;
  saturation: number;
  centerEdgeShare: number;
  dhash: string; // 16 hex chars
  analysisMs: number;
}

export interface PhotoCoachModel {
  attributes: string[];
  intercept: number;
  coefficients: Record<string, number>;
  attribute_prevalence: Record<string, number>;
  coaching_rules: { attribute: string; adjusted_effect: number; ci95_excludes_zero: boolean; direction: string; issue_label: string; tip: string; trigger_when_attribute_equals: number }[];
  target_mean: number;
}

// Thresholds are engineering heuristics for the technical checks (documented in the UI).
export const THRESHOLDS = {
  blurSharpness: 60, // Laplacian variance below this -> flagged blurry
  softSharpness: 150,
  darkBrightness: 60,
  brightBrightness: 205,
  lowContrast: 32,
  lowSaturation: 0.12,
  weakCenterFraming: 0.3,
  analysisMaxSide: 256,
};

export function toGray(img: PixelImage): Float64Array {
  const g = new Float64Array(img.width * img.height);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = 0.299 * img.data[j] + 0.587 * img.data[j + 1] + 0.114 * img.data[j + 2];
  }
  return g;
}

/** Area-average downsample to tw x th (mirrors numpy slicing on linspace edges). */
export function areaResize(gray: Float64Array, w: number, h: number, tw: number, th: number): Float64Array {
  const ys: number[] = [], xs: number[] = [];
  for (let i = 0; i <= th; i++) ys.push(Math.trunc((i * h) / th));
  for (let j = 0; j <= tw; j++) xs.push(Math.trunc((j * w) / tw));
  const out = new Float64Array(tw * th);
  for (let i = 0; i < th; i++) {
    const y0 = ys[i], y1 = Math.max(ys[i] + 1, ys[i + 1]);
    for (let j = 0; j < tw; j++) {
      const x0 = xs[j], x1 = Math.max(xs[j] + 1, xs[j + 1]);
      let s = 0, n = 0;
      for (let y = y0; y < Math.min(y1, h); y++) for (let x = x0; x < Math.min(x1, w); x++) { s += gray[y * w + x]; n++; }
      out[i * tw + j] = n ? s / n : 0;
    }
  }
  return out;
}

/** 64-bit dHash: 9x8 grid, bit = right pixel brighter than left, row-major. Returned as 16 hex chars. */
export function dhashGray(gray: Float64Array, w: number, h: number): string {
  const small = areaResize(gray, w, h, 9, 8);
  let hex = "";
  let nibble = 0, bits = 0;
  for (let i = 0; i < 8; i++) {
    for (let j = 0; j < 8; j++) {
      const b = small[i * 9 + j + 1] > small[i * 9 + j] ? 1 : 0;
      nibble = (nibble << 1) | b;
      bits++;
      if (bits === 4) { hex += nibble.toString(16); nibble = 0; bits = 0; }
    }
  }
  return hex;
}

export function hammingHex(a: string, b: string): number {
  let d = 0;
  for (let i = 0; i < 16; i++) {
    let x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    while (x) { d += x & 1; x >>= 1; }
  }
  return d;
}

export function analyzePixels(img: PixelImage): PhotoDiagnostics {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const w = img.width, h = img.height;
  const gray = toGray(img);
  const n = w * h;
  let sum = 0, sumSq = 0, dark = 0, bright = 0, sat = 0;
  for (let i = 0; i < n; i++) {
    const v = gray[i];
    sum += v; sumSq += v * v;
    if (v < 20) dark++;
    if (v > 240) bright++;
    const r = img.data[i * 4], g = img.data[i * 4 + 1], b = img.data[i * 4 + 2];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sat += mx === 0 ? 0 : (mx - mn) / mx;
  }
  const mean = sum / n;
  const contrast = Math.sqrt(Math.max(0, sumSq / n - mean * mean));

  // Laplacian variance (3x3 kernel), interior pixels
  let lSum = 0, lSq = 0, lN = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w] - 4 * gray[i];
      lSum += lap; lSq += lap * lap; lN++;
    }
  }
  const sharpness = lN ? lSq / lN - (lSum / lN) ** 2 : 0;

  // Edge energy distribution (Sobel magnitude) - centre 50% box vs whole image
  let eAll = 0, eCenter = 0;
  const cx0 = w * 0.25, cx1 = w * 0.75, cy0 = h * 0.25, cy1 = h * 0.75;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = -gray[i - w - 1] - 2 * gray[i - 1] - gray[i + w - 1] + gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1];
      const gy = -gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1] + gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
      const m = Math.hypot(gx, gy);
      eAll += m;
      if (x >= cx0 && x < cx1 && y >= cy0 && y < cy1) eCenter += m;
    }
  }
  const centerEdgeShare = eAll > 0 ? eCenter / eAll : 0;
  const dhash = dhashGray(gray, w, h);
  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    width: w, height: h, sharpness, brightness: mean, shadowClip: dark / n, highlightClip: bright / n,
    contrast, saturation: sat / n, centerEdgeShare, dhash, analysisMs: t1 - t0,
  };
}

/** Browser helper: decode a File/Blob and analyse a downscaled copy. Nothing leaves the device. */
export async function analyzeBlob(blob: Blob): Promise<{ diagnostics: PhotoDiagnostics; previewUrl: string; originalWidth: number; originalHeight: number }> {
  const bmp = await createImageBitmap(blob);
  const scale = Math.min(1, THRESHOLDS.analysisMaxSide / Math.max(bmp.width, bmp.height));
  const w = Math.max(8, Math.round(bmp.width * scale));
  const h = Math.max(8, Math.round(bmp.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h);
  const diagnostics = analyzePixels({ width: w, height: h, data: data.data });
  const previewUrl = URL.createObjectURL(blob);
  const res = { diagnostics, previewUrl, originalWidth: bmp.width, originalHeight: bmp.height };
  bmp.close();
  return res;
}

export type CheckStatus = "good" | "warn" | "bad";
export interface CoachTip {
  id: string;
  status: CheckStatus;
  title: string;
  titleMs: string;
  tip: string;
  tipMs: string;
}

export interface CoachResult {
  diagnostics: PhotoDiagnostics;
  blurFlag: 0 | 1;
  attributes: Record<string, number>;
  pawpularityEstimate: number;
  technicalScore: number; // 0-100 quality of measurable technical properties
  tips: CoachTip[];
}

export function pawpularityScore(model: PhotoCoachModel, attrs: Record<string, number>): number {
  let s = model.intercept;
  for (const a of model.attributes) s += model.coefficients[a] * attrs[a];
  return Math.min(100, Math.max(1, s));
}

export function coach(model: PhotoCoachModel, d: PhotoDiagnostics, checklist: Partial<Record<string, boolean>> = {}): CoachResult {
  const T = THRESHOLDS;
  const blurFlag: 0 | 1 = d.sharpness < T.blurSharpness ? 1 : 0;
  const attributes: Record<string, number> = {};
  for (const a of model.attributes) attributes[a] = model.attribute_prevalence[a];
  attributes["Blur"] = blurFlag;
  // Framing proxy: weak centre detail suggests the pet is not the main subject.
  attributes["Subject Focus"] = d.centerEdgeShare < T.weakCenterFraming ? 1 : 0;
  attributes["Near"] = d.centerEdgeShare < T.weakCenterFraming ? 0 : 1;
  for (const [k, v] of Object.entries(checklist)) {
    if (v !== undefined && model.attributes.includes(k)) attributes[k] = v ? 1 : 0;
  }
  const tips: CoachTip[] = [];
  if (blurFlag) tips.push({ id: "blur", status: "bad", title: "Photo looks blurry", titleMs: "Foto kelihatan kabur", tip: "Retake in good light, hold steady, tap to focus on the pet.", tipMs: "Ambil semula dalam cahaya terang, pegang stabil, ketik untuk fokus pada haiwan." });
  else if (d.sharpness < T.softSharpness) tips.push({ id: "soft", status: "warn", title: "Slightly soft focus", titleMs: "Fokus agak lembut", tip: "A sharper shot reads better as a thumbnail; tap to focus on the face.", tipMs: "Gambar lebih tajam lebih jelas sebagai lakaran kecil; ketik untuk fokus pada muka." });
  else tips.push({ id: "sharp", status: "good", title: "Sharp and in focus", titleMs: "Tajam dan fokus", tip: "Good detail.", tipMs: "Perincian baik." });

  if (d.brightness < T.darkBrightness || d.shadowClip > 0.35) tips.push({ id: "dark", status: "bad", title: "Too dark", titleMs: "Terlalu gelap", tip: "Move near a window or into daylight; avoid flash glare.", tipMs: "Bergerak dekat tingkap atau ke cahaya siang; elakkan silau denyar." });
  else if (d.brightness > T.brightBrightness || d.highlightClip > 0.25) tips.push({ id: "bright", status: "warn", title: "Overexposed", titleMs: "Terlalu terang", tip: "Lower exposure or move out of direct harsh light.", tipMs: "Kurangkan dedahan atau elak cahaya terus yang keras." });
  else tips.push({ id: "exposure", status: "good", title: "Balanced exposure", titleMs: "Dedahan seimbang", tip: "Brightness is in a comfortable range.", tipMs: "Kecerahan dalam julat yang selesa." });

  if (d.contrast < T.lowContrast) tips.push({ id: "contrast", status: "warn", title: "Low contrast / flat lighting", titleMs: "Kontras rendah / cahaya rata", tip: "Use a plainer background or side light so the pet stands out.", tipMs: "Guna latar lebih ringkas atau cahaya sisi supaya haiwan lebih menonjol." });
  if (d.centerEdgeShare < T.weakCenterFraming) tips.push({ id: "framing", status: "warn", title: "Detail sits near the edges", titleMs: "Perincian tertumpu di tepi", tip: "Crop so the pet fills most of the frame (centre).", tipMs: "Pangkas supaya haiwan memenuhi kebanyakan bingkai (tengah)." });
  if (Math.min(d.width, d.height) < 64) tips.push({ id: "small", status: "warn", title: "Very small image", titleMs: "Imej sangat kecil", tip: "Upload a higher-resolution photo.", tipMs: "Muat naik foto beresolusi lebih tinggi." });

  // Technical score: weighted measurable properties, independent of the Pawpularity model.
  const sharpS = Math.min(1, Math.log1p(d.sharpness) / Math.log1p(600));
  const expS = 1 - Math.min(1, Math.abs(d.brightness - 128) / 128);
  const conS = Math.min(1, d.contrast / 64);
  const frameS = Math.min(1, d.centerEdgeShare / 0.5);
  const technicalScore = Math.round(100 * (0.4 * sharpS + 0.25 * expS + 0.15 * conS + 0.2 * frameS));

  return { diagnostics: d, blurFlag, attributes, pawpularityEstimate: pawpularityScore(model, attributes), technicalScore, tips };
}
