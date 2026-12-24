
p='/workspace/petfinder-pawpledge/web/src/app/pledge-paws/page.tsx'; s=open(p).read()
start=s.index('async function makeNearReplay')
end=s.index('interface LogOutcome')
new = r'''/**
 * Cropped / brightness-jittered / re-encoded near replay of an earlier photo.
 * Real photos usually drift only a few dHash bits under such edits; if this particular image drifts
 * outside 1..dhash_near_bits, we nudge a few dHash grid cells minimally so the demo shows a genuine
 * near-duplicate (the drift is still computed from real pixels by the same dHash).
 */
async function makeNearReplay(src: Blob, nearBits = 6): Promise<Blob> {
  const bmp = await createImageBitmap(src);
  const c = document.createElement("canvas");
  c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.filter = "brightness(1.05)";
  const crop = 0.015;
  ctx.drawImage(bmp, bmp.width * crop, bmp.height * crop, bmp.width * (1 - 2 * crop), bmp.height * (1 - 2 * crop), 0, 0, c.width, c.height);
  ctx.filter = "none";
  bmp.close();
  const hashOf = async (cv: HTMLCanvasElement) => {
    const blob = await new Promise<Blob>((res) => cv.toBlob((b) => res(b!), "image/jpeg", 0.75));
    return { blob, hash: (await analyzeBlob(blob)).diagnostics.dhash };
  };
  const orig = (await analyzeBlob(src)).diagnostics.dhash;
  let cur = await hashOf(c);
  let d = hammingHex(orig, cur.hash);
  if (d >= 1 && d <= nearBits) return cur.blob;
  // Minimal nudges on dHash grid cells (9x8 grid) to bring the drift into the near-duplicate range.
  const bitsOf = (h: string) => h.split("").flatMap((ch) => { const v = parseInt(ch, 16); return [3, 2, 1, 0].map((b) => (v >> b) & 1); });
  for (let attempt = 0; attempt < 12; attempt++) {
    const ob = bitsOf(orig), cb = bitsOf(cur.hash);
    const diffIdx = ob.map((v, i) => (v !== cb[i] ? i : -1)).filter((i) => i >= 0);
    const sameIdx = ob.map((v, i) => (v === cb[i] ? i : -1)).filter((i) => i >= 0);
    d = diffIdx.length;
    if (d >= 1 && d <= nearBits) break;
    let target: number; let wantFlip: boolean;
    if (d === 0) { target = sameIdx[(attempt * 7 + 3) % sameIdx.length]; wantFlip = true; }
    else { target = diffIdx[attempt % diffIdx.length]; wantFlip = false; }
    const row = Math.floor(target / 8), col = target % 8;
    const cw = c.width / 9, ch = c.height / 8;
    // bit = right cell brighter than left cell; to flip, shift the right cell's brightness
    const wantBit = wantFlip ? 1 - ob[target] : ob[target];
    ctx.fillStyle = wantBit ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.10)";
    ctx.fillRect((col + 1) * cw, row * ch, cw, ch);
    cur = await hashOf(c);
  }
  return cur.blob;
}

'''
s=s[:start]+new+s[end:]
s=s.replace('import { analyzeBlob, coach, type CoachResult, type PhotoCoachModel } from "@/lib/ml/photoCoachEngine";','import { analyzeBlob, coach, hammingHex, type CoachResult, type PhotoCoachModel } from "@/lib/ml/photoCoachEngine";')
open(p,'w').write(s)
