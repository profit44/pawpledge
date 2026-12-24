/**
 * Python 3.13 (Unicode 15.1) semantics for the string operations used by ml/reference_eval.py.
 * Browsers ship newer Unicode tables, so we start from JS Unicode properties and apply a compact
 * delta (pyUnicodeDelta.json, ~6 KB) listing code points where JS and Python disagree.
 */
import delta from "./pyUnicodeDelta.json";

type Ranges = Array<[number, number]>;

function parseRanges(s: string): Ranges {
  if (!s) return [];
  return s.split(",").map((part) => {
    const [a, b] = part.split("-");
    const lo = parseInt(a, 16);
    return [lo, b ? parseInt(b, 16) : lo] as [number, number];
  });
}

function inRanges(cp: number, rs: Ranges): boolean {
  let lo = 0;
  let hi = rs.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (cp < rs[mid][0]) hi = mid - 1;
    else if (cp > rs[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

function parseMap(s: string): Map<number, string> {
  const m = new Map<number, string>();
  if (!s) return m;
  for (const part of s.split(";")) {
    if (!part) continue;
    const i = part.indexOf(">");
    m.set(parseInt(part.slice(0, i), 16), part.slice(i + 1));
  }
  return m;
}

const D = delta as Record<string, string>;
const wordAdd = parseRanges(D.word_add);
const wordRem = parseRanges(D.word_rem);
const mnAdd = parseRanges(D.mn_add);
const mnRem = parseRanges(D.mn_rem);
const alphaAdd = parseRanges(D.alpha_add);
const alphaRem = parseRanges(D.alpha_rem);
const upperAdd = parseRanges(D.upper_add);
const upperRem = parseRanges(D.upper_rem);
const digitAdd = parseRanges(D.digit_add);
const digitRem = parseRanges(D.digit_rem);
const spaceAdd = parseRanges(D.space_add);
const spaceRem = parseRanges(D.space_rem);
const lowerDiff = parseMap(D.lower_diff);
const nfkdDiff = parseMap(D.nfkd_diff);

const RE_WORD = /[\p{L}\p{N}_]/u;
const RE_MN = /\p{Mn}/u;
const RE_ALPHA = /\p{L}/u;
const RE_UPPER = /[\p{Lu}\p{Lt}]/u;
const RE_DIGIT = /\p{Nd}/u;
const RE_SPACE = /^\s$/u;

export function isWord(cp: number, c: string): boolean {
  if (inRanges(cp, wordAdd)) return true;
  if (inRanges(cp, wordRem)) return false;
  return RE_WORD.test(c);
}
export function isMn(cp: number, c: string): boolean {
  if (inRanges(cp, mnAdd)) return true;
  if (inRanges(cp, mnRem)) return false;
  return RE_MN.test(c);
}
export function isAlpha(cp: number, c: string): boolean {
  if (inRanges(cp, alphaAdd)) return true;
  if (inRanges(cp, alphaRem)) return false;
  return RE_ALPHA.test(c);
}
export function isUpper(cp: number, c: string): boolean {
  if (inRanges(cp, upperAdd)) return true;
  if (inRanges(cp, upperRem)) return false;
  return RE_UPPER.test(c);
}
export function isDigit(cp: number, c: string): boolean {
  if (inRanges(cp, digitAdd)) return true;
  if (inRanges(cp, digitRem)) return false;
  return RE_DIGIT.test(c);
}
export function isSpace(cp: number, c: string): boolean {
  if (inRanges(cp, spaceAdd)) return true;
  if (inRanges(cp, spaceRem)) return false;
  return RE_SPACE.test(c);
}

export function pyLower(s: string): string {
  let out = "";
  for (const c of s) {
    const cp = c.codePointAt(0)!;
    const d = lowerDiff.get(cp);
    out += d !== undefined ? d : c.toLowerCase();
  }
  return out;
}

export function pyStripAccentsUnicode(s: string): string {
  let nfkd = "";
  for (const c of s) {
    const d = nfkdDiff.get(c.codePointAt(0)!);
    nfkd += d !== undefined ? d : c.normalize("NFKD");
  }
  let out = "";
  for (const c of nfkd) {
    if (!isMn(c.codePointAt(0)!, c)) out += c;
  }
  return out;
}

export function pyStrip(s: string): string {
  const cps = Array.from(s);
  let i = 0;
  let j = cps.length;
  while (i < j && isSpace(cps[i].codePointAt(0)!, cps[i])) i++;
  while (j > i && isSpace(cps[j - 1].codePointAt(0)!, cps[j - 1])) j--;
  return cps.slice(i, j).join("");
}

/** Python str.split() with no arguments: split on runs of Unicode whitespace. */
export function pySplit(s: string): string[] {
  const out: string[] = [];
  let cur = "";
  for (const c of s) {
    if (isSpace(c.codePointAt(0)!, c)) {
      if (cur) out.push(cur);
      cur = "";
    } else cur += c;
  }
  if (cur) out.push(cur);
  return out;
}

/** Python len(str): number of code points. */
export function pyLen(s: string): number {
  let n = 0;
  for (const ch of s) { if (ch) n++; }
  return n;
}
