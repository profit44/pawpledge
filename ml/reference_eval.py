"""Pure-Python (standard library only) reference evaluator for the PawPledge long-wait model.

Phase 2's browser TypeScript engine must reproduce this file's logic. It mirrors:
  * pandas / numpy semantics used in ml/features.py (incl. banker's rounding-free float ops),
  * scikit-learn TfidfVectorizer(strip_accents='unicode', lowercase, token_pattern='(?u)\\b[a-z]{2,}\\b',
    ngram_range=(1,2), sublinear_tf=True, norm='l2') + TruncatedSVD.transform,
  * LightGBM numeric splits (<=, NaN -> default_left) stored in flat arrays,
  * isotonic (linear interpolation, clipped) or Platt calibration.

Usage: python reference_eval.py artifacts/long_wait_model.json input_profiles.json
"""
from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from typing import Any, Dict, List

RAW_NUMERIC = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
               "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
TOKEN_RE = re.compile(r"(?u)\b[a-z]{2,}\b")
PY_TOKEN_RE = re.compile(r"[a-z]{2,}")
SENT_SPLIT_RE = re.compile(r"[.!?]+")
WS_RE = re.compile(r"[\s\x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+")
CONTACT_RE = re.compile(r"\d{3}[- ]?\d{3,4}|whatsapp|call|contact|sms")
FEE_RE = re.compile(r"fee|rm\s?\d|donation")
MED_RE = re.compile(r"vaccin|deworm|steril|neuter|spay|vet|medical|sick|injur|wound|disab|blind|special")
URG_RE = re.compile(r"urgent|asap|immediate|forever home|please adopt")


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _cat(v) -> str:
    return "Missing" if _isna(v) else str(v)


def _num(v) -> float:
    return float("nan") if _isna(v) else float(v)


def _strip_accents_unicode(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn")


def _py_split(s: str) -> List[str]:
    # Python str.split() without arguments splits on Unicode whitespace runs
    return [t for t in WS_RE.split(s) if t != ""]


def _pd_len(v) -> float:
    # pandas .str.len() on a column where missing became NaN -> NaN
    return float("nan") if _isna(v) else float(len(str(v)))


def tfidf_vector(desc, tf: Dict[str, Any]) -> Dict[int, float]:
    vocab = tf["_vocab"]
    idf = tf["idf"]
    s = "" if _isna(desc) else str(desc)
    s = _strip_accents_unicode(s).lower()
    toks = TOKEN_RE.findall(s)
    counts: Dict[int, float] = {}
    for t in toks:
        j = vocab.get(t)
        if j is not None:
            counts[j] = counts.get(j, 0.0) + 1.0
    for a, b in zip(toks[:-1], toks[1:]):
        j = vocab.get(a + " " + b)
        if j is not None:
            counts[j] = counts.get(j, 0.0) + 1.0
    vec = {}
    for j, c in counts.items():
        v = (1.0 + math.log(c)) * idf[j]
        vec[j] = v
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        for j in vec:
            vec[j] /= norm
    return vec


def build_features(p: Dict[str, Any], art: Dict[str, Any]) -> List[float]:
    fb = art["feature_builder"]
    f: Dict[str, float] = {}
    num = {c: _num(p.get(c)) for c in RAW_NUMERIC}
    for c in RAW_NUMERIC:
        f[c] = num[c]
    for c in ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]:
        f[c + "_code"] = float(fb["code_maps"][c].get(_cat(p.get(c)), -1))
    for c in ["State", "Breed1", "Breed2", "Color1"]:
        f[c + "_freq"] = float(fb["freq_maps"][c].get(_cat(p.get(c)), 0.0))
    age = _cat(p.get("AGE_BIN"))
    f["age_bin_ord"] = float(fb["age_order"].index(age)) if age in fb["age_order"] else -1.0
    f["age_bin_freq"] = float(fb["freq_maps"]["AGE_BIN"].get(age, 0.0))
    name_raw = p.get("Name")
    name = "" if _isna(name_raw) else str(name_raw)
    stripped = name.strip()
    f["has_name"] = 1.0 if len(stripped) > 0 else 0.0
    f["name_len"] = float(len(stripped))
    # pandas: name.str.split().str.len().fillna(0) -- NaN name stays NaN -> 0; whitespace-only -> 0
    f["name_words"] = float(len(_py_split(name)))
    qty = num["Quantity"] if num["Quantity"] >= 1 else 1.0
    f["photo_per_pet"] = num["PhotoAmt"] / qty
    f["video_per_pet"] = num["VideoAmt"] / qty
    f["media_total"] = num["PhotoAmt"] + num["VideoAmt"]
    f["has_video"] = 1.0 if num["VideoAmt"] > 0 else 0.0
    f["single_photo"] = 1.0 if num["PhotoAmt"] <= 1 else 0.0
    f["log_photo"] = math.log1p(num["PhotoAmt"])
    b1 = _cat(p.get("Breed1"))
    b2 = p.get("Breed2")
    b2s = _cat(b2)
    has_b2 = (not _isna(b2)) and b2s != "Missing" and b2s != ""
    mixed_name = b1 in fb["mixed_breeds"]
    f["has_breed2"] = 1.0 if has_b2 else 0.0
    f["breed1_mixed_or_domestic"] = 1.0 if mixed_name else 0.0
    f["is_mixed"] = 1.0 if (mixed_name or has_b2) else 0.0
    f["is_purebred"] = 1.0 if (not mixed_name and not has_b2) else 0.0
    c2 = not _isna(p.get("Color2"))
    c3 = not _isna(p.get("Color3"))
    f["n_colors"] = float(1 + int(c2) + int(c3))
    v, d, s, h = num["Vaccinated"], num["Dewormed"], num["Sterilized"], num["Health"]
    f["n_care_yes"] = float(int(v == 1) + int(d == 1) + int(s == 1))
    f["n_care_unsure"] = float(int(v == 3) + int(d == 3) + int(s == 3))
    f["n_care_no"] = float(int(v == 2) + int(d == 2) + int(s == 2))
    f["care_complete"] = 1.0 if (v == 1 and d == 1 and s == 1) else 0.0
    f["healthy"] = 1.0 if h == 1 else 0.0
    f["minor_injury"] = 1.0 if h == 2 else 0.0
    f["serious_injury"] = 1.0 if h == 3 else 0.0
    fee = num["Fee"]
    f["fee_free"] = 1.0 if fee == 0 else 0.0
    f["log_fee"] = math.log1p(fee)
    f["fee_tier"] = 0.0 if fee == 0 else 1.0 if fee <= 50 else 2.0 if fee <= 150 else 3.0 if fee <= 300 else 4.0
    f["fee_per_pet"] = fee / qty
    f["is_group"] = 1.0 if num["Quantity"] > 1 else 0.0
    f["log_quantity"] = math.log1p(num["Quantity"])
    f["gender_mixed_group"] = 1.0 if num["Gender"] == 3 else 0.0
    # text stats (pandas semantics: NaN description propagates to NaN for len-based stats)
    draw = p.get("Description")
    d_isna = False  # features.py fills missing descriptions with "" before computing stats
    dd = "" if _isna(draw) else str(draw)
    lower = dd.lower()
    toks = PY_TOKEN_RE.findall(lower)
    n_words = float(len(toks))
    uniq = float(len(set(toks)))
    chars = _pd_len(draw)
    letters = float(sum(ch.isalpha() for ch in dd))
    upper = float(sum(ch.isupper() for ch in dd))
    digits = float(sum(ch.isdigit() for ch in dd))
    sents = float(max(1, len([x for x in SENT_SPLIT_RE.split(dd) if x.strip()])))
    nan = float("nan")
    f["desc_chars"] = chars
    f["desc_words"] = nan if d_isna else n_words
    f["desc_unique_ratio"] = nan if d_isna else uniq / max(n_words, 1.0)
    f["desc_sentences"] = nan if d_isna else sents
    f["desc_avg_word_len"] = nan if d_isna else chars / max(n_words, 1.0)
    f["desc_upper_ratio"] = nan if d_isna else upper / max(letters, 1.0)
    f["desc_digit_ratio"] = nan if d_isna else digits / max(chars, 1.0)
    f["desc_exclaim"] = nan if d_isna else float(dd.count("!"))
    f["desc_question"] = nan if d_isna else float(dd.count("?"))
    f["desc_has_contact"] = nan if d_isna else (1.0 if CONTACT_RE.search(lower) else 0.0)
    f["desc_mentions_fee"] = nan if d_isna else (1.0 if FEE_RE.search(lower) else 0.0)
    f["desc_mentions_medical"] = nan if d_isna else (1.0 if MED_RE.search(lower) else 0.0)
    f["desc_mentions_urgent"] = nan if d_isna else (1.0 if URG_RE.search(lower) else 0.0)
    f["desc_empty"] = nan if d_isna else (1.0 if chars <= 3 else 0.0)
    if fb.get("use_text", True):
        tf = fb["tfidf"]
        if "_vocab" not in tf:
            tf["_vocab"] = {t: i for i, t in enumerate(tf["terms"])}
        vec = tfidf_vector(draw, tf)
        svd = fb["svd_components"]
        scale = fb.get("svd_scale")
        for k, comp in enumerate(svd):
            acc = 0.0
            if scale is None:
                for j, val in vec.items():
                    acc += val * comp[j]
            else:
                q = 0.0
                for j, val in vec.items():
                    q += val * comp[j]
                acc = q * scale[k]
            f[f"svd_{k}"] = acc
    return [f[name] for name in art["feature_order"]]


def raw_score(model: Dict[str, Any], x: List[float]) -> float:
    s = 0.0
    if model.get("format") == "flat":
        for F, T, L, R, V in model["trees"]:
            i = 0
            while i >= 0:
                val = x[F[i]]
                if val != val:
                    go_left = True
                else:
                    go_left = val <= T[i]
                i = L[i] if go_left else R[i]
            s += V[-i - 1]
        return s
    for t in model["trees"]:
        node = t
        while not isinstance(node, float):
            val = x[node[0]]
            if val != val:
                go_left = (node[4] if len(node) > 4 else 1) == 1
            else:
                go_left = val <= node[1]
            node = node[2] if go_left else node[3]
        s += node
    return s


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def calibrate(calib, raw: float) -> float:
    if calib is None or calib.get("method") == "none":
        return sigmoid(raw)
    if calib["method"] == "platt":
        return sigmoid(calib["a"] * raw + calib["b"])
    xs, ys = calib["x"], calib["y"]
    pr = sigmoid(raw)
    if pr <= xs[0]:
        return ys[0]
    if pr >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= pr:
            lo = mid
        else:
            hi = mid
    if xs[hi] == xs[lo]:
        return ys[hi]
    w = (pr - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + w * (ys[hi] - ys[lo])


def predict(art: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, float]:
    x = build_features(profile, art)
    raw = raw_score(art["model"], x)
    return {"raw_score": raw, "risk_uncalibrated": sigmoid(raw),
            "risk_calibrated": calibrate(art.get("calibration"), raw), "features": x}


if __name__ == "__main__":
    art = json.load(open(sys.argv[1]))
    profiles = json.load(open(sys.argv[2]))
    if isinstance(profiles, dict):
        profiles = profiles.get("inputs") or profiles.get("samples")
    for p in profiles:
        r = predict(art, p)
        print(json.dumps({k: r[k] for k in ["raw_score", "risk_uncalibrated", "risk_calibrated"]}))
