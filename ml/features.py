"""Leak-free feature engineering for the PawPledge long-wait risk model.

Every statistic that depends on data (category vocabularies, frequency maps,
TF-IDF vocabulary/IDF, SVD components) is learned in ``FeatureBuilder.fit`` and
applied in ``transform``.  In cross-validation ``fit`` only ever sees the
training fold.
"""
from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

SPEED_MAP = {
    "Same Day": 0,
    "1-7 Days": 1,
    "8-30 Days": 2,
    "31-90 Days": 3,
    "Not adopted in 100 days": 4,
}
AGE_ORDER = [
    "Quantile 0-12%", "Quantile 12-25%", "Quantile 25-38%", "Quantile 38-50%",
    "Quantile 50-62%", "Quantile 62-75%", "Quantile 75-88%", "Quantile 88-100%",
]
AGE_LABEL = {
    "Quantile 0-12%": "Age Q0-12% (youngest)", "Quantile 12-25%": "Age Q12-25%",
    "Quantile 25-38%": "Age Q25-38%", "Quantile 38-50%": "Age Q38-50%",
    "Quantile 50-62%": "Age Q50-62%", "Quantile 62-75%": "Age Q62-75%",
    "Quantile 75-88%": "Age Q75-88%", "Quantile 88-100%": "Age Q88-100% (oldest)",
}
MIXED_BREEDS = {"Mixed Breed", "Domestic Short Hair", "Domestic Medium Hair", "Domestic Long Hair"}

RAW_NUMERIC = [
    "Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
    "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt",
]
RAW_CATEGORICAL = ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "AGE_BIN"]

TOKEN_RE = re.compile(r"[a-z]{2,}")
SENT_RE = re.compile(r"[.!?]+")


def load_adoption(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.copy()
    df["speed"] = df["AdoptionSpeed"].astype(str).map(SPEED_MAP).astype(int)
    df["long_wait"] = (df["speed"] == 4).astype(int)
    return df


def _s(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), "Missing").astype(str)


def base_tabular(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline tabular features: raw attributes + string categoricals + description length."""
    X = pd.DataFrame(index=df.index)
    for c in RAW_NUMERIC:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in RAW_CATEGORICAL:
        X[c] = _s(df[c])
    desc = df["Description"].fillna("").astype(str)
    X["desc_len"] = desc.str.len().astype(float)
    X["desc_words"] = desc.str.split().str.len().astype(float)
    X["has_name"] = (df["Name"].fillna("").astype(str).str.strip().str.len() > 0).astype(float)
    return X


class OrdinalEncoderTrainOnly:
    """Maps categories to integer codes learned on the training fold; unseen -> -1."""

    def __init__(self, cols: List[str]):
        self.cols = cols
        self.maps: Dict[str, Dict[str, int]] = {}

    def fit(self, X: pd.DataFrame):
        for c in self.cols:
            vals = sorted(set(_s(X[c]).tolist()))
            self.maps[c] = {v: i for i, v in enumerate(vals)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.cols:
            out[c] = _s(X[c]).map(self.maps[c]).fillna(-1).astype(float)
        return out


def _text_stats(desc: pd.Series) -> Dict[str, np.ndarray]:
    d = desc.fillna("").astype(str)
    lower = d.str.lower()
    toks = lower.map(lambda t: TOKEN_RE.findall(t))
    n_words = toks.map(len).astype(float)
    uniq = toks.map(lambda t: len(set(t))).astype(float)
    chars = d.str.len().astype(float)
    letters = d.map(lambda t: sum(ch.isalpha() for ch in t)).astype(float)
    upper = d.map(lambda t: sum(ch.isupper() for ch in t)).astype(float)
    digits = d.map(lambda t: sum(ch.isdigit() for ch in t)).astype(float)
    sents = d.map(lambda t: max(1, len([s for s in SENT_RE.split(t) if s.strip()]))).astype(float)
    contact = r"\d{3}[- ]?\d{3,4}|whatsapp|call|contact|sms"
    fee = r"fee|rm\s?\d|donation"
    med = r"vaccin|deworm|steril|neuter|spay|vet|medical|sick|injur|wound|disab|blind|special"
    urg = r"urgent|asap|immediate|forever home|please adopt"
    return {
        "desc_chars": chars.values,
        "desc_words": n_words.values,
        "desc_unique_ratio": (uniq / n_words.clip(lower=1)).values,
        "desc_sentences": sents.values,
        "desc_avg_word_len": (chars / n_words.clip(lower=1)).values,
        "desc_upper_ratio": (upper / letters.clip(lower=1)).values,
        "desc_digit_ratio": (digits / chars.clip(lower=1)).values,
        "desc_exclaim": d.str.count("!").astype(float).values,
        "desc_question": d.str.count("\\?").astype(float).values,
        "desc_has_contact": lower.str.contains(contact, regex=True).astype(float).values,
        "desc_mentions_fee": lower.str.contains(fee, regex=True).astype(float).values,
        "desc_mentions_medical": lower.str.contains(med, regex=True).astype(float).values,
        "desc_mentions_urgent": lower.str.contains(urg, regex=True).astype(float).values,
        "desc_empty": (chars <= 3).astype(float).values,
    }


class FeatureBuilder:
    """Domain features + fold-fitted encodings + TF-IDF/SVD text components."""

    def __init__(self, n_svd: int = 48, max_features: int = 6000, use_text: bool = True, seed: int = 42,
                 svd_bits: int | None = None):
        self.n_svd = n_svd
        self.max_features = max_features
        self.use_text = use_text
        self.seed = seed
        self.svd_bits = svd_bits

    def _freq(self, col: str, values: pd.Series) -> np.ndarray:
        m = self.freq_maps_[col]
        return _s(values).map(m).fillna(0.0).astype(float).values

    def _code(self, col: str, values: pd.Series) -> np.ndarray:
        m = self.code_maps_[col]
        return _s(values).map(m).fillna(-1).astype(float).values

    def fit(self, df: pd.DataFrame):
        n = len(df)
        self.freq_maps_ = {}
        for c in ["State", "Breed1", "Breed2", "Color1", "Color2", "Color3", "AGE_BIN"]:
            vc = _s(df[c]).value_counts()
            self.freq_maps_[c] = (vc / n).astype(float).to_dict()
        self.code_maps_ = {}
        for c in ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]:
            vals = sorted(set(_s(df[c]).tolist()))
            self.code_maps_[c] = {v: i for i, v in enumerate(vals)}
        if self.use_text:
            self.tfidf_ = TfidfVectorizer(
                lowercase=True, token_pattern=r"(?u)\b[a-z]{2,}\b", ngram_range=(1, 2),
                min_df=3, max_features=self.max_features, sublinear_tf=True, strip_accents="unicode",
            )
            T = self.tfidf_.fit_transform(df["Description"].fillna("").astype(str))
            k = min(self.n_svd, T.shape[1] - 1)
            self.svd_ = TruncatedSVD(n_components=k, random_state=self.seed)
            self.svd_.fit(T)
            self.svd_q_ = None
            self.svd_scale_ = None
            if self.svd_bits:
                # symmetric per-component integer quantization; the dequantized matrix is what the
                # model is trained on AND what the browser evaluates, so both agree exactly.
                comp = self.svd_.components_
                lim = 2 ** (self.svd_bits - 1) - 1
                scales = np.abs(comp).max(axis=1) / lim
                scales = np.array([float(f"{v:.6g}") for v in scales])
                q = np.round(comp / scales[:, None])
                self.svd_q_ = q.astype(int)
                self.svd_scale_ = scales
                self.svd_.components_ = q * scales[:, None]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        num = {c: pd.to_numeric(df[c], errors="coerce").astype(float) for c in RAW_NUMERIC}
        for c in RAW_NUMERIC:
            X[c] = num[c].values
        for c in ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State"]:
            X[c + "_code"] = self._code(c, df[c])
        for c in ["State", "Breed1", "Breed2", "Color1"]:
            X[c + "_freq"] = self._freq(c, df[c])
        age = _s(df["AGE_BIN"])
        X["age_bin_ord"] = age.map({a: i for i, a in enumerate(AGE_ORDER)}).fillna(-1).astype(float).values
        X["age_bin_freq"] = self._freq("AGE_BIN", df["AGE_BIN"])
        name = df["Name"].fillna("").astype(str).str.strip()
        X["has_name"] = (name.str.len() > 0).astype(float).values
        X["name_len"] = name.str.len().astype(float).values
        X["name_words"] = name.str.split().str.len().fillna(0).astype(float).values
        qty = num["Quantity"].clip(lower=1)
        X["photo_per_pet"] = (num["PhotoAmt"] / qty).values
        X["video_per_pet"] = (num["VideoAmt"] / qty).values
        X["media_total"] = (num["PhotoAmt"] + num["VideoAmt"]).values
        X["has_video"] = (num["VideoAmt"] > 0).astype(float).values
        X["single_photo"] = (num["PhotoAmt"] <= 1).astype(float).values
        X["log_photo"] = np.log1p(num["PhotoAmt"]).values
        b1 = _s(df["Breed1"])
        b2s = _s(df["Breed2"])
        has_b2 = df["Breed2"].notna() & (b2s != "Missing") & (b2s != "")
        mixed_name = b1.isin(MIXED_BREEDS)
        X["has_breed2"] = has_b2.astype(float).values
        X["breed1_mixed_or_domestic"] = mixed_name.astype(float).values
        X["is_mixed"] = (mixed_name | has_b2).astype(float).values
        X["is_purebred"] = (~mixed_name & ~has_b2).astype(float).values
        c2 = df["Color2"].notna()
        c3 = df["Color3"].notna()
        X["n_colors"] = (1 + c2.astype(int) + c3.astype(int)).astype(float).values
        v, d, s, h = num["Vaccinated"], num["Dewormed"], num["Sterilized"], num["Health"]
        X["n_care_yes"] = ((v == 1).astype(int) + (d == 1).astype(int) + (s == 1).astype(int)).astype(float).values
        X["n_care_unsure"] = ((v == 3).astype(int) + (d == 3).astype(int) + (s == 3).astype(int)).astype(float).values
        X["n_care_no"] = ((v == 2).astype(int) + (d == 2).astype(int) + (s == 2).astype(int)).astype(float).values
        X["care_complete"] = ((v == 1) & (d == 1) & (s == 1)).astype(float).values
        X["healthy"] = (h == 1).astype(float).values
        X["minor_injury"] = (h == 2).astype(float).values
        X["serious_injury"] = (h == 3).astype(float).values
        fee = num["Fee"]
        X["fee_free"] = (fee == 0).astype(float).values
        X["log_fee"] = np.log1p(fee).values
        X["fee_tier"] = np.select([fee == 0, fee <= 50, fee <= 150, fee <= 300], [0, 1, 2, 3], default=4).astype(float)
        X["fee_per_pet"] = (fee / qty).values
        X["is_group"] = (num["Quantity"] > 1).astype(float).values
        X["log_quantity"] = np.log1p(num["Quantity"]).values
        X["gender_mixed_group"] = (num["Gender"] == 3).astype(float).values
        for k, v_ in _text_stats(df["Description"]).items():
            X[k] = v_
        if self.use_text:
            T = self.tfidf_.transform(df["Description"].fillna("").astype(str))
            S = self.svd_.transform(T)
            for j in range(S.shape[1]):
                X[f"svd_{j}"] = S[:, j]
        return X.astype(float)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def export(self) -> dict:
        out = {
            "freq_maps": self.freq_maps_,
            "code_maps": self.code_maps_,
            "age_order": AGE_ORDER,
            "mixed_breeds": sorted(MIXED_BREEDS),
            "use_text": self.use_text,
        }
        if self.use_text:
            vocab = self.tfidf_.vocabulary_
            terms = [None] * len(vocab)
            for t, i in vocab.items():
                terms[i] = t
            out["tfidf"] = {
                "terms": terms,
                "idf": [round(float(x), 6) for x in self.tfidf_.idf_],
                "ngram_max": 2,
                "sublinear_tf": True,
                "norm": "l2",
            }
            if self.svd_bits:
                out["svd_components"] = [[int(x) for x in row] for row in self.svd_q_]
                out["svd_scale"] = [float(x) for x in self.svd_scale_]
                out["svd_bits"] = self.svd_bits
            else:
                out["svd_components"] = [[float(x) for x in row] for row in self.svd_.components_]
        return out
