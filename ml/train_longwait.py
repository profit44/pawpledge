"""Model 1 - Calibrated Long-Wait Risk Model (AdoptionSpeed == 4, not adopted within 100 days).

Strict leak-free 5-fold Stratified CV.  Every encoder / vectorizer / SVD / calibrator is
fitted on training data of the fold only.  Calibration uses inner 3-fold OOF predictions
on the outer training fold, and the calibration method (Platt vs Isotonic) is chosen on
those inner OOF predictions only.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (AGE_LABEL, RAW_CATEGORICAL, FeatureBuilder, OrdinalEncoderTrainOnly,  # noqa: E402
                      base_tabular, load_adoption)
from lgbm_export import export_booster, flatten_trees  # noqa: E402

SEED = 42
N_SPLITS = 5
LGB_TAB = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=30,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
               random_state=SEED, verbose=-1, n_jobs=4)
# Compact browser export configuration (selected by ml/compact_experiment.py under the same CV):
# 8-bit per-component SVD quantization + fixed 400 boosting rounds (no early stopping).
# Polish pass: 63 leaves / min_child_samples 60 raised 5-fold ROC AUC from 0.7989 to ~0.8043
# (lift@10% 2.64x -> ~2.72x) on both CV seeds while the cold first-visit transfer stays <= 850 KB.
LGB_UP = dict(n_estimators=400, learning_rate=0.025, num_leaves=63, min_child_samples=60,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
              random_state=SEED, verbose=-1, n_jobs=4)
SVD_DIM = 48
TFIDF_MAX = 6000
SVD_BITS = 8


def new_fb():
    return FeatureBuilder(SVD_DIM, TFIDF_MAX, True, SEED, svd_bits=SVD_BITS)


def fit_lgb_fixed(Xtr, ytr):
    return lgb.LGBMClassifier(**LGB_UP).fit(Xtr, ytr)


def lift_at(y, p, frac):
    n = len(y)
    k = int(round(n * frac))
    order = np.argsort(-np.asarray(p), kind="mergesort")[:k]
    rate = float(np.asarray(y)[order].mean())
    return rate, rate / float(np.mean(y)), k


def metric_block(y, p) -> Dict[str, float]:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    r10, l10, _ = lift_at(y, p, 0.10)
    r20, l20, _ = lift_at(y, p, 0.20)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "top10_rate": r10, "lift_top10": l10,
        "top20_rate": r20, "lift_top20": l20,
    }


def fit_lgb(params, Xtr, ytr, es_frac=0.15, seed=SEED):
    """Fit LightGBM with early stopping on a held-out slice of the TRAINING data only."""
    a, b = train_test_split(np.arange(len(ytr)), test_size=es_frac, stratify=ytr, random_state=seed)
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr.iloc[a], ytr[a], eval_X=Xtr.iloc[b], eval_y=ytr[b],
          callbacks=[lgb.early_stopping(150, verbose=False)])
    return m


def fit_platt(raw, y):
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(raw).reshape(-1, 1), y)
    return {"method": "platt", "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def fit_iso(p, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, y)
    return {"method": "isotonic", "x": [float(v) for v in iso.X_thresholds_],
            "y": [float(v) for v in iso.y_thresholds_]}


def apply_cal(cal, raw):
    from lgbm_export import apply_calibration
    return np.array([apply_calibration(cal, r) for r in raw])


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def make_logreg():
    num_cols = [c for c in base_tabular(pd.DataFrame({c: [] for c in RAW_CATEGORICAL + ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "Description", "Name"]})).columns if c not in RAW_CATEGORICAL]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), RAW_CATEGORICAL),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.5, max_iter=3000))])


def run_cv(df: pd.DataFrame, verbose=True):
    y = df["long_wait"].values
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    n = len(df)
    oof = {k: np.zeros(n) for k in ["majority", "logreg", "lgbm_tabular", "upgraded_raw",
                                    "upgraded_platt", "upgraded_isotonic", "upgraded_selected"]}
    fold_rows = []
    chosen = []
    best_iters = []
    fold_id = np.zeros(n, int)
    for f, (tr, te) in enumerate(skf.split(df, y)):
        t0 = time.time()
        dtr, dte = df.iloc[tr], df.iloc[te]
        ytr = y[tr]
        fold_id[te] = f
        # 1. majority / base-rate
        oof["majority"][te] = ytr.mean()
        # 2. regularized logistic regression
        B_tr, B_te = base_tabular(dtr), base_tabular(dte)
        lr = make_logreg().fit(B_tr, ytr)
        oof["logreg"][te] = lr.predict_proba(B_te)[:, 1]
        # 3. tabular LightGBM
        oe = OrdinalEncoderTrainOnly(RAW_CATEGORICAL).fit(B_tr)
        mt = fit_lgb(LGB_TAB, oe.transform(B_tr), ytr)
        oof["lgbm_tabular"][te] = mt.predict_proba(oe.transform(B_te))[:, 1]
        # 4. upgraded LightGBM + text, with inner-OOF calibration
        inner = StratifiedKFold(3, shuffle=True, random_state=SEED + 1)
        inner_raw = np.zeros(len(tr))
        inner_iters = []
        for itr, iva in inner.split(dtr, ytr):
            fb = new_fb().fit(dtr.iloc[itr])
            mi = fit_lgb_fixed(fb.transform(dtr.iloc[itr]), ytr[itr])
            inner_iters.append(LGB_UP["n_estimators"])
            inner_raw[iva] = logit(mi.predict_proba(fb.transform(dtr.iloc[iva]))[:, 1])
        platt = fit_platt(inner_raw, ytr)
        iso = fit_iso(1 / (1 + np.exp(-inner_raw)), ytr)
        b_p = brier_score_loss(ytr, apply_cal(platt, inner_raw))
        b_i = brier_score_loss(ytr, apply_cal(iso, inner_raw))
        pick = "platt" if b_p <= b_i else "isotonic"
        chosen.append({"fold": f, "inner_brier_platt": float(b_p), "inner_brier_isotonic": float(b_i), "selected": pick})
        fb = new_fb().fit(dtr)
        mu = fit_lgb_fixed(fb.transform(dtr), ytr)
        best_iters.append(int(LGB_UP["n_estimators"]))
        raw_te = logit(mu.predict_proba(fb.transform(dte))[:, 1])
        oof["upgraded_raw"][te] = 1 / (1 + np.exp(-raw_te))
        oof["upgraded_platt"][te] = apply_cal(platt, raw_te)
        oof["upgraded_isotonic"][te] = apply_cal(iso, raw_te)
        oof["upgraded_selected"][te] = oof["upgraded_platt"][te] if pick == "platt" else oof["upgraded_isotonic"][te]
        for name in oof:
            mb = metric_block(y[te], oof[name][te])
            fold_rows.append({"fold": f, "model": name, **mb})
        if verbose:
            print(f"fold {f} done in {time.time()-t0:.1f}s; n_estimators={LGB_UP["n_estimators"]}; calib={pick}", flush=True)
    return oof, pd.DataFrame(fold_rows), chosen, best_iters, fold_id


def summarize(y, oof, folds):
    out = {}
    for name, p in oof.items():
        pooled = metric_block(y, p)
        fm = folds[folds.model == name]
        out[name] = {"pooled_oof": pooled,
                     "fold_mean": {k: float(fm[k].mean()) for k in pooled},
                     "fold_std": {k: float(fm[k].std(ddof=1)) for k in pooled}}
    return out


def error_analysis(df, y, p, raw):
    rows = []
    groups = {
        "species": df["Type"].map({1: "Dog", 2: "Cat"}).astype(str),
        "age_bin": df["AGE_BIN"].astype(str).map(AGE_LABEL),
        "state": df["State"].astype(str),
    }
    for gname, g in groups.items():
        for val in sorted(g.unique()):
            m = (g == val).values
            yy, pp, rr = y[m], p[m], raw[m]
            both = len(np.unique(yy)) == 2
            r10 = np.nan
            if m.sum() >= 50:
                k = max(1, int(round(m.sum() * 0.10)))
                r10 = float(yy[np.argsort(-rr, kind="mergesort")[:k]].mean())
            rows.append({
                "group": gname, "value": val, "n": int(m.sum()),
                "long_wait_rate": float(yy.mean()),
                "mean_pred": float(pp.mean()),
                "roc_auc": float(roc_auc_score(yy, rr)) if both else None,
                "pr_auc": float(average_precision_score(yy, rr)) if both else None,
                "brier": float(brier_score_loss(yy, pp)),
                "top10_rate_within_group": r10,
                "calibration_gap": float(pp.mean() - yy.mean()),
            })
    return pd.DataFrame(rows)


def calibration_table(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    rows = []
    for b in range(bins):
        m = (q == b).values
        rows.append({"bin": b + 1, "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                     "observed_rate": float(y[m].mean())})
    return rows


def train_final(df, n_estimators):
    """Final deployment model: features on all data; calibration from 5-fold OOF raw scores."""
    y = df["long_wait"].values
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    oof_raw = np.zeros(len(df))
    for tr, te in skf.split(df, y):
        fb = new_fb().fit(df.iloc[tr])
        m = lgb.LGBMClassifier(**{**LGB_UP, "n_estimators": n_estimators}).fit(fb.transform(df.iloc[tr]), y[tr])
        oof_raw[te] = logit(m.predict_proba(fb.transform(df.iloc[te]))[:, 1])
    platt = fit_platt(oof_raw, y)
    iso = fit_iso(1 / (1 + np.exp(-oof_raw)), y)
    fb = new_fb().fit(df)
    X = fb.transform(df)
    model = lgb.LGBMClassifier(**{**LGB_UP, "n_estimators": n_estimators}).fit(X, y)
    return fb, X, model, platt, iso, oof_raw


def build_samples(df, fb, X, artifact, k=50):
    from reference_eval import predict as ref_predict
    rng = np.random.RandomState(SEED)
    # stratified by species x long_wait, proportional
    idx = []
    strata = df.groupby([df["Type"], df["long_wait"]]).indices
    for key, ids in strata.items():
        take = max(2, int(round(k * len(ids) / len(df))))
        idx.extend(rng.choice(ids, size=min(take, len(ids)), replace=False).tolist())
    idx = sorted(idx)[:60]
    cols = ["Type", "Name", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
            "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
            "VideoAmt", "Description", "PhotoAmt", "AGE_BIN"]
    out = []
    for j, i in enumerate(idx):
        r = df.iloc[i]
        rec = {"sample_id": f"starter-{j+1:03d}", "source_row": int(i)}
        for c in cols:
            v = r[c]
            if pd.isna(v):
                rec[c] = None
            elif isinstance(v, (np.integer,)):
                rec[c] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[c] = float(v)
            else:
                rec[c] = str(v) if c not in ("Type",) else int(v)
        rec["species"] = "Dog" if int(r["Type"]) == 1 else "Cat"
        rec["historical_adoption_speed"] = str(r["AdoptionSpeed"])
        rec["historical_long_wait"] = int(r["long_wait"])
        x = X.iloc[i].tolist()
        prof = {c: rec[c] for c in cols}
        rp = ref_predict(artifact, prof)
        rec["reference_risk_raw"] = float(rp["risk_uncalibrated"])
        rec["reference_risk_calibrated"] = float(rp["risk_calibrated"])
        out.append(rec)
    return out


def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = load_adoption(data_path)
    y = df["long_wait"].values
    t0 = time.time()
    oof, folds, chosen, best_iters, fold_id = run_cv(df)
    summary = summarize(y, oof, folds)
    up_cal = oof["upgraded_selected"]
    ea = error_analysis(df, y, up_cal, oof["upgraded_raw"])
    calib_tbl = {
        "upgraded_raw": calibration_table(y, oof["upgraded_raw"]),
        "upgraded_selected": calibration_table(y, up_cal),
        "lgbm_tabular": calibration_table(y, oof["lgbm_tabular"]),
    }
    n_final = int(round(np.mean(best_iters) * 1.0))
    fb, X, model, platt, iso, final_oof_raw = train_final(df, n_final)
    # choose deployment calibration by Brier on the (feature-fold OOF) raw scores; ranking unaffected
    b_p = brier_score_loss(y, apply_cal(platt, final_oof_raw))
    b_i = brier_score_loss(y, apply_cal(iso, final_oof_raw))
    deploy_cal = platt if b_p <= b_i else iso
    artifact = {
        "model_name": "PawPledge Long-Wait Risk (LightGBM + domain features + TF-IDF/SVD description)",
        "target": "P(AdoptionSpeed == 4) = probability the profile is not adopted within 100 days",
        "version": "polish-1",
        "training_rows": int(len(df)),
        "n_estimators": n_final,
        "feature_builder": fb.export(),
        "feature_order": list(X.columns),
        "model": {"format": "flat", "feature_names": list(X.columns),
                  "trees": flatten_trees(export_booster(model.booster_)["trees"]),
                  "layout": "each tree = [F, T, L, R, V]; node i: feature F[i], threshold T[i]; child >= 0 -> internal node, child < 0 -> leaf V[-child-1]; go left iff x[F[i]] <= T[i] (NaN -> left)"},
        "calibration": deploy_cal,
        "calibration_selection": {"oof_brier_platt": float(b_p), "oof_brier_isotonic": float(b_i),
                                  "selected": deploy_cal["method"]},
        "input_schema": {
            "Type": "1=Dog, 2=Cat", "Gender": "1=Male, 2=Female, 3=Mixed (group)",
            "MaturitySize": "1=Small, 2=Medium, 3=Large, 4=Extra Large", "FurLength": "1=Short, 2=Medium, 3=Long",
            "Vaccinated/Dewormed/Sterilized": "1=Yes, 2=No, 3=Not Sure", "Health": "1=Healthy, 2=Minor Injury, 3=Serious Injury",
            "AGE_BIN": "one of " + ", ".join(fb.export()["age_order"]),
            "missing_categories": "null / empty -> 'Missing'",
        },
    }
    assert artifact["model"]["feature_names"] == list(X.columns)
    path = os.path.join(out_dir, "long_wait_model.json")
    with open(path, "w") as fh:
        json.dump(artifact, fh, separators=(",", ":"))
    # reference predictions from LightGBM python for 500 random rows (parity test input)
    rng = np.random.RandomState(7)
    rows = np.sort(rng.choice(len(df), 500, replace=False))
    py_raw = model.predict_proba(X.iloc[rows], raw_score=True)
    py_prob = model.predict_proba(X.iloc[rows])[:, 1]
    ref = []
    inputs = []
    for k, i in enumerate(rows):
        r = df.iloc[i]
        inputs.append({c: (None if pd.isna(r[c]) else (int(r[c]) if isinstance(r[c], (np.integer,)) else (float(r[c]) if isinstance(r[c], (np.floating,)) else str(r[c]))))
                       for c in ["Type", "Name", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
                                 "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
                                 "VideoAmt", "Description", "PhotoAmt", "AGE_BIN"]})
        ref.append({"row": int(i), "lgbm_raw": float(py_raw[k]), "lgbm_prob": float(py_prob[k])})
    with open(os.path.join(out_dir, "long_wait_parity_reference.json"), "w") as fh:
        json.dump({"note": "500 random starter rows; lgbm_* are LightGBM Python outputs of the exported final model (trained on the 8-bit-quantized SVD features)",
                   "inputs": inputs, "reference": ref}, fh, separators=(",", ":"), ensure_ascii=False)
    samples = build_samples(df, fb, X, artifact)
    # Starter profiles are training rows. Store the 5-fold out-of-fold calibrated risk so the app
    # can rank them without showing the deployed model's in-sample score.
    for rec in samples:
        i = int(rec["source_row"])
        rec["held_out_risk_calibrated"] = float(oof["upgraded_selected"][i])
        rec["held_out_fold"] = int(fold_id[i])
    with open(os.path.join(out_dir, "sample_pets.json"), "w") as fh:
        json.dump({
            "attribution": "Profiles are a subset of the PetFinder.my Adoption Prediction starter dataset (Kaggle, 2019), accessed via the public Hugging Face mirror multabench/core-img-cls-petfinder. Pet descriptions are reproduced as starter metadata for demo testing; no photos are included.",
            "n": len(samples), "samples": samples}, fh, separators=(",", ":"), ensure_ascii=False)
    # feature importance
    imp = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=X.columns)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    oof_df = pd.DataFrame({"row": np.arange(len(df)), "fold": fold_id, "y": y,
                           "species": df["Type"].map({1: "Dog", 2: "Cat"}).values,
                           "age_bin": df["AGE_BIN"].astype(str).values, "state": df["State"].astype(str).values,
                           **{k: v for k, v in oof.items()}})
    oof_df.to_csv(os.path.join(out_dir, "long_wait_oof.csv"), index=False)
    ea.to_csv(os.path.join(out_dir, "long_wait_error_analysis.csv"), index=False)
    folds.to_csv(os.path.join(out_dir, "long_wait_fold_metrics.csv"), index=False)
    raw_bytes = os.path.getsize(path)
    gz_bytes = len(gzip.compress(open(path, "rb").read(), 9))
    result = {
        "n_rows": int(len(df)), "long_wait_rate": float(y.mean()),
        "cv": summary, "calibration_choice_per_fold": chosen, "best_iterations": best_iters,
        "final_n_estimators": n_final,
        "deployment_calibration": artifact["calibration_selection"],
        "calibration_tables": calib_tbl,
        "error_analysis": ea.to_dict(orient="records"),
        "feature_gain_importance_top20": {k: float(v) for k, v in imp.head(20).items()},
        "svd_gain_share": float(imp[[c for c in imp.index if c.startswith("svd_")]].sum()),
        "artifact_bytes": raw_bytes, "artifact_gzip_bytes": gz_bytes,
        "n_features": int(X.shape[1]), "n_trees": len(artifact["model"]["trees"]), "svd_bits": SVD_BITS,
        "n_samples_exported": len(samples),
        "runtime_s": time.time() - t0,
    }
    with open(os.path.join(out_dir, "long_wait_metrics.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v["pooled_oof"].items()} for k, v in summary.items()}, indent=1))
    print("artifact bytes", raw_bytes, "gz", gz_bytes, "runtime", round(result["runtime_s"], 1))
    return result


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/workspace/petfinder-audit/hf/data.parquet",
         sys.argv[2] if len(sys.argv) > 2 else "/workspace/petfinder-pawpledge/artifacts")
