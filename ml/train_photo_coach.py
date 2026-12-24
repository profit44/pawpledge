"""Model 2 - Photo Coach (Pawpularity 1-100) from the 12 binary photo-composition attributes.

Strict 5-fold CV (shuffled, seed 42; regression so plain KFold on rows is used).
Compares Mean baseline vs Ridge vs LightGBM, and estimates the marginal Pawpularity
impact of each attribute with fold-wise Ridge coefficients, out-of-fold permutation
importance, and unadjusted mean differences with bootstrap CIs.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

SEED = 42
ATTRS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage",
         "Human", "Occlusion", "Info", "Blur"]

COACH_TEXT = {
    "Blur": ("Photo looks blurry", "Retake in good light, hold steady, tap to focus on the pet."),
    "Occlusion": ("Pet is partly hidden", "Move objects/cage bars out of the way so the whole pet is visible."),
    "Collage": ("Photo is a collage", "Use one clear single photo as the cover image instead of a collage."),
    "Info": ("Text/graphics overlay", "Remove text, watermarks or graphics from the cover photo."),
    "Group": ("Several pets in one photo", "Add a solo photo of this pet as the cover image."),
    "Human": ("A person is in the photo", "Prefer a photo of the pet alone for the cover image."),
    "Subject Focus": ("Pet is not the main subject", "Crop so the pet fills most of the frame."),
    "Eyes": ("Eyes not clearly visible", "Capture the pet looking toward the camera with eyes open."),
    "Face": ("Face not clearly visible", "Shoot from the front so the face is visible."),
    "Near": ("Pet is far away", "Move closer so the pet fills the frame."),
    "Action": ("Pet is mid-action", "Optional: a calm, posed shot is easier to read at thumbnail size."),
    "Accessory": ("Accessory present", "Accessories are fine; keep them from hiding the face."),
}


def metrics(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def main(path="/workspace/petfinder-audit/paw_train.csv", out_dir="/workspace/petfinder-pawpledge/artifacts"):
    df = pd.read_csv(path)
    X = df[ATTRS].astype(float).values
    y = df["Pawpularity"].astype(float).values
    kf = KFold(5, shuffle=True, random_state=SEED)
    oof = {k: np.zeros(len(df)) for k in ["mean", "ridge", "lightgbm"]}
    ridge_coefs, perm_rows, fold_rows = [], [], []
    for f, (tr, te) in enumerate(kf.split(X)):
        oof["mean"][te] = y[tr].mean()
        rg = Ridge(alpha=10.0).fit(X[tr], y[tr])
        oof["ridge"][te] = rg.predict(X[te])
        ridge_coefs.append(rg.coef_)
        gb = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                               reg_lambda=5.0, random_state=SEED, verbose=-1).fit(X[tr], y[tr])
        p_te = gb.predict(X[te])
        oof["lightgbm"][te] = p_te
        base = mean_squared_error(y[te], p_te)
        rng = np.random.RandomState(SEED + f)
        row = {}
        for j, a in enumerate(ATTRS):
            incs = []
            for _ in range(10):
                Xp = X[te].copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                incs.append(mean_squared_error(y[te], gb.predict(Xp)) - base)
            row[a] = float(np.mean(incs))
        perm_rows.append(row)
        for name in oof:
            fold_rows.append({"fold": f, "model": name, **metrics(y[te], oof[name][te])})
    folds = pd.DataFrame(fold_rows)
    summary = {}
    for name, p in oof.items():
        fm = folds[folds.model == name]
        summary[name] = {"pooled_oof": metrics(y, p),
                         "fold_mean": {k: float(fm[k].mean()) for k in ["rmse", "mae", "r2"]},
                         "fold_std": {k: float(fm[k].std(ddof=1)) for k in ["rmse", "mae", "r2"]}}
    # marginal impacts
    coefs = np.vstack(ridge_coefs)
    rng = np.random.RandomState(SEED)
    impacts = []
    for j, a in enumerate(ATTRS):
        on, off = y[X[:, j] == 1], y[X[:, j] == 0]
        diffs = [rng.choice(on, len(on)).mean() - rng.choice(off, len(off)).mean() for _ in range(2000)]
        # univariate slope == unadjusted difference; keep multivariate ridge as adjusted marginal effect
        impacts.append({
            "attribute": a,
            "prevalence": float(X[:, j].mean()),
            "n_with": int((X[:, j] == 1).sum()),
            "mean_pawpularity_with": float(on.mean()),
            "mean_pawpularity_without": float(off.mean()),
            "unadjusted_diff": float(on.mean() - off.mean()),
            "unadjusted_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "adjusted_ridge_coef_mean": float(coefs[:, j].mean()),
            "adjusted_ridge_coef_std_across_folds": float(coefs[:, j].std(ddof=1)),
            "oof_permutation_mse_increase": float(np.mean([r[a] for r in perm_rows])),
        })
    # final deployable ridge on all rows (linear, tiny, browser friendly)
    final = Ridge(alpha=10.0).fit(X, y)
    ols = LinearRegression().fit(X, y)
    resid_sd = float(np.std(y - oof["ridge"]))
    rules = []
    for imp in impacts:
        a = imp["attribute"]
        c = imp["adjusted_ridge_coef_mean"]
        lo, hi = imp["unadjusted_ci95"]
        significant = (lo > 0) or (hi < 0)
        direction = "hurts" if c < 0 else "helps"
        issue, tip = COACH_TEXT[a]
        rules.append({"attribute": a, "adjusted_effect": round(c, 3), "unadjusted_diff": round(imp["unadjusted_diff"], 3),
                      "ci95_excludes_zero": bool(significant), "direction": direction,
                      "issue_label": issue, "tip": tip,
                      "trigger_when_attribute_equals": 1 if c < 0 else 0})
    rules_sorted = sorted(rules, key=lambda r: r["adjusted_effect"])
    artifact = {
        "model_name": "PawPledge Photo Coach (Ridge on 12 Pawpularity photo-composition attributes)",
        "training_rows": int(len(df)),
        "attributes": ATTRS,
        "intercept": float(final.intercept_),
        "coefficients": {a: float(c) for a, c in zip(ATTRS, final.coef_)},
        "ols_coefficients_reference": {a: float(c) for a, c in zip(ATTRS, ols.coef_)},
        "ridge_alpha": 10.0,
        "oof_residual_sd": resid_sd,
        "target_mean": float(y.mean()),
        "target_sd": float(y.std()),
        "score_formula": "predicted_pawpularity = clip(intercept + sum_j coef_j * attr_j, 1, 100)",
        "cv_summary": summary,
        "attribute_impacts": impacts,
        "coaching_rules": rules_sorted,
        "client_diagnostics_note": "Phase 2 maps Canvas diagnostics to attributes: Laplacian variance -> Blur; luminance histogram -> exposure; RMS contrast -> contrast; center/edge energy ratio -> Subject Focus / Near; dHash -> duplicate detection. Attributes needing semantic understanding (Eyes, Face, Human, Collage, Info, Accessory, Group, Action, Occlusion) are asked as quick yes/no checklist items or left unknown; unknown attributes are imputed with their training prevalence.",
        "attribute_prevalence": {a: float(X[:, j].mean()) for j, a in enumerate(ATTRS)},
        "attribution": "Trained on the PetFinder.my Pawpularity Contest starter dataset train.csv (9,912 photos, Kaggle 2021) via public mirror.",
    }
    with open(os.path.join(out_dir, "photo_coach_model.json"), "w") as fh:
        json.dump(artifact, fh, indent=1)
    result = {"n_rows": int(len(df)), "cv": summary, "attribute_impacts": impacts,
              "artifact_bytes": os.path.getsize(os.path.join(out_dir, "photo_coach_model.json"))}
    with open(os.path.join(out_dir, "photo_coach_metrics.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    pd.DataFrame({"y": y, **oof}).to_csv(os.path.join(out_dir, "photo_coach_oof.csv"), index=False)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v["pooled_oof"].items()} for k, v in summary.items()}, indent=1))
    print(pd.DataFrame(impacts).round(3).to_string())
    return result


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
