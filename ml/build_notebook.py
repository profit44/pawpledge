"""Build the self-contained public Kaggle notebook for PawPledge Phase 1.

The pipeline modules in ml/ are embedded verbatim into the notebook (written to ./pawpledge_ml at runtime),
so the notebook runs end to end on Kaggle without external project files, given the starter datasets.
"""
import os
import nbformat as nbf

ROOT = "/workspace/petfinder-pawpledge"
ML = os.path.join(ROOT, "ml")
MODULES = ["features.py", "lgbm_export.py", "reference_eval.py", "train_longwait.py", "train_photo_coach.py",
           "antibot.py", "cost_margin.py", "make_charts.py"]

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md('''
# PawPledge - Modeling & Validation (PetFinder.my - AI Fur Good)

**PawPledge** is a digital fundraising app for shelter pets that the data says are most likely to **wait a long time for adoption**. Sponsors pledge to named long-waiters from a risk-ranked queue. Pet owners log daily care for their own pets with a fresh photo; each verified log unlocks a simulated sponsor match for the highest-risk shelter pet, and an on-device anti-bot scorer rejects replayed or automated logs. This notebook documents and validates the data science behind the live app ([pawpledge-two.vercel.app](https://pawpledge-two.vercel.app), code: [github.com/profit44/pawpledge](https://github.com/profit44/pawpledge)).

| Model | Purpose in the product | Data |
|---|---|---|
| **1. Long-Wait Risk** | Ranks profiles by P(not adopted within 100 days) so pledges/sponsor matching prioritise pets that need visibility most | PetFinder.my Adoption Prediction starter data (public HF mirror, 14,652 profiles) |
| **2. Photo Coach** | Gives evidence-based photo tips from the 12 Pawpularity composition attributes + client-side image diagnostics | PetFinder.my Pawpularity starter data (9,912 photos) |
| **3. Anti-bot scorer** | Protects pledge-to-fund conversion from replay, burst and cron abuse | **Synthetic** adversarial benchmark (clearly labelled) |

**Compliance.** No request is ever sent to PetFinder.my. Only the optional starter datasets (public mirrors) and synthetic bot logs are used.

**Validation principles.** Strict 5-fold stratified CV; every encoder, frequency map, TF-IDF vocabulary/IDF, SVD basis and probability calibrator is fitted on the training part of each fold only. Calibration method (Platt vs isotonic) is chosen on inner 3-fold out-of-fold predictions of the outer training fold. All numbers below are computed by this notebook.
''')

code('''
import os, sys, json, gzip, glob, time, shutil, platform, warnings
warnings.filterwarnings("ignore")  # keep the notebook output focused on results
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image

# Locate the starter datasets (local workspace or Kaggle input)
def find_file(cands, pattern):
    for c in cands:
        if os.path.exists(c):
            return c
    hits = glob.glob(pattern, recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(pattern)

ADOPTION = find_file(["/workspace/petfinder-audit/hf/data.parquet", "../input/petfinder-pawpledge-starters/data.parquet"], "/kaggle/input/**/data.parquet")
PAW = find_file(["/workspace/petfinder-audit/paw_train.csv", "../input/petfinder-pawpledge-starters/paw_train.csv"], "/kaggle/input/**/paw_train.csv")
ROOT = "/workspace/petfinder-pawpledge" if os.path.isdir("/workspace/petfinder-pawpledge") else "/kaggle/working/petfinder-pawpledge"
ART = os.path.join(ROOT, "artifacts"); os.makedirs(os.path.join(ART, "charts"), exist_ok=True)
print("adoption:", ADOPTION); print("pawpularity:", PAW); print("python", platform.python_version())
''')

embed = ["import os", "MOD_DIR = os.path.join(ROOT, 'ml')",
         "os.makedirs(MOD_DIR, exist_ok=True)", "SOURCES = {}"]
for m in MODULES:
    src = open(os.path.join(ML, m)).read()
    assert "'''" not in src, m
    assert not src.rstrip().endswith("\\"), m
    embed.append("SOURCES[%r] = r'''%s'''" % (m, src))
embed += ["for name, src in SOURCES.items():",
          "    p = os.path.join(MOD_DIR, name)",
          "    if not os.path.exists(p) or open(p).read() != src:",
          "        open(p, 'w').write(src)",
          "sys.path.insert(0, MOD_DIR)",
          "import features, train_longwait, train_photo_coach, antibot, cost_margin, make_charts, reference_eval",
          "make_charts.ROOT = ROOT; make_charts.ART = ART; make_charts.CH = os.path.join(ART, 'charts')",
          "print('modules ready:', sorted(SOURCES))"]
md("## 0. Pipeline modules\nThe exact source of the pipeline (`features.py`, `train_longwait.py`, `train_photo_coach.py`, `antibot.py`, `cost_margin.py`, `reference_eval.py`, `make_charts.py`) is embedded below so the notebook is self-contained.")
code("\n".join(embed))

md('''
## 1. Exploratory data analysis - Adoption starter data
Target: **long wait** = `AdoptionSpeed == "Not adopted in 100 days"`. Note: this public mirror contains `AGE_BIN` (age quantile bins) instead of raw `Age` in months, so age analysis uses these bins.
''')
code('''
df = features.load_adoption(ADOPTION)
print(df.shape)
display(df.drop(columns=["Description"]).head(3))
print("Long-wait rate: {:.4f}".format(df.long_wait.mean()))
fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
df.AdoptionSpeed.astype(str).value_counts().reindex(list(features.SPEED_MAP)).plot.bar(ax=axes[0], color="#1F2A44")
axes[0].set_title("Adoption speed distribution"); axes[0].tick_params(axis="x", rotation=30)
sp = df.assign(species=df.Type.map({1: "Dog", 2: "Cat"})).groupby("species").long_wait.mean()
sp.plot.bar(ax=axes[1], color=["#F26B5B", "#0E8A8A"]); axes[1].set_title("Long-wait rate by species"); axes[1].tick_params(axis="x", rotation=0)
ag = df.groupby(df.AGE_BIN.astype(str)).long_wait.mean().reindex(features.AGE_ORDER)
ag.plot.bar(ax=axes[2], color="#0E8A8A"); axes[2].set_title("Long-wait rate by age quantile bin"); axes[2].tick_params(axis="x", rotation=45)
st = df.groupby(df.State.astype(str)).long_wait.agg(["mean", "count"]).sort_values("count", ascending=False)
st["mean"].plot.bar(ax=axes[3], color="#E3A72F"); axes[3].set_title("Long-wait rate by state (sorted by volume)"); axes[3].tick_params(axis="x", rotation=60)
for ax in axes[1:]:
    ax.axhline(df.long_wait.mean(), ls="--", color="grey")
plt.tight_layout(); plt.show()
display(st.rename(columns={"mean": "long_wait_rate", "count": "n"}).round(3))
''')
code('''
# Listing effort vs outcome
eff = pd.DataFrame({
    "photos": pd.cut(df.PhotoAmt, [-1, 1, 2, 4, 7, 100], labels=["0-1", "2", "3-4", "5-7", "8+"]),
    "has_video": df.VideoAmt > 0,
    "desc_words": pd.cut(df.Description.fillna("").str.split().str.len(), [-1, 10, 30, 60, 120, 10000], labels=["0-10", "11-30", "31-60", "61-120", "120+"]),
    "fee_free": df.Fee == 0,
    "long_wait": df.long_wait,
})
display(eff.groupby("photos", observed=True).long_wait.agg(["mean", "count"]).round(3))
display(eff.groupby("desc_words", observed=True).long_wait.agg(["mean", "count"]).round(3))
display(eff.groupby("has_video").long_wait.agg(["mean", "count"]).round(3))
display(eff.groupby("fee_free").long_wait.agg(["mean", "count"]).round(3))
''')

md('''
## 2. Model 1 - Calibrated Long-Wait Risk (strict 5-fold Stratified CV)

Compared models:
1. **Base-rate** (predict training-fold prevalence)
2. **Regularized logistic regression** on one-hot categoricals + scaled numerics + description length
3. **Tabular LightGBM** (raw attributes, train-fold ordinal codes, description length)
4. **Upgraded LightGBM + text**: domain features (description richness, photo/video per pet, age bin, mixed/purebred flags, vaccination/deworming/sterilisation completeness, health, fee tier, group size, state/breed/colour frequencies) + 48 TF-IDF/SVD components of `Description`. SVD components are stored with 8-bit per-component quantization; the quantized matrix is what the model is trained on and what the browser evaluates. Fixed 400 rounds, up to 63 leaves per tree.
   Probability calibration: Platt and isotonic fitted on inner 3-fold OOF predictions; the method with lower inner Brier is selected (per fold).
''')
code('''
t0 = time.time()
lw = train_longwait.main(ADOPTION, ART)
PARITY_DIR = os.path.join(ROOT, "tests", "fixtures")
os.makedirs(PARITY_DIR, exist_ok=True)
PARITY = os.path.join(PARITY_DIR, "long_wait_parity_reference.json")
if os.path.exists(os.path.join(ART, "long_wait_parity_reference.json")):
    shutil.move(os.path.join(ART, "long_wait_parity_reference.json"), PARITY)
print("elapsed {:.0f}s".format(time.time() - t0))
''')
code('''
rows = []
labels = {"majority": "Base-rate baseline", "logreg": "Regularized logistic regression", "lgbm_tabular": "Tabular LightGBM",
          "upgraded_raw": "Upgraded LightGBM + text (raw score)", "upgraded_platt": "Upgraded + Platt",
          "upgraded_isotonic": "Upgraded + isotonic", "upgraded_selected": "Upgraded + selected calibration (isotonic chosen in all folds)"}
for k, lab in labels.items():
    m = lw["cv"][k]
    rows.append({"model": lab, **{kk: round(vv, 4) for kk, vv in m["pooled_oof"].items()},
                 "roc_auc_fold_sd": round(m["fold_std"]["roc_auc"], 4)})
cv_table = pd.DataFrame(rows)
display(cv_table)
print("Calibration choice per fold:", [(c["fold"], c["selected"], round(c["inner_brier_platt"], 4), round(c["inner_brier_isotonic"], 4)) for c in lw["calibration_choice_per_fold"]])
''')
code('''
make_charts.chart_model_comparison(lw, os.path.join(ART, "charts", "01_long_wait_model_comparison.png"))
display(Image(os.path.join(ART, "charts", "01_long_wait_model_comparison.png")))
oof = pd.read_csv(os.path.join(ART, "long_wait_oof.csv"))
make_charts.chart_calibration_lift(lw, oof, os.path.join(ART, "charts", "02_calibration_and_lift.png"))
display(Image(os.path.join(ART, "charts", "02_calibration_and_lift.png")))
''')
md('''
### 2.1 Honest error analysis by species, age bin and Malaysian state
Metrics are computed on pooled out-of-fold predictions. Groups with fewer than 50 profiles have unstable estimates and are flagged.
''')
code('''
ea = pd.DataFrame(lw["error_analysis"])
for g in ["species", "age_bin", "state"]:
    display(Markdown("**{}**".format(g)))
    display(ea[ea.group == g].drop(columns="group").round(4).reset_index(drop=True))
make_charts.chart_error_analysis(ea, os.path.join(ART, "charts", "03_error_analysis_species_age_state.png"))
display(Image(os.path.join(ART, "charts", "03_error_analysis_species_age_state.png")))
''')
code('''
imp = pd.Series(lw["feature_gain_importance_top20"]).sort_values()
ax = imp.plot.barh(figsize=(8, 6), color="#0E8A8A")
ax.set_title("Top-20 features by LightGBM gain (final model) - SVD text components share of total gain: {:.1%}".format(lw["svd_gain_share"]))
plt.tight_layout(); plt.show()
''')

md('''
### 2.2 Browser export parity
The deployed model is exported as compact JSON (flat tree arrays + quantized SVD). A pure-Python, standard-library-only reference evaluator (`reference_eval.py`) rebuilds every feature from the raw profile and evaluates the trees; Phase 2's TypeScript engine must match it. Requirement: max abs diff < 1e-5 vs LightGBM on 500 starter rows.
''')
code('''
art = json.load(open(os.path.join(ART, "long_wait_model.json")))
ref = json.load(open(PARITY))
diffs_raw, diffs_p = [], []
for p, r in zip(ref["inputs"], ref["reference"]):
    o = reference_eval.predict(art, p)
    diffs_raw.append(abs(o["raw_score"] - r["lgbm_raw"]))
    diffs_p.append(abs(o["risk_uncalibrated"] - r["lgbm_prob"]))
parity = {"n_rows": len(diffs_p), "max_abs_diff_raw_score": max(diffs_raw), "max_abs_diff_probability": max(diffs_p)}
print(parity)
assert parity["max_abs_diff_probability"] < 1e-5 and parity["n_rows"] == 500
def gzs(p):
    b = open(p, "rb").read(); return len(b), len(gzip.compress(b, 9))
print("long_wait_model.json raw/gzip bytes:", gzs(os.path.join(ART, "long_wait_model.json")))
samples = json.load(open(os.path.join(ART, "sample_pets.json")))
print("sample profiles:", samples["n"]); print(samples["attribution"])
''')

md('''
## 3. Model 2 - Photo Coach (Pawpularity)
Strict 5-fold CV comparing a mean baseline, Ridge regression and LightGBM on the 12 binary photo attributes. We also estimate each attribute's marginal association with Pawpularity (unadjusted difference with bootstrap 95% CI, fold-averaged adjusted Ridge coefficient, out-of-fold permutation importance).
''')
code('''
pc = train_photo_coach.main(PAW, ART)
display(pd.DataFrame({k: v["pooled_oof"] for k, v in pc["cv"].items()}).T.round(4))
imp_tbl = pd.DataFrame(pc["attribute_impacts"])
imp_tbl["ci95"] = imp_tbl.unadjusted_ci95.map(lambda c: "[{:.2f}, {:.2f}]".format(*c))
display(imp_tbl.drop(columns=["unadjusted_ci95"]).round(3))
d = imp_tbl.sort_values("unadjusted_diff")
fig, ax = plt.subplots(figsize=(8, 5))
lo = [u - c[0] for u, c in zip(d.unadjusted_diff, d.unadjusted_ci95)]
hi = [c[1] - u for u, c in zip(d.unadjusted_diff, d.unadjusted_ci95)]
ax.errorbar(d.unadjusted_diff, range(len(d)), xerr=[lo, hi], fmt="o", color="#1F2A44", ecolor="#9AA3B2", capsize=3)
ax.axvline(0, color="#F26B5B", ls="--")
ax.set_yticks(range(len(d))); ax.set_yticklabels(d.attribute)
ax.set_xlabel("Pawpularity difference (attribute = 1 minus 0), bootstrap 95% CI")
ax.set_title("Photo attributes vs Pawpularity")
plt.tight_layout(); plt.show()
''')
md('''
**Honest finding.** The 12 binary attributes alone carry almost no out-of-sample signal for Pawpularity (R^2 ~ 0 for every model). Only **Blur** shows an unadjusted difference whose bootstrap CI excludes zero. PawPledge therefore uses the attribute model only as *directional coaching text*, labels every tip with its evidence strength, and relies on direct client-side image diagnostics (sharpness, exposure, contrast, framing, duplicates) for the live photo check. We do not claim the attribute model predicts popularity.
''')

md('''
## 4. Model 3 - Anti-bot & abuse filtering (SYNTHETIC benchmark)
Deterministic multi-signal scorer: perceptual dHash replay (history-level exact / near-duplicate repeat counts and fractions), burst velocity, inter-arrival regularity, daily cap and session anomaly, combined with noisy-OR. At submission level, the first exact replay (dHash identical to an earlier photo of the same device) is rejected immediately; device-level labelling still requires repeated duplicates.

The benchmark is **synthetic**: 2,000 simulated 14-day device histories per split - 70% human care loggers (circadian timing, skipped days, occasional honest re-share of an own photo) and 7.5% each of exact-replay bots, cropped/brightness-jittered near-replay bots, burst farms and periodic cron bots. The operating threshold is selected on a development seed and all reported metrics come from an independent held-out seed.
''')
code('''
ab = antibot.main(ART)
t = ab["test"]
display(pd.DataFrame([{k: t[k] for k in ["roc_auc", "pr_auc", "threshold", "precision", "recall", "f1", "false_positive_rate", "tp", "fp", "fn", "tn"]}]).round(4))
display(pd.DataFrame(ab["test_per_class"]).T.round(4))
display(pd.DataFrame(ab["test_signal_ablation"]).T.round(4))
''')

md('''
## 5. Operating cost & margin per 1,000 monthly active users
Architecture **A**: static hosting + in-browser ML (no server inference). Architecture **B**: API-hosted vision/language model checks per photo and per text. Prices were read from the providers' public pricing pages on 24 Dec 2026. Usage, token counts, funding and fee values are **scenario assumptions**, not observed revenue.
''')
code('''
cost = cost_margin.main()
sz = pd.DataFrame(cost["measured"]["artifact_sizes"]).T
display(sz)
display(pd.Series(cost["measured"]["latency"]).to_frame("value"))
display(pd.DataFrame(cost["architecture_a_static_browser_ml"]).T.round(4))
display(pd.DataFrame(cost["architecture_b_api_vlm"]).T)
display(pd.DataFrame(cost["funding"]).T.round(2))
display(pd.DataFrame(cost["margins"]).T.round(4))
display(pd.DataFrame({m: {k: v["paid_pledges_needed_to_cover_api_cost_per_1000_mau"] for k, v in dd.items()} for m, dd in cost["break_even"].items()}).round(3))
print(cost["hosting_break_even"])
''')
code('''
ab_json = json.load(open(os.path.join(ART, "antibot_config.json")))
make_charts.chart_antibot_cost(ab_json, cost, os.path.join(ART, "charts", "04_antibot_and_cost_margin.png"))
display(Image(os.path.join(ART, "charts", "04_antibot_and_cost_margin.png")))
''')

md('''
## 6. Limitations
- The starter data is historical (2019) Malaysian listing data; the mirror has 14,652 of the original 14,993 profiles and age only as quantile bins. Risk scores describe association with historical long waits, not causal effects.
- Error analysis shows weaker ranking for cats than dogs, and several states have too few profiles for reliable estimates.
- The 12 Pawpularity attributes have negligible predictive power; photo coaching is directional.
- Anti-bot results are from a synthetic benchmark; real traffic will differ and thresholds must be re-validated with human play-test logs.
- Cost and funds figures are scenario estimates. The production build's cold first visit was later measured at 823,993 gzip bytes (805 KiB) on the rebuilt static export.
- The deployed model is fitted on all starter profiles, so its scores on those same profiles are in-sample (ROC AUC 0.993) and are not the cross-validated performance (ROC AUC 0.803). The app ranks starter profiles by their out-of-fold scores.
- Identical descriptions can cross random folds. A description-grouped sensitivity check lowers raw ROC AUC from 0.804 to 0.792.
''')

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = os.path.join(ROOT, "notebooks", "pawpledge_modeling_and_validation.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
