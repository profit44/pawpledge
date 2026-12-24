"""Exploratory size/accuracy trade-off for the browser export (strict 5-fold CV, raw scores)."""
import sys, os, json, gzip
import numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FeatureBuilder, load_adoption
from lgbm_export import export_booster

df = load_adoption("/workspace/petfinder-audit/hf/data.parquet")
y = df.long_wait.values

def rnd(o, nd):
    if isinstance(o, float):
        return float(f"{o:.{nd}g}")
    if isinstance(o, list):
        return [rnd(v, nd) for v in o]
    return o

def gz(o):
    return len(gzip.compress(json.dumps(o, separators=(",", ":")).encode(), 9))

def run(svd, maxf, params, n_estimators=None):
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = np.zeros(len(df)); sizes = []; iters = []
    for tr, te in skf.split(df, y):
        fb = FeatureBuilder(svd, maxf, True, 42).fit(df.iloc[tr])
        Xtr = fb.transform(df.iloc[tr])
        if n_estimators is None:
            from train_longwait import fit_lgb
            m = fit_lgb(params, Xtr, y[tr]); iters.append(m.best_iteration_)
        else:
            m = lgb.LGBMClassifier(**{**params, "n_estimators": n_estimators}).fit(Xtr, y[tr])
        oof[te] = m.predict_proba(fb.transform(df.iloc[te]))[:, 1]
    fb = FeatureBuilder(svd, maxf, True, 42).fit(df)
    ne = n_estimators or int(np.mean(iters))
    m = lgb.LGBMClassifier(**{**params, "n_estimators": ne}).fit(fb.transform(df), y)
    ex = fb.export(); mdl = export_booster(m.booster_)
    s_svd = gz(rnd(ex["svd_components"], 4)); s_tf = gz(ex["tfidf"]); s_m = gz(rnd(mdl, 6))
    return dict(svd=svd, maxf=maxf, leaves=params["num_leaves"], n_estimators=ne, auc=roc_auc_score(y, oof), ap=average_precision_score(y, oof),
                gz_svd=s_svd, gz_tfidf=s_tf, gz_trees=s_m, gz_total=s_svd + s_tf + s_m)

base = dict(n_estimators=4000, learning_rate=0.025, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=4)
cfgs = []
for svd, maxf in [(48, 6000), (32, 3000), (24, 2500), (16, 2000), (16, 1500), (12, 1500), (8, 1000)]:
    cfgs.append((svd, maxf, base, None))
small = {**base, "num_leaves": 15, "learning_rate": 0.05}
for svd, maxf in [(16, 1500), (24, 2500)]:
    for ne in [200, 300]:
        cfgs.append((svd, maxf, small, ne))
out = []
for svd, maxf, p, ne in cfgs:
    r = run(svd, maxf, p, ne); out.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
json.dump(out, open("/workspace/petfinder-pawpledge/artifacts/size_experiment.json", "w"), indent=1)
