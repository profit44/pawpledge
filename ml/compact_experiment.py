"""Compact export candidates: strict 5-fold CV raw-score AUC with SVD quantization simulated."""
import sys, os, json, gzip
import numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FeatureBuilder, load_adoption

df = load_adoption("/workspace/petfinder-audit/hf/data.parquet")
y = df.long_wait.values
BASE = dict(learning_rate=0.025, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=6)


def quantize(fb, bits):
    if bits is None:
        return
    svd = fb.svd_.components_
    lim = 2 ** (bits - 1) - 1
    scales = np.abs(svd).max(axis=1) / lim
    scales = np.array([float(f"{s:.6g}") for s in scales])
    q = np.round(svd / scales[:, None])
    fb.svd_.components_ = q * scales[:, None]


def cv(svd, maxf, bits, n_est, leaves=31, lr=0.025):
    params = {**BASE, "num_leaves": leaves, "learning_rate": lr}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = np.zeros(len(df))
    for tr, te in skf.split(df, y):
        dtr = df.iloc[tr]
        fb = FeatureBuilder(svd, maxf, True, 42).fit(dtr)
        quantize(fb, bits)
        Xtr = fb.transform(dtr)
        if n_est is None:
            a, b = train_test_split(np.arange(len(tr)), test_size=0.15, stratify=y[tr], random_state=42)
            m = lgb.LGBMClassifier(**params, n_estimators=4000).fit(Xtr.iloc[a], y[tr][a], eval_X=Xtr.iloc[b], eval_y=y[tr][b],
                                                               callbacks=[lgb.early_stopping(150, verbose=False)])
        else:
            m = lgb.LGBMClassifier(**params, n_estimators=n_est).fit(Xtr, y[tr])
        oof[te] = m.predict_proba(fb.transform(df.iloc[te]))[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof), int(m.best_iteration_ or m.n_estimators_)


cfgs = [
    (48, 6000, None, None, 31, 0.025),
    (48, 6000, 8, None, 31, 0.025),
    (48, 6000, 10, None, 31, 0.025),
    (48, 6000, 8, 400, 31, 0.025),
    (48, 6000, 8, 300, 31, 0.04),
    (48, 6000, 8, 450, 15, 0.04),
    (32, 3000, 8, None, 31, 0.025),
    (32, 4000, 8, None, 31, 0.025),
    (24, 3000, 10, None, 31, 0.025),
]
for c in cfgs:
    auc, ap, it = cv(*c)
    print(json.dumps(dict(svd=c[0], maxf=c[1], bits=c[2], n_est=c[3], leaves=c[4], lr=c[5], auc=round(auc, 4), ap=round(ap, 4), iters=it)), flush=True)
