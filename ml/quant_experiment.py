"""Effect of SVD-component quantization on exported-model fidelity and CV AUC."""
import sys, os, json, gzip
import numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FeatureBuilder, load_adoption

df = load_adoption("/workspace/petfinder-audit/hf/data.parquet")
y = df.long_wait.values
a = json.load(open("/workspace/petfinder-pawpledge/artifacts/long_wait_model.json"))
svd = np.array(a["feature_builder"]["svd_components"])

def g(o):
    return len(gzip.compress(json.dumps(o, separators=(",", ":")).encode(), 9))

for bits in [6, 7, 8, 10, 12]:
    lim = 2 ** (bits - 1) - 1
    scales = np.abs(svd).max(axis=1) / lim
    q = np.round(svd / scales[:, None]).astype(int)
    deq = q * scales[:, None]
    print("bits", bits, "gz", g({"scale": [float(f"{s:.6g}") for s in scales], "q": q.tolist()}),
          "rel_fro_err", float(np.linalg.norm(deq - svd) / np.linalg.norm(svd)))
