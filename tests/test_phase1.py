"""Phase 1 verification tests for PawPledge."""
import glob
import gzip
import json
import os
import sys

import nbformat

ROOT = "/workspace/petfinder-pawpledge"
ART = os.path.join(ROOT, "artifacts")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import reference_eval as R  # noqa: E402


def test_parity_500_rows():
    art = json.load(open(os.path.join(ART, "long_wait_model.json")))
    ref = json.load(open(os.path.join(ROOT, "tests", "fixtures", "long_wait_parity_reference.json")))
    assert len(ref["inputs"]) == 500
    worst_p = worst_raw = 0.0
    for p, r in zip(ref["inputs"], ref["reference"]):
        o = R.predict(art, p)
        worst_raw = max(worst_raw, abs(o["raw_score"] - r["lgbm_raw"]))
        worst_p = max(worst_p, abs(o["risk_uncalibrated"] - r["lgbm_prob"]))
    print("parity max abs diff prob", worst_p, "raw", worst_raw)
    assert worst_p < 1e-5


def test_sample_profiles_match_reference():
    art = json.load(open(os.path.join(ART, "long_wait_model.json")))
    s = json.load(open(os.path.join(ART, "sample_pets.json")))
    assert 40 <= s["n"] <= 60
    worst = 0.0
    for x in s["samples"]:
        o = R.predict(art, x)
        worst = max(worst, abs(o["risk_calibrated"] - x["reference_risk_calibrated"]))
    print("sample profiles", s["n"], "max diff", worst)
    assert worst < 1e-5


def test_artifacts_valid_json_and_compact():
    files = sorted(glob.glob(os.path.join(ART, "*.json")))
    total_gz = 0
    for f in files:
        json.load(open(f))
        g = len(gzip.compress(open(f, "rb").read(), 9))
        total_gz += g
        print(os.path.basename(f), os.path.getsize(f), g)
    model_gz = len(gzip.compress(open(os.path.join(ART, "long_wait_model.json"), "rb").read(), 9))
    photo_gz = len(gzip.compress(open(os.path.join(ART, "photo_coach_model.json"), "rb").read(), 9))
    print("total gz", total_gz)
    assert model_gz < 650_000  # shipped 63-leaf export is about 588 KB gzip
    assert photo_gz < 20_000
    assert total_gz < 750_000


def test_notebook_executed_without_errors():
    nb = nbformat.read(os.path.join(ROOT, "notebooks", "pawpledge_modeling_and_validation.ipynb"), as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    unexecuted = [i for i, c in enumerate(code) if c.get("execution_count") is None]
    print("code cells", len(code), "errors", len(errors), "unexecuted", unexecuted)
    assert not errors and not unexecuted


if __name__ == "__main__":
    for fn in [test_parity_500_rows, test_sample_profiles_match_reference, test_artifacts_valid_json_and_compact,
               test_notebook_executed_without_errors]:
        fn()
        print("PASS", fn.__name__)
