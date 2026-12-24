"""Compact pure-JSON LightGBM export + dependency-free reference evaluator.

The exported format is deliberately minimal so a browser TypeScript engine can
re-implement it exactly:

* trees: list of trees; each tree is a nested list
    - leaf node     : float (leaf value)
    - internal node : [feature_index, threshold, left_child, right_child]
      (optionally a 5th element default_left; absent means 1)
  Decision rule: go left when x[feature_index] <= threshold else right
  (LightGBM decision_type == "<="; NaN follows default_left).
* raw score = sum(leaf values over trees); probability = sigmoid(raw score).
* optional calibration: Platt sigmoid(a * raw + b) or isotonic
  (piecewise-linear interpolation, clipped to the fitted range).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List


def _convert(node: Dict[str, Any]):
    if "leaf_value" in node:
        return float(node["leaf_value"])
    assert node.get("decision_type", "<=") == "<=", node.get("decision_type")
    return [
        int(node["split_feature"]),
        float(node["threshold"]),
        _convert(node["left_child"]),
        _convert(node["right_child"]),
        1 if node.get("default_left", True) else 0,
    ]


def _strip_default(node):
    if isinstance(node, float):
        return node
    f, thr, l, r, dl = node
    l2, r2 = _strip_default(l), _strip_default(r)
    if dl == 1:
        return [f, thr, l2, r2]
    return [f, thr, l2, r2, dl]


def export_booster(booster) -> Dict[str, Any]:
    dump = booster.dump_model()
    assert dump["objective"].startswith("binary"), dump["objective"]
    assert not dump.get("average_output", False)
    assert not dump.get("pandas_categorical"), "categorical splits not supported"
    trees = [_strip_default(_convert(t["tree_structure"])) for t in dump["tree_info"]]
    return {"feature_names": list(dump["feature_names"]), "trees": trees, "objective": dump["objective"]}


def _eval_tree(node, x: List[float]) -> float:
    while not isinstance(node, float):
        v = x[node[0]]
        if v != v:  # NaN
            go_left = (node[4] if len(node) > 4 else 1) == 1
        else:
            go_left = v <= node[1]
        node = node[2] if go_left else node[3]
    return node


def raw_score(model: Dict[str, Any], x: List[float]) -> float:
    s = 0.0
    for t in model["trees"]:
        s += _eval_tree(t, x)
    return s


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def apply_calibration(calib, raw: float) -> float:
    if calib is None or calib.get("method") == "none":
        return sigmoid(raw)
    if calib["method"] == "platt":
        return sigmoid(calib["a"] * raw + calib["b"])
    if calib["method"] == "isotonic":
        xs, ys = calib["x"], calib["y"]
        p = sigmoid(raw)
        if p <= xs[0]:
            return ys[0]
        if p >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= p:
                lo = mid
            else:
                hi = mid
        if xs[hi] == xs[lo]:
            return ys[hi]
        w = (p - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + w * (ys[hi] - ys[lo])
    raise ValueError(calib)


def predict_proba_json(artifact: Dict[str, Any], x: List[float], calibrated: bool = True) -> float:
    raw = raw_score(artifact["model"], x)
    if calibrated:
        return apply_calibration(artifact.get("calibration"), raw)
    return sigmoid(raw)


def flatten_trees(nested_trees, thr_sig: int = 12, leaf_sig: int = 9):
    """Convert nested trees to flat arrays [F, T, L, R, V] per tree.
    Node i: feature F[i], threshold T[i]; child index >= 0 is an internal node,
    child index < 0 means leaf V[-child-1]. Threshold/leaf rounding is verified by the parity test.
    """
    out = []
    for tr in nested_trees:
        F, T, L, R, V = [], [], [], [], []

        def add(n):
            if isinstance(n, float):
                V.append(float(f"{n:.{leaf_sig}g}"))
                return -len(V)
            assert len(n) == 4, "default_left != 1 not supported in flat format"
            idx = len(F)
            F.append(int(n[0]))
            T.append(float(f"{n[1]:.{thr_sig}g}"))
            L.append(0)
            R.append(0)
            L[idx] = add(n[2])
            R[idx] = add(n[3])
            return idx

        root = add(tr)
        assert root == 0 or isinstance(tr, float)
        if isinstance(tr, float):
            # degenerate single-leaf tree: encode as leaf via a dummy split that always goes left
            out.append([[0], [1e308], [-1], [-1], [float(f"{tr:.{leaf_sig}g}")]])
        else:
            out.append([F, T, L, R, V])
    return out


def raw_score_flat(model, x):
    s = 0.0
    for F, T, L, R, V in model["trees"]:
        i = 0
        while i >= 0:
            v = x[F[i]]
            go_left = True if v != v else v <= T[i]
            i = L[i] if go_left else R[i]
        s += V[-i - 1]
    return s
