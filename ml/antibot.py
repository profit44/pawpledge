"""Model 3 - Deterministic multi-signal anti-bot / abuse scorer + SYNTHETIC adversarial benchmark.

Signals (all computable client-side or in a tiny edge function):
 1. Perceptual dHash replay: minimum Hamming distance between the submitted photo's 64-bit
    dHash and the recent hashes of the same device/session (exact = 0, near-duplicate <= k).
 2. Burst velocity: max submissions in a sliding window (default 10 minutes).
 3. Inter-arrival regularity: coefficient of variation (CV) of inter-arrival times; cron-like
    bots have very low CV, humans have high CV.
 4. Daily cap: submissions per device per rolling 24h beyond a cap.
 5. Session/device anomaly: many distinct sessions on one device in a day, or submissions at
    inhuman hours with machine-like spacing.

The benchmark is SYNTHETIC: 2,000 simulated device histories (seeded RNG) with realistic human
care-loggers and four attack classes. It measures the scorer, not real-world traffic.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

SEED = 20261224

DEFAULT_CONFIG = {
    "dhash_near_bits": 6,          # Hamming distance <= 6 of 64 => near-duplicate
    "replay_window_hours": 72,
    "burst_window_minutes": 10,
    "burst_count_threshold": 4,    # >= 4 submissions within 10 min
    "regularity_min_events": 6,
    "regularity_cv_threshold": 0.15,
    "daily_cap": 8,
    "sessions_per_day_threshold": 5,
    # replay signals are counted over the whole device history: a single honest re-share of one's own
    # photo is common, repeated replays are not.
    "replay_exact_min_repeats": 2,   # at least 2 exact repeats of an earlier photo ...
    "replay_exact_min_fraction": 0.30,  # ... AND exact repeats >= 30% of prior submissions
    "replay_near_min_repeats": 3,    # at least 3 duplicate/near-duplicate repeats ...
    "replay_near_min_fraction": 0.30,   # ... AND duplicates >= 30% of prior submissions
    "weights": {"replay_exact": 0.45, "replay_near": 0.35, "burst": 0.30, "regularity": 0.35,
                "daily_cap": 0.20, "session_anomaly": 0.10},
    "flag_threshold": 0.30,
}


# ---------------------------------------------------------------- dHash helpers
def dhash_from_gray(img: np.ndarray) -> int:
    """64-bit difference hash from a grayscale image (any size); mirrors the browser Canvas version.
    Resize to 9x8 by area averaging, compare horizontally adjacent pixels."""
    h, w = img.shape
    ys = np.linspace(0, h, 9).astype(int)
    xs = np.linspace(0, w, 10).astype(int)
    small = np.zeros((8, 9))
    for i in range(8):
        for j in range(9):
            block = img[ys[i]:max(ys[i] + 1, ys[i + 1]), xs[j]:max(xs[j] + 1, xs[j + 1])]
            small[i, j] = block.mean()
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------- scorer
@dataclass
class Event:
    t: float            # seconds since start of history
    dhash: int
    session: int = 0


def score_history(events: List[Event], cfg: Dict = DEFAULT_CONFIG) -> Dict:
    """Score one device history. Returns max event-level risk and the signal breakdown."""
    ev = sorted(events, key=lambda e: e.t)
    w = cfg["weights"]
    max_risk = 0.0
    fired = {k: 0 for k in w}
    exact_repeats = 0
    near_repeats = 0
    per_event = []
    for i, e in enumerate(ev):
        sig = {k: 0.0 for k in w}
        dmin = None
        # 1. replay (history-level counts)
        win = [r for r in ev[:i] if e.t - r.t <= cfg["replay_window_hours"] * 3600]
        if win:
            dmin = min(hamming(e.dhash, r.dhash) for r in win)
            if dmin == 0:
                exact_repeats += 1
            elif dmin <= cfg["dhash_near_bits"]:
                near_repeats += 1
        prior = max(i, 1)
        if exact_repeats >= cfg["replay_exact_min_repeats"] and exact_repeats / prior >= cfg["replay_exact_min_fraction"]:
            sig["replay_exact"] = 1.0
        if (exact_repeats + near_repeats >= cfg["replay_near_min_repeats"]
                and (exact_repeats + near_repeats) / prior >= cfg["replay_near_min_fraction"]):
            sig["replay_near"] = 1.0
        # 2. burst
        burst = sum(1 for r in ev[: i + 1] if 0 <= e.t - r.t <= cfg["burst_window_minutes"] * 60)
        if burst >= cfg["burst_count_threshold"]:
            sig["burst"] = min(1.0, (burst - cfg["burst_count_threshold"] + 1) / 3.0)
        # 3. regularity over the last N inter-arrivals
        if i >= cfg["regularity_min_events"]:
            ts = [r.t for r in ev[i - cfg["regularity_min_events"]: i + 1]]
            ia = np.diff(ts)
            cv = float(np.std(ia) / max(np.mean(ia), 1e-9))
            if cv < cfg["regularity_cv_threshold"]:
                sig["regularity"] = 1.0 - cv / cfg["regularity_cv_threshold"]
        # 4. daily cap
        day = sum(1 for r in ev[: i + 1] if 0 <= e.t - r.t <= 86400)
        if day > cfg["daily_cap"]:
            sig["daily_cap"] = min(1.0, (day - cfg["daily_cap"]) / cfg["daily_cap"])
        # 5. session anomaly
        sess = len({r.session for r in ev[: i + 1] if 0 <= e.t - r.t <= 86400})
        if sess >= cfg["sessions_per_day_threshold"]:
            sig["session_anomaly"] = 1.0
        # noisy-OR combination
        risk = 1.0 - np.prod([1.0 - w[k] * sig[k] for k in w])
        for k in w:
            fired[k] += int(sig[k] > 0)
        max_risk = max(max_risk, float(risk))
        per_event.append({"index": i, "t": e.t, "risk": float(risk), "flagged": bool(risk >= cfg["flag_threshold"]),
                          "signals": sig, "min_hamming": dmin, "event": e})
    return {"risk": max_risk, "signals_fired": fired, "n_events": len(ev), "events": per_event}


def score_submission(history: List[Event], candidate: Event, cfg: Dict = DEFAULT_CONFIG) -> Dict:
    """Score a candidate new submission appended to a device history (mirrors TS scoreSubmission).

    Submission-level rule: the FIRST exact replay (dHash identical to an earlier photo of this device
    within the replay window) is rejected immediately. Device-level scoring (score_history) is unchanged.
    """
    all_ev = list(history) + [candidate]
    hs_events = score_history(all_ev, cfg)["events"]
    idx = max(i for i, pe in enumerate(hs_events) if pe["event"] is candidate)
    ev = {k: v for k, v in hs_events[idx].items() if k != "event"}
    ev["signals"] = dict(ev["signals"])
    if ev["min_hamming"] == 0:
        ev["signals"]["replay_exact"] = 1.0
        ev["risk"] = max(ev["risk"], cfg["weights"]["replay_exact"])
        ev["flagged"] = True
    return ev


# ---------------------------------------------------------------- synthetic benchmark
def _rand_hash(rng) -> int:
    return int(rng.integers(0, 2**63 - 1, dtype=np.int64)) << 1 | int(rng.integers(0, 2))


def _flip_bits(h: int, k: int, rng) -> int:
    for b in rng.choice(64, size=k, replace=False):
        h ^= (1 << int(b))
    return h


def _human_times(rng, days=14) -> List[float]:
    """Human care logger: ~Poisson daily activity with circadian preference (evening peak),
    occasional multi-log day, log-normal gaps."""
    ts = []
    for d in range(days):
        n = rng.poisson(1.1)
        if rng.random() < 0.25:
            n = 0  # skipped day
        for _ in range(n):
            # circadian: mixture of morning / evening
            hour = rng.normal(20, 1.8) if rng.random() < 0.6 else rng.normal(8, 1.5)
            hour = float(np.clip(hour, 0, 23.99))
            ts.append(d * 86400 + hour * 3600 + rng.uniform(0, 60))
    # sometimes humans log twice in a short span (photo + note)
    extra = []
    for t in ts:
        if rng.random() < 0.12:
            extra.append(t + rng.uniform(30, 400))
    return sorted(ts + extra)


def simulate(n_total=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    classes = ["human"] * int(n_total * 0.70) + ["exact_replay_bot"] * int(n_total * 0.075) + \
              ["near_replay_bot"] * int(n_total * 0.075) + ["burst_farm"] * int(n_total * 0.075) + \
              ["cron_bot"] * int(n_total * 0.075)
    histories = []
    for cls in classes:
        ev: List[Event] = []
        if cls == "human":
            ts = _human_times(rng)
            pool = [_rand_hash(rng) for _ in range(max(1, len(ts)))]
            recent_uploads: List[int] = []
            for j, t in enumerate(ts):
                if recent_uploads and rng.random() < 0.06:
                    # honest re-share of own earlier photo (a few days later), possibly re-encoded
                    h = recent_uploads[int(rng.integers(0, len(recent_uploads)))]
                    if rng.random() < 0.5:
                        h = _flip_bits(h, int(rng.integers(1, 4)), rng)
                else:
                    h = pool[j]
                recent_uploads.append(h)
                ev.append(Event(t, h, session=int(rng.integers(0, 2))))
            # heavy but honest users: some log several pets
            if rng.random() < 0.08:
                for t in _human_times(rng, days=14):
                    ev.append(Event(t + rng.uniform(0, 1200), _rand_hash(rng), session=0))
        elif cls == "exact_replay_bot":
            h = _rand_hash(rng)
            ts = _human_times(rng)
            if len(ts) < 6:
                ts = sorted(rng.uniform(0, 14 * 86400, 8))
            for t in ts:
                ev.append(Event(float(t), h if rng.random() < 0.85 else _rand_hash(rng), session=int(rng.integers(0, 3))))
        elif cls == "near_replay_bot":
            base = _rand_hash(rng)
            ts = _human_times(rng)
            if len(ts) < 6:
                ts = sorted(rng.uniform(0, 14 * 86400, 8))
            for j, t in enumerate(ts):
                # crop / brightness jitter / re-encode => small Hamming drift (1..6 bits), sometimes switch photo
                if j > 0 and rng.random() < 0.10:
                    base = _rand_hash(rng)
                h = base if rng.random() < 0.2 else _flip_bits(base, int(rng.integers(1, 7)), rng)
                ev.append(Event(float(t), h, session=int(rng.integers(0, 3))))
        elif cls == "burst_farm":
            n_bursts = int(rng.integers(2, 6))
            for b in range(n_bursts):
                start = rng.uniform(0, 14 * 86400)
                k = int(rng.integers(5, 25))
                gaps = rng.exponential(float(rng.uniform(5, 60)), k)  # seconds between submissions
                t = start
                for j in range(k):
                    t += gaps[j]
                    ev.append(Event(float(t), _rand_hash(rng), session=int(rng.integers(0, 8))))
        elif cls == "cron_bot":
            period = float(rng.choice([3600, 2 * 3600, 3 * 3600, 6 * 3600, 12 * 3600, 86400]))
            jitter = float(rng.choice([0.0, 0.01, 0.03, 0.06]))  # relative jitter
            start = rng.uniform(0, 86400)
            t = start
            while t < 14 * 86400:
                ev.append(Event(float(t), _rand_hash(rng), session=int(rng.integers(0, 2))))
                t += period * (1 + rng.normal(0, jitter))
        ev = sorted(ev, key=lambda e: e.t)
        histories.append((cls, ev))
    return histories


def evaluate(histories, cfg):
    rows = []
    for cls, ev in histories:
        s = score_history(ev, cfg)
        rows.append({"cls": cls, "risk": s["risk"], "n_events": s["n_events"], **{f"fired_{k}": v for k, v in s["signals_fired"].items()}})
    return rows


def metrics_at(y, s, thr):
    pred = (np.asarray(s) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "false_positive_rate": float(fp / max(fp + tn, 1)), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def main(out_dir="/workspace/petfinder-pawpledge/artifacts"):
    # threshold selection on a development benchmark (seed A), final metrics on an independent test benchmark (seed B)
    dev = simulate(2000, seed=SEED)
    test = simulate(2000, seed=SEED + 1)
    cfg = dict(DEFAULT_CONFIG)
    dev_rows = evaluate(dev, cfg)
    y_dev = np.array([r["cls"] != "human" for r in dev_rows]).astype(int)
    s_dev = np.array([r["risk"] for r in dev_rows])
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    # operating point: maximize F1 on dev subject to FPR <= 2%
    best = None
    for thr in grid:
        m = metrics_at(y_dev, s_dev, thr)
        if m["false_positive_rate"] <= 0.02 and (best is None or m["f1"] > best["f1"]):
            best = m
    cfg["flag_threshold"] = best["threshold"]
    test_rows = evaluate(test, cfg)
    y = np.array([r["cls"] != "human" for r in test_rows]).astype(int)
    s = np.array([r["risk"] for r in test_rows])
    op = metrics_at(y, s, cfg["flag_threshold"])
    fpr, tpr, thr = roc_curve(y, s)
    per_class = {}
    for cls in sorted(set(r["cls"] for r in test_rows)):
        m = [r for r in test_rows if r["cls"] == cls]
        flagged = np.mean([r["risk"] >= cfg["flag_threshold"] for r in m])
        per_class[cls] = {"n": len(m), "flag_rate_at_threshold": float(flagged),
                          "mean_risk": float(np.mean([r["risk"] for r in m])),
                          "mean_events": float(np.mean([r["n_events"] for r in m]))}
    # ablation: each signal alone (flag if signal fired at least once)
    ablation = {}
    for sig in cfg["weights"]:
        fired = np.array([r[f"fired_{sig}"] > 0 for r in test_rows]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, fired, labels=[0, 1]).ravel()
        ablation[sig] = {"precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
                         "false_positive_rate": float(fp / max(fp + tn, 1))}
    # dHash robustness check on real image transforms is done in dhash_check.py (optional)
    result = {
        "label": "SYNTHETIC adversarial benchmark - simulated device histories, not real user traffic",
        "benchmark_design": {
            "dev_seed": SEED, "test_seed": SEED + 1, "n_histories_each": 2000, "horizon_days": 14,
            "mix": {"human": 0.70, "exact_replay_bot": 0.075, "near_replay_bot": 0.075, "burst_farm": 0.075, "cron_bot": 0.075},
            "human": "Poisson ~1.1 logs/day with skipped days, circadian morning/evening mixture, occasional quick double log, 6% honest re-share of own earlier photo (half re-encoded, 1-3 bit drift), 8% multi-pet heavy users",
            "exact_replay_bot": "same dHash resubmitted on 85% of human-like timestamps",
            "near_replay_bot": "cropped/brightness-jittered/re-encoded replay: 1-6 bit dHash drift, 10% photo switch",
            "burst_farm": "2-5 bursts of 5-24 submissions with 5-60 s exponential gaps, up to 8 sessions",
            "cron_bot": "periodic schedule every 1-24 h with 0-6% relative jitter",
            "threshold_selection": "grid search on dev benchmark: max F1 subject to FPR <= 2%",
        },
        "dev_operating_point": best,
        "test": {
            "roc_auc": float(roc_auc_score(y, s)),
            "pr_auc": float(average_precision_score(y, s)),
            **op,
        },
        "test_per_class": per_class,
        "test_signal_ablation": ablation,
        "roc_curve": {"fpr": [float(v) for v in fpr], "tpr": [float(v) for v in tpr]},
        "config": cfg,
    }
    with open(os.path.join(out_dir, "antibot_config.json"), "w") as fh:
        json.dump({"config": cfg, "benchmark": {k: v for k, v in result.items() if k != "config"}}, fh, indent=1)
    import pandas as pd
    pd.DataFrame(test_rows).assign(split="test").to_csv(os.path.join(out_dir, "antibot_synthetic_test_scores.csv"), index=False)
    print(json.dumps({"dev": best, "test": result["test"], "per_class": per_class, "ablation": ablation}, indent=1))
    return result


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
