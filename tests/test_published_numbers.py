"""Tie published PawPledge numbers to recomputed results.

Run from the repository root:
    python3 -m pytest tests/test_published_numbers.py
or
    python3 tests/test_published_numbers.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")


def _oof():
    with open(os.path.join(ART, "long_wait_oof.csv"), newline="") as fh:
        return list(csv.DictReader(fh))


def _auc(y, p):
    # Mann-Whitney AUC with tie handling.
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks = [0.0] * len(p)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    rank_sum = sum(r for r, yy in zip(ranks, y) if yy == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _top_rate(y, p, frac=0.10):
    n = len(y)
    k = int(round(n * frac))
    order = sorted(range(n), key=lambda i: -p[i])
    return sum(y[i] for i in order[:k]) / k


def _brier(y, p):
    return sum((a - b) ** 2 for a, b in zip(y, p)) / len(y)


class PublishedNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _oof()
        cls.y = [int(r["y"]) for r in cls.rows]
        cls.metrics = json.load(open(os.path.join(ART, "long_wait_metrics.json")))
        cls.writeup = open(os.path.join(ROOT, "docs", "KAGGLE_WRITEUP.md"), encoding="utf-8").read()
        cls.readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()

    def test_row_count_and_base_rate(self):
        self.assertEqual(len(self.rows), 14652)
        self.assertEqual(self.metrics["n_rows"], 14652)
        rate = sum(self.y) / len(self.y)
        self.assertAlmostEqual(rate, 0.2719082719082719, places=6)
        self.assertIn("14,652", self.writeup)
        self.assertIn("27.2%", self.writeup)

    def test_cv_table_matches_oof(self):
        expected = {
            "majority": (0.500, 0.272, 0.198, 0.99),
            "logreg": (0.745, 0.514, 0.168, 2.28),
            "lgbm_tabular": (0.770, 0.560, 0.161, 2.45),
            "upgraded_selected": (0.803, 0.615, 0.150, 2.68),
        }
        base = sum(self.y) / len(self.y)
        for name, (auc, ap, brier, lift) in expected.items():
            p = [float(r[name]) for r in self.rows]
            got_auc = _auc(self.y, p)
            got_brier = _brier(self.y, p)
            got_lift = _top_rate(self.y, p) / base
            stored = self.metrics["cv"][name]["pooled_oof"]
            self.assertAlmostEqual(got_auc, stored["roc_auc"], places=6)
            self.assertAlmostEqual(got_brier, stored["brier"], places=6)
            self.assertAlmostEqual(got_lift, stored["lift_top10"], places=6)
            self.assertEqual(round(got_auc, 3), auc)
            self.assertEqual(round(stored["pr_auc"], 3), ap)
            self.assertEqual(round(got_brier, 3), brier)
            self.assertEqual(round(got_lift, 2), lift)

    def test_top_decile_rate_in_writeup(self):
        p = [float(r["upgraded_selected"]) for r in self.rows]
        rate = _top_rate(self.y, p)
        self.assertAlmostEqual(rate, 0.7296928327645051, places=6)
        self.assertIn("73.0%", self.writeup)
        raw = [float(r["upgraded_raw"]) for r in self.rows]
        self.assertEqual(round(_auc(self.y, raw), 3), 0.804)
        self.assertIn("0.804", self.writeup)

    def test_group_counts_add_up(self):
        with open(os.path.join(ART, "long_wait_error_analysis.csv"), newline="") as fh:
            groups = list(csv.DictReader(fh))
        totals = {}
        for g in groups:
            totals[g["group"]] = totals.get(g["group"], 0) + int(g["n"])
        self.assertEqual(totals["species"], 14652)
        self.assertEqual(totals["age_bin"], 14652)
        self.assertEqual(totals["state"], 14652)
        by_state = {g["value"]: int(g["n"]) for g in groups if g["group"] == "state"}
        self.assertEqual(by_state["Selangor"], 8522)
        self.assertEqual(by_state["Kuala Lumpur"], 3750)
        self.assertEqual(by_state["Sabah"], 22)
        self.assertEqual(by_state["Sarawak"], 13)
        self.assertEqual(by_state["Labuan"], 3)
        self.assertEqual(by_state["Kelantan"], 14)

    def test_text_gain_share(self):
        self.assertEqual(round(self.metrics["svd_gain_share"] * 100, 1), 62.6)
        self.assertIn("62.6%", self.writeup)

    def test_starter_queue_uses_held_out_scores(self):
        samples = json.load(open(os.path.join(ART, "sample_pets.json")))["samples"]
        public = json.load(open(os.path.join(ROOT, "web", "public", "data", "sample_pets.json")))["samples"]
        self.assertEqual(len(samples), 50)
        self.assertEqual(samples, public)
        for s in samples:
            row = self.rows[int(s["source_row"])]
            self.assertEqual(int(row["y"]), int(s["historical_long_wait"]))
            self.assertAlmostEqual(float(s["held_out_risk_calibrated"]), float(row["upgraded_selected"]), places=12)
            self.assertEqual(int(s["held_out_fold"]), int(row["fold"]))
        home = open(os.path.join(ROOT, "web", "src", "app", "page.tsx"), encoding="utf-8").read()
        dash = open(os.path.join(ROOT, "web", "src", "app", "dashboard", "page.tsx"), encoding="utf-8").read()
        pledge = open(os.path.join(ROOT, "web", "src", "app", "pledge-paws", "page.tsx"), encoding="utf-8").read()
        self.assertIn("held_out_risk_calibrated", home)
        self.assertIn("held_out_risk_calibrated", dash)
        self.assertIn("held_out_risk_calibrated", pledge)
        self.assertNotIn("risk: predict(model, s).risk_calibrated", home)

    def test_cost_table_uses_measured_transfer(self):
        cost = json.load(open(os.path.join(ART, "cost_margin.json")))
        measured = cost["architecture_a_static_browser_ml_phase2_measured"]
        self.assertAlmostEqual(measured["base"]["transfer_gb_per_1000_mau"], 0.827065, places=6)
        self.assertEqual(cost["phase2_measured_bundle"]["first_visit_transfer_gz_bytes"], 823993)
        self.assertAlmostEqual(cost["hosting_break_even_phase2_measured"]["mau_until_vercel_hobby_transfer_exceeded"], 120909.48111696179, places=3)
        bench = open(os.path.join(ROOT, "web", "src", "app", "benchmarks", "page.tsx"), encoding="utf-8").read()
        self.assertIn("architecture_a_static_browser_ml_phase2_measured", bench)
        self.assertIn("0.83 GB", self.writeup)
        self.assertIn("120,000 MAU", self.writeup)

    def test_writeup_word_limit_and_simulation_label(self):
        plain = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", self.writeup)
        words = re.findall(r"\b[\w'’-]+\b", plain)
        self.assertLessEqual(len(words), 1500)
        self.assertIn("SIMULATED", self.writeup)
        self.assertIn("invented", self.writeup.lower())
        self.assertNotIn("Cost Proof", open(os.path.join(ROOT, "web", "src", "app", "benchmarks", "page.tsx"), encoding="utf-8").read())

    def test_sensitivity_claims_match_saved_audit(self):
        audit = json.load(open(os.path.join(ROOT, "docs", "audit_sensitivity.json")))
        dep = audit["deployed_in_sample"]
        self.assertEqual(round(dep["deployed_in_sample_cal_auc"], 3), 0.993)
        self.assertEqual(round(dep["deployed_in_sample_top10"] * 100, 1), 99.7)
        self.assertEqual(round(dep["oof_cal_auc"], 3), 0.803)
        grp = audit["description_grouped_cv"]
        self.assertEqual(grp["held_out_rows_sharing_description_with_train_under_random_cv"], 1179)
        self.assertEqual(round(grp["grouped_raw_roc_auc"], 3), 0.792)
        self.assertEqual(round(grp["random_stratified_raw_top10_rate"] * 100, 1), 74.1)
        self.assertEqual(round(grp["grouped_raw_top10_rate"] * 100, 1), 69.6)
        for phrase in ["0.993", "99.7%", "1,179", "0.792", "69.6%", "70.6%", "75.3%", "0.796", "0.811", "71.8%", "74.1%"]:
            self.assertIn(phrase, self.writeup)


if __name__ == "__main__":
    unittest.main()
