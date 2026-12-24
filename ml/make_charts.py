"""Publication-grade charts for the PawPledge Kaggle writeup and web app."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

ROOT = "/workspace/petfinder-pawpledge"
ART = os.path.join(ROOT, "artifacts")
CH = os.path.join(ART, "charts")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "figure.dpi": 110, "savefig.dpi": 180, "savefig.bbox": "tight",
})
TEAL, CORAL, NAVY, GOLD, GREY = "#0E8A8A", "#F26B5B", "#1F2A44", "#E3A72F", "#9AA3B2"


def chart_model_comparison(metrics, out):
    cv = metrics["cv"]
    names = [("majority", "Base-rate\nbaseline"), ("logreg", "Regularized\nlogistic"),
             ("lgbm_tabular", "Tabular\nLightGBM"), ("upgraded_raw", "Upgraded LightGBM\n+ text (raw)"),
             ("upgraded_platt", "Upgraded\n+ Platt"), ("upgraded_selected", "Upgraded + isotonic\n(selected)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, key, title, fmt in [(axes[0], "roc_auc", "ROC-AUC (pooled out-of-fold)", "{:.3f}"),
                               (axes[1], "pr_auc", "PR-AUC / Average Precision", "{:.3f}"),
                               (axes[2], "brier", "Brier score (lower is better)", "{:.3f}")]:
        vals = [cv[n]["pooled_oof"][key] for n, _ in names]
        errs = [cv[n]["fold_std"][key] for n, _ in names]
        colors = [GREY, GREY, NAVY, TEAL, TEAL, CORAL]
        bars = ax.bar(range(len(vals)), vals, yerr=errs, color=colors, capsize=3, width=0.7)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([lbl.replace("\n", " ") for _, lbl in names], fontsize=8.5, rotation=28, ha="right", rotation_mode="anchor")
        ax.set_title(title)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.012 if key != "brier" else 0.003), fmt.format(v),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        if key == "roc_auc":
            ax.set_ylim(0.4, 0.9)
        elif key == "pr_auc":
            ax.axhline(metrics["long_wait_rate"], color=CORAL, ls="--", lw=1)
            ax.text(0.0, metrics["long_wait_rate"] + 0.008, "prevalence {:.3f}".format(metrics["long_wait_rate"]), color=CORAL, fontsize=9)
            ax.set_ylim(0, 0.75)
        else:
            ax.set_ylim(0, 0.24)
    fig.suptitle("PawPledge Long-Wait Risk Model - strict 5-fold stratified CV (error bars = fold SD)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_calibration_lift(metrics, oof, out):
    y = oof["y"].values
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    for key, label, col in [("upgraded_raw", "raw LightGBM score", GREY), ("upgraded_selected", "after isotonic calibration", TEAL)]:
        tbl = metrics["calibration_tables"][key]
        ax.plot([r["mean_pred"] for r in tbl], [r["observed_rate"] for r in tbl], "o-", color=col, label=label, lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color=NAVY, lw=1, label="perfect calibration")
    ax.set_xlabel("Mean predicted risk (decile bins)")
    ax.set_ylabel("Observed long-wait rate")
    ax.set_title("Calibration (out-of-fold)")
    ax.legend(fontsize=9, loc="upper left")
    ax = axes[1]
    base = y.mean()
    fracs = np.linspace(0.02, 1.0, 50)
    for key, label, col in [("logreg", "Logistic", GREY), ("lgbm_tabular", "Tabular LightGBM", NAVY), ("upgraded_raw", "Upgraded + text", TEAL)]:
        p = oof[key].values
        order = np.argsort(-p, kind="mergesort")
        ys = [y[order[:max(1, int(round(f * len(y))))]].mean() / base for f in fracs]
        ax.plot(fracs * 100, ys, label=label, color=col, lw=2)
    ax.axhline(1, color=CORAL, ls="--", lw=1)
    for f, col in [(10, CORAL), (20, GOLD)]:
        ax.axvline(f, color=col, ls=":", lw=1.2)
    ax.set_xlabel("Share of profiles targeted, highest predicted risk first (%)")
    ax.set_ylabel("Lift vs. average long-wait rate")
    ax.set_title("Cumulative lift (out-of-fold)")
    ax.legend(fontsize=9)
    ax = axes[2]
    p = oof["upgraded_selected"].values
    dec = pd.qcut(pd.Series(p).rank(method="first", ascending=False), 10, labels=False)
    rates = [y[(dec == d).values].mean() * 100 for d in range(10)]
    cols = [CORAL if d < 2 else TEAL for d in range(10)]
    bars = ax.bar(range(1, 11), rates, color=cols)
    ax.axhline(base * 100, color=NAVY, ls="--", lw=1.2, label="overall {:.1f}%".format(base * 100))
    for b, v in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, "{:.0f}%".format(v), ha="center", fontsize=8.5)
    ax.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax.set_ylabel("Long-wait rate (%)")
    ax.set_title("Long-wait rate by predicted risk decile")
    ax.set_xticks(range(1, 11))
    ax.legend(fontsize=9)
    fig.suptitle("PawPledge Long-Wait Risk - calibration and targeting value", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_error_analysis(ea, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.5, 1.8]})
    for ax, grp, title in [(axes[0], "species", "By species"), (axes[1], "age_bin", "By age quantile bin"),
                           (axes[2], "state", "By Malaysian state")]:
        d = ea[ea.group == grp].copy()
        if grp == "state":
            d = d.sort_values("n", ascending=True)
        if grp == "age_bin":
            order = ["Age Q0-12% (youngest)", "Age Q12-25%", "Age Q25-38%", "Age Q38-50%", "Age Q50-62%",
                     "Age Q62-75%", "Age Q75-88%", "Age Q88-100% (oldest)"]
            d["o"] = d.value.map({v: i for i, v in enumerate(order)})
            d = d.sort_values("o")
        ypos = np.arange(len(d))
        auc = d.roc_auc.fillna(0).values
        colors = [GREY if n < 50 else TEAL for n in d.n]
        ax.barh(ypos, auc, color=colors, height=0.65)
        labels = ["{} (n={})".format(v, n) for v, n in zip(d.value, d.n)]
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=9)
        for i, (a, lw) in enumerate(zip(auc, d.long_wait_rate)):
            ax.text(a + 0.01, i, "AUC {:.3f} | LW {:.0f}%".format(a, lw * 100), va="center", fontsize=8.5)
        ax.set_xlim(0, 1.3)
        ax.axvline(0.5, color=CORAL, ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Out-of-fold ROC-AUC")
    fig.suptitle("Honest error analysis - upgraded model, grey = fewer than 50 profiles (unstable)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_antibot_cost(ab, cost, out):
    scores = pd.read_csv(os.path.join(ART, "antibot_synthetic_test_scores.csv"))
    thr = ab["config"]["flag_threshold"]
    y = (scores.cls != "human").astype(int).values
    s = scores.risk.values
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fpr, tpr, _ = roc_curve(y, s)
    ax = axes[0]
    t = ab["benchmark"]["test"]
    ax.plot(fpr, tpr, color=TEAL, lw=2.2, label="multi-signal scorer (AUC {:.3f})".format(t["roc_auc"]))
    ax.plot([0, 1], [0, 1], ls="--", color=GREY)
    ax.scatter([t["false_positive_rate"]], [t["recall"]], color=CORAL, zorder=5, s=60,
               label="operating point {:.2f}: recall {:.3f}, FPR {:.3f}".format(thr, t["recall"], t["false_positive_rate"]))
    ax.set_xlabel("False positive rate (humans flagged)")
    ax.set_ylabel("Recall (bots flagged)")
    ax.set_title("Anti-bot ROC - SYNTHETIC benchmark")
    ax.legend(fontsize=8.5, loc="lower right")
    ax = axes[1]
    cm = confusion_matrix(y, (s >= thr).astype(int), labels=[0, 1])
    ax.imshow(cm, cmap="GnBu")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else NAVY)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["allowed", "flagged"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["human", "bot"])
    ax.set_xlabel("Scorer decision"); ax.set_ylabel("Synthetic class")
    ax.grid(False)
    ax.set_title("Confusion matrix @ {:.2f} (held-out synthetic test)".format(thr))
    ax = axes[2]
    scen = ["low", "base", "high"]
    x = np.arange(3)
    net = [cost["funding"][k]["net_funds_usd_per_1000_mau"] for k in scen]
    a_cost = [cost["architecture_a_static_browser_ml"][k]["monthly_hosting_cost_usd"] or 0 for k in scen]
    b_cost = [cost["architecture_b_api_vlm"]["gemini-3.1-flash-lite"]["monthly_cost_per_1000_mau_" + k] for k in scen]
    b2 = [cost["architecture_b_api_vlm"]["claude-haiku-5.5"]["monthly_cost_per_1000_mau_" + k] for k in scen]
    w = 0.2
    ax.bar(x - 1.5 * w, net, w, color=TEAL, label="Net funds raised (scenario)")
    ax.bar(x - 0.5 * w, a_cost, w, color=NAVY, label="Arch A: static + browser ML")
    ax.bar(x + 0.5 * w, b_cost, w, color=CORAL, label="Arch B: Gemini 3.1 Flash-Lite API")
    ax.bar(x + 1.5 * w, b2, w, color=GOLD, label="Arch B: Claude Haiku 5.5 / GPT-6 Luna API")
    for xi, v in zip(x - 1.5 * w, net):
        ax.text(xi, v + 10, "USD {:,.0f}".format(v), ha="center", fontsize=9, fontweight="bold")
    for xi, v in zip(x + 0.5 * w, b_cost):
        ax.text(xi, v + 10, "{:.2f}".format(v), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in scen])
    ax.set_ylabel("USD per month per 1,000 active users")
    ax.set_title("Monthly cost vs. scenario net funds (per 1,000 MAU)")
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Abuse filtering benchmark (synthetic) and operating cost vs. funds", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    os.makedirs(CH, exist_ok=True)
    metrics = json.load(open(os.path.join(ART, "long_wait_metrics.json")))
    oof = pd.read_csv(os.path.join(ART, "long_wait_oof.csv"))
    ea = pd.read_csv(os.path.join(ART, "long_wait_error_analysis.csv"))
    ab = json.load(open(os.path.join(ART, "antibot_config.json")))
    cost = json.load(open(os.path.join(ART, "cost_margin.json")))
    chart_model_comparison(metrics, os.path.join(CH, "01_long_wait_model_comparison.png"))
    chart_calibration_lift(metrics, oof, os.path.join(CH, "02_calibration_and_lift.png"))
    chart_error_analysis(ea, os.path.join(CH, "03_error_analysis_species_age_state.png"))
    chart_antibot_cost(ab, cost, os.path.join(CH, "04_antibot_and_cost_margin.png"))
    print("charts written", sorted(os.listdir(CH)))


if __name__ == "__main__":
    main()
