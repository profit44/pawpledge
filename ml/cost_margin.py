"""Operating cost & margin model for PawPledge (per 1,000 monthly active users).

Measured inputs: artifact byte sizes (raw + gzip -9) and single-thread CPU latency of the
pure-Python reference evaluator.
Scenario inputs (clearly labelled assumptions, NOT observed revenue): usage per active user,
API token counts per analysis, sponsorship conversion and amounts, payment-processor fees.

Price sources (fetched 24 Dec 2026):
  * Google Gemini Developer API pricing: Gemini 3.1 Flash-Lite $0.25 / 1M input tokens (text/image), $1.50 / 1M output.
  * Anthropic pricing: Claude Haiku 5.5 $0.10 / 1M input tokens, $0.50 / 1M output tokens.
  * OpenAI API pricing: GPT-6 Luna (smallest current tier listed) $0.10 / 1M input, $0.50 / 1M output (short context, standard).
  * Vercel Hobby: $0/month, 100 GB Fast Data Transfer and 1M CDN requests included.
  * Cloudflare Pages Free: static asset requests are free and unlimited.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time

ART = "/workspace/petfinder-pawpledge/artifacts"

API_PRICES = {
    "gemini-3.1-flash-lite": {"input_per_m": 0.25, "output_per_m": 1.50, "source": "https://ai.google.dev/gemini-api/docs/pricing"},
    "claude-haiku-5.5": {"input_per_m": 0.10, "output_per_m": 0.50, "source": "https://docs.anthropic.com/en/docs/about-claude/pricing"},
    "gpt-6-luna": {"input_per_m": 0.10, "output_per_m": 0.50, "source": "https://platform.openai.com/docs/pricing"},
}

# Usage scenarios per monthly active user (assumptions)
USAGE = {
    "low": {"sessions_per_month": 2, "photo_checks_per_month": 1, "text_checks_per_month": 1, "paid_pledges_per_month": 0.5},
    "base": {"sessions_per_month": 4, "photo_checks_per_month": 3, "text_checks_per_month": 3, "paid_pledges_per_month": 1.0},
    "high": {"sessions_per_month": 8, "photo_checks_per_month": 6, "text_checks_per_month": 6, "paid_pledges_per_month": 2.0},
}
# Tokens per API analysis (assumptions): one photo (~1024px) + prompt, or profile text + prompt
TOKENS = {
    "photo_check": {"input": 1300, "output": 200},
    "text_check": {"input": 700, "output": 150},
}
HOST_MONTHLY_FIXED = {"low": 0.0, "base": 0.0, "high": 0.0}  # free static hosting within included quotas

# Fundraising scenarios per 1,000 MAU (assumptions, not observed revenue)
FUNDING = {
    "low": {"share_users_sponsoring": 0.02, "avg_monthly_pledge_usd": 3.0, "sponsor_match_usd_per_1000_mau": 0.0},
    "base": {"share_users_sponsoring": 0.05, "avg_monthly_pledge_usd": 5.0, "sponsor_match_usd_per_1000_mau": 50.0},
    "high": {"share_users_sponsoring": 0.10, "avg_monthly_pledge_usd": 8.0, "sponsor_match_usd_per_1000_mau": 150.0},
}
PROCESSOR_PCT = 0.03   # assumption: ~3% payment processing on donations
PROCESSOR_FIXED = 0.30  # assumption: ~$0.30 per transaction
AVG_TX_USD = {"low": 3.0, "base": 5.0, "high": 8.0}


def sizes(path):
    b = open(path, "rb").read()
    return {"bytes": len(b), "gzip_bytes": len(gzip.compress(b, 9))}


def measure_latency(n=300):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import reference_eval as R
    art = json.load(open(os.path.join(ART, "long_wait_model.json")))
    ref = json.load(open("/workspace/petfinder-pawpledge/tests/fixtures/long_wait_parity_reference.json"))
    inputs = ref["inputs"][:n]
    # warm-up
    for p in inputs[:10]:
        R.predict(art, p)
    t0 = time.perf_counter()
    for p in inputs:
        R.predict(art, p)
    dt = time.perf_counter() - t0
    full_ms = dt / len(inputs) * 1000
    # tree-only latency (features precomputed)
    feats = [R.build_features(p, art) for p in inputs]
    t0 = time.perf_counter()
    for x in feats:
        R.calibrate(art.get("calibration"), R.raw_score(art["model"], x))
    tree_ms = (time.perf_counter() - t0) / len(feats) * 1000
    # LightGBM python latency on precomputed features, single thread
    import numpy as np
    import lightgbm as lgb  # noqa
    return {"reference_python_end_to_end_ms_per_profile": full_ms,
            "reference_python_tree_eval_ms_per_profile": tree_ms,
            "n_profiles_timed": len(inputs),
            "note": "Single-thread CPython reference evaluator incl. TF-IDF/SVD feature building; a browser JS engine is typically faster than CPython, but browser latency must be measured in Phase 2."}


def main():
    files = ["long_wait_model.json", "photo_coach_model.json", "antibot_config.json", "sample_pets.json",
             "long_wait_parity_reference.json", "cost_margin.json"]
    sz = {}
    for f in files:
        p = os.path.join(ART, f)
        if os.path.exists(p) and f != "cost_margin.json":
            sz[f] = sizes(p)
    lat = measure_latency()
    model_gz = sz["long_wait_model.json"]["gzip_bytes"]
    photo_gz = sz["photo_coach_model.json"]["gzip_bytes"]
    anti_gz = sz["antibot_config.json"]["gzip_bytes"]
    samples_gz = sz["sample_pets.json"]["gzip_bytes"]
    APP_SHELL_GZ = 250_000  # assumption for Phase 2 app shell (HTML/JS/CSS/maps) - to be replaced by measured build size
    first_load_bytes = APP_SHELL_GZ + model_gz + photo_gz + anti_gz
    users = 1000

    arch_a = {}
    for k, u in USAGE.items():
        # first session downloads everything; later sessions revalidate via ETag (~1 KB assumed)
        per_user = first_load_bytes + samples_gz + (u["sessions_per_month"] - 1) * 1024
        gb = per_user * users / 1e9
        arch_a[k] = {
            "transfer_gb_per_1000_mau": gb,
            "vercel_hobby_included_gb": 100,
            "share_of_vercel_hobby_transfer": gb / 100,
            "monthly_hosting_cost_usd": 0.0 if gb < 100 else None,
            "server_inference_cost_usd": 0.0,
            "client_cpu_ms_per_prediction_reference": lat["reference_python_end_to_end_ms_per_profile"],
        }

    arch_b = {}
    for model, price in API_PRICES.items():
        per_photo = (TOKENS["photo_check"]["input"] * price["input_per_m"] + TOKENS["photo_check"]["output"] * price["output_per_m"]) / 1e6
        per_text = (TOKENS["text_check"]["input"] * price["input_per_m"] + TOKENS["text_check"]["output"] * price["output_per_m"]) / 1e6
        row = {"usd_per_photo_check": per_photo, "usd_per_text_check": per_text, "price_source": price["source"],
               "input_per_m": price["input_per_m"], "output_per_m": price["output_per_m"]}
        for k, u in USAGE.items():
            analyses = users * (u["photo_checks_per_month"] + u["text_checks_per_month"])
            row[f"monthly_cost_per_1000_mau_{k}"] = users * (u["photo_checks_per_month"] * per_photo + u["text_checks_per_month"] * per_text)
            row[f"analyses_per_1000_mau_{k}"] = analyses
        arch_b[model] = row

    funding = {}
    for k, f in FUNDING.items():
        gross = users * f["share_users_sponsoring"] * f["avg_monthly_pledge_usd"] + f["sponsor_match_usd_per_1000_mau"]
        n_tx = users * f["share_users_sponsoring"] * USAGE[k]["paid_pledges_per_month"]
        fees = gross * PROCESSOR_PCT + n_tx * PROCESSOR_FIXED if gross > 0 else 0.0
        # sponsor match assumed invoiced, no processor fee -> approximate by applying pct only to user pledges
        user_gross = users * f["share_users_sponsoring"] * f["avg_monthly_pledge_usd"]
        fees = user_gross * PROCESSOR_PCT + n_tx * PROCESSOR_FIXED
        net = gross - fees
        funding[k] = {**f, "gross_usd_per_1000_mau": gross, "transactions": n_tx, "processor_fees_usd": fees,
                      "net_funds_usd_per_1000_mau": net}

    margins = {}
    for k in ["low", "base", "high"]:
        net = funding[k]["net_funds_usd_per_1000_mau"]
        margins[k] = {
            "net_funds_usd_per_1000_mau": net,
            "arch_a_cost_usd": arch_a[k]["monthly_hosting_cost_usd"],
            "arch_a_margin_usd": net - (arch_a[k]["monthly_hosting_cost_usd"] or 0.0),
            "arch_a_cost_share_of_net_funds": (arch_a[k]["monthly_hosting_cost_usd"] or 0.0) / net if net else None,
        }
        for model in API_PRICES:
            c = arch_b[model][f"monthly_cost_per_1000_mau_{k}"]
            margins[k][f"arch_b_{model}_cost_usd"] = c
            margins[k][f"arch_b_{model}_margin_usd"] = net - c
            margins[k][f"arch_b_{model}_cost_share_of_net_funds"] = c / net if net else None

    # Break-even analysis requested by host: cost per analysis vs funds
    break_even = {}
    for model in API_PRICES:
        be = {}
        for k in ["low", "base", "high"]:
            c = arch_b[model][f"monthly_cost_per_1000_mau_{k}"]
            net_per_pledge = AVG_TX_USD[k] * (1 - PROCESSOR_PCT) - PROCESSOR_FIXED
            be[k] = {
                "api_cost_usd_per_1000_mau": c,
                "net_usd_per_avg_pledge": net_per_pledge,
                "paid_pledges_needed_to_cover_api_cost_per_1000_mau": c / net_per_pledge,
                "scenario_paid_pledges_per_1000_mau": funding[k]["transactions"],
            }
        # MAU at which Architecture A exceeds Vercel Hobby included transfer (then needs paid plan / Cloudflare)
        break_even[model] = be
    per_user_transfer = first_load_bytes + samples_gz + (USAGE["base"]["sessions_per_month"] - 1) * 1024
    hosting_break = {
        "vercel_hobby_transfer_limit_gb": 100,
        "base_transfer_bytes_per_mau": per_user_transfer,
        "mau_until_vercel_hobby_transfer_exceeded": 100e9 / per_user_transfer,
        "cloudflare_pages_free": "static asset bandwidth free/unlimited per Cloudflare Pages docs",
    }
    # API cost per analysis expressed as share of one net pledge
    per_analysis = {m: {"photo_check_usd": arch_b[m]["usd_per_photo_check"], "text_check_usd": arch_b[m]["usd_per_text_check"]} for m in API_PRICES}

    out = {
        "measured": {"artifact_sizes": sz, "latency": lat},
        "assumptions": {
            "usage_per_mau": USAGE, "tokens_per_api_analysis": TOKENS, "funding_scenarios": FUNDING,
            "processor_fee": {"pct": PROCESSOR_PCT, "fixed_usd": PROCESSOR_FIXED},
            "app_shell_gz_bytes_assumption": APP_SHELL_GZ,
            "repeat_session_revalidation_bytes_assumption": 1024,
            "label": "Usage, token counts, funding and fee values are scenario assumptions, not observed live revenue.",
        },
        "architecture_a_static_browser_ml": arch_a,
        "architecture_b_api_vlm": arch_b,
        "api_cost_per_analysis": per_analysis,
        "funding": funding,
        "margins": margins,
        "break_even": break_even,
        "hosting_break_even": hosting_break,
    }
    with open(os.path.join(ART, "cost_margin.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"sizes": sz, "latency": lat, "A": arch_a, "B": {m: {k: v for k, v in r.items() if "base" in k or "usd_per" in k} for m, r in arch_b.items()},
                      "funding": funding, "margins": margins, "hosting": hosting_break}, indent=1))
    return out


if __name__ == "__main__":
    main()
