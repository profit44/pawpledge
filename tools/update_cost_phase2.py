
"""Phase 2: fold the measured production transfer + browser latency into cost_margin.json (artifacts + web copy)."""
import json, sys

ROOT = "/workspace/petfinder-pawpledge"
tm = json.load(open(f"{ROOT}/tools/transfer_measured.json"))
lat = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None
home = tm["routes"]["/"]
first = home["first_visit_wire_bytes"]
model_wire = next(f["wire"] for f in home["files"] if f["path"] == "/data/long_wait_model.json")
samples_wire = next(f["wire"] for f in home["files"] if f["path"] == "/data/sample_pets.json")
shell_wire = first - model_wire - samples_wire

for p in [f"{ROOT}/artifacts/cost_margin.json", f"{ROOT}/web/public/data/cost_margin.json"]:
    c = json.load(open(p))
    usage = c["assumptions"]["usage_per_mau"]
    reval = c["assumptions"]["repeat_session_revalidation_bytes_assumption"]
    phase2 = {
        "measured_at": tm["measured_at"],
        "method": tm["method"],
        "first_visit_transfer_gz_bytes": first,
        "long_wait_model_wire_bytes": model_wire,
        "sample_pets_wire_bytes": samples_wire,
        "app_shell_and_prefetch_wire_bytes": shell_wire,
        "phase1_app_shell_assumption_bytes": c["assumptions"]["app_shell_gz_bytes_assumption"],
        "per_route_first_visit_wire_bytes": {k: v["first_visit_wire_bytes"] for k, v in tm["routes"].items()},
        "note": "Cold first visit of the home route of the Next.js static export, gzip on the wire, including Next.js prefetch of the other routes.",
    }
    if lat:
        phase2["browser_latency"] = lat
    c["phase2_measured_bundle"] = {
        "first_visit_transfer_gz_bytes": first,
        "measured_at": tm["measured_at"],
        "note": f"app shell + prefetch {shell_wire/1024:.1f} KB + long-wait model {model_wire/1024:.1f} KB + starter profiles {samples_wire/1024:.1f} KB (gzip on the wire)",
    }
    c["phase2_measured"] = phase2
    arch = {}
    for k, u in usage.items():
        per_user = first + (u["sessions_per_month"] - 1) * reval
        gb = per_user * 1000 / 1e9
        arch[k] = {
            "transfer_gb_per_1000_mau": gb,
            "vercel_hobby_included_gb": 100,
            "share_of_vercel_hobby_transfer": gb / 100,
            "monthly_hosting_cost_usd": 0.0,
            "server_inference_cost_usd": 0.0,
        }
    c["architecture_a_static_browser_ml_phase2_measured"] = arch
    base_per_user = first + (usage["base"]["sessions_per_month"] - 1) * reval
    c["hosting_break_even_phase2_measured"] = {
        "vercel_hobby_transfer_limit_gb": 100,
        "base_transfer_bytes_per_mau": base_per_user,
        "mau_until_vercel_hobby_transfer_exceeded": 100e9 / base_per_user,
    }
    json.dump(c, open(p, "w"), indent=1)
print(json.dumps({"first": first, "model": model_wire, "samples": samples_wire, "shell": shell_wire}))
