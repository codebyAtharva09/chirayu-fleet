"""Writes the dashboard's data snapshot (src/data/*.json) from the pipeline's reference artifacts, so every number the
console shows is the number in the deck, the README and the model card.

    python dashboard/export_data.py            # from the repository root, after run_all.py

Fleet replay, orders and accuracy: artifacts/results.json, stream_FD001.csv, work_orders_FD001.json.
Self-healing MLOps tab: the loop on the served fleet-FD001 bundle (artifacts/served_retrain.json), the same run the deck
reports; the most drifted features come from the pipeline's drift check (results.json drift_demo).
Fleet drop-down: public/fleets/FD00x.json, every test engine of each fleet cycle by cycle with its orders
(stream_FD00x.csv, work_orders_FD00x.json); loaded by the browser when that fleet is chosen.

    python dashboard/export_data.py --fleets-only   # only public/fleets (e.g. after a partial run)
"""
import sys
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART, OUT = ROOT / "artifacts", Path(__file__).resolve().parent / "src" / "data"
FLEETS_OUT = Path(__file__).resolve().parent / "public" / "fleets"
LEVELS = ["NORMAL", "WATCH", "HIGH", "CRITICAL"]


def stream_units(fleet):
    stream = pd.read_csv(ART / f"stream_{fleet}.csv")
    units = {}
    for unit, g in stream.groupby("unit"):
        g = g.sort_values("cycle")
        units[str(int(unit))] = {"pred": g["pred"].round(1).tolist(), "lo": g["lo90"].round(1).tolist(),
                                 "hi": g["hi90"].round(1).tolist(), "lvl": [LEVELS.index(x) for x in g["level"]],
                                 "true": g["true_rul"].astype(int).tolist(), "h": g["health"].round(2).tolist()}
    return units


def export_fleets():
    """One file per fleet for the console's fleet drop-down."""
    FLEETS_OUT.mkdir(parents=True, exist_ok=True)
    for fleet in ("FD001", "FD002", "FD003", "FD004"):
        orders = json.loads((ART / f"work_orders_{fleet}.json").read_text())
        (FLEETS_OUT / f"{fleet}.json").write_text(json.dumps({"fleet": fleet, "units": stream_units(fleet), "orders": orders},
                                                              separators=(",", ":")))
    print("wrote", ", ".join(sorted(p.name for p in FLEETS_OUT.glob("*.json"))))


def main():
    R = json.loads((ART / "results.json").read_text())
    SR = json.loads((ART / "served_retrain.json").read_text())
    FC = json.loads((ART / "fold_check.json").read_text())
    S = R["subsets"]

    units = stream_units("FD001")
    (OUT / "fleet.json").write_text(json.dumps({"units": units}, separators=(",", ":")))
    (OUT / "orders.json").write_text((ART / "work_orders_FD001.json").read_text())

    fleets = {}
    for x, s in S.items():
        snap, t = s["test_fleet_snapshot"], s["test"]
        fleets[x] = {"rmse": t["ens"]["rmse"], "ridge": t["ridge"]["rmse"], "nasa": t["ens"]["nasa_score"],
                     "coverage": s["conformal"]["coverage_test_last_cycle"], "rmse_uncapped": t["ens"]["rmse_uncapped_truth"],
                     "critical_recall": [FC[x]["test_trajectories"]["of_those_flagged_critical_in_time"], FC[x]["test_trajectories"]["engines_ending_within_20_cycles"]],
                     "critical_precision": snap["critical_precision_true_rul_le_30"], "engines": sum(snap["levels"].values()),
                     "detected_before_failure": s["health"]["detected_before_failure"],
                     "median_lead": s["health"]["median_lead_cycles"]}
    cost = FC["cost_vs_best_fixed_interval"]["50"]
    d, g, can, ct = SR["drift"], SR["gate"], SR["canary"], SR["test_confirmation_after_decision"]
    forced = SR["forced_drill"]
    drift = {
        "trigger": {"drifted_feature_share": d["psi_over_0.2_share"], "error_ratio": d["error_ratio"],
                    "thresholds": d["thresholds"], "fired": d["fired"]},
        "gate": {"FD003_held_out": g["FD003_held_out"],
                 "FD001_held_out": {"champion": g["FD001_guard"]["champion_out_of_fold"], "challenger": g["FD001_guard"]["challenger"]}},
        "post_deployment": {"new_champion": can["new_champion"], "previous": can["previous"], "passed": can["passed"]},
        "release_drill": {"defect": forced["defect"], "rolled_back": forced["rolled_back"],
                          "agreement": 1 - forced["label_free_check"]["critical_call_disagreement"],
                          "seconds_to_rollback": round(forced["seconds_to_rollback"])},
        "timings_seconds": {"retrain_to_promotion": SR["retrain_to_promotion_seconds"]},
        "flow_engines": SR["engines"],
        "registry": {"start": SR["registry"]["champion"], "challenger": SR["registry"]["challenger"],
                     "champion_after_flow": SR["registry"]["serving_after_flow"]},
        "top_drifted": R["drift_demo"]["top_drifted"],
        "test_confirmation_after_decision": {k: {"initial": v["champion"]["rmse"], "in_service": v["in_service"]["rmse"]}
                                             for k, v in ct.items()},
    }
    results = {"fleets": fleets, "cost": {"ratio": 50, "fixed": cost["best_fixed_interval"], "agent": cost["agent"], "threshold": 20},
               "drills": S["FD001"]["agent_drills"], "sensors": {x: {"kept": s["data"]["sensors_kept"], "dropped": s["data"]["sensors_dropped"]}
                                                                 for x, s in S.items()},
               "drift": drift,
               "near_failure_in_time": [sum(FC[x]["test_trajectories"]["of_those_flagged_critical_in_time"] for x in S),
                                        sum(FC[x]["test_trajectories"]["engines_ending_within_20_cycles"] for x in S)]}
    (OUT / "results.json").write_text(json.dumps(results))
    print("wrote", ", ".join(p.name for p in OUT.glob("*.json")))
    export_fleets()


if __name__ == "__main__":
    export_fleets() if "--fleets-only" in sys.argv else main()
