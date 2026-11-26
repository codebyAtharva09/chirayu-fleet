"""Retraining when new data arrives. A served model trained on one fleet receives new run-to-failure engines:
drift check -> trigger -> challenger -> gate -> promote -> canary check -> rollback, all recorded
in the MLflow registry.

    python retrain.py --data ../data/CMAPSS --incoming FD003         # one batch: a NASA subset
    python retrain.py --data ../data/CMAPSS --watch inbox            # watch a folder for new batches

In watch mode every new file dropped in the folder (C-MAPSS training format: engines that ran to failure)
goes through the data contract first; a file that breaks it moves to inbox/rejected with the reason, a good
one runs the flow and moves to inbox/processed. No one has to start the retraining.
"""
import argparse
import shutil
import time
from pathlib import Path

import mlflow

from pm import registry
from pm.data import load_run_to_failure
from pm.preprocess import DataContractError, enforce
from run_experiments import FLEET_MODEL, drift_demo


def report(out):
    t = out["trigger"]
    lines = [f"drift: {t['drifted_feature_share']:.0%} of features, error x{t['error_ratio']:.2f} -> "
             f"{'retrain' if t['fired'] else 'no retrain needed'}"]
    if "drift_tests" in out:
        d = out["drift_tests"]
        lines.append(f"second test: Wasserstein > 0.1 spreads on {d['wasserstein_over_0.1_share']:.0%} of features; "
                     f"predictions shifted by PSI {d['prediction_psi']:.2f}")
    if "label_delay" in out:
        ld = out["label_delay"]
        lines.append("estimated error on the new engines as they arrive (before any failed), by batch: "
                     + ", ".join(f"{r['estimated_rmse']:.1f}" for r in ld["batches"])
                     + f" vs {ld['reference_rmse_realised']:.1f} on the own fleet; realised once they failed: "
                     + ", ".join(f"{r['realised_rmse']:.1f}" for r in ld["batches"]))
    if t["fired"]:
        gate = {k: f"{v['champion']:.1f} -> {v['challenger']:.1f}" for k, v in out["gate"].items()}
        post, drill = out["post_deployment"], out["release_drill"]
        canary = (f" | canary on the next failures: {post['new_champion']:.1f} vs {post['previous']:.1f} -> "
                  f"{'kept' if post['passed'] else 'rolled back'}") if post else ""
        lines += [f"gate (RMSE champion -> challenger): {gate}", f"promoted: {out['promoted']}{canary}",
                  f"release drill: broken model RMSE {drill['new_champion']:.1f} -> "
                  f"{'rolled back automatically' if drill['rolled_back'] else 'NOT caught'} | registry: {out['registry']}"]
        if "timings_seconds" in out:
            ts = out["timings_seconds"]
            lines.append(f"timings: trigger to new champion {ts['trigger_to_new_champion']:.0f} s, "
                         f"bad release to rollback {ts['bad_release_to_rollback']:.1f} s")
    return "\n".join(lines)


def process_inbox(inbox, data_dir, reference, name):
    """Run the flow on every new file in `inbox`; returns {file name: outcome}."""
    inbox = Path(inbox)
    client = registry.setup("teliport-pm")  # before any run starts, so runs and their parents share one store
    outcomes = {}
    for path in sorted(p for p in inbox.iterdir() if p.is_file() and p.suffix in (".txt", ".csv")):
        done = inbox / "processed"
        try:
            batch = load_run_to_failure(path)
            enforce(batch, path.name)
            with mlflow.start_run(run_name=f"retrain on arrival: {path.name}"):
                mlflow.set_tag("trigger_source", "watch folder")
                out = drift_demo(data_dir, client, reference, path.stem, name, incoming_batch=batch)
            outcomes[path.name] = {"status": "processed", **{k: out[k] for k in (
                "trigger", "promoted", "post_deployment", "release_drill", "timings_seconds") if k in out}}
            print(f"[{path.name}]\n{report(out)}")
        except (DataContractError, ValueError) as err:
            done = inbox / "rejected"
            outcomes[path.name] = {"status": "rejected", "reason": str(err)}
            print(f"[{path.name}] rejected: {err}")
        done.mkdir(exist_ok=True)
        shutil.move(str(path), done / path.name)
        if outcomes[path.name]["status"] == "rejected":
            (done / f"{path.name}.reason.txt").write_text(outcomes[path.name]["reason"])
    return outcomes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--reference", default="FD001", help="subset the serving model was trained on")
    ap.add_argument("--incoming", default="FD003", help="subset the new engines come from")
    ap.add_argument("--watch", help="folder to watch for new batches of run-to-failure engines")
    ap.add_argument("--interval", type=float, default=10, help="seconds between checks of the watch folder")
    ap.add_argument("--once", action="store_true", help="with --watch: process what is there now and stop")
    ap.add_argument("--model", default=FLEET_MODEL, help="registered model name")
    args = ap.parse_args()
    client = registry.setup("teliport-pm")
    if args.watch:
        Path(args.watch).mkdir(parents=True, exist_ok=True)
        print(f"watching {args.watch} for new run-to-failure engines (Ctrl+C to stop)")
        while True:
            process_inbox(args.watch, args.data, args.reference, args.model)
            if args.once:
                break
            time.sleep(args.interval)
        return
    with mlflow.start_run(run_name=f"retrain {args.reference} -> {args.incoming}"):
        print(report(drift_demo(args.data, client, args.reference, args.incoming, args.model)))


if __name__ == "__main__":
    main()
