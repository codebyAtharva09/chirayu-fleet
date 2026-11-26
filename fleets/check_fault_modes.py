"""Checks the unsupervised fault fingerprint against the compressor simulator's ground truth, which C-MAPSS
does not provide: when the deployed fleet model raises a work order on a held-out machine, does its suspected
fault name the machine's true failure mode? The fingerprint's clusters are unnamed ("mode A", "mode B"), so
they are matched to the true modes by the majority on the training machines, never on the test machines.

    python fleets/check_fault_modes.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pm.data import load_subset  # noqa: E402
from pm.serving import FleetModel  # noqa: E402


def main():
    fm = FleetModel.load(ROOT / "serving" / "COMP.pkl")
    train, test = load_subset(ROOT.parent / "data" / "fleets" / "COMP", "COMP")
    truth = pd.read_csv(Path(__file__).with_name("compressor_data") / "compressors_true_failure_modes.csv")
    true = {(r.set, r.unit): r.failure_mode for r in truth.itertuples()}

    def call(df):  # the fingerprint's verdict at the machine's latest cycle
        _, _, D, *_ = fm.predict(df.drop(columns=["unit", "rul"]), last_only=True)
        return fm.fault.predict(D)[0]

    names = Counter((call(g), true[("train", u)]) for u, g in train.groupby("unit"))
    label = {c: max((t for (cc, t) in names if cc == c), key=lambda t: names[(c, t)]) for c in fm.fault.names_}
    hits, calls = 0, 0
    for u, g in test.groupby("unit"):
        state = fm.assess(g.drop(columns=["unit", "rul"]), unit=int(u))
        if state["work_order"]:
            calls += 1
            hits += label[state["work_order"]["suspected_fault"]] == true[("test", u)]
    out = {"cluster_names_from_training": label, "held_out_work_orders": calls, "fault_correct": hits,
           "accuracy": hits / calls if calls else None}
    print(json.dumps(out, indent=2))
    (ROOT / "artifacts" / "fleets" / "COMP" / "fault_mode_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
