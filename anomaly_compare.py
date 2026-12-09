"""Our health monitor (Hotelling T², pm/health.py) against an Isolation Forest, on the same footing.

Both are fitted on the healthy early cycles (11-50) of the same training engines, calibrated to the same per-cycle
false-alarm quantile on held-out engines, and need the same 3 cycles in a row to raise an alarm. They are judged
out of fold on every training engine, which runs to failure, so the lead time is known:
- detected: share of engines with an alarm before failure,
- median and 10th-percentile lead (cycles between the first alarm and failure),
- late: engines whose first alarm comes with 30 cycles or fewer left,
- false early alarms: engines alarmed in their first 50 cycles, when they are healthy.
Writes artifacts/anomaly_compare.json.

    python anomaly_compare.py [--data DIR]
"""
import argparse
import json
import time

import numpy as np
from sklearn.ensemble import IsolationForest

from pm.config import ARTIFACTS, N_FOLDS, SEED, SUBSETS
from pm.data import default_data_dir, load_subset
from pm.features import build_features, unit_bounds
from pm.health import HealthMonitor
from pm.preprocess import Preprocessor
from run_experiments import inner_split, unit_folds


class ForestMonitor(HealthMonitor):
    """Same protocol as HealthMonitor (healthy window, calibration quantile, persistence); the score is an
    Isolation Forest's anomaly score instead of Hotelling T²."""

    def fit(self, D, cycles):
        self.forest_ = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(D[self._healthy(cycles)])
        return self

    def score(self, D):
        return -self.forest_.score_samples(D)  # higher = more anomalous, always positive


def judge(monitor, ratio, units, cycles, rul):
    alarm = monitor.alarms(ratio, units)
    leads, early = [], []
    for s, e in unit_bounds(units):
        hits = np.flatnonzero(alarm[s:e])
        leads.append(int(rul[s + hits[0]]) if len(hits) else None)
        early.append(bool(alarm[s:e][cycles[s:e] <= monitor.healthy_until].any()))
    found = [x for x in leads if x is not None]
    return {"engines": len(leads), "detected_pct": round(100 * len(found) / len(leads), 1),
            "median_lead": float(np.median(found)) if found else None,
            "p10_lead": round(float(np.percentile(found, 10)), 1) if found else None,
            "late_le_30": int(sum(x <= 30 for x in found)) + leads.count(None),
            "false_early_pct": round(100 * float(np.mean(early)), 1)}


def run(data_dir, subset):
    train, _ = load_subset(data_dir, subset)
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    prep = Preprocessor().fit(train)
    Z, _ = prep.transform(train)
    units, cycles, rul = train["unit"].to_numpy(), train["cycle"].to_numpy(), train["rul"].to_numpy()
    D = build_features(units, cycles, Z, prep.sensors)[[f"dev_{s}" for s in prep.sensors]].to_numpy()
    folds = unit_folds(units, N_FOLDS, SEED)
    out = {}
    for name, cls in (("Hotelling T² (ours)", HealthMonitor), ("Isolation Forest", ForestMonitor)):
        t0, ratio = time.time(), np.zeros(len(units))
        for k in range(N_FOLDS):
            val = folds == k
            fit, inner = inner_split(units, ~val, SEED + k)
            m = cls().fit(D[fit], cycles[fit]).calibrate(D[inner], cycles[inner])
            ratio[val] = m.ratio(D[val])
        out[name] = {**judge(cls(), ratio, units, cycles, rul), "seconds": round(time.time() - t0, 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()))
    args = ap.parse_args()
    res = {"protocol": "fit on cycles 11-50 of training engines, per-cycle threshold = 99.5% quantile of healthy "
                       "cycles on held-out engines, alarm after 3 cycles in a row; 5 engine folds, judged out of fold"}
    for subset in SUBSETS:
        res[subset] = run(args.data, subset)
        print(subset, json.dumps(res[subset]), flush=True)
    (ARTIFACTS / "anomaly_compare.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", ARTIFACTS / "anomaly_compare.json")


if __name__ == "__main__":
    main()
