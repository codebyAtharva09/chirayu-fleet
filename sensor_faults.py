"""Slow sensor faults on the official test engines: bias, drift and a stuck reading on one sensor per engine.

The cleaner catches gaps, out-of-range values and spikes; these faults stay in range and grow slowly, so they need
the cross-sensor check (pm/sensor_check.py). For every test engine one sensor (drawn at random from the sensors
the model uses) goes wrong 15-60 cycles before the engine's last reading, in the direction that makes the engine
look healthier (the dangerous case: wear is hidden). Each fault is scored three ways on the deployed models
(serving/FDxxx.pkl, fitted on training engines only):
- clean: the untouched test set (also gives the checker's false-flag rate),
- faulty, unprotected: the models read the faulty sensor,
- faulty, protected: the checker names the sensor and the models read its estimate from the other sensors.
Writes artifacts/sensor_faults.json.

    python sensor_faults.py [--subsets FD001 FD003]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from pm import sequence_model
from pm.config import ARTIFACTS, ROOT, RUL_CAP, SEED, SUBSETS, WINDOW
from pm.data import default_data_dir, load_subset
from pm.features import build_features, make_windows, sequence_input, unit_bounds
from pm.metrics import rmse
from pm.sensor_check import SensorCheck, inject_slow_fault
from pm.serving import FleetModel, lgb_predict

KINDS = {"bias": {"size": 2.5}, "drift": {"rate": 0.1}, "stuck": {}}
BIAS_SIZE, DRIFT_RATE = 2.5, 0.1  # in within-regime noise sigmas: 2.5 sigma is about a whole life's wear on a sensor
ONSET_BEFORE_END = (15, 60)


def predict_all(fm, units, cycles, Z):
    """FleetModel.predict for the whole fleet at once (same models, same causal features)."""
    F = build_features(units, cycles, Z, fm.prep.sensors)
    W = make_windows(units, sequence_input(Z, cycles), WINDOW)
    gbm = np.mean([np.clip(lgb_predict(m, F), 0, RUL_CAP) for m in fm.lgb_models], axis=0)
    cnn = np.mean([np.clip(sequence_model.predict(n, W, "cpu"), 0, RUL_CAP) for n in fm.nets], axis=0)
    pred = fm.w * gbm + (1 - fm.w) * cnn
    lo, hi = fm.conformal.interval(pred)
    D = F[[f"dev_{s}" for s in fm.prep.sensors]].to_numpy()
    ratio = np.mean([hm.ratio(D) for hm in fm.health_folds], axis=0)
    alarm = fm.health.alarms(ratio, units)
    top = np.array(fm.prep.sensors)[np.argsort(-fm.health.contributions(D), axis=1)[:, :3]]
    return pred, lo, hi, ratio, alarm, top, fm.fault.predict(D)


def levels_at_end(fm, units, cycles, out, ok):
    """Replay the triage agent cycle by cycle (as in streaming) and return each engine's level at its last cycle."""
    pred, lo, hi, ratio, alarm, top, fault = out
    agent, levels = fm.new_agent(), {}
    for i in range(len(units)):
        levels[int(units[i])] = agent.step(int(units[i]), int(cycles[i]), float(pred[i]), float(lo[i]), float(hi[i]),
                                           float(ratio[i]), bool(alarm[i]), list(top[i]), fault[i], data_ok=bool(ok[i]))
    return levels


def run(subset, data_dir):
    t0 = time.time()
    fm = FleetModel.load(ROOT / "serving" / f"{subset}.pkl")
    sensors = fm.prep.sensors
    train, test = load_subset(data_dir, subset)
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    test = test.sort_values(["unit", "cycle"]).reset_index(drop=True)

    Ztr, _ = fm.prep.transform(train)
    utr = train["unit"].to_numpy()
    check = SensorCheck().fit(Ztr, utr, train[sensors].to_numpy())
    # direction that hides wear: against each sensor's average change from new to near failure
    rul = train["rul"].to_numpy()
    wear = Ztr[rul < 10].mean(0) - Ztr[rul > 150].mean(0)
    hide = -np.sign(wear)

    units, cycles = test["unit"].to_numpy(), test["cycle"].to_numpy()
    ends = np.array([e - 1 for _, e in unit_bounds(units)])
    y_end = np.minimum(test["rul"].to_numpy()[ends], RUL_CAP)
    true_end = test["rul"].to_numpy()[ends]
    regimes = fm.prep.regimes.predict(test)
    sd = np.vstack([fm.prep.normalizer.stats_[r][1] for r in regimes])  # within-regime noise sigma, per row

    def score(df):
        """Unprotected: the cleaner's verdict and values. Protected: the named sensor replaced and no longer
        counted against the cycle (as FleetModel.predict does with the check)."""
        Z, r, ok, _ = fm.prep.transform_with_quality(df)
        suspect, fixed = check.check(Z, units, df[sensors].to_numpy())
        ok_fixed = SensorCheck.retrust(fm.prep, df, r, units, suspect)
        return Z, ok, suspect, fixed, ok_fixed

    def summary(out, ok, rows=slice(None)):
        lv = levels_at_end(fm, units, cycles, out, ok)
        lv = np.array([lv[int(u)] for u in units[ends]])
        near20, near30 = true_end <= 20, true_end <= 30
        return {"rmse": round(rmse(y_end[rows], out[0][ends][rows]), 2),
                "critical_within_20": f"{int((lv[near20] == 'CRITICAL').sum())}/{int(near20.sum())}",
                "high_or_critical_within_30": f"{int(np.isin(lv[near30], ['HIGH', 'CRITICAL']).sum())}/{int(near30.sum())}"}

    Zc, okc, sc, Zc_fixed, okc_fixed = score(test)
    clean_out = predict_all(fm, units, cycles, Zc)
    flagged_clean = sc[ends] >= 0
    res = {"sensors": sensors, "threshold": round(check.threshold_, 2),
           "stuck_runs": dict(zip(sensors, check.flat_)),
           "clean": {**summary(clean_out, okc), "engines": len(ends),
                     "engines_falsely_flagged": int(flagged_clean.sum()),
                     "cycles_falsely_flagged_pct": round(100 * float((sc >= 0).mean()), 2),
                     "with_check": summary(predict_all(fm, units, cycles, Zc_fixed), okc_fixed)}}

    rng = np.random.default_rng(SEED)
    lives = cycles[ends]
    pick = rng.integers(0, len(sensors), len(ends))
    onset = np.maximum(12, lives - rng.integers(*ONSET_BEFORE_END, len(ends)) + 1)
    for kind in ("bias", "drift", "stuck"):
        bad = test.copy()
        bad[sensors] = bad[sensors].astype(float)
        for k, (s, e) in enumerate(unit_bounds(units)):
            j = pick[k]
            part = inject_slow_fault(bad.iloc[s:e], sensors[j], kind, onset[k], BIAS_SIZE, DRIFT_RATE,
                                     sd[s:e, j], hide[j])
            bad.iloc[s:e, bad.columns.get_loc(sensors[j])] = part[sensors[j]].to_numpy()
        Z, ok, suspect, fixed, ok_fixed = score(bad)
        raw_out = predict_all(fm, units, cycles, Z)
        fix_out = predict_all(fm, units, cycles, fixed)
        flagged = suspect[ends] >= 0
        right = flagged & (suspect[ends] == pick)
        first = []
        for k, (s, e) in enumerate(unit_bounds(units)):
            hits = np.flatnonzero(suspect[s:e] >= 0)
            if len(hits):
                first.append(int(cycles[s + hits[0]] - onset[k]))
        res[kind] = {
            "engines": len(ends), "flagged": int(flagged.sum()), "right_sensor": int(right.sum()),
            "flagged_pct": round(100 * flagged.mean(), 1),
            "right_sensor_pct_of_flagged": round(100 * right.sum() / max(flagged.sum(), 1), 1),
            "median_cycles_to_flag": float(np.median(first)) if first else None,
            "unprotected": summary(raw_out, ok), "protected": summary(fix_out, ok_fixed),
        }
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    ap.add_argument("--data", default=str(default_data_dir()))
    args = ap.parse_args()
    results = {"protocol": {"fault_per_engine": "one sensor, drawn at random from the model's sensors (seed 42)",
                            "onset": f"{ONSET_BEFORE_END[0]}-{ONSET_BEFORE_END[1]} cycles before the last reading",
                            "direction": "towards a healthy-looking value (hides wear)",
                            "bias_sigma": BIAS_SIZE, "drift_sigma_per_cycle": DRIFT_RATE,
                            "stuck": "reading frozen at its value at onset",
                            "models": "deployed serving/FDxxx.pkl, fitted on training engines only"}}
    for subset in args.subsets:
        results[subset] = run(subset, args.data)
        print(subset, json.dumps(results[subset]), flush=True)
    path = ARTIFACTS / "sensor_faults.json"
    if path.exists() and set(args.subsets) != set(SUBSETS):
        results = {**json.loads(path.read_text()), **results}
    path.write_text(json.dumps(results, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
