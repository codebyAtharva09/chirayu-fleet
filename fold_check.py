"""Validation checks a reviewer asked for, on artifacts and training engines only (the test answers only score):

1. Fold-local preprocessing. The pipeline fits regimes, sensor selection, cleaning and scaling once on all training
   engines, then runs grouped CV. Here the same LightGBM out-of-fold run is repeated with the preprocessing refitted
   inside every fold on that fold's training engines only, so the size of any leak into the CV numbers is measured.
2. Full test-trajectory decisions. The agent's level on every cycle of every official test engine (never used to
   fit, calibrate or choose anything): when it first raised CRITICAL, and how far from failure the engine really was.

    python fold_check.py --data ../data/CMAPSS      # -> artifacts/fold_check.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm.data import default_data_dir, load_subset
from pm.features import build_features
from pm.metrics import rmse
from pm.preprocess import Preprocessor
from run_experiments import N_FOLDS, RUL_CAP, SEED, clip, fit_lgb, inner_split, tuned_params, unit_folds

ROOT = Path(__file__).resolve().parent
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def features(prep, df):
    Z, _ = prep.transform(df)
    return build_features(df["unit"].to_numpy(), df["cycle"].to_numpy(), Z, prep.sensors)


def fold_local(data_dir, subset):
    train, _ = load_subset(data_dir, subset)
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    u, y = train["unit"].to_numpy(), np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    folds, tuned = unit_folds(u, N_FOLDS, SEED), tuned_params(subset)
    glob_prep = Preprocessor().fit(train)
    F_glob = features(glob_prep, train)
    oof_glob, oof_local, sensor_sets, regimes = np.zeros(len(y)), np.zeros(len(y)), [], []
    for k in range(N_FOLDS):
        val = folds == k
        fit, inner = inner_split(u, ~val, SEED + k)
        m = fit_lgb(F_glob[fit], y[fit], F_glob[inner], y[inner], tuned)
        oof_glob[val] = clip(m.predict(F_glob[val]))
        prep = Preprocessor().fit(train[~val])  # this fold's training engines only
        F = features(prep, train)
        m = fit_lgb(F[fit], y[fit], F[inner], y[inner], tuned)
        oof_local[val] = clip(m.predict(F[val]))
        sensor_sets.append(sorted(prep.sensors))
        regimes.append(int(prep.regimes.k_))
    return {"oof_rmse_global_preprocessing": round(rmse(y, oof_glob), 3),
            "oof_rmse_fold_local_preprocessing": round(rmse(y, oof_local), 3),
            "difference": round(rmse(y, oof_local) - rmse(y, oof_glob), 3),
            "sensors_same_in_every_fold": all(s == sorted(glob_prep.sensors) for s in sensor_sets),
            "regimes_same_in_every_fold": all(r == int(glob_prep.regimes.k_) for r in regimes)}


def trajectories(subset):
    s = pd.read_csv(ROOT / "artifacts" / f"stream_{subset}.csv")
    rows = []
    for unit, g in s.groupby("unit"):
        crit = g[g["level"] == "CRITICAL"]
        rows.append({"unit": unit, "true_rul_at_end": int(g["true_rul"].iloc[-1]),
                     "true_rul_at_first_critical": int(crit["true_rul"].iloc[0]) if len(crit) else None})
    df = pd.DataFrame(rows)
    flagged = df.dropna(subset=["true_rul_at_first_critical"])
    first = flagged["true_rul_at_first_critical"]
    due = df[df["true_rul_at_end"] <= 20]  # engines whose record ends inside the CRITICAL window
    return {"test_engines": len(df), "engines_ever_critical": len(flagged),
            "true_rul_at_first_critical": {"median": float(first.median()) if len(first) else None,
                                           "p10": float(first.quantile(0.1)) if len(first) else None,
                                           "min": float(first.min()) if len(first) else None},
            "first_critical_with_true_rul_le_40": int((first <= 40).sum()),
            "first_critical_too_early_true_rul_gt_60": int((first > 60).sum()),
            "engines_ending_within_20_cycles": len(due),
            "of_those_flagged_critical_in_time": int(due["true_rul_at_first_critical"].notna().sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()))
    args = ap.parse_args()
    out = {}
    for subset in SUBSETS:
        out[subset] = {"fold_local_preprocessing": fold_local(args.data, subset),
                       "test_trajectories": trajectories(subset)}
        print(subset, json.dumps(out[subset]), flush=True)
    (ROOT / "artifacts" / "fold_check.json").write_text(json.dumps(out, indent=2))
    print("wrote artifacts/fold_check.json")
