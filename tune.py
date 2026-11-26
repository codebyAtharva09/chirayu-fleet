"""Hyperparameter search for the LightGBM RUL model on training engines only: grouped 5-fold cross-validation
with the pipeline's own folds, early stopping on an inner engine-grouped split, never the test set. A setting is
adopted for a subset only if it beats the current one out of fold by at least MIN_GAIN on average and on at least
4 of the 5 folds; otherwise the current setting stays. The decision and its evidence go to tuned_params.json,
which the pipeline reads.

    python tune.py --data ../data/CMAPSS            # about 30-40 minutes on a laptop
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from pm.config import N_FOLDS, ROOT, RUL_CAP, SEED, SUBSETS
from pm.data import load_subset
from pm.features import build_features
from pm.preprocess import Preprocessor
from run_experiments import LGB_PARAMS, clip, inner_split, log, sample_weight, unit_folds

TRIALS = 24
MIN_GAIN = 0.02  # 2% lower out-of-fold RMSE
SPACE = {"learning_rate": [0.02, 0.03, 0.05], "num_leaves": [15, 31, 63, 127], "min_child_samples": [20, 40, 80, 160],
         "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.4, 0.55, 0.7, 0.85], "reg_lambda": [0.0, 1.0, 5.0, 20.0],
         "max_depth": [-1, 8, 12]}
OUT = ROOT / "tuned_params.json"


def oof_rmse(F, y, units, folds, params):
    """Per-fold out-of-fold RMSE of LightGBM with `params` (the pipeline's folds, inner split and weights)."""
    per_fold = []
    for k in range(N_FOLDS):
        val = folds == k
        fit, inner = inner_split(units, ~val, SEED + k)
        m = lgb.LGBMRegressor(**{**LGB_PARAMS, **params})
        m.fit(F[fit], y[fit], sample_weight=sample_weight(y[fit]), eval_set=[(F[inner], y[inner])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        per_fold.append(float(np.sqrt(np.mean((clip(m.predict(F[val])) - y[val]) ** 2))))
    return per_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--trials", type=int, default=TRIALS)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for subset in args.subsets:
        t0 = time.time()
        train, _ = load_subset(args.data, subset)  # the test set is not even loaded into the search
        train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
        prep = Preprocessor().fit(train)
        Z, _ = prep.transform(train)
        units = train["unit"].to_numpy()
        F = build_features(units, train["cycle"].to_numpy(), Z, prep.sensors)
        y = np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
        folds = unit_folds(units, N_FOLDS, SEED)
        base = oof_rmse(F, y, units, folds, {})
        best, best_params = base, {}
        for _ in range(args.trials):
            params = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
            params = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, np.floating) else v)
                      for k, v in params.items()}
            score = oof_rmse(F, y, units, folds, params)
            if np.mean(score) < np.mean(best):
                best, best_params = score, params
        gain = 1 - np.mean(best) / np.mean(base)
        folds_better = int(sum(b < a for a, b in zip(base, best)))
        adopt = bool(best_params) and bool(gain >= MIN_GAIN) and folds_better >= 4
        out[subset] = {"adopted": adopt, "params": best_params if adopt else {},
                       "oof_rmse_current": float(np.mean(base)), "oof_rmse_best": float(np.mean(best)),
                       "gain": float(gain), "folds_better": folds_better, "trials": args.trials,
                       "candidate": best_params, "minutes": round((time.time() - t0) / 60, 1)}
        log(f"{subset}: OOF RMSE {np.mean(base):.3f} -> {np.mean(best):.3f} ({gain:+.1%}, {folds_better}/5 folds) "
            f"{'ADOPTED' if adopt else 'kept current'}")
        OUT.write_text(json.dumps(out, indent=2))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()
