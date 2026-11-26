"""Why the model works and how sure the numbers are, on the official NASA test sets (last cycle, truth capped
at 125): ablations of the design choices, a shuffled-target control, the spread over training seeds, bootstrap
confidence intervals, and where the error sits (by remaining life, operating regime and history length).

Ablations retrain LightGBM (90–100% of the blend) with the pipeline's folds and seeds, one design choice
removed at a time. Differences come with a paired bootstrap over test engines, so a gap smaller than the
noise of a 100-engine test set is reported as such. Nothing here feeds back into the model: choosing a design
by its test-set score would leak the test set into it.

    python analysis.py --data ../data/CMAPSS
"""
import argparse
import json

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from pm import registry
from pm.config import ARTIFACTS, N_FOLDS, RUL_CAP, SEED, SUBSETS
from pm.data import load_subset
from pm.features import build_features
from pm.preprocess import Preprocessor
from run_experiments import LGB_PARAMS, clip, inner_split, last_rows, log, sample_weight, tuned_params, unit_folds

VARIANTS = {
    "full design": {},
    "no own-baseline deviation": {"drop": ("dev_",)},
    "no rolling-window features": {"drop": ("ewm_", "mean", "std", "slope")},
    "no regime normalisation": {"regimes": False},
    "no near-failure weighting": {"weights": False},
    "no engine age (cycle count)": {"drop": ("cycle",)},
}
CONTROL = "shuffled training targets (sanity control)"  # must be far worse, or the model learns something else
SEEDS = [SEED + i for i in range(5)]  # fold assignment and LightGBM seed both change
RUL_BANDS = [(0, 30), (31, 60), (61, 125), (126, 10_000)]  # true remaining life at the last test cycle
SHORT_HISTORY = 50  # test engines observed for fewer cycles than this
BOOTSTRAP = 2000


def fit(X, y, Xv, yv, weighted, seed, params=None):
    model = lgb.LGBMRegressor(**{**LGB_PARAMS, **(params or {}), "random_state": seed})
    model.fit(X, y, sample_weight=sample_weight(y) if weighted else None, eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def predict_variant(train, test, regimes=True, drop=(), weights=True, shuffle=False, seed=SEED, params=None):
    """Test-set predictions at each engine's last cycle, averaged over the pipeline's five folds."""
    prep = Preprocessor(regimes=regimes).fit(train)
    utr, ute = train["unit"].to_numpy(), test["unit"].to_numpy()
    Ztr, _ = prep.transform(train)
    Zte, _ = prep.transform(test)
    Ftr = build_features(utr, train["cycle"].to_numpy(), Ztr, prep.sensors)
    Fte = build_features(ute, test["cycle"].to_numpy(), Zte, prep.sensors)
    cols = [c for c in Ftr.columns if not c.startswith(drop)] if drop else list(Ftr.columns)
    y = np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    if shuffle:
        y = np.random.default_rng(seed).permutation(y)
    folds, pred = unit_folds(utr, N_FOLDS, seed), np.zeros(len(Fte))
    for k in range(N_FOLDS):
        part, inner = inner_split(utr, folds != k, seed + k)
        model = fit(Ftr.loc[part, cols], y[part], Ftr.loc[inner, cols], y[inner], weights, seed, params)
        pred += clip(model.predict(Fte[cols])) / N_FOLDS
    return pred[last_rows(ute)]


def rmse(err):
    return float(np.sqrt(np.mean(err ** 2)))


def bootstrap(err, rng):
    """95% interval of RMSE over test engines resampled with replacement."""
    idx = rng.integers(0, len(err), (BOOTSTRAP, len(err)))
    return [float(v) for v in np.percentile(np.sqrt((err[idx] ** 2).mean(axis=1)), [2.5, 97.5])]


def paired_delta(err_variant, err_full, rng):
    """RMSE(variant) - RMSE(full design) with a 95% paired-bootstrap interval."""
    idx = rng.integers(0, len(err_full), (BOOTSTRAP, len(err_full)))
    deltas = np.sqrt((err_variant[idx] ** 2).mean(axis=1)) - np.sqrt((err_full[idx] ** 2).mean(axis=1))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": rmse(err_variant) - rmse(err_full), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def breakdown(shipped, train, test):
    """Where the deployed blend's error and band coverage sit, from its own test predictions."""
    truth_raw = shipped["true_rul"].to_numpy()
    truth = np.minimum(truth_raw, RUL_CAP)
    err = shipped["pred"].to_numpy() - truth
    inside = (truth >= shipped["lo90"].to_numpy()) & (truth <= shipped["hi90"].to_numpy())

    def cell(mask):
        return {"engines": int(mask.sum()), "rmse": rmse(err[mask]) if mask.any() else None,
                "bias": float(err[mask].mean()) if mask.any() else None,
                "coverage": float(inside[mask].mean()) if mask.any() else None}

    out = {"by_true_rul": {f"{lo}-{hi}" if hi < 10_000 else f">{lo - 1}": cell((truth_raw >= lo) & (truth_raw <= hi))
                           for lo, hi in RUL_BANDS}}
    lengths = test.groupby("unit")["cycle"].max().reindex(shipped["unit"]).to_numpy()
    out["short_history"] = {"threshold_cycles": SHORT_HISTORY, "short": cell(lengths < SHORT_HISTORY),
                            "rest": cell(lengths >= SHORT_HISTORY)}
    prep = Preprocessor().fit(train)  # regimes from the training engines, as in the pipeline
    last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit").loc[shipped["unit"]]
    regime = prep.regimes.predict(last.reset_index())
    if len(set(regime)) > 1:
        out["by_regime_at_last_cycle"] = {str(r): cell(regime == r) for r in sorted(set(regime))}
    # error against uncapped truth: the expected underestimation of engines far from failure, from the cap
    out["mean_error_vs_uncapped_truth"] = {
        k: float((shipped["pred"].to_numpy() - truth_raw)[m].mean()) if m.any() else None
        for k, m in {"true RUL <= 125": truth_raw <= RUL_CAP, "true RUL > 125": truth_raw > RUL_CAP}.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out = {"bootstrap_resamples": BOOTSTRAP, "variants": list(VARIANTS), "control": CONTROL, "seeds": SEEDS,
           "subsets": {}}
    for subset in SUBSETS:
        train, test = load_subset(args.data, subset)
        train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
        test = test.sort_values(["unit", "cycle"]).reset_index(drop=True)
        truth = np.minimum(test["rul"].to_numpy()[last_rows(test["unit"].to_numpy())], RUL_CAP).astype(float)
        tuned = tuned_params(subset)  # the pipeline's own settings for this subset
        errs = {name: predict_variant(train, test, params=tuned, **cfg) - truth for name, cfg in VARIANTS.items()}
        shipped = pd.read_csv(ARTIFACTS / f"test_predictions_{subset}.csv")  # the pipeline's blended predictions
        err_blend = shipped["pred"].to_numpy() - np.minimum(shipped["true_rul"].to_numpy(), RUL_CAP)
        res = {"blend": {"rmse": rmse(err_blend), "ci95": bootstrap(err_blend, rng)}, "variants": {}}
        for name, err in errs.items():
            res["variants"][name] = {"rmse": rmse(err), "ci95": bootstrap(err, rng)}
            if name != "full design":
                res["variants"][name]["vs_full"] = paired_delta(err, errs["full design"], rng)
        res["control"] = {"rmse": rmse(predict_variant(train, test, shuffle=True, params=tuned) - truth)}
        by_seed = [res["variants"]["full design"]["rmse"]] + [
            rmse(predict_variant(train, test, seed=s, params=tuned) - truth) for s in SEEDS[1:]]
        res["seed_spread"] = {"rmse": by_seed, "mean": float(np.mean(by_seed)), "std": float(np.std(by_seed, ddof=1))}
        res["breakdown"] = breakdown(shipped, train, test)
        out["subsets"][subset] = res
        log(f"{subset}: " + " | ".join(f"{n} {v['rmse']:.2f}" for n, v in res["variants"].items())
            + f" | control {res['control']['rmse']:.1f} | seeds {res['seed_spread']['mean']:.2f}±{res['seed_spread']['std']:.2f}")

    (ARTIFACTS / "analysis.json").write_text(json.dumps(out, indent=2))
    registry.setup("teliport-pm")
    with mlflow.start_run(run_name="analysis: ablations, control, seeds, bootstrap"):
        mlflow.set_tag("code_version", registry.code_version())
        for subset, res in out["subsets"].items():
            mlflow.log_metrics({f"{subset}.{n.replace(' ', '_').replace('(', '').replace(')', '')}.rmse": v["rmse"]
                                for n, v in res["variants"].items()})
            mlflow.log_metrics({f"{subset}.shuffled_control.rmse": res["control"]["rmse"],
                                f"{subset}.seed_mean.rmse": res["seed_spread"]["mean"],
                                f"{subset}.seed_std.rmse": res["seed_spread"]["std"]})
        mlflow.log_artifact(str(ARTIFACTS / "analysis.json"))
    log(f"wrote {ARTIFACTS / 'analysis.json'}")


if __name__ == "__main__":
    main()
