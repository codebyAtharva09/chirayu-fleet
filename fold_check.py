"""Validation checks a reviewer asked for, on artifacts and training engines only (the test answers only score):

1. Fold-local preprocessing. The pipeline fits regimes, sensor selection, cleaning and scaling once on all training
   engines, then runs grouped CV. Here the same LightGBM out-of-fold run is repeated with the preprocessing refitted
   inside every fold on that fold's training engines only, so the size of any leak into the CV numbers is measured.
3. A fair cost baseline. The agent's maintenance cost against the best fixed-interval schedule for each fleet,
   chosen with hindsight on the same engines (as favourable to fixed-interval servicing as it can be).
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


def deadlines(subset):
    """The agent's work-order deadlines on every cycle of the unseen test engines, against NASA's true failure cycle
    (last cycle + true RUL): does any order turn CRITICAL past its own deadline, and does every hard deadline fall
    before the real failure? (The replay never removes an engine, so an order left open past its deadline is
    reported as overdue at the end of the record.)"""
    from pm.agent import TriageAgent
    s = pd.read_csv(ROOT / "artifacts" / f"stream_{subset}.csv")
    rows = []
    for unit, g in s.groupby("unit"):
        agent, crit_at, deadline = TriageAgent(fleet=subset), None, None
        for r in g.itertuples():
            before = agent.work_orders.get(unit)
            was_critical = before is not None and before.severity == "CRITICAL"
            agent.step(unit, r.cycle, r.pred, r.lo90, r.hi90, r.health, False)
            wo = agent.work_orders.get(unit)
            if wo is not None and wo.severity == "CRITICAL" and not was_critical:
                crit_at, deadline = int(r.cycle), int(wo.required_by_cycle)
        if crit_at is None:
            continue
        failure = int(g["cycle"].iloc[-1] + g["true_rul"].iloc[-1])
        final = agent.work_orders[unit]
        rows.append({"late_at_escalation": crit_at > deadline,
                     "margin": failure - int(final.required_by_cycle),
                     "overdue_at_end": final.overdue_by > 0})
    df = pd.DataFrame(rows)
    return {"critical_orders": len(df), "escalated_past_own_deadline": int(df["late_at_escalation"].sum()),
            "hard_deadline_before_true_failure": int((df["margin"] > 0).sum()),
            "margin_cycles_median": float(df["margin"].median()), "margin_cycles_min": int(df["margin"].min()),
            "left_open_past_deadline_at_record_end": int(df["overdue_at_end"].sum())}


def cycle_only(data_dir, subset):
    """How much of the RUL an engine's age alone predicts: LightGBM on the cycle count only, same capped target,
    scored like the headline (last cycle of each official test engine, truth capped at 125)."""
    import lightgbm as lgb
    train, test = load_subset(data_dir, subset)
    y = np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=SEED, verbose=-1)
    model.fit(train[["cycle"]], y)
    last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1)
    return round(rmse(np.minimum(last["rul"].to_numpy(), RUL_CAP), clip(model.predict(last[["cycle"]]))), 2)


def cost_vs_best_fixed(data_dir):
    R = json.loads((ROOT / "artifacts" / "results.json").read_text())
    pc, totals = R["policy_cost"], R["policy_cost"]["totals"]
    lives = {s: load_subset(data_dir, s)[0].groupby("unit")["cycle"].max().to_numpy() for s in SUBSETS}

    def rate(engines, failures, cycles, ratio):
        return 1000 * (engines - failures + ratio * failures) / cycles

    agent = totals[f"lower_bound@{pc['agent_threshold']}"]
    out = {}
    for ratio in pc["by_ratio"]:
        r = float(ratio)
        engines = failures = cycles = 0
        intervals = {}
        for s, life in lives.items():
            best = min(((rate(len(life), int((life < T).sum()), int(np.where(life < T, life, T).sum()), r), T)
                        for T in range(30, int(life.max()) + 1)))
            T = best[1]
            intervals[s] = T
            engines, failures, cycles = engines + len(life), failures + int((life < T).sum()), cycles + int(np.where(life < T, life, T).sum())
        best_fixed = rate(engines, failures, cycles, r)
        ours = rate(agent["engines"], agent["failures"], agent["cycles"], r)
        out[ratio] = {"agent": round(ours, 3), "best_fixed_interval": round(best_fixed, 3),
                      "best_fixed_intervals": intervals, "best_fixed_failures": failures,
                      "saving_vs_best_fixed": round(1 - ours / best_fixed, 3),
                      "cross_validated_fixed_interval": round(pc["by_ratio"][ratio]["fixed_interval"], 3),
                      "saving_vs_cross_validated_fixed": round(1 - ours / pc["by_ratio"][ratio]["fixed_interval"], 3)}
    return out


def nested_threshold(data_dir, sweep=(0, 5, 10, 15, 20, 25, 30, 40, 50)):
    """The cost saving with the CRITICAL threshold chosen out of sample, fully nested. Inside each fleet, for each
    outer fold k of engines: the inner folds (all but k) are scored by LightGBM models and 90% bands refit WITHOUT
    fold k, the threshold is chosen on them, and it is then applied to fold k, scored by the usual out-of-fold
    model and band (fit on every fold but k). Fold k's labels never touch its own threshold. It uses the core
    CRITICAL rule (first cycle the band's lower edge reaches the threshold), isolating the threshold choice."""
    from pm.config import ALPHA
    from pm.conformal import MondrianConformal
    from run_experiments import NOTICE

    def outcomes(u, c, lo):
        out = []
        for unit in np.unique(u):
            rows = u == unit
            life, cyc, low = int(c[rows].max()), c[rows], lo[rows]
            per = {}
            for T in sweep:
                hit = np.flatnonzero(low <= T)
                lead = life - int(cyc[hit[0]]) if hit.size else -1
                per[T] = (False, life - lead) if lead >= NOTICE else (True, life)
            out.append(per)
        return out

    def rate(rows, T, ratio):
        failed = sum(r[T][0] for r in rows)
        return 1000 * (len(rows) - failed + ratio * failed) / sum(r[T][1] for r in rows), failed

    R = json.loads((ROOT / "artifacts" / "results.json").read_text())
    ratios = list(R["policy_cost"]["by_ratio"])
    scored = {r: [] for r in ratios}  # failure cost -> outcomes of every engine under its out-of-sample threshold
    chosen = {r: [] for r in ratios}
    fixed20 = []
    for subset in SUBSETS:
        train, _ = load_subset(data_dir, subset)
        train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
        u, y = train["unit"].to_numpy(), np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
        c = train["cycle"].to_numpy()
        folds, tuned = unit_folds(u, N_FOLDS, SEED), tuned_params(subset)
        F = features(Preprocessor().fit(train), train)

        def oof_over(keep):
            """Out-of-fold estimates and band lower edges over the folds in `keep`, using only those folds."""
            pred, lo = np.full(len(y), np.nan), np.full(len(y), np.nan)
            for j in keep:
                val, rest = folds == j, np.isin(folds, [f for f in keep if f != j])
                fit, inner = inner_split(u, rest, SEED + j)
                pred[val] = clip(fit_lgb(F[fit], y[fit], F[inner], y[inner], tuned).predict(F[val]))
            for j in keep:
                val, rest = folds == j, np.isin(folds, [f for f in keep if f != j])
                lo[val] = MondrianConformal(ALPHA).fit(pred[rest], y[rest]).interval(pred[val])[0]
            return lo

        lo_all = oof_over(list(range(N_FOLDS)))
        for k in range(N_FOLDS):
            inner_folds = [f for f in range(N_FOLDS) if f != k]
            lo_in = oof_over(inner_folds)
            m_in = np.isin(folds, inner_folds)
            inner_rows = outcomes(u[m_in], c[m_in], lo_in[m_in])
            outer_rows = outcomes(u[folds == k], c[folds == k], lo_all[folds == k])
            fixed20 += outer_rows
            for r in ratios:
                T = min(sweep, key=lambda T: rate(inner_rows, T, float(r))[0])
                chosen[r].append(T)
                scored[r] += [{"T": row[T]} for row in outer_rows]
    best_fixed = json.loads((ROOT / "artifacts" / "fold_check.json").read_text())["cost_vs_best_fixed_interval"]
    out = {}
    for r in ratios:
        nested, failures = rate(scored[r], "T", float(r))
        f20 = rate(fixed20, 20, float(r))[0]
        bf = best_fixed[r]["best_fixed_interval"]
        out[r] = {"nested_cost": round(nested, 3), "nested_failures": failures, "engines": len(scored[r]),
                  "thresholds_chosen": sorted(set(chosen[r])), "fixed_threshold_20_cost": round(f20, 3),
                  "best_fixed_interval": bf, "saving_nested_vs_best_fixed": round(1 - nested / bf, 3),
                  "saving_threshold_20_vs_best_fixed": round(1 - f20 / bf, 3)}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()))
    ap.add_argument("--cost-only", action="store_true", help="only refresh the cost comparison")
    ap.add_argument("--nested-only", action="store_true", help="only add the nested threshold check")
    args = ap.parse_args()
    path = ROOT / "artifacts" / "fold_check.json"
    if args.nested_only:
        out = json.loads(path.read_text())
        out["cost_threshold_chosen_out_of_sample"] = nested_threshold(args.data)
        path.write_text(json.dumps(out, indent=2))
        print(json.dumps(out["cost_threshold_chosen_out_of_sample"], indent=1))
        raise SystemExit
    if args.cost_only:
        out = json.loads(path.read_text())
        out["cost_vs_best_fixed_interval"] = cost_vs_best_fixed(args.data)
        for subset in SUBSETS:
            out[subset]["cycle_count_only_rmse"] = cycle_only(args.data, subset)
            out[subset]["work_order_deadlines"] = deadlines(subset)
        path.write_text(json.dumps(out, indent=2))
        print(json.dumps(out["cost_vs_best_fixed_interval"], indent=1))
        raise SystemExit
    out = {"cost_vs_best_fixed_interval": cost_vs_best_fixed(args.data)}
    for subset in SUBSETS:
        out[subset] = {"cycle_count_only_rmse": cycle_only(args.data, subset),
                       "work_order_deadlines": deadlines(subset),
                       "fold_local_preprocessing": fold_local(args.data, subset),
                       "test_trajectories": trajectories(subset)}
        print(subset, json.dumps(out[subset]), flush=True)
    (ROOT / "artifacts" / "fold_check.json").write_text(json.dumps(out, indent=2))
    print("wrote artifacts/fold_check.json")
