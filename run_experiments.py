"""End-to-end run on the NASA C-MAPSS subsets: cross-fitted RUL models, calibrated
intervals, health monitor, fault-mode fingerprints, closed-loop triage-agent replay,
robustness to corrupted data and a drift -> retrain -> champion/challenger demo.

    python run_experiments.py --data ../data/CMAPSS            # all four subsets
    python run_experiments.py --data ../data/CMAPSS --quick    # FD001, few epochs (smoke test)

Writes artifacts/results.json plus predictions, work orders and an example trajectory.
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
from mlflow import MlflowClient
from scipy.stats import wasserstein_distance
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from pm import registry, sequence_model
from pm.agent import LEVELS, AgentConfig, TriageAgent
from pm.config import ALPHA, ARTIFACTS, N_FOLDS, ROOT, RUL_CAP, SEED, SENSORS, SUBSETS, WINDOW
from pm.conformal import MondrianConformal
from pm.data import load_subset
from pm.fault_modes import FaultModeFingerprint, reference_direction
from pm.features import build_features, make_windows, sequence_input, unit_bounds
from pm.sensor_check import SensorCheck
from pm.serving import FleetModel
from pm.health import HealthMonitor
from pm.metrics import nasa_score, psi, rmse
from pm.preprocess import Preprocessor, enforce, inject_faults

LGB_PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
    n_estimators=4000, n_jobs=16, verbose=-1, random_state=SEED,
)
NOTICE = 5  # a failure counts as prevented only with at least this many cycles of notice
SHOP_CAPACITY = [0.75, 1.0, 1.25, 1.5]  # shop removal capacity as a share of the fleet's average need
SERVING = ARTIFACTS.parent / "serving"  # one deployable FleetModel per subset (kept out of the MLflow artifacts)
# Training engines kept out of every drift-demo model: the promotion gate, and the batch of failures that
# arrives after a promotion and decides whether to keep it or roll back.
FLOW_ENGINES = {"reference_gate": 20, "incoming_gate": 25, "incoming_post": 25}
POST_DEPLOY_TOLERANCE = 1.05  # roll back when the new champion is more than 5% worse than the model it replaced
FLEET_MODEL = "rul-fleet"  # registered model name in MLflow
RETRAIN_TRIGGER = {"drifted_feature_share": 0.25, "error_ratio": 1.3}  # retrain when either threshold is reached
CRITICAL_SWEEP = (0, 5, 10, 15, 20, 25, 30, 40, 50)  # CRITICAL thresholds replayed for the cost model
COST_RATIOS = (5, 10, 20, 50, 100)  # an in-service failure costs this many planned shop visits
FAILURE_COST_RATIO = 50  # planning assumption for a safety-critical engine fleet; the sweep shows every ratio
DRILL_CYCLES = 5  # length of the injected sensor-bus failure and model outage in the agent drills

warnings.filterwarnings("ignore", message=".*eval_set.*")


def environment():
    """Versions of the packages that produced this run (provenance next to the code hash and data hashes)."""
    from importlib.metadata import version
    return {"python": sys.version.split()[0], **{name: version(name) for name in (
        "numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "torch", "mlflow")}}


def is_cmapss(subset):
    return subset in SUBSETS


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def file_hashes(data_dir, subset):
    """Data version: SHA-256 of every input file, stored with the run's results."""
    names = (f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt")
    return {n: hashlib.sha256((Path(data_dir) / n).read_bytes()).hexdigest()[:16] for n in names}


def sample_weight(y):
    """Near-failure rows are the rare, costly class: weight rises to 2x at failure."""
    return 1.0 + (RUL_CAP - y) / RUL_CAP


def tuned_params(subset):
    """LightGBM settings a grouped-CV search on training engines adopted for this subset (tune.py), or none."""
    path = ROOT / "tuned_params.json"
    entry = json.loads(path.read_text()).get(subset, {}) if path.exists() else {}
    return entry.get("params", {}) if entry.get("adopted") else {}


def fit_lgb(X_fit, y_fit, X_val, y_val, params=None):
    model = lgb.LGBMRegressor(**{**LGB_PARAMS, **(params or {})})
    model.fit(X_fit, y_fit, sample_weight=sample_weight(y_fit), eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def clip(p):
    return np.clip(p, 0, RUL_CAP)


def unit_folds(units, n_folds, seed):
    order = np.random.default_rng(seed).permutation(np.unique(units))
    fold_of = {u: i % n_folds for i, u in enumerate(order)}
    return np.array([fold_of[u] for u in units])


def inner_split(units, mask, seed, frac=0.12, min_units=8):
    """Hold out a few training engines for early stopping and threshold calibration."""
    cand = np.unique(units[mask])
    held = np.random.default_rng(seed).choice(cand, max(min_units, int(round(frac * len(cand)))), replace=False)
    inner = mask & np.isin(units, held)
    return mask & ~inner, inner


def last_rows(units):
    out = np.zeros(len(units), dtype=bool)
    for _, e in unit_bounds(units):
        out[e - 1] = True
    return out


def replay(units, cycles, pred, bound, hi, ratio, alarm, top, fault, fleet, cfg=None, data_ok=None):
    """Feed the agent one cycle at a time, exactly as in streaming operation. A NaN prediction means the
    model service gave no answer that cycle; data_ok carries the data-quality gate's verdict per cycle."""
    agent = TriageAgent(cfg, model_version=f"{fleet}-ensemble-v1", fleet=fleet)
    levels = np.empty(len(units), dtype=object)
    for i in range(len(units)):
        rul = None if np.isnan(pred[i]) else float(pred[i])
        levels[i] = agent.step(int(units[i]), int(cycles[i]), rul, float(bound[i]), float(hi[i]),
                               float(ratio[i]), bool(alarm[i]), list(top[i]), fault[i],
                               data_ok=True if data_ok is None else bool(data_ok[i]))
    return agent, levels


def capacity_study(units, cycles, levels, bound, capacities=SHOP_CAPACITY):
    """The fleet view of the CRITICAL calls. The engines enter service at staggered times, as a real fleet's
    ages are spread, so removals arrive at an average rate of (engines / mean life) per cycle. The shop can
    take a share of that rate; the queue is served smallest remaining lower bound first. An engine still
    queued when it fails is a capacity breach; its lower bound runs out in the queue first, so a planner sees
    it coming and can add a slot."""
    calls, never = [], 0
    lives = [int(cycles[e - 1]) for _, e in unit_bounds(units)]
    offsets = np.random.default_rng(SEED).permutation(np.linspace(0, np.mean(lives), len(lives), endpoint=False))
    for (s, e), start in zip(unit_bounds(units), offsets):
        crit, life = np.flatnonzero(levels[s:e] == "CRITICAL"), int(cycles[e - 1])
        if crit.size:
            calls.append((start + int(cycles[s + crit[0]]), start + life, float(bound[s + crit[0]])))
        else:
            never += 1
    calls.sort()
    rate = len(lives) / np.mean(lives)  # removals per cycle the fleet needs on average
    out = {}
    for share in capacities:
        gap, queue, k, failed, waits = 1 / (share * rate), [], 0, 0, []  # the shop frees a slot every `gap` cycles
        horizon, now = max(life for _, life, _ in calls), 0.0
        while now <= horizon:
            now += gap
            while k < len(calls) and calls[k][0] <= now:
                queue.append(calls[k])
                k += 1
            failed += sum(life <= now for _, life, _ in queue)
            queue = [c for c in queue if c[1] > now]
            if queue:  # an unused slot is lost
                best = min(queue, key=lambda c: c[2] - (now - c[0]))  # smallest remaining lower bound
                queue.remove(best)
                waits.append(now - best[0])
        out[f"{share:.0%} of the average removal rate"] = {
            "removed_in_time": len(waits), "failed_waiting": failed, "median_wait": float(np.median(waits)) if waits else None}
    return {"engines": len(lives), "no_critical_call": never, "removals_per_cycle_needed": float(rate),
            "by_shop_capacity": out}


def replay_metrics(agent, units, cycles):
    rows = []
    for s, e in unit_bounds(units):
        u, life = int(units[s]), int(cycles[e - 1])
        hist = agent.work_orders[u].history if u in agent.work_orders else []
        opened = next((c for c, _, _ in hist), None)
        critical = next((c for c, _, sev in hist if sev == "CRITICAL"), None)
        rows.append((u, life, None if opened is None else life - opened, None if critical is None else life - critical))
    df = pd.DataFrame(rows, columns=["unit", "life", "lead_workorder", "lead_critical"]).astype(float)
    prevented = df["lead_critical"] >= NOTICE
    used = ((df["life"] - df["lead_critical"]) / df["life"])[prevented]
    return {
        "engines": len(df),
        "failures_prevented": float(prevented.mean()),
        "missed_or_late": int((~prevented).sum()),
        "median_lead_workorder": float(df["lead_workorder"].median()),
        "median_lead_critical": float(df["lead_critical"].median()),
        "p10_lead_critical": float(df["lead_critical"].quantile(0.10)),
        "life_used": float(used.mean()),
        "work_orders_per_engine": len(agent.work_orders) / len(df),
        "engines_sent_to_human": len({u for u, _, _ in agent.reviews}) / len(df),
    }, df


def run_subset(data_dir, subset, device, reference, quick):
    t0 = time.time()
    # C-MAPSS knows its fault modes (FD001 is HPC-only) and its controller-held shaft speeds; another fleet
    # gets neutral mode names and no exclusions
    fault_naming = {} if is_cmapss(subset) else {"reference_name": "mode A", "other_name": "mode B", "exclude": ()}
    mapping = Path(data_dir) / f"{subset}_mapping.json"  # written by onboard.py for an onboarded fleet
    fleet_map = json.loads(mapping.read_text()) if mapping.exists() else {}
    regime_columns, covariates = fleet_map.get("regime_settings"), fleet_map.get("covariate_settings", [])
    train, test = load_subset(data_dir, subset)
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    test = test.sort_values(["unit", "cycle"]).reset_index(drop=True)
    out = {"validation": {"train": enforce(train, f"train_{subset}"), "test": enforce(test, f"test_{subset}")}}

    prep = Preprocessor(regime_columns=regime_columns, covariate_columns=covariates).fit(train)
    Ztr, _ = prep.transform(train)
    cleaning_train, ok_tr = prep.cleaner.last_report_, prep.cleaner.row_ok_
    Zte, regimes_te = prep.transform(test)
    ok_te = prep.cleaner.row_ok_
    out["data"] = {
        "regimes": prep.regimes.k_, "regime_silhouette": prep.regimes.silhouette_,
        "sensors_kept": prep.sensors, "sensors_dropped": [s for s in SENSORS if s not in prep.sensors],
        "sensor_scores": prep.sensor_scores.round(3).to_dict(orient="index"),
        "cleaning_train": cleaning_train, "cleaning_test": prep.cleaner.last_report_,
        "min_test_history": int(test.groupby("unit")["cycle"].max().min()),
        "sha256": file_hashes(data_dir, subset),
    }

    utr, ute = train["unit"].to_numpy(), test["unit"].to_numpy()
    ctr, cte = train["cycle"].to_numpy(), test["cycle"].to_numpy()
    ytr = np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    yte = np.minimum(test["rul"].to_numpy(), RUL_CAP).astype(float)
    Ftr = build_features(utr, ctr, Ztr, prep.sensors)
    Fte = build_features(ute, cte, Zte, prep.sensors)
    dev_cols = [f"dev_{s}" for s in prep.sensors]
    Dtr, Dte = Ftr[dev_cols].to_numpy(), Fte[dev_cols].to_numpy()

    Wtr = make_windows(utr, sequence_input(Ztr, ctr), WINDOW)
    Wte = make_windows(ute, sequence_input(Zte, cte), WINDOW)
    end_tr, end_te = last_rows(utr), last_rows(ute)
    names = np.array(prep.sensors)

    folds = unit_folds(utr, N_FOLDS, SEED)
    tuned = tuned_params(subset)  # chosen on training engines only, never on the test set
    out["lgb_params"] = {**LGB_PARAMS, **tuned, "tuned": bool(tuned)}
    oof = {k: np.zeros(len(ytr)) for k in ("lgb", "cnn", "health")}
    tst = {k: np.zeros(len(yte)) for k in ("lgb", "cnn", "health")}
    oof_top = np.empty((len(ytr), 3), dtype=object)
    oof_fault = np.empty(len(ytr), dtype=object)
    models, monitors = [], []
    for k in range(N_FOLDS):
        val = folds == k
        fit, inner = inner_split(utr, ~val, SEED + k)
        m_lgb = fit_lgb(Ftr[fit], ytr[fit], Ftr[inner], ytr[inner], tuned)
        oof["lgb"][val] = clip(m_lgb.predict(Ftr[val]))
        tst["lgb"] += clip(m_lgb.predict(Fte)) / N_FOLDS
        net = sequence_model.train(Wtr[fit], ytr[fit], Wtr[inner], ytr[inner], device, SEED + k, epochs=8 if quick else 60)
        oof["cnn"][val] = clip(sequence_model.predict(net, Wtr[val], device))
        tst["cnn"] += clip(sequence_model.predict(net, Wte, device)) / N_FOLDS
        hm = HealthMonitor().fit(Dtr[fit], ctr[fit]).calibrate(Dtr[inner], ctr[inner])
        oof["health"][val] = hm.ratio(Dtr[val])
        tst["health"] += hm.ratio(Dte) / N_FOLDS
        oof_top[val] = names[np.argsort(-hm.contributions(Dtr[val]), axis=1)[:, :3]]
        fp = FaultModeFingerprint().fit(Dtr[~val & end_tr], prep.sensors, reference, **fault_naming)
        oof_fault[val] = fp.predict(Dtr[val])
        models.append((m_lgb, net))
        monitors.append(hm)
        log(f"{subset} fold {k}: lgb {rmse(ytr[val], oof['lgb'][val]):.2f}  cnn {rmse(ytr[val], oof['cnn'][val]):.2f}  "
            f"lgb trees {m_lgb.best_iteration_}")

    grid = np.linspace(0, 1, 21)
    w = float(min(grid, key=lambda a: rmse(ytr, a * oof["lgb"] + (1 - a) * oof["cnn"])))
    oof["ens"] = w * oof["lgb"] + (1 - w) * oof["cnn"]
    tst["ens"] = w * tst["lgb"] + (1 - w) * tst["cnn"]

    out["test"] = {
        name: {"rmse": rmse(yte[end_te], tst[name][end_te]), "nasa_score": nasa_score(yte[end_te], tst[name][end_te])}
        for name in ("lgb", "cnn", "ens")
    }
    out["test"]["ens"]["rmse_uncapped_truth"] = rmse(test["rul"].to_numpy()[end_te], tst["ens"][end_te])
    out["test"]["ens"]["mae"] = float(np.mean(np.abs(yte[end_te] - tst["ens"][end_te])))
    # a linear baseline on the same features, which the chosen models have to beat
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Ftr, ytr, ridge__sample_weight=sample_weight(ytr))
    p_ridge = clip(ridge.predict(Fte))
    out["test"]["ridge"] = {"rmse": rmse(yte[end_te], p_ridge[end_te]), "nasa_score": nasa_score(yte[end_te], p_ridge[end_te])}
    out["ensemble_weight_lgb"] = w
    near = ytr <= 30
    out["oof"] = {"rmse": rmse(ytr, oof["ens"]), "rmse_true_rul_le_30": rmse(ytr[near], oof["ens"][near])}

    # Calibrated uncertainty: test intervals from all out-of-fold residuals; replay intervals
    # cross-conformal (each fold calibrated only on the other folds).
    cp = MondrianConformal(ALPHA).fit(oof["ens"], ytr)
    lo_te, hi_te = cp.interval(tst["ens"])
    lo_oof, hi_oof = np.zeros(len(ytr)), np.zeros(len(ytr))
    for k in range(N_FOLDS):
        val = folds == k
        lo_oof[val], hi_oof[val] = MondrianConformal(ALPHA).fit(oof["ens"][~val], ytr[~val]).interval(oof["ens"][val])
    inside = (yte >= lo_te) & (yte <= hi_te)
    near_pred = tst["ens"] < 25
    out["conformal"] = {
        "target_coverage": 1 - ALPHA,
        "coverage_test_last_cycle": float(inside[end_te].mean()),
        "coverage_test_all_cycles": float(inside.mean()),
        "lower_bound_holds_test": float((yte >= lo_te).mean()),
        "coverage_oof_cross_conformal": float(((ytr >= lo_oof) & (ytr <= hi_oof)).mean()),
        "mean_width_test_last_cycle": float((hi_te - lo_te)[end_te].mean()),
        "mean_width_pred_below_25": float((hi_te - lo_te)[near_pred].mean()) if near_pred.any() else None,
        "band_quantiles_lo": cp.lo_.round(2).tolist(), "band_quantiles_hi": cp.hi_.round(2).tolist(),
    }

    # Health monitor (anomaly detection), judged on out-of-fold engines.
    monitor = HealthMonitor()
    alarm_oof = monitor.alarms(oof["health"], utr)
    leads, early_false = [], []
    for s, e in unit_bounds(utr):
        hits = np.flatnonzero(alarm_oof[s:e])
        leads.append(int(train["rul"].iloc[s + hits[0]]) if len(hits) else None)
        early_false.append(bool(alarm_oof[s:e][ctr[s:e] <= monitor.healthy_until].any()))
    detected = [x for x in leads if x is not None]
    out["health"] = {
        "detected_before_failure": len(detected) / len(leads),
        "median_lead_cycles": float(np.median(detected)) if detected else None,
        "p10_lead_cycles": float(np.percentile(detected, 10)) if detected else None,
        "false_alarm_engines_first_50_cycles": float(np.mean(early_false)),
    }

    fp_all = FaultModeFingerprint().fit(Dtr[end_tr], prep.sensors, reference, **fault_naming)
    eol_mode = dict(zip(utr[end_tr], fp_all.predict(Dtr[end_tr])))
    out["fault_modes"] = {"n_modes": fp_all.n_modes_, "silhouette": fp_all.silhouette_,
                          "engines_per_mode": dict(Counter(eol_mode.values()))}

    # Closed-loop replay of every training engine (out-of-fold models) to failure.
    replays = {}
    for policy, bound in (("lower_bound", lo_oof), ("point_estimate", oof["ens"])):
        agent, levels = replay(utr, ctr, oof["ens"], bound, hi_oof, oof["health"], alarm_oof, oof_top, oof_fault, subset,
                               data_ok=ok_tr)
        metrics, per_unit = replay_metrics(agent, utr, ctr)
        if policy == "lower_bound":
            calls = [(wo.unit, wo.suspected_fault) for wo in agent.work_orders.values()]
            metrics["fault_call_matches_end_of_life"] = float(np.mean([eol_mode[u] == f for u, f in calls])) if calls else None
            lb_levels, lb_agent, lb_units = levels, agent, per_unit
            late = per_unit[~(per_unit["lead_critical"] >= NOTICE)]
            metrics["missed_or_late_engines"] = [
                {"unit": int(r.unit), "life": int(r.life),
                 "critical_cycles_before_failure": None if np.isnan(r.lead_critical) else int(r.lead_critical)}
                for r in late.itertuples()]
        replays[policy] = metrics
    out["agent_replay"] = replays

    # Alarm management in ISA-18.2 terms over the same full-life replay: how many notifications a planner
    # gets per engine life, and how much chattering the persistent alarm (on-delay) and the step-down
    # hysteresis (deadband) remove compared with acting on every raw change.
    stats, n_engines = lb_agent.stats, len(np.unique(utr))
    events = sum(len(wo.history) for wo in lb_agent.work_orders.values()) + len(lb_agent.reviews)
    raw_t2 = oof["health"] > 1
    flips = lambda flag: int(sum(np.count_nonzero(np.diff(flag[s:e].astype(int))) for s, e in unit_bounds(utr)))
    out["alarm_management"] = {
        "notifications_per_engine_life": events / n_engines,
        "notifications_per_100_engine_cycles": 100 * events / len(utr),
        "work_order_events": events - len(lb_agent.reviews), "human_reviews": len(lb_agent.reviews),
        "level_changes_raw_rules": stats["raw_level_changes"], "level_changes_raised": stats["level_changes"],
        "chatter_suppressed_share": 1 - stats["level_changes"] / max(stats["raw_level_changes"], 1),
        "downgrades_held_by_hysteresis": stats["downgrades_held"],
        "t2_alarm_flips_raw": flips(raw_t2), "t2_alarm_flips_with_on_delay": flips(alarm_oof),
    }
    out["fleet_capacity"] = capacity_study(utr, ctr, lb_levels, lo_oof)

    lives = train.groupby("unit")["cycle"].max()
    fold_of_unit = pd.Series(folds, index=utr).groupby(level=0).first()
    fixed_fail, fixed_used = [], []
    for u, life in lives.items():
        interval = lives[fold_of_unit != fold_of_unit[u]].min()
        fixed_fail.append(life < interval)
        if life >= interval:
            fixed_used.append(interval / life)
    out["fixed_interval_baseline"] = {"failures": float(np.mean(fixed_fail)), "life_used": float(np.mean(fixed_used))}

    # Threshold sweep for the cost model: every engine ends either in a planned removal at its CRITICAL call
    # (when that came at least NOTICE cycles early) or in an in-service failure.
    fixed_cycles = [min(life, lives[fold_of_unit != fold_of_unit[u]].min()) for u, life in lives.items()]
    sweep = {"fixed_interval": {"engines": len(lives), "failures": int(np.sum(fixed_fail)), "cycles": int(np.sum(fixed_cycles))}}
    for policy, bound in (("lower_bound", lo_oof), ("point_estimate", oof["ens"])):
        for crit in CRITICAL_SWEEP:
            agent, _ = replay(utr, ctr, oof["ens"], bound, hi_oof, oof["health"], alarm_oof, oof_top, oof_fault, subset,
                              AgentConfig(critical_rul=crit, high_rul=max(40, crit + 10)), data_ok=ok_tr)
            per_unit = replay_metrics(agent, utr, ctr)[1]
            ok = per_unit["lead_critical"] >= NOTICE
            used = np.where(ok, per_unit["life"] - per_unit["lead_critical"], per_unit["life"])
            sweep[f"{policy}@{crit}"] = {"engines": len(per_unit), "failures": int((~ok).sum()), "cycles": int(used.sum())}
    out["policy_sweep"] = sweep

    # Agent on the official test fleet as it stands at each engine's last cycle.
    fit_all, inner_all = inner_split(utr, np.ones(len(utr), bool), SEED + 99)
    final_hm = HealthMonitor().fit(Dtr[fit_all], ctr[fit_all]).calibrate(Dtr[inner_all], ctr[inner_all])
    top_te = names[np.argsort(-final_hm.contributions(Dte), axis=1)[:, :3]]
    alarm_te = monitor.alarms(tst["health"], ute)
    fault_te = fp_all.predict(Dte)
    test_agent, test_levels = replay(ute, cte, tst["ens"], lo_te, hi_te, tst["health"], alarm_te, top_te,
                                     fault_te, subset, data_ok=ok_te)
    final = pd.DataFrame({"unit": ute[end_te], "true_rul": test["rul"].to_numpy()[end_te], "pred": tst["ens"][end_te],
                          "lo90": lo_te[end_te], "hi90": hi_te[end_te], "level": test_levels[end_te]})
    crit, high_up = final["level"] == "CRITICAL", final["level"].isin(["HIGH", "CRITICAL"])
    out["test_fleet_snapshot"] = {
        "levels": final["level"].value_counts().to_dict(),
        "critical_precision_true_rul_le_30": float((final.loc[crit, "true_rul"] <= 30).mean()) if crit.any() else None,
        "true_rul_le_15": int((final["true_rul"] <= 15).sum()),
        "true_rul_le_15_flagged_critical": int(((final["true_rul"] <= 15) & crit).sum()),
        "true_rul_le_40": int((final["true_rul"] <= 40).sum()),
        "true_rul_le_40_flagged_high_or_critical": int(((final["true_rul"] <= 40) & high_up).sum()),
        "false_high_true_rul_gt_80": int(((final["true_rul"] > 80) & high_up).sum()),
    }

    # Agent drills on the test fleet, end to end through the data-quality gate and the agent.
    # Bus failure: most sensors go blank for the last DRILL_CYCLES cycles of five engines.
    # Model outage: the model gives no answer for those cycles on five other engines.
    units_end = ute[end_te]
    last = test.groupby("unit")["cycle"].transform("max").to_numpy() - cte < DRILL_CYCLES
    bus_units, outage_units = units_end[:5], units_end[5:10]
    bus = test.copy()
    blank = np.random.default_rng(SEED).choice(prep.sensors, int(0.6 * len(prep.sensors)), replace=False)
    bus.loc[np.isin(ute, bus_units) & last, blank] = np.nan
    prep.transform(bus)
    bus_agent, bus_levels = replay(ute, cte, tst["ens"], lo_te, hi_te, tst["health"], alarm_te, top_te, fault_te, subset,
                                   data_ok=prep.cleaner.row_ok_)
    down = np.where(np.isin(ute, outage_units) & last, np.nan, tst["ens"])
    out_agent, out_levels = replay(ute, cte, down, lo_te, hi_te, tst["health"], alarm_te, top_te, fault_te, subset,
                                   AgentConfig(fixed_interval=float(lives.min())), data_ok=ok_te)
    before = {int(u): test_levels[np.flatnonzero((ute == u) & ~last)[-1]] for u in units_end[:10]}

    def drill(agent, levels, units, code):
        rows = {int(u): np.flatnonzero((ute == u) & last) for u in units}
        return {
            "engines": len(units),
            "routed_to_human": sum(any(r[0] == u and r[2].startswith(code) for r in agent.reviews) for u in rows),
            "never_downgraded": sum(all(LEVELS.index(levels[i]) >= LEVELS.index(before[u]) for i in idx)
                                    for u, idx in rows.items()),
            "orders_from_untrusted_data": sum(c >= cte[idx[0]] for u, idx in rows.items() if u in agent.work_orders
                                              for c, _, _ in agent.work_orders[u].history) if code == "E0" else None,
            "fallback_orders": sum(1 for u in rows if u in agent.work_orders
                                   and agent.work_orders[u].rule.startswith("R5")) if code == "E3" else None,
        }

    out["agent_drills"] = {"cycles": DRILL_CYCLES, "bus_failure": drill(bus_agent, bus_levels, bus_units, "E0"),
                           "model_outage": drill(out_agent, out_levels, outage_units, "E3")}

    # Robustness: 5 % dropped readings and 0.5 % spikes injected into the test fleet.
    corrupted = inject_faults(test, regimes_te, 0.05, 0.005, 8.0, np.random.default_rng(SEED))
    Zb, _ = prep.transform(corrupted)
    Fb = build_features(ute, cte, Zb, prep.sensors)
    Wb = make_windows(ute, sequence_input(Zb, cte), WINDOW)
    pb = np.mean([w * clip(m.predict(Fb)) + (1 - w) * clip(sequence_model.predict(n, Wb, device)) for m, n in models], axis=0)
    out["robustness"] = {"missing_rate": 0.05, "spike_rate": 0.005, "rmse_clean": out["test"]["ens"]["rmse"],
                         "rmse_corrupted": rmse(yte[end_te], pb[end_te]), "cleaning": prep.cleaner.last_report_}

    # Why each engine's RUL is low: LightGBM's exact tree contributions (TreeSHAP), summed per sensor, in cycles.
    contrib = np.mean([m.predict(Fte[end_te], pred_contrib=True) for m, _ in models], axis=0)[:, :-1]
    sensor_of = [c.split("_")[-1] if c != "cycle" else "age" for c in Fte.columns]
    by_sensor = pd.DataFrame(contrib, columns=Fte.columns).T.groupby(sensor_of).sum().T
    drivers = {int(u): [(s, round(float(v), 1)) for s, v in row.nsmallest(3).items()]
               for u, (_, row) in zip(ute[end_te], by_sensor.iterrows())}
    orders = test_agent.export()
    for wo in orders:
        wo["rul_drivers"] = drivers[wo["unit"]]

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    final.round(2).to_csv(ARTIFACTS / f"test_predictions_{subset}.csv", index=False)
    (ARTIFACTS / f"work_orders_{subset}.json").write_text(json.dumps(orders, indent=2))
    # The test fleet cycle by cycle, for the dashboard's live replay.
    pd.DataFrame({"unit": ute, "cycle": cte, "pred": tst["ens"], "lo90": lo_te, "hi90": hi_te,
                  "health": tst["health"], "level": test_levels, "true_rul": test["rul"].to_numpy()}
                 ).round(2).to_csv(ARTIFACTS / f"stream_{subset}.csv", index=False)
    # The deployable bundle a service loads to triage engines of this fleet from raw readings, registered in
    # MLflow so the API always serves the fleet's champion version (and a rollback changes what it serves).
    bundle = SERVING / f"{subset}.pkl"
    fleet_model = FleetModel(subset, prep, [m for m, _ in models], [n for _, n in models], w, cp, final_hm, monitors,
                             fp_all, float(lives.min()), f"{subset}-ensemble-{registry.code_version()}")
    # cross-sensor check for slow sensor faults (bias, drift, stuck), fitted on training engines only
    fleet_model.sensor_check = SensorCheck().fit(Ztr, utr, train[prep.sensors].to_numpy(dtype=float))
    fleet_model.save(bundle)
    if not quick:  # a smoke test never replaces the fleet's served model
        with mlflow.start_run(run_name=f"deploy {subset}", nested=True):
            mlflow.log_metrics({"test_rmse": out["test"]["ens"]["rmse"],
                                "band_coverage": out["conformal"]["coverage_test_last_cycle"]})
            version = registry.register_bundle(bundle, f"fleet-{subset}", {"test_rmse": round(out["test"]["ens"]["rmse"], 2),
                                                                           "code_version": registry.code_version()})
            registry.promote(MlflowClient(), f"fleet-{subset}", version)
        out["deployed"] = {"model": f"fleet-{subset}", "version": version}
        for wo in orders:  # every order names the registered version that served it, as the live API does
            wo["model_version"] = f"fleet-{subset} v{version}"
        (ARTIFACTS / f"work_orders_{subset}.json").write_text(json.dumps(orders, indent=2))

    example = None
    if subset == "FD001":
        lb = lb_units.dropna(subset=["lead_critical"])
        lb = lb[(lb["life"] >= 180) & (lb["life"] <= 240)]
        pick = int(lb.iloc[(lb["lead_critical"] - lb["lead_critical"].median()).abs().argsort().iloc[0]]["unit"])
        m = utr == pick
        example = {"unit": pick, "cycle": ctr[m].tolist(), "true_rul": ytr[m].tolist(),
                   "pred": oof["ens"][m].round(2).tolist(), "lo90": lo_oof[m].round(2).tolist(),
                   "hi90": hi_oof[m].round(2).tolist(), "health": oof["health"][m].round(3).tolist(),
                   "level": lb_levels[m].tolist(), "work_order": next(wo for wo in lb_agent.export() if wo["unit"] == pick)}
    out["seconds"] = round(time.time() - t0, 1)
    end_dirs = Dtr[end_tr]
    return out, example, end_dirs, prep.sensors


def estimated_vs_realised(model, F_ref, y_ref, F_new, y_new, units_new, lives, batches=5):
    """The label-delay problem: a new engine's true RUL is known only once it fails. A 'nanny' model, trained on
    the reference engines held out of the model, learns the model's squared error from its inputs and its own
    prediction (direct loss estimation); it estimates the error on new engines the moment their readings
    arrive. The realised error is computed afterwards, as if each batch's engines had failed. The estimate
    assumes the link between inputs and error carries over (no concept drift), so it is an early warning,
    not a replacement for the realised figure."""
    def inputs(F):
        return np.column_stack([F.to_numpy(dtype=float), clip(model.predict(F))])

    nanny = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                              verbose=-1, random_state=SEED)
    nanny.fit(inputs(F_ref), (clip(model.predict(F_ref)) - y_ref) ** 2)
    est_sq, err_sq = np.clip(nanny.predict(inputs(F_new)), 0, None), (clip(model.predict(F_new)) - y_new) ** 2
    order = np.unique(units_new)  # engines arrive in the order of their ids
    rows = []
    for group in np.array_split(order, batches):
        m = np.isin(units_new, group)
        rows.append({"engines": int(len(group)), "estimated_rmse": float(np.sqrt(est_sq[m].mean())),
                     "realised_rmse": float(np.sqrt(err_sq[m].mean()))})
    return {"reference_rmse_realised": float(np.sqrt(((clip(model.predict(F_ref)) - y_ref) ** 2).mean())),
            "batches": rows, "median_cycles_until_labels": float(lives.loc[order].median())}


def drift_demo(data_dir, client, reference="FD001", incoming="FD003", name=FLEET_MODEL, incoming_batch=None):
    """A fleet served by a model trained on `reference` (FD001: HPC faults only) starts receiving `incoming`
    engines (FD003: fan faults too). The full loop runs through the MLflow registry: drift monitor -> retrain
    trigger -> challenger -> gate on held-out engines -> promote -> post-deployment check on the next batch of
    failures -> automatic rollback if the new champion is worse. A release drill then force-promotes a model
    with a known defect to prove the rollback fires. NASA test sets are scored only after every decision.
    `incoming_batch` replaces the incoming subset with any batch of run-to-failure engines (the watch folder)."""
    a_tr, a_te = load_subset(data_dir, reference)
    if incoming_batch is None:
        b_tr, b_te = load_subset(data_dir, incoming)
    else:
        b_tr, b_te = incoming_batch.sort_values(["unit", "cycle"]).reset_index(drop=True), None
    ua, ub = a_tr["unit"].to_numpy(), b_tr["unit"].to_numpy()
    rng = np.random.default_rng(SEED)
    a_gate = np.isin(ua, rng.choice(np.unique(ua), FLOW_ENGINES["reference_gate"], replace=False))
    # a quarter of the incoming engines each for the gate and the post-deployment check, at most FLOW_ENGINES
    n_gate = min(FLOW_ENGINES["incoming_gate"], len(np.unique(ub)) // 4)
    n_post = min(FLOW_ENGINES["incoming_post"], len(np.unique(ub)) // 4)
    if n_gate < 3:
        raise ValueError(f"{incoming}: {len(np.unique(ub))} engines are too few to judge a retrain (need 12)")
    held = rng.choice(np.unique(ub), n_gate + n_post, replace=False)
    b_gate = np.isin(ub, held[:n_gate])
    b_post = np.isin(ub, held[n_gate:])  # failures that arrive after a promotion
    b_new = ~b_gate & ~b_post
    prep = Preprocessor().fit(a_tr[~a_gate])

    def feats(df):
        Z, _ = prep.transform(df)
        return build_features(df["unit"].to_numpy(), df["cycle"].to_numpy(), Z, prep.sensors)

    Fa, Fb, Fa_te = (feats(d) for d in (a_tr, b_tr, a_te))
    ya, yb, ya_te = (np.minimum(d["rul"].to_numpy(), RUL_CAP).astype(float) for d in (a_tr, b_tr, a_te))
    end_a = last_rows(a_te["unit"].to_numpy())
    if b_te is not None:
        Fb_te, yb_te = feats(b_te), np.minimum(b_te["rul"].to_numpy(), RUL_CAP).astype(float)
        end_b = last_rows(b_te["unit"].to_numpy())

    def err(model, F, y, rows):
        return rmse(y[rows], clip(model.predict(F[rows])))

    with mlflow.start_run(run_name=f"retraining flow {reference} -> {incoming}", nested=True):
        fit, inner = inner_split(ua, ~a_gate, SEED)
        champion = fit_lgb(Fa[fit], ya[fit], Fa[inner], ya[inner])
        v_start = registry.register(champion, name, Fa, {"trained_on": reference, "role": "initial champion"})
        registry.promote(client, name, v_start)

        cols = [c for c in Fa.columns if c != "cycle"]
        psis = pd.Series({c: psi(Fa[c].to_numpy()[~a_gate], Fb[c].to_numpy()[b_new]) for c in cols}).sort_values(ascending=False)
        realised, baseline = err(champion, Fb, yb, b_new), err(champion, Fa, ya, a_gate)
        share, ratio = float((psis > 0.2).mean()), realised / baseline
        # a second, assumption-light drift test beside the PSI heuristic (Evidently's default for large samples):
        # Wasserstein distance in units of the reference spread, drifted above 0.1; and drift of the predictions
        ref_sd = {c: float(np.std(Fa[c].to_numpy()[~a_gate])) or 1.0 for c in cols}
        wass = pd.Series({c: wasserstein_distance(Fa[c].to_numpy()[~a_gate], Fb[c].to_numpy()[b_new]) / ref_sd[c]
                          for c in cols})
        pred_psi = psi(clip(champion.predict(Fa[~a_gate])), clip(champion.predict(Fb[b_new])))
        # no-drift control: the same label-free tests on held-out engines of the reference fleet must stay quiet
        ctrl_psi = pd.Series({c: psi(Fa[c].to_numpy()[~a_gate], Fa[c].to_numpy()[a_gate]) for c in cols})
        ctrl_wass = pd.Series({c: wasserstein_distance(Fa[c].to_numpy()[~a_gate], Fa[c].to_numpy()[a_gate]) / ref_sd[c]
                               for c in cols})
        no_drift_control = {"compared": f"{reference} training engines vs {reference} held-out engines",
                            "psi_over_0.2_share": float((ctrl_psi > 0.2).mean()),
                            "wasserstein_over_0.1_share": float((ctrl_wass > 0.1).mean()),
                            "label_free_trigger_fires": bool((ctrl_psi > 0.2).mean() >= RETRAIN_TRIGGER["drifted_feature_share"])}
        label_delay = estimated_vs_realised(champion, Fa[a_gate], ya[a_gate], Fb[b_new], yb[b_new], ub[b_new],
                                            b_tr.groupby("unit")["cycle"].max())
        trigger = {"drifted_feature_share": share, "error_ratio": ratio, "thresholds": RETRAIN_TRIGGER,
                   "fired": bool(share >= RETRAIN_TRIGGER["drifted_feature_share"] or ratio >= RETRAIN_TRIGGER["error_ratio"])}
        mlflow.log_metrics({"drift.feature_share": share, "drift.error_ratio": ratio})
        summary = {
            "features_psi_over_0.2": int((psis > 0.2).sum()), "features_total": len(cols),
            "top_drifted": psis.head(5).round(2).to_dict(), "champion_error_on_new_fleet_realised": realised,
            "drift_tests": {"psi_over_0.2_share": share, "wasserstein_over_0.1_share": float((wass > 0.1).mean()),
                            "prediction_psi": float(pred_psi),
                            "label_free_trigger_fires": bool(share >= RETRAIN_TRIGGER["drifted_feature_share"])},
            "no_drift_control": no_drift_control,
            "label_delay": label_delay,
            "champion_error_own_holdout": baseline, "trigger": trigger, "model": name,
            "flow_engines": {"reference_gate": FLOW_ENGINES["reference_gate"], "incoming_gate": n_gate,
                             "incoming_post": n_post, "incoming_train": int(len(np.unique(ub)) - n_gate - n_post)},
        }
        if not trigger["fired"]:
            return {**summary, "promoted": False}
        t_fired = time.perf_counter()

        units = np.r_[ua[~a_gate], ub[b_new] + 1000]
        F_all, y_all = pd.concat([Fa[~a_gate], Fb[b_new]], ignore_index=True), np.r_[ya[~a_gate], yb[b_new]]
        fit, inner = inner_split(units, np.ones(len(units), bool), SEED)
        challenger = fit_lgb(F_all[fit], y_all[fit], F_all[inner], y_all[inner])
        v_chal = registry.register(challenger, name, Fa, {"trained_on": f"{reference}+{incoming}", "role": "challenger"})
        gate = {f"{incoming}_held_out": {"champion": err(champion, Fb, yb, b_gate), "challenger": err(challenger, Fb, yb, b_gate)},
                f"{reference}_held_out": {"champion": err(champion, Fa, ya, a_gate), "challenger": err(challenger, Fa, ya, a_gate)}}
        g_new, g_old = gate[f"{incoming}_held_out"], gate[f"{reference}_held_out"]
        promoted = bool(g_new["challenger"] < g_new["champion"] and g_old["challenger"] <= 1.05 * g_old["champion"])
        if promoted:
            registry.promote(client, name, v_chal)
        t_decided = time.perf_counter()

        # Post-deployment check: the next batch of failures, unseen by every model and decision so far.
        def post_check(new, old):
            e_new, e_old = err(new, Fb, yb, b_post), err(old, Fb, yb, b_post)
            return {"new_champion": e_new, "previous": e_old, "passed": bool(e_new <= POST_DEPLOY_TOLERANCE * e_old)}

        post = post_check(challenger, champion) if promoted else None
        if post and not post["passed"]:
            registry.rollback(client, name, "post-deployment check failed")
        serving = challenger if promoted and post["passed"] else champion

        # Release drill: a model trained on misaligned feature columns (a stale-schema bug) is force-promoted.
        broken = fit_lgb(pd.DataFrame(np.roll(F_all.to_numpy(), 1, axis=1), columns=F_all.columns)[fit], y_all[fit],
                         F_all[inner], y_all[inner])
        v_drill = registry.register(broken, name, Fa, {"role": "release drill", "defect": "feature columns misaligned"})
        registry.promote(client, name, v_drill)
        t_bad = time.perf_counter()
        drill = post_check(broken, serving)
        if not drill["passed"]:
            registry.rollback(client, name, "release drill: post-deployment check failed")
        t_back = time.perf_counter()
        final_version = registry.alias_version(client, name, "champion")
        in_service = registry.load_champion(name)  # what a serving process would load

        mlflow.log_metrics({"gate.incoming.challenger": g_new["challenger"], "gate.incoming.champion": g_new["champion"],
                            "drill.broken_rmse": drill["new_champion"], "drill.serving_rmse": drill["previous"]})
        mlflow.set_tags({"promoted": promoted, "drill_rolled_back": not drill["passed"], "champion_version": final_version})
        return {
            **summary, "gate": gate, "promoted": promoted, "post_deployment": post,
            "release_drill": {**drill, "rolled_back": not drill["passed"]},
            "registry": {"start": v_start, "challenger": v_chal, "drill": v_drill, "champion_after_flow": final_version},
            "timings_seconds": {"trigger_to_new_champion": round(t_decided - t_fired, 1),
                                "bad_release_to_rollback": round(t_back - t_bad, 1)},
            "test_confirmation_after_decision": {
                **({f"{incoming}_test": {"initial": err(champion, Fb_te, yb_te, end_b),
                                         "in_service": err(in_service, Fb_te, yb_te, end_b)}} if b_te is not None else {}),
                f"{reference}_test": {"initial": err(champion, Fa_te, ya_te, end_a), "in_service": err(in_service, Fa_te, ya_te, end_a)}},
        }


def policy_cost(subsets):
    """Fleet-wide maintenance cost per 1,000 cycles in service: a planned removal costs 1, an in-service failure
    costs `ratio`. Compares the agent acting on the lower bound, on the point estimate, and fixed-interval servicing."""
    totals = {}
    for res in subsets.values():
        for key, v in res["policy_sweep"].items():
            t = totals.setdefault(key, {"engines": 0, "failures": 0, "cycles": 0})
            for f in t:
                t[f] += v[f]

    def rate(t, ratio):
        return 1000 * (t["engines"] - t["failures"] + ratio * t["failures"]) / t["cycles"]

    out = {"totals": totals, "by_ratio": {}, "assumed_ratio": FAILURE_COST_RATIO,
           "agent_threshold": AgentConfig().critical_rul}
    for ratio in COST_RATIOS:
        row = {"fixed_interval": rate(totals["fixed_interval"], ratio)}
        for policy in ("lower_bound", "point_estimate"):
            curve = {crit: rate(totals[f"{policy}@{crit}"], ratio) for crit in CRITICAL_SWEEP}
            best = min(curve, key=curve.get)
            row[policy] = {"curve": curve, "best_threshold": best, "best_cost": curve[best]}
        out["by_ratio"][ratio] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="where the CNN-GRU trains")
    ap.add_argument("--out", help="results folder for an onboarded fleet (default: artifacts/)")
    args = ap.parse_args()
    global ARTIFACTS, SERVING
    if args.quick:  # smoke test: its own output folders, so it can never overwrite a full run's results
        args.subsets = ["FD001"]
        ARTIFACTS, SERVING = ARTIFACTS / "quick", SERVING / "quick"
    elif args.out:  # an onboarded fleet: its own results folder; its served model is serving/<fleet>.pkl
        ARTIFACTS = Path(args.out).resolve()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device {device}, subsets {args.subsets}")
    results = {"created": datetime.now().isoformat(timespec="seconds"), "device": device,
               "environment": environment(),
               "protocol": {"rul_cap": RUL_CAP, "window": WINDOW, "folds": N_FOLDS, "alpha": ALPHA,
                            "test_metric": ("official NASA test sets" if all(map(is_cmapss, args.subsets)) else
                                            "held-out test machines") + f", last cycle, truth capped at {RUL_CAP}"},
               "subsets": {}}
    client = registry.setup("teliport-pm")
    with mlflow.start_run(run_name=f"pipeline {'quick' if args.quick else 'full'} {results['created']}") as run:
        mlflow.set_tags({"code_version": registry.code_version(), "device": device, "quick": args.quick})
        mlflow.log_params({**results["protocol"], "notice_cycles": NOTICE, "retrain_trigger": RETRAIN_TRIGGER,
                           **{f"lgb.{k}": v for k, v in LGB_PARAMS.items()},
                           **{f"agent.{k}": v for k, v in vars(AgentConfig()).items()}})
        reference, example = None, None
        for subset in args.subsets:
            res, ex, end_dirs, sensors = run_subset(args.data, subset, device, reference if is_cmapss(subset) else None,
                                                    args.quick)
            if subset == "FD001":
                reference, example = reference_direction(end_dirs, sensors), ex
            results["subsets"][subset] = res
            t = res["test"]["ens"]
            log(f"{subset}: RMSE {t['rmse']:.2f} score {t['nasa_score']:.0f} | coverage "
                f"{res['conformal']['coverage_test_last_cycle']:.2f} | replay {res['agent_replay']['lower_bound']}")
            mlflow.set_tags({f"data.{subset}.{f}": h for f, h in res["data"]["sha256"].items()})
            mlflow.log_metrics({f"{subset}.{k}": v for k, v in subset_metrics(res).items()})
        results["policy_cost"] = policy_cost(results["subsets"])
        if not args.quick and all((Path(args.data) / f"train_{s}.txt").exists() for s in ("FD001", "FD003")):
            results["drift_demo"] = drift_demo(args.data, client)
            log(f"drift demo: {results['drift_demo']}")
        results["mlflow_run_id"] = run.info.run_id

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        name = "results_quick.json" if args.quick else "results.json"
        (ARTIFACTS / name).write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        if example:
            (ARTIFACTS / "example_engine.json").write_text(json.dumps(example, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        for path in ARTIFACTS.iterdir():  # this run's files only, not other runs' sub-folders (quick, fleets)
            if path.is_file():
                mlflow.log_artifact(str(path), "artifacts")
    log(f"wrote {ARTIFACTS / name} | MLflow run {run.info.run_id}")


def subset_metrics(res):
    """The numbers tracked across runs in MLflow for one subset."""
    t, snap, drills = res["test"], res["test_fleet_snapshot"], res["agent_drills"]
    return {
        "test_rmse": t["ens"]["rmse"], "test_rmse_uncapped": t["ens"]["rmse_uncapped_truth"],
        "nasa_score": t["ens"]["nasa_score"], "ridge_rmse": t["ridge"]["rmse"], "cnn_rmse": t["cnn"]["rmse"],
        "band_coverage": res["conformal"]["coverage_test_last_cycle"],
        "t2_false_alarm_engines": res["health"]["false_alarm_engines_first_50_cycles"],
        "critical_precision": snap["critical_precision_true_rul_le_30"] or 0.0,
        "replay_failures_prevented": res["agent_replay"]["lower_bound"]["failures_prevented"],
        "replay_life_used": res["agent_replay"]["lower_bound"]["life_used"],
        "robust_rmse_corrupted": res["robustness"]["rmse_corrupted"],
        "drill_bus_routed": drills["bus_failure"]["routed_to_human"],
        "drill_outage_routed": drills["model_outage"]["routed_to_human"],
    }


if __name__ == "__main__":
    main()
