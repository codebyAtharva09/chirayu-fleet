"""The retraining loop on the SERVED fleet model, through the running API, in a scratch registry (the real registry
and stores are never touched).

The fleet-FD001 bundle the API serves (trained on FD001: HPC faults only) starts receiving FD003 engines (fan faults
too). Drift -> a challenger bundle retrained on FD001 + the new engines -> shadow scoring on live readings -> gate on
held-out engines -> promote -> the API switches -> label-free release check -> canary on the next failures. A release
drill then promotes a bundle with misaligned feature columns: the label-free check catches it at once (no failure
labels needed) and rolls it back. NASA's test sets are scored only after every decision.

    python served_retrain.py            # -> artifacts/served_retrain.json
"""
import argparse
import contextlib
import io
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# the next failures are split: the first engines are scored in shadow, the rest are the canary's (independent evidence)
ENGINES = {"reference_guard": 20, "incoming_gate": 25, "incoming_post": 25, "shadow": 12, "carried": 2}
LEARNING_CURVE = (10, 20, 30)  # new-fleet engines that have failed when the retrain runs (plus all of them)
GATE_OLD_FLEET_TOLERANCE = 1.10  # the challenger may be at most 10% worse on the old fleet than the champion's OOF error
from pm.release import COVERAGE_DROP  # noqa: E402  (one tolerance for gate, release check and canary; see pm/release.py)
LEARNING_DRAWS = 3    # random draws of new-fleet engines per learning-curve point


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def capped(df):
    return np.minimum(df["rul"].to_numpy(), 125).astype(float)


def rows(engine):
    out = engine.drop(columns=["unit", "rul"]).to_dict("records")
    return [{k: (None if v != v else v) for k, v in r.items()} for r in out]


def champion_out_of_fold(bundle, train, units):
    """The served bundle's own out-of-fold estimates for some training engines: each engine is scored by the fold
    models (LightGBM and CNN-GRU) that never saw it, with the pipeline's fold assignment, so the champion and a
    challenger can be compared on exactly the same unseen engines."""
    from pm import sequence_model
    from pm.config import N_FOLDS, SEED, WINDOW
    from pm.features import build_features, make_windows, sequence_input
    from pm.serving import lgb_predict
    from run_experiments import unit_folds
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    fold_of = dict(zip(train["unit"], unit_folds(train["unit"].to_numpy(), N_FOLDS, SEED)))
    sub = train[train["unit"].isin(units)].reset_index(drop=True)
    u, c = sub["unit"].to_numpy(), sub["cycle"].to_numpy()
    Z, _ = bundle.prep.transform(sub)
    F, W = build_features(u, c, Z, bundle.prep.sensors), make_windows(u, sequence_input(Z, c), WINDOW)
    folds, pred = np.array([fold_of[x] for x in u]), np.zeros(len(sub))
    for k in np.unique(folds):
        rows = folds == k
        gbm = np.clip(lgb_predict(bundle.lgb_models[k], F[rows]), 0, 125)
        cnn = np.clip(sequence_model.predict(bundle.nets[k], W[rows], "cpu"), 0, 125)
        pred[rows] = bundle.w * gbm + (1 - bundle.w) * cnn
    return pred, capped(sub)


def triage(model, engine, unit):
    """The agent's level at the last cycle and every review code it raised over the engine's record (as
    FleetModel.assess, keeping the agent's review queue)."""
    from pm.serving import finite
    df, F, D, pred, lo, hi, ratio, ok = model.predict(engine)
    alarm = model.health.alarms(ratio, np.ones(len(df), dtype=int))
    names = np.array(model.prep.sensors)
    top = names[np.argsort(-model.health.contributions(D), axis=1)[:, :3]]
    fault = model.fault.predict(D)
    agent, level = model.new_agent(), "NORMAL"
    for i, cycle in enumerate(df["cycle"]):
        level = agent.step(unit, int(cycle), finite(pred[i]), float(lo[i]), float(hi[i]), float(ratio[i]),
                           bool(alarm[i]), list(top[i]), fault[i], data_ok=bool(ok[i]))
    return level, sorted({reason[:2] for _, _, reason in agent.reviews}), bool(alarm.any())


def run(data_dir, out_path=None, engines=ENGINES, seed=42, test_engines=None, learning_curve=LEARNING_CURVE):
    """The whole flow; `test_engines` limits the final test-set confirmation to the first N engines (smoke tests)."""
    scratch = Path(tempfile.mkdtemp(prefix="teliport-served-retrain-"))
    saved_env = {k: os.environ.get(k) for k in ("TELIPORT_MLOPS", "CMMS_STORE", "MLFLOW_DISABLE_AGENT_HINT",
                                                "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR")}
    os.environ.update({"TELIPORT_MLOPS": str(scratch / "mlops"), "CMMS_STORE": str(scratch / "cmms" / "closures.json"),
                       "MLFLOW_DISABLE_AGENT_HINT": "1", "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false"})
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry, release
    from pm.data import load_subset
    from pm.metrics import psi
    from pm.serving import FleetModel
    from run_experiments import RETRAIN_TRIGGER, fit_lgb, tuned_params
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    saved = {"store": registry.STORE, "closures": api.CLOSURES, "ttl": api.ALIAS_TTL,
             "caches": {c: getattr(api, c) for c in ("_served", "_shadow", "_live", "_live_orders", "_aliases",
                                                     "_fleets", "_clients", "_db", "_trusted") if hasattr(api, c)},
             "uri": mlflow.get_tracking_uri()}
    registry.STORE = scratch / "mlops"
    api.CLOSURES = scratch / "cmms" / "closures.json"
    api.ALIAS_TTL = 0.0  # production re-reads the alias every 5 s; here at once
    for cache in ("_served", "_shadow", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db", "_trusted"):
        if hasattr(api, cache):
            setattr(api, cache, {})
    api._release_checks.clear()  # the service's own post-promotion checks: this run's only
    quiet = contextlib.redirect_stderr(io.StringIO())
    try:
        results = json.loads((ROOT / "artifacts" / "results.json").read_text())
        champion_oof = results["subsets"]["FD001"]["oof"]["rmse"]
        champion = FleetModel.load(ROOT / "serving" / "FD001.pkl")
        a_tr, a_te = load_subset(data_dir, "FD001")
        b_tr, b_te = load_subset(data_dir, "FD003")
        b_tr, b_te = b_tr.assign(unit=b_tr["unit"] + 1000), b_te.assign(unit=b_te["unit"] + 1000)
        rng = np.random.default_rng(seed)
        guard = rng.choice(a_tr["unit"].unique(), engines["reference_guard"], replace=False)
        held = rng.choice(b_tr["unit"].unique(), engines["incoming_gate"] + engines["incoming_post"], replace=False)
        b_gate, b_post = held[:engines["incoming_gate"]], held[engines["incoming_gate"]:]
        a_guard = a_tr[a_tr["unit"].isin(guard)]
        b_new = b_tr[~b_tr["unit"].isin(held)]
        gate_df, post_df = b_tr[b_tr["unit"].isin(b_gate)], b_tr[b_tr["unit"].isin(b_post)]

        client = registry.setup("teliport-pm")
        with mlflow.start_run(run_name="served retraining: fleet-FD001 meets FD003"), quiet:
            v1 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {"role": "served champion"})
        registry.promote(client, "fleet-FD001", v1)
        http = TestClient(api.app)
        assert http.get("/health").json()["champion_versions"]["FD001"] == v1

        # 1 drift on the served model's own features, and its error on the new engines once they failed, against
        #   its out-of-fold error on its own fleet (an honest baseline: engines unseen by the scoring models)
        Fa, Fb = release.features(champion, a_tr), release.features(champion, b_new)
        cols = [c for c in Fa.columns if c != "cycle"]
        share = float(np.mean([psi(Fa[c].to_numpy(), Fb[c].to_numpy()) > 0.2 for c in cols]))
        oof_guard_pred, y_guard = champion_out_of_fold(champion, a_tr, guard)
        own = rmse(oof_guard_pred, y_guard)
        new_err = rmse(release.served_predictions(champion, b_new)[:, 0], capped(b_new))
        drift = {"psi_over_0.2_share": share, "error_on_new_engines": new_err, "error_on_own_engines_out_of_fold": own,
                 "error_ratio": new_err / own, "thresholds": RETRAIN_TRIGGER,
                 "fired": bool(share >= RETRAIN_TRIGGER["drifted_feature_share"]
                               or new_err / own >= RETRAIN_TRIGGER["error_ratio"])}
        assert drift["fired"], drift

        # 2 challenger bundle: FD001 (minus the guard engines) + the new FD003 engines, registered
        t0 = time.perf_counter()
        train = pd.concat([a_tr[~a_tr["unit"].isin(guard)], b_new], ignore_index=True)
        challenger, chal_oof = release.retrain(champion, train, fit_lgb, tuned_params("FD001"), seed)
        challenger.version = f"{champion.version}-retrained-FD001+FD003"
        release.attach_check_set(challenger, a_guard)  # the service reruns the release check on it after any promotion
        t_retrain = time.perf_counter() - t0
        path = scratch / "FD001_challenger.pkl"
        challenger.save(path)
        with mlflow.start_run(run_name="challenger bundle"), quiet:
            v2 = registry.register_bundle(path, "fleet-FD001", {"role": "challenger", "trained_on": "FD001+FD003"})

        # 3 shadow: the registered challenger scores live readings of new engines beside the champion (only the
        #   champion serves); once those engines fail, the disagreements are scored against the truth
        registry.set_challenger(client, "fleet-FD001", v2)
        shadow_units = list(b_post[:engines["shadow"]])
        streams = {u: rows(post_df[post_df["unit"] == u]) for u in shadow_units}
        cut = {u: len(r) - 15 for u, r in streams.items()}  # stop 15 cycles before failure; the rest after promotion
        carry_units = shadow_units[:engines.get("carried", 2)]
        for u, r in streams.items():
            for reading in r[:cut[u]]:
                http.post(f"/fleets/FD001/engines/{u}/readings", json=reading)
        shadow = http.get("/fleets/FD001/shadow").json().get(v2)
        with api._db_lock:
            logged = api.telemetry().execute("SELECT unit, cycle, champion_rul, challenger_rul, champion_level, "
                                             "challenger_level FROM shadow WHERE challenger = ?", (v2,)).fetchall()
        truth = {(int(u), int(c)): min(float(r), 125.0) for u, c, r in post_df[["unit", "cycle", "rul"]].to_numpy()}
        split = [abs(b - truth[(u, c)]) < abs(a - truth[(u, c)]) for u, c, a, b, la, lb in logged if la != lb]
        shadow["level_disagreements"] = len(split)
        shadow["challenger_closer_to_truth_when_levels_differ"] = round(float(np.mean(split)), 3) if split else None
        # an engine-level bootstrap: readings of one engine are correlated, engines are the independent unit
        by_engine = {}
        for (u, c, a, b, la, lb) in logged:
            if la != lb:
                by_engine.setdefault(u, []).append(abs(b - truth[(u, c)]) < abs(a - truth[(u, c)]))
        if by_engine:
            keys, srng, boots = list(by_engine), np.random.default_rng(seed), []
            for _ in range(1000):
                pick = srng.choice(len(keys), len(keys), replace=True)
                vals = [x for i in pick for x in by_engine[keys[i]]]
                boots.append(np.mean(vals))
            shadow["closer_95ci_engine_bootstrap"] = [round(float(np.percentile(boots, q)), 3) for q in (2.5, 97.5)]
            shadow["engines_with_disagreements"] = len(keys)
        shadow["all_answers_finite"] = all(a is not None and b is not None for _, _, a, b, _, _ in logged)

        t_gate = time.perf_counter()  # shadow runs on calendar time in service: not part of the decision time
        # 4 gate on held-out engines, scored exactly as served; the FD001 guard compares both models on the same
        #   engines, each unseen by the models scoring it, with a paired bootstrap over engines
        p_old, p_new = release.served_predictions(champion, gate_df), release.served_predictions(challenger, gate_df)
        y_gate = capped(gate_df)
        p_guard = release.served_predictions(challenger, a_guard)[:, 0]
        g_guard = rmse(p_guard, y_guard)
        gunits = a_guard.sort_values(["unit", "cycle"])["unit"].to_numpy()
        boot, brng = [], np.random.default_rng(seed)
        for _ in range(1000):
            pick = brng.choice(guard, len(guard), replace=True)
            idx = np.concatenate([np.flatnonzero(gunits == x) for x in pick])
            boot.append(rmse(p_guard[idx], y_guard[idx]) - rmse(oof_guard_pred[idx], y_guard[idx]))
        gate = {"FD003_held_out": {"champion": rmse(p_old[:, 0], y_gate), "challenger": rmse(p_new[:, 0], y_gate)},
                "FD003_band_coverage": {"champion": float(np.mean((y_gate >= p_old[:, 1]) & (y_gate <= p_old[:, 2]))),
                                        "challenger": float(np.mean((y_gate >= p_new[:, 1]) & (y_gate <= p_new[:, 2])))},
                "FD001_guard": {"champion_out_of_fold": own, "challenger": g_guard, "tolerance": GATE_OLD_FLEET_TOLERANCE,
                                "engines": len(guard),
                                "challenger_minus_champion_95ci": [round(float(np.percentile(boot, q)), 2) for q in (2.5, 97.5)],
                                "champion_out_of_fold_all_engines": champion_oof}}
        gate_passed = bool(gate["FD003_held_out"]["challenger"] < gate["FD003_held_out"]["champion"]
                           and g_guard <= GATE_OLD_FLEET_TOLERANCE * own
                           and gate["FD003_band_coverage"]["challenger"] >= gate["FD003_band_coverage"]["champion"] - COVERAGE_DROP)

        # 5 label-free release check BEFORE promotion, on the artifact the API would load from the registry
        staged, staged_v = registry.load_fleet("fleet-FD001", alias="challenger")
        assert staged_v == v2
        lf = release.release_check(staged, champion, a_guard)
        promoted = bool(gate_passed and lf["passed"] and shadow["all_answers_finite"])
        api_switch = None
        if promoted:
            registry.promote(client, "fleet-FD001", v2)
            api_switch = http.get("/health").json()["champion_versions"]["FD001"]
        decision_seconds = t_retrain + (time.perf_counter() - t_gate)  # refit + gate + label-free check + promotion
        # measured after the decision, so not in its time: the variation a release check must tolerate, i.e. the
        # same retrain with another random seed
        twin, _ = release.retrain(champion, train, fit_lgb, tuned_params("FD001"), seed + 1000)
        seed_only = release.release_check(twin, challenger, a_guard)

        # 6 open orders carried across the switch: the rest of the shadow engines' lives on the new champion
        carried = []
        for u in carry_units:
            r = streams[u]
            before = {o["unit"]: o for o in http.get("/live/work-orders?status=all").json()}.get(u)
            state = None
            for reading in r[cut[u]:]:
                state = http.post(f"/fleets/FD001/engines/{u}/readings", json=reading).json()
            after = state["work_order"]
            carried.append({"engine": int(u) - 1000, "before": before and before["severity"],
                            "after": after and after["severity"],
                            "model_event": bool(after and any(h[1] == "MODEL" for h in after["history"])),
                            "opened_by_version": after and after.get("opened_by_version"),
                            "served_by_version": after and after["registry_version"]})

        # 7 canary once the next failures are known (simulated here: their labels are scored at once)
        live, _ = registry.load_fleet("fleet-FD001")
        canary_df = post_df[~post_df["unit"].isin(shadow_units)]  # engines the shadow stage never saw
        y_post = capped(canary_df)

        def canary_view(model):
            pp = release.served_predictions(model, canary_df)
            return rmse(pp[:, 0], y_post), float(np.mean((y_post >= pp[:, 1]) & (y_post <= pp[:, 2])))

        (new_rmse, new_cov), (old_rmse, old_cov) = canary_view(live), canary_view(champion)
        canary = {"new_champion": new_rmse, "previous": old_rmse, "band_coverage": new_cov,
                  "previous_band_coverage": old_cov, "max_coverage_drop": COVERAGE_DROP}
        canary["minimum_coverage"] = min(release.NOMINAL_COVERAGE, old_cov) - COVERAGE_DROP  # target or the old model
        canary["passed"] = bool(new_rmse <= 1.05 * old_rmse and new_cov >= canary["minimum_coverage"])
        if promoted and not canary["passed"]:
            registry.rollback(client, "fleet-FD001", "canary failed")
        serving = challenger if promoted and canary["passed"] else champion

        # 8 release drills: every defect is registered and checked before promotion, as a real release would be;
        #   one is then force-promoted past the checks, and the same check run after promotion rolls it back
        defects = release.drills(serving)
        drill_table = {}
        for i, (name, broken) in enumerate(defects.items()):
            bpath = scratch / f"FD001_drill_{i}.pkl"
            broken.save(bpath)
            with mlflow.start_run(run_name=f"release drill {i}"), quiet:
                vd = registry.register_bundle(bpath, "fleet-FD001", {"role": "release drill", "defect": name})
            registry.set_challenger(client, "fleet-FD001", vd)
            staged, _ = registry.load_fleet("fleet-FD001", alias="challenger")
            check = release.release_check(staged, serving, a_guard)
            c_rmse, c_cov = canary_view(staged)
            ref_rmse, ref_cov = canary_view(serving)
            drill_table[name] = {"version": vd, **check, "blocked_before_promotion": not check["passed"],
                                 "canary_rmse": c_rmse, "canary_previous": ref_rmse, "canary_band_coverage": c_cov,
                                 "canary_previous_band_coverage": ref_cov,
                                 "caught_by_canary": bool(c_rmse > 1.05 * ref_rmse
                                                          or c_cov < min(release.NOMINAL_COVERAGE, ref_cov) - COVERAGE_DROP)}
        forced_name = "the two most important feature columns swapped"
        forced_v = drill_table[forced_name]["version"]
        registry.promote(client, "fleet-FD001", forced_v)  # an operator bypasses the release checks
        t_bad = time.perf_counter()
        served_bad = http.get("/health").json()["champion_versions"]["FD001"]
        # nothing in this script checks or rolls back: the next reading makes the service load the new champion, and
        # the service itself reruns the release check on the release's check set and rolls it back
        probe = rows(a_guard[a_guard["unit"] == guard[0]])
        http.post("/fleets/FD001/engines/90001/readings", json=probe[0])
        after_check = None
        for _ in range(240):
            done = [r for r in http.get("/fleets/FD001/release-checks").json() if r["to"] == forced_v]
            if done:
                after_check = done[0]
                break
            time.sleep(0.5)
        assert after_check is not None, "the service never checked the forced release"
        t_back = time.perf_counter()
        served_after = http.get("/health").json()["champion_versions"]["FD001"]
        service_checks = http.get("/fleets/FD001/release-checks").json()

        # 9 only now: NASA's test sets, last cycle; and the triage agent's own call on every test engine
        def test_view(model, test):
            p = release.served_predictions(model, test)
            last = test.groupby("unit").cumcount(ascending=False).to_numpy() == 0
            y, units_ = capped(test)[last], test["unit"].to_numpy()[last]
            level = np.array([model.assess(test[test["unit"] == u].drop(columns=["unit", "rul"]), unit=int(u))["level"]
                              for u in units_])
            crit = level == "CRITICAL"
            return {"rmse": rmse(p[last, 0], y), "near_failure": int((y <= 20).sum()),
                    "near_failure_flagged_critical": int((crit & (y <= 20)).sum()),
                    "critical_with_true_rul_21_40": int((crit & (y > 20) & (y <= 40)).sum()),
                    "critical_with_true_rul_over_40": int((crit & (y > 40)).sum())}

        if test_engines:
            a_te = a_te[a_te["unit"].isin(sorted(a_te["unit"].unique())[:test_engines])]
            b_te = b_te[b_te["unit"].isin(sorted(b_te["unit"].unique())[:test_engines])]
        # before the retrain: what the served champion's other routes (health alarm, E1 conflict to a person) catch
        y_last = b_te.groupby("unit")["rul"].last().clip(upper=125)
        near_units = y_last.index[y_last <= 20]
        before = {}
        for u in near_units:
            level, codes, alarm = triage(champion, b_te[b_te["unit"] == u].drop(columns=["unit", "rul"]), int(u))
            before[int(u)] = {"level": level, "reviews": codes, "health_alarm": alarm}
        far_units = y_last.index[y_last > 60]  # engines far from failure: how often do the same routes flag them?
        far = {}
        for u in far_units:
            level, codes, alarm = triage(champion, b_te[b_te["unit"] == u].drop(columns=["unit", "rul"]), int(u))
            far[int(u)] = {"level": level, "reviews": codes, "health_alarm": alarm}
        far_after = {}
        for u in far_units:  # the same engines after the retrain: the refit health monitor should quieten on them
            level, codes, alarm = triage(serving, b_te[b_te["unit"] == u].drop(columns=["unit", "rul"]), int(u))
            far_after[int(u)] = {"level": level, "reviews": codes, "health_alarm": alarm}
        raw_last = b_te.groupby("unit")["rul"].last()  # uncapped: > 125 means truly healthy, 61-125 is the early-warning zone
        split = {}
        for name, keep in (("true_rul_61_125", lambda r: r <= 125), ("true_rul_over_125", lambda r: r > 125)):
            us = [int(u) for u in far_units if keep(raw_last[u])]
            split[name] = {"engines": len(us),
                           "health_alarm_before": sum(far[u]["health_alarm"] for u in us),
                           "health_alarm_after": sum(far_after[u]["health_alarm"] for u in us),
                           "high_or_critical_before": sum(far[u]["level"] in ("HIGH", "CRITICAL") for u in us),
                           "high_or_critical_after": sum(far_after[u]["level"] in ("HIGH", "CRITICAL") for u in us)}
        fallback = {"near_failure": len(near_units), "far_from_failure": len(far_units), "far_split": split,
                    "far_flagged_by_any_route_after_retrain": sum(v["level"] != "NORMAL" or v["health_alarm"] or bool(v["reviews"])
                                                                  for v in far_after.values()),
                    "far_high_or_critical_after_retrain": sum(v["level"] in ("HIGH", "CRITICAL") for v in far_after.values()),
                    "far_high_or_critical": sum(v["level"] in ("HIGH", "CRITICAL") for v in far.values()),
                    "far_flagged_by_any_route": sum(v["level"] != "NORMAL" or v["health_alarm"] or bool(v["reviews"])
                                                    for v in far.values()),
                    "critical": sum(v["level"] == "CRITICAL" for v in before.values()),
                    "high_or_critical": sum(v["level"] in ("HIGH", "CRITICAL") for v in before.values()),
                    "health_alarm_or_review": sum(v["health_alarm"] or bool(v["reviews"]) for v in before.values()),
                    "flagged_by_any_route": sum(v["level"] != "NORMAL" or v["health_alarm"] or bool(v["reviews"])
                                                for v in before.values())}
        # how many failed engines of the new fleet the retrain needs: the same retrain with fewer of them
        curve = []
        new_units = sorted(b_new["unit"].unique())
        for n in [k for k in learning_curve if k < len(new_units)] + [len(new_units)]:
            draws = []
            for d in range(LEARNING_DRAWS if n < len(new_units) else 1):  # every draw passes the same checks
                part = b_new[b_new["unit"].isin(np.random.default_rng(seed + d).choice(new_units, n, replace=False))]
                model, _ = release.retrain(champion, pd.concat([a_tr[~a_tr["unit"].isin(guard)], part], ignore_index=True),
                                           fit_lgb, tuned_params("FD001"), seed + d)
                view = test_view(model, b_te)
                m_rmse, m_cov = canary_view(model)
                pg = release.served_predictions(model, gate_df)
                m_guard = rmse(release.served_predictions(model, a_guard)[:, 0], y_guard)
                m_gcov = float(np.mean((y_gate >= pg[:, 1]) & (y_gate <= pg[:, 2])))
                draws.append({"FD003_test_rmse": view["rmse"], "near_failure_flagged_critical": view["near_failure_flagged_critical"],
                              "early_critical_21_40": view["critical_with_true_rul_21_40"],
                              "gate": bool(rmse(pg[:, 0], y_gate) < gate["FD003_held_out"]["champion"]
                                           and m_guard <= GATE_OLD_FLEET_TOLERANCE * own
                                           and m_gcov >= gate["FD003_band_coverage"]["champion"] - COVERAGE_DROP),
                              "release_check": release.release_check(model, champion, a_guard)["passed"],
                              "canary": bool(m_rmse <= 1.05 * old_rmse
                                             and m_cov >= min(release.NOMINAL_COVERAGE, old_cov) - COVERAGE_DROP)})
            curve.append({"new_fleet_engines": n, "draws": len(draws),
                          "FD003_test_rmse": [round(x["FD003_test_rmse"], 2) for x in draws],
                          "near_failure_flagged_critical": [x["near_failure_flagged_critical"] for x in draws],
                          "early_critical_21_40": [x["early_critical_21_40"] for x in draws],
                          "passed_gate_check_canary": sum(x["gate"] and x["release_check"] and x["canary"] for x in draws),
                          "passed": {k: sum(x[k] for x in draws) for k in ("gate", "release_check", "canary")}})
        # the suspected fault on the orders: on FD003 test engines within 60 cycles of failure, does the order name the
        # fault an independent fingerprint names? The reference is fit only on the FD003 training engines the
        # challenger never trained on (gate and canary engines), with the same FD001 direction naming HPC.
        from pm.fault_modes import FaultModeFingerprint
        held_df = b_tr[b_tr["unit"].isin(held)].sort_values(["unit", "cycle"]).reset_index(drop=True)
        Fh = release.features(champion, held_df)
        end_h = held_df.groupby("unit").cumcount(ascending=False).to_numpy() == 0
        Dh = Fh[[f"dev_{s}" for s in champion.prep.sensors]].to_numpy()[end_h]
        old_names = list(map(str, champion.fault.names_))
        ref_fp = FaultModeFingerprint().fit(Dh, champion.prep.sensors,
                                            dict(zip(champion.fault.sensors, champion.fault.centroids_[old_names.index("HPC")])))
        fault_units = y_last.index[y_last <= 60]

        def deviations(u):
            return champion.predict(b_te[b_te["unit"] == u].drop(columns=["unit", "rul"]))[2][-1:]

        def named(model, u):
            return str(model.fault.predict(deviations(u))[0])

        ref_names = {int(u): str(ref_fp.predict(deviations(u))[0]) for u in fault_units}
        fault_view = {"engines": len(fault_units), "reference": f"fingerprint fit only on the {len(held)} FD003 training engines "
                                                              "the challenger never trained on",
                      "reference_modes": list(map(str, ref_fp.names_)),
                      "reference_says_fan": sum(v == "Fan" for v in ref_names.values()),
                      "champion_modes": list(map(str, champion.fault.names_)),
                      "in_service_modes": list(map(str, serving.fault.names_)),
                      "champion_agrees": sum(named(champion, u) == ref_names[int(u)] for u in fault_units),
                      "in_service_agrees": sum(named(serving, u) == ref_names[int(u)] for u in fault_units)}
        confirmation = {"FD003_test": {"champion": test_view(champion, b_te), "in_service": test_view(serving, b_te)},
                        "FD001_test": {"champion": test_view(champion, a_te), "in_service": test_view(serving, a_te)}}
        out = {
            "model": "fleet-FD001 (the served bundle)", "seed": seed,
            "registry": {"champion": v1, "challenger": v2, "serving_after_flow": served_after},
            "engines": {**engines, "incoming_train": int(b_new["unit"].nunique())},
            "drift": drift, "retrain_seconds": round(t_retrain, 1), "challenger_out_of_fold_rmse": chal_oof,
            "shadow": shadow, "gate": gate, "gate_passed": gate_passed, "label_free_check": lf, "promoted": promoted,
            "api_served_after_promotion": api_switch, "retrain_to_promotion_seconds": round(decision_seconds, 1),
            "orders_carried_across_switch": carried, "canary": canary,
            "release_drills": drill_table,
            "forced_drill": {"defect": forced_name, "api_served_bad_release": served_bad, "label_free_check": after_check,
                             "rolled_back": after_check["result"] == "failed" and after_check.get("rolled_back_to") is not None,
                             "rolled_back_by": "the service itself (api.post_promotion_check)",
                             "api_served_after_rollback": served_after, "seconds_to_rollback": round(t_back - t_bad, 2)},
            "service_post_promotion_checks": service_checks,
            "test_confirmation_after_decision": confirmation,
            "seed_only_variation": seed_only,
            "suspected_fault_on_orders": fault_view,
            "before_retrain_other_routes": fallback,
            "learning_curve": curve,
        }
        if out_path:
            Path(out_path).write_text(json.dumps(out, indent=2, default=float))
        return out
    finally:  # leave the process as it was: the real registry, stores and caches
        for con in api._db.values():
            con.close()
        registry.STORE, api.CLOSURES, api.ALIAS_TTL = saved["store"], saved["closures"], saved["ttl"]
        for c, v in saved["caches"].items():
            setattr(api, c, v)
        mlflow.set_tracking_uri(saved["uri"])
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    from pm.data import default_data_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()))
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "served_retrain.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123], help="first: the reported run; rest: repeats")
    a = ap.parse_args()
    out = run(a.data, None, seed=a.seeds[0])
    repeats = []
    for s in a.seeds[1:]:  # the same flow with other engine splits and seeds: how stable are the outcomes?
        r = run(a.data, None, seed=s, learning_curve=())
        ct = r["test_confirmation_after_decision"]["FD003_test"]
        repeats.append({"seed": s, "gate": r["gate"]["FD003_held_out"], "promoted": r["promoted"],
                        "label_free_disagreement": r["label_free_check"]["critical_call_disagreement"],
                        "guard_band_coverage": [r["label_free_check"]["calibration"]["previous_band_coverage"],
                                                r["label_free_check"]["calibration"]["band_coverage"]],
                        "seed_only_disagreement": r["seed_only_variation"]["critical_call_disagreement"],
                        "drill_metrics": {k: {"disagreement": v["critical_call_disagreement"],
                                              "band_coverage": v["calibration"]["band_coverage"]}
                                          for k, v in r["release_drills"].items()},
                        "drills_blocked": {k: v["blocked_before_promotion"] for k, v in r["release_drills"].items()},
                        "FD003_near_failure_critical": [ct["champion"]["near_failure_flagged_critical"],
                                                        ct["in_service"]["near_failure_flagged_critical"],
                                                        ct["in_service"]["near_failure"]],
                        "FD003_false_critical_21_40": [ct["champion"]["critical_with_true_rul_21_40"],
                                                       ct["in_service"]["critical_with_true_rul_21_40"]],
                        "FD003_false_critical_over_40": [ct["champion"]["critical_with_true_rul_over_40"],
                                                         ct["in_service"]["critical_with_true_rul_over_40"]],
                        "FD003_test_rmse": [ct["champion"]["rmse"], ct["in_service"]["rmse"]]})
    out["repeat_runs"] = repeats
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    keys = ("drift", "shadow", "gate", "label_free_check", "promoted", "canary", "release_drills", "forced_drill",
            "test_confirmation_after_decision", "repeat_runs")
    print(json.dumps({k: out[k] for k in keys}, indent=1, default=float))

if __name__ == "__main__":
    main()
