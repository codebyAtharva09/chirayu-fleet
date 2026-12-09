"""Export a fleet's deployed model to a NumPy-only edge pack (no LightGBM, no PyTorch), so a phone or an
in-vehicle telematics unit can triage engines on-device.

    python edge/export.py --fleet FD001

Writes edge/pack_FD001/ with fleet.json (preprocessing, trees, band, health monitor), the agent rules
(pm/agent.py, pure Python), edge_rul.py and sample engines, then checks the pack against the full model on
every test engine. The edge pack runs the LightGBM part of the blend, which carries 90-100% of its weight.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pm.config import RUL_CAP  # noqa: E402
from pm.conformal import EDGES  # noqa: E402
from pm.data import default_data_dir, load_subset  # noqa: E402
from pm.serving import FleetModel  # noqa: E402


def flatten(node, out):
    """LightGBM's nested tree as flat arrays: feature (-1 for a leaf), threshold, left, right, value."""
    i = len(out["feature"])
    for key in out:
        out[key].append(0)
    if "leaf_value" in node:
        out["feature"][i], out["value"][i] = -1, node["leaf_value"]
        return i
    assert node["decision_type"] == "<=", node["decision_type"]
    out["feature"][i], out["threshold"][i] = node["split_feature"], node["threshold"]
    out["default_left"][i] = int(node["default_left"])
    out["left"][i] = flatten(node["left_child"], out)
    out["right"][i] = flatten(node["right_child"], out)
    return i


def trees_of(model):
    dump = model.booster_.dump_model(num_iteration=model.best_iteration_)
    trees = []
    for info in dump["tree_info"]:
        arrays = {k: [] for k in ("feature", "threshold", "left", "right", "value", "default_left")}
        flatten(info["tree_structure"], arrays)
        trees.append(arrays)
    return trees


def export(fleet, out=None, data_dir=None):
    fm = FleetModel.load(ROOT / "serving" / f"{fleet}.pkl")
    prep, cleaner, health = fm.prep, fm.prep.cleaner, fm.health
    regimes = prep.regimes
    stats = prep.normalizer.stats_
    pack = {
        "fleet": fleet, "model_version": fm.version, "rul_cap": RUL_CAP,
        "sensors": prep.sensors, "feature_windows": [10, 30], "ewma_span": 10, "baseline_cycles": 10,
        "regimes": {"columns": getattr(regimes, "columns", ["op1", "op2", "op3"]),
                    "mu": regimes.mu_.tolist(), "sd": regimes.sd_.tolist(),
                    "centers": regimes.km_.cluster_centers_.tolist() if regimes.km_ is not None else None},
        "covariates": getattr(prep.normalizer, "covariates", []),
        "normalizer": {str(r): {"mean": m.tolist(), "sd": s.tolist(),
                                "beta": prep.normalizer.coef_[r].tolist() if getattr(prep.normalizer, "coef_", {}) else None}
                       for r, (m, s) in stats.items()},
        "cleaner": {"lo": cleaner.lo_.tolist(), "hi": cleaner.hi_.tolist(), "sigma": cleaner.sigma_.tolist(),
                    "window": cleaner.window, "n_sigmas": cleaner.n_sigmas, "max_bad_share": cleaner.max_bad_share,
                    "min_bad": getattr(cleaner, "min_bad", 1), "range_margin": cleaner.range_margin,
                    "hard_margin": getattr(cleaner, "hard_margin", 10.0), "max_stale": getattr(cleaner, "max_stale", 3)},
        "models": [trees_of(m) for m in fm.lgb_models],
        "band": {"edges": EDGES.tolist(), "lo": fm.conformal.lo_.tolist(), "hi": fm.conformal.hi_.tolist()},
        "health": {"folds": [{"mu": h.mu_.tolist(), "precision": h.precision_.tolist(), "threshold": h.threshold_}
                             for h in fm.health_folds],
                   "explain": {"mu": health.mu_.tolist(), "precision": health.precision_.tolist()},
                   "persistence": health.persistence},
        "fixed_interval": fm.fixed_interval,
        # fault-mode fingerprint: the suspected fault named on every work order, as in the full model
        "fault": {"cols": [int(c) for c in fm.fault.cols], "centroids": fm.fault.centroids_.tolist(),
                  "names": [str(n) for n in fm.fault.names_]},
    }
    out = Path(out) if out else ROOT / "edge" / f"pack_{fleet}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fleet.json").write_text(json.dumps(pack, separators=(",", ":")))
    shutil.copy(ROOT / "pm" / "agent.py", out / "agent.py")
    shutil.copy(ROOT / "edge" / "edge_rul.py", out / "edge_rul.py")
    _, test = load_subset(Path(data_dir) if data_dir else default_data_dir(), fleet)
    for unit in test["unit"].unique()[:3]:
        test[test["unit"] == unit].drop(columns=["unit", "rul"]).to_csv(out / f"engine_{unit}.csv", index=False)
    return fm, test, out


def verify(fm, test, out):
    """The edge pack must reproduce the full model's LightGBM path on every cycle of every test engine."""
    sys.path.insert(0, str(out))
    from edge_rul import EdgeModel
    edge = EdgeModel(out / "fleet.json")
    from pm.serving import finite
    worst, blend_gap, same_level, cycles, critical_differs = 0.0, [], 0, 0, 0
    for unit, engine in test.groupby("unit"):
        df = engine.drop(columns=["unit", "rul"])
        dfp, F, D, pred, lo, hi, ratio, ok = fm.predict(df, check_sensors=False)
        # the server's level on every cycle (the full blend and its band), to compare with the edge's decisions
        alarm = fm.health.alarms(ratio, np.ones(len(dfp), dtype=int))
        names = np.array(fm.prep.sensors)
        top = names[np.argsort(-fm.health.contributions(D), axis=1)[:, :3]]
        faults, agent, server = fm.fault.predict(D), fm.new_agent(), []
        for i, cycle in enumerate(dfp["cycle"]):
            server.append(agent.step(1, int(cycle), finite(pred[i]), float(lo[i]), float(hi[i]), float(ratio[i]),
                                     bool(alarm[i]), list(top[i]), faults[i], data_ok=bool(ok[i])))
        gbm = np.mean([np.clip(m.predict(F), 0, RUL_CAP) for m in fm.lgb_models], axis=0)
        states = [edge.step(row) for row in df.to_dict("records")]
        mine = np.array([s["rul"] for s in states])
        expected_fault = fm.fault.predict(F[[f"dev_{s}" for s in fm.prep.sensors]].to_numpy())
        if [s["fault"] for s in states] != list(expected_fault):
            raise AssertionError(f"edge fault call differs from the full model on unit {unit}")
        edge.reset()
        worst = max(worst, float(np.abs(mine - gbm).max()))
        blend_gap.append(abs(mine[-1] - pred[-1]))
        levels = [s["level"] for s in states]
        same_level += sum(a == b for a, b in zip(levels, server))
        critical_differs += sum((a == "CRITICAL") != (b == "CRITICAL") for a, b in zip(levels, server))
        cycles += len(levels)
    verify.levels = {"cycles": cycles, "same_level": same_level / cycles, "critical_call_differs": critical_differs / cycles}
    return worst, float(np.mean(blend_gap))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleet", default="FD001")
    ap.add_argument("--data", default=str(default_data_dir()), help="folder with NASA's C-MAPSS files")
    args = ap.parse_args()
    fm, test, out = export(args.fleet, data_dir=args.data)
    worst, gap = verify(fm, test, out)
    (out / "verification.json").write_text(json.dumps({"max_abs_edge_minus_lightgbm": worst, "mean_abs_edge_minus_blend_last_cycle": gap,
                                                       **verify.levels}, indent=2))  # kept with the pack, checked by the tests
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"edge pack {out} ({size:.1f} MB): max |edge - LightGBM| over every test cycle = {worst:.2e}; "
          f"mean |edge - full blend| at the last cycle = {gap:.2f} cycles; same level as the server on "
          f"{verify.levels['same_level']:.1%} of {verify.levels['cycles']} test cycles, CRITICAL call differs on "
          f"{verify.levels['critical_call_differs']:.2%}")
