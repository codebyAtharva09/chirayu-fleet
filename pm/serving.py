"""The deployable unit for one fleet: preprocessing, the RUL blend, the calibrated band, the health monitor,
the fault fingerprint and the agent settings, saved together so a service can triage an engine from raw
readings exactly as the pipeline does."""
import pickle

import numpy as np
import pandas as pd

from . import sequence_model
from .agent import AgentConfig, TriageAgent
from .config import RUL_CAP, WINDOW
from .features import build_features, make_windows, sequence_input

SMALL = 64  # rows up to which LightGBM predicts on one thread (same result; per-call overhead dominates)


def finite(x):
    """A model output the agent may act on, or None (the agent then treats the model as unavailable: E3)."""
    return float(x) if np.isfinite(x) else None


def lgb_predict(model, F, **kw):
    """The fitted booster on the feature matrix in training column order: the same trees and iteration as
    LGBMRegressor.predict, without its per-call pandas checks, which cost more than the trees on one row."""
    cols = model.__dict__.get("_serving_columns")
    if cols is None:  # read from the booster once, not on every reading
        cols = model.__dict__["_serving_columns"] = list(model.feature_name_)
    return model.booster_.predict(F[cols].to_numpy(dtype=float), num_iteration=model.best_iteration_,
                                  num_threads=1 if len(F) <= SMALL else 0, **kw)


class FleetModel:
    def __init__(self, subset, prep, lgb_models, nets, w, conformal, health, health_folds, fault, fixed_interval,
                 version):
        """health explains alarms (per-sensor terms); health_folds are the cross-fitted monitors whose mean
        ratio raises them, exactly as in the pipeline's evaluation."""
        self.subset, self.prep, self.lgb_models, self.w = subset, prep, lgb_models, w
        self.nets = [net.cpu().eval() for net in nets]
        self.conformal, self.health, self.health_folds, self.fault = conformal, health, health_folds, fault
        self.fixed_interval, self.version = fixed_interval, version

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path):
        return pickle.loads(path.read_bytes())

    def predict(self, readings, last_only=False, suspects=False, check_sensors=True):
        """RUL, 90% band, health ratio and features for one engine's readings, oldest first: for every cycle,
        or for the newest one only (features still use the whole history; every step is causal, so the
        newest cycle's answer is the same either way). With suspects=True, also the sensors flagged missing
        or implausible on each returned cycle. check_sensors=False skips the cross-sensor check (the edge pack, which
        has none, is verified against that path)."""
        df = readings.sort_values("cycle").reset_index(drop=True)
        units, cycles = np.ones(len(df), dtype=int), df["cycle"].to_numpy()
        Z, regimes, ok, flagged = self.prep.transform_with_quality(df.assign(unit=1))
        check = getattr(self, "sensor_check", None) if check_sensors else None  # older bundles have none
        if check is not None:
            # a sensor failing the cross-sensor check (bias, drift, stuck) is named and replaced by its estimate
            # from the other sensors, so the models never read it, and it no longer makes the cycle untrusted
            suspect, Z = check.check(Z, units, df[self.prep.sensors].to_numpy(dtype=float))
            if (suspect >= 0).any():
                ok = check.retrust(self.prep, df.assign(unit=1), regimes, units, suspect)
                flagged = flagged.copy()
                flagged[suspect >= 0, suspect[suspect >= 0]] = True
        F = build_features(units, cycles, Z, self.prep.sensors)
        W = make_windows(units, sequence_input(Z, cycles), WINDOW)
        rows = slice(-1, None) if last_only else slice(None)
        F, W, ok, flagged = F.iloc[rows], W[rows], ok[rows], flagged[rows]
        gbm = np.mean([np.clip(lgb_predict(m, F), 0, RUL_CAP) for m in self.lgb_models], axis=0)
        cnn = np.mean([np.clip(sequence_model.predict(n, W, "cpu"), 0, RUL_CAP) for n in self.nets], axis=0)
        pred = self.w * gbm + (1 - self.w) * cnn
        lo, hi = self.conformal.interval(pred)
        bad = ~(np.isfinite(pred) & np.isfinite(lo) & np.isfinite(hi))  # never pass a NaN/inf estimate on
        if bad.any():
            pred, lo, hi = (np.where(bad, np.nan, np.asarray(a, dtype=float)) for a in (pred, lo, hi))
        D = F[[f"dev_{s}" for s in self.prep.sensors]].to_numpy()
        ratio = np.mean([hm.ratio(D) for hm in self.health_folds], axis=0)
        if suspects:
            names = np.array(self.prep.sensors)
            return df, F, D, pred, lo, hi, ratio, ok, [list(names[row]) for row in flagged]
        return df, F, D, pred, lo, hi, ratio, ok

    def new_agent(self):
        return TriageAgent(AgentConfig(fixed_interval=self.fixed_interval), model_version=self.version,
                           fleet=self.subset)

    def drivers(self, F_last):
        """Sensors pulling the newest RUL estimate down the most, in cycles (LightGBM tree contributions)."""
        contrib = np.mean([lgb_predict(m, F_last, pred_contrib=True) for m in self.lgb_models], axis=0)[0, :-1]
        sensor_of = [c.split("_")[-1] if c != "cycle" else "age" for c in F_last.columns]
        return [(s, round(float(v), 1)) for s, v in pd.Series(contrib).groupby(sensor_of).sum().nsmallest(3).items()]

    def state(self, agent, unit, cycle, level, F_last, pred, lo, hi, ratio, ok):
        """The engine as the API reports it; the 'why' is computed only when it backs a HIGH/CRITICAL call.
        A cycle without a usable estimate (model unavailable, or a non-finite output) reports none."""
        orders = [wo for wo in agent.export() if wo["unit"] == unit]
        usable = finite(pred) is not None
        return {
            "fleet": self.subset, "model_version": self.version, "cycle": int(cycle), "data_ok": bool(ok),
            "rul_estimate": round(float(pred), 1) if usable else None,
            "rul_interval_90": [round(float(lo), 1), round(float(hi), 1)] if usable else None,
            "health_ratio": round(float(ratio), 2), "level": level,
            "rul_drivers": self.drivers(F_last) if level in ("HIGH", "CRITICAL") and usable else [],
            "work_order": orders[0] if orders else None,
            "reviews": [r for u, _, r in agent.reviews if u == unit],
        }

    def assess(self, readings, unit=1):
        """Replay the engine through the triage agent and return its state at the latest cycle."""
        df, F, D, pred, lo, hi, ratio, ok = self.predict(readings)
        alarm = self.health.alarms(ratio, np.ones(len(df), dtype=int))
        names = np.array(self.prep.sensors)
        top = names[np.argsort(-self.health.contributions(D), axis=1)[:, :3]]
        fault = self.fault.predict(D)
        agent, level = self.new_agent(), "NORMAL"
        for i, cycle in enumerate(df["cycle"]):
            level = agent.step(unit, int(cycle), finite(pred[i]), float(lo[i]), float(hi[i]), float(ratio[i]),
                               bool(alarm[i]), list(top[i]), fault[i], data_ok=bool(ok[i]))
        return self.state(agent, unit, df["cycle"].iloc[-1], level, F.iloc[[-1]], pred[-1], lo[-1], hi[-1],
                          ratio[-1], ok[-1])


class EngineStream:
    """One engine's live triage: each new cycle steps a persistent agent and runs the models on that cycle only.
    The causal cleaning and features still read the engine's history, so a reading costs more as the life grows
    (bounded by the API's cycles-per-life cap). Because every step is causal, the result equals replaying the whole
    history with FleetModel.assess."""

    def __init__(self, fleet, unit):
        self.fleet, self.unit = fleet, unit
        self.rows, self.alarm_run, self.agent = [], 0, fleet.new_agent()
        self.suspects = {}  # cycle -> sensors flagged missing or implausible on it (named in the review queue)

    def add(self, reading):
        """reading: one cycle as a dict (cycle, op1-op3, s1-s21; a missing sensor is None)."""
        self.rows.append(reading)
        fm = self.fleet
        try:
            df, F, D, pred, lo, hi, ratio, ok, flagged = fm.predict(pd.DataFrame(self.rows), last_only=True, suspects=True)
        except Exception:
            self.rows.pop()  # not scored, so not taken: the same cycle can be sent again
            raise
        self.suspects[int(df["cycle"].iloc[-1])] = flagged[0]
        self.alarm_run = self.alarm_run + 1 if ratio[0] > 1 else 0
        top = list(np.array(fm.prep.sensors)[np.argsort(-fm.health.contributions(D)[0])[:3]])
        cycle = int(df["cycle"].iloc[-1])
        level = self.agent.step(self.unit, cycle, finite(pred[0]), float(lo[0]), float(hi[0]), float(ratio[0]),
                                self.alarm_run >= fm.health.persistence, top, fm.fault.predict(D)[0],
                                data_ok=bool(ok[0]))
        return {**fm.state(self.agent, self.unit, cycle, level, F, pred[0], lo[0], hi[0], ratio[0], ok[0]),
                "suspect_sensors": flagged[0]}

    def replay(self, rows):
        """Rebuild the stream from the engine's readings so far (on a new model version, or after a restart) in
        one batch pass: the models run once over the history and the agent takes the same steps it took reading
        by reading, so the result is identical at a fraction of the cost."""
        if not rows:
            return None
        self.rows = list(rows)
        fm = self.fleet
        df, F, D, pred, lo, hi, ratio, ok, flagged = fm.predict(pd.DataFrame(self.rows), suspects=True)
        self.suspects = {int(c): f for c, f in zip(df["cycle"], flagged)}
        alarm = fm.health.alarms(ratio, np.ones(len(df), dtype=int))
        top = np.array(fm.prep.sensors)[np.argsort(-fm.health.contributions(D), axis=1)[:, :3]]
        fault = fm.fault.predict(D)
        for i, cycle in enumerate(df["cycle"]):
            level = self.agent.step(self.unit, int(cycle), finite(pred[i]), float(lo[i]), float(hi[i]),
                                    float(ratio[i]), bool(alarm[i]), list(top[i]), fault[i], data_ok=bool(ok[i]))
            self.alarm_run = self.alarm_run + 1 if ratio[i] > 1 else 0
        return {**fm.state(self.agent, self.unit, df["cycle"].iloc[-1], level, F.iloc[[-1]], pred[-1], lo[-1], hi[-1],
                           ratio[-1], ok[-1]), "suspect_sensors": flagged[-1]}
