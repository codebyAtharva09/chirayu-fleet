"""On-device triage for one engine, cycle by cycle, with only NumPy: the data-quality gate, causal cleaning,
features, the LightGBM ensemble (from exported trees), the calibrated 90% band, the T² health monitor and
the triage agent's rules.

    python edge_rul.py engine_1.csv          # on a phone: pkg install python python-numpy

Mirrors pm/preprocess.py, pm/features.py, pm/health.py and pm/conformal.py exactly; export.py checks it.
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from agent import AgentConfig, TriageAgent

LEVEL_ORDER = ["NORMAL", "WATCH", "HIGH", "CRITICAL"]


class EdgeModel:
    def __init__(self, path):
        p = json.loads(Path(path).read_text())
        self.p = p
        self.sensors = p["sensors"]
        reg = p["regimes"]
        self.reg_mu, self.reg_sd = np.array(reg["mu"]), np.array(reg["sd"])
        self.centers = None if reg["centers"] is None else np.array(reg["centers"])
        self.norm = {int(r): (np.array(v["mean"]), np.array(v["sd"]), None if v["beta"] is None else np.array(v["beta"]))
                     for r, v in p["normalizer"].items()}
        c = p["cleaner"]
        self.lo, self.hi, self.sigma = np.array(c["lo"]), np.array(c["hi"]), np.array(c["sigma"])
        self.models = [[{k: np.array(v) for k, v in tree.items()} for tree in model] for model in p["models"]]
        self.band_edges, self.band_lo, self.band_hi = (np.array(p["band"][k]) for k in ("edges", "lo", "hi"))
        h = p["health"]
        self.h_folds = [(np.array(f["mu"]), np.array(f["precision"]), f["threshold"]) for f in h["folds"]]
        self.h_mu, self.h_prec = np.array(h["explain"]["mu"]), np.array(h["explain"]["precision"])
        fp = p.get("fault")  # packs exported before the fingerprint was added carry none
        self.f_cols = fp["cols"] if fp else None
        self.f_centroids = np.array(fp["centroids"]) if fp else None
        self.f_names = fp["names"] if fp else None
        self.reset()

    def reset(self):
        """Forget the current engine (call before streaming a new one)."""
        self.n = 0
        self.last = None              # last filled reading, for forward fill
        self.recent = []              # filled readings of the last `window` cycles, for the spike median
        self.cum = []                 # running sums (x, x², t, t², t·x) of the last cycles, for the rolling windows
        self.ewma = None
        self.base_sum = None
        self.alarm_run = 0
        self.missing_run = np.zeros(len(self.sensors), dtype=int)  # cycles in a row each sensor has been missing
        self.agent = TriageAgent(AgentConfig(fixed_interval=self.p["fixed_interval"]),
                                 model_version=f"{self.p['model_version']}-edge", fleet=self.p["fleet"])

    def _clean(self, row):
        settings = np.array([row[c] for c in self.p["regimes"]["columns"]], dtype=float)
        regime = 0 if self.centers is None else int(
            np.argmin(((self.centers - (settings - self.reg_mu) / self.reg_sd) ** 2).sum(axis=1)))
        mean, sd, beta = self.norm[regime]
        raw = np.array([row[s] if row[s] is not None else math.nan for s in self.sensors], dtype=float)
        if beta is not None:  # remove the effect of continuous conditions such as ambient temperature
            raw = raw - np.array([[1.0, *(row[c] for c in self.p["covariates"])]]) @ beta
            raw = raw[0]
        z = (raw - mean) / sd
        implausible = (z < self.lo) | (z > self.hi)
        bad = int((np.isnan(z) | implausible).sum())
        c = self.p["cleaner"]
        data_ok = not (bad > c["max_bad_share"] * len(z) and bad >= c["min_bad"])
        # the same two extra rules as pm.preprocess.Cleaner: an impossible reading, or a sensor missing for
        # max_stale cycles in a row, makes the cycle untrusted (packs exported before them: the same defaults)
        margin, k = c.get("range_margin", 0.5), c.get("hard_margin", 10.0)
        span = (self.hi - self.lo) / (1 + 2 * margin)
        impossible = (z < self.lo + (margin - k) * span) | (z > self.hi - (margin - k) * span)
        self.missing_run = np.where(np.isnan(z), self.missing_run + 1, 0)
        data_ok = data_ok and not impossible.any() and not (self.missing_run >= c.get("max_stale", 3)).any()
        z[implausible] = math.nan
        filled = np.where(np.isnan(z), self.last if self.last is not None else 0.0, z)
        self.last = filled
        self.recent = (self.recent + [filled])[-self.p["cleaner"]["window"]:]
        if len(self.recent) >= 3:
            med = np.median(np.array(self.recent), axis=0)
            filled = np.where(np.abs(filled - med) > self.p["cleaner"]["n_sigmas"] * self.sigma, med, filled)
        return filled, data_ok

    def _features(self, x, cycle):
        a = 2.0 / (self.p["ewma_span"] + 1)
        self.ewma = x if self.ewma is None else a * x + (1 - a) * self.ewma
        if self.n < self.p["baseline_cycles"]:
            self.base_sum = x if self.base_sum is None else self.base_sum + x
        base = self.base_sum / min(self.n + 1, self.p["baseline_cycles"])
        # Window sums as differences of running sums, the same arithmetic as pm/features.py, so values match to
        # the last bit (a direct sum can leave 1e-8 where training has exactly 0, and trees split at zero).
        t = float(self.n)
        prev = self.cum[-1] if self.cum else (np.zeros_like(x), np.zeros_like(x), 0.0, 0.0, np.zeros_like(x))
        self.cum = (self.cum + [(prev[0] + x, prev[1] + x * x, prev[2] + t, prev[3] + t * t, prev[4] + t * x)])
        self.cum = self.cum[-(max(self.p["feature_windows"]) + 1):]
        parts = [x, self.ewma, self.ewma - base]
        for w in self.p["feature_windows"]:
            n = min(self.n + 1, w)
            zero = (np.zeros_like(x), np.zeros_like(x), 0.0, 0.0, np.zeros_like(x))
            lo = self.cum[-1 - n] if len(self.cum) > n else zero
            sx, sxx, st, stt, stx = (h - l for h, l in zip(self.cum[-1], lo))
            mean = sx / n
            denom = n * stt - st ** 2
            slope = (n * stx - st * sx) / denom if denom > 0 else np.zeros_like(sx)
            parts += [mean, np.sqrt(np.maximum(sxx / n - mean ** 2, 0.0)), slope]
        return np.concatenate(parts + [np.array([cycle], dtype=float)])

    def _rul(self, f):
        preds = []
        for model in self.models:
            total = 0.0
            for tree in model:
                node = 0
                while tree["feature"][node] != -1:
                    v = f[tree["feature"][node]]
                    go_left = tree["default_left"][node] if math.isnan(v) else v <= tree["threshold"][node]
                    node = tree["left"][node] if go_left else tree["right"][node]
                total += tree["value"][node]
            preds.append(min(max(total, 0.0), self.p["rul_cap"]))
        return sum(preds) / len(preds)

    def step(self, row):
        """Feed one cycle's readings; returns the engine's state after it."""
        cycle = int(row["cycle"])
        x, data_ok = self._clean(row)
        f = self._features(x, cycle)
        self.n += 1
        rul = self._rul(f)
        b = int(np.digitize(rul, self.band_edges))
        lo, hi = max(rul + self.band_lo[b], 0.0), rul + self.band_hi[b]
        k = len(self.sensors)
        dev = f[2 * k:3 * k]
        health = float(np.mean([((dev - mu) * ((dev - mu) @ prec)).sum() / thr for mu, prec, thr in self.h_folds]))
        d = dev - self.h_mu
        contrib = d * (d @ self.h_prec)  # per-sensor terms that explain an alarm
        self.alarm_run = self.alarm_run + 1 if health > 1 else 0
        top = [self.sensors[i] for i in np.argsort(-contrib)[:3]]
        fault = None
        if self.f_cols is not None:  # same rule as pm/fault_modes.py: nearest direction of the deviation pattern
            v = dev[self.f_cols]
            fault = self.f_names[int(np.argmax(self.f_centroids @ (v / (np.linalg.norm(v) + 1e-12))))]
        level = self.agent.step(1, cycle, rul, lo, hi, health, self.alarm_run >= self.p["health"]["persistence"],
                                top, fault, data_ok=data_ok)
        return {"cycle": cycle, "rul": rul, "lo90": lo, "hi90": hi, "health": health, "level": level,
                "data_ok": data_ok, "fault": fault}


def read_engine(path):
    with open(path, newline="") as f:
        return [{k: (float(v) if v not in ("", None) else None) for k, v in row.items()} for row in csv.DictReader(f)]


def main(path):
    model = EdgeModel(Path(__file__).with_name("fleet.json"))
    rows, times, state = read_engine(path), [], None
    for row in rows:
        t0 = time.perf_counter()
        state = model.step(row)
        times.append((time.perf_counter() - t0) * 1000)
        if state["level"] in ("HIGH", "CRITICAL") or row is rows[-1]:
            print(f"cycle {state['cycle']:>3}: RUL {state['rul']:5.1f} [{state['lo90']:5.1f}, {state['hi90']:5.1f}] "
                  f"{state['level']}{'' if state['data_ok'] else ' (untrusted data)'}")
    orders = model.agent.export()
    times.sort()
    print(f"\n{len(rows)} cycles on-device: median {times[len(times) // 2]:.1f} ms, "
          f"p95 {times[int(0.95 * len(times))]:.1f} ms per cycle")
    print(f"work order: {orders[0]['wo_id']} {orders[0]['severity']} ({orders[0]['rule']})" if orders else "no work order")


if __name__ == "__main__":
    import argparse
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", nargs="?", default=Path(__file__).with_name("engine_1.csv"))
    ap.add_argument("--cores", help="pin to these CPU cores, e.g. 0 for one small core of a phone")
    args = ap.parse_args()
    if args.cores:
        os.sched_setaffinity(0, {int(c) for c in args.cores.split(",")})
        print(f"pinned to cores {sorted(os.sched_getaffinity(0))}")
    main(args.engine)
