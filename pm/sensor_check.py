"""Sensor validation by analytical redundancy: every sensor is predicted from the other sensors of the same engine.

A slow sensor fault (bias, drift, a stuck reading) stays inside the plausible range, so the cleaner cannot see it,
but it breaks the agreement between sensors that wear normally keeps. The checker
- predicts each regime-normalised sensor from the others (ridge, fitted on training engines),
- smooths the residuals per engine and scales them by their spread on held-out training engines,
- names the faulty sensor by matched filtering: a fault in sensor j moves the residual vector along a known
  direction (row j of I - W), so the sensor whose direction best explains the residuals is the suspect,
- also flags a sensor whose raw reading has not changed for a run of cycles that never occurs in training (stuck),
- replaces a flagged sensor, from the flag on, with its estimate from the other sensors, so the RUL models keep
  running on a backup value instead of the faulty one.
Everything is causal (current and past cycles only) and a flag holds until the sensor is repaired."""
import numpy as np
import pandas as pd

from .features import ewma, unit_bounds

FLAT_WINDOWS = (8, 12, 16, 24, 32)


class SensorCheck:
    def __init__(self, span=10, quantile=0.9995, persistence=5, alpha=1.0, folds=5, seed=42):
        self.span, self.quantile, self.persistence = span, quantile, persistence
        self.alpha, self.folds, self.seed = alpha, folds, seed

    def _coef(self, Z):
        """W[:, j] predicts sensor j from the others (W[j, j] = 0); ridge on standardised inputs."""
        m = Z.shape[1]
        W = np.zeros((m, m))
        for j in range(m):
            others = [k for k in range(m) if k != j]
            X = Z[:, others]
            W[others, j] = np.linalg.solve(X.T @ X + self.alpha * np.eye(m - 1), X.T @ Z[:, j])
        return W

    def _smooth(self, R, units):
        out = np.empty_like(R)
        for s, e in unit_bounds(units):
            out[s:e] = ewma(R[s:e], self.span)
        return out

    def fit(self, Z, units, raw):
        """Z: cleaned, regime-normalised training sensors; raw: the same sensors as read (for the stuck check)."""
        Z = np.asarray(Z, dtype=float)
        self.W_ = self._coef(Z)
        # residual spread and threshold from engines the coefficients were not fitted on
        ids = np.unique(units)
        fold_of = dict(zip(ids, np.random.default_rng(self.seed).permutation(len(ids)) % self.folds))
        f = np.array([fold_of[u] for u in units])
        E = np.empty_like(Z)
        for k in range(self.folds):
            W = self._coef(Z[f != k])
            E[f == k] = self._smooth(Z[f == k] - Z[f == k] @ W, units[f == k])
        self.scale_ = E.std(axis=0) + 1e-9
        G = (np.eye(len(self.W_)) - self.W_) / self.scale_  # row j: residual direction of a fault in sensor j
        self.G_ = G / np.linalg.norm(G, axis=1, keepdims=True)
        self.threshold_ = float(np.quantile(self._stat(E / self.scale_)[0], self.quantile))
        # stuck: the shortest run of identical raw readings that never happens on a training engine
        raw = np.asarray(raw, dtype=float)
        self.flat_ = []
        for j in range(raw.shape[1]):
            longest = max(self._longest_flat(raw[s:e, j]) for s, e in unit_bounds(units))
            self.flat_.append(next((w for w in FLAT_WINDOWS if w > longest), None))
        return self

    @staticmethod
    def _longest_flat(x):
        best = run = 1
        for a, b in zip(x[:-1], x[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        return best

    def _stat(self, S):
        """Matched-filter statistic per cycle: how strongly the scaled residuals point along each sensor's fault
        direction; returns the largest one and which sensor gives it."""
        proj = np.abs(S @ self.G_.T)
        return proj.max(axis=1), proj.argmax(axis=1)

    def check(self, Z, units, raw):
        """Per cycle: the suspect sensor index (-1 if none) and the repaired Z. A flag needs the statistic above
        the threshold for `persistence` cycles in a row naming the same sensor, or a stuck run; it then holds for
        the rest of that engine's history."""
        Z = np.asarray(Z, dtype=float)
        raw = np.asarray(raw, dtype=float)
        suspect = np.full(len(Z), -1)
        fixed = Z.copy()
        for s, e in unit_bounds(units):
            z = Z[s:e]
            S = ewma(z - z @ self.W_, self.span) / self.scale_
            stat, who = self._stat(S)
            flagged, run, last = -1, 0, -1
            same = np.ones(z.shape[1], dtype=int)
            for t in range(len(z)):
                if flagged < 0:
                    if stat[t] > self.threshold_:
                        run = run + 1 if who[t] == last else 1
                        last = who[t]
                        if run >= self.persistence:
                            flagged = int(who[t])
                    else:
                        run, last = 0, -1
                    if flagged < 0:  # stuck readings, checked on the raw values
                        if t:
                            same = np.where(raw[s + t] == raw[s + t - 1], same + 1, 1)
                        for j, w in enumerate(self.flat_):
                            if w and same[j] >= w:
                                flagged = j
                                break
                if flagged >= 0:
                    suspect[s + t] = flagged
                    others = np.arange(z.shape[1]) != flagged
                    fixed[s + t, flagged] = z[t, others] @ self.W_[others, flagged]
        return suspect, fixed

    @staticmethod
    def retrust(prep, df, regimes, units, suspect):
        """The data-quality verdict once the named sensor is replaced: its readings (e.g. a value frozen in another
        operating regime, which looks impossible there) no longer count against the cycle; any other bad sensor
        still does."""
        Zn = prep.normalizer.transform(df, regimes)
        return prep.cleaner.trust(Zn, units, replaced=suspect)[0]


def inject_slow_fault(df, sensor, kind, onset, size, rate, scale, direction):
    """One sensor of one engine goes wrong from `onset` (a cycle number): 'bias' adds size*scale, 'drift' adds
    rate*scale per cycle, 'stuck' freezes the reading. direction=-1 pushes towards a healthy-looking value."""
    out = df.copy()
    m = out["cycle"].to_numpy() >= onset
    x = out[sensor].to_numpy(dtype=float).copy()
    if kind == "bias":
        x[m] = x[m] + direction * size * scale[m]
    elif kind == "drift":
        steps = out["cycle"].to_numpy()[m] - onset + 1
        x[m] = x[m] + direction * rate * steps * scale[m]
    elif kind == "stuck":
        x[m] = x[np.flatnonzero(m)[0]]
    out[sensor] = x
    return out


def suspects_named(suspect, sensors):
    return [sensors[i] if i >= 0 else None for i in suspect]


def frame(units, cycles, suspect, sensors):
    return pd.DataFrame({"unit": units, "cycle": cycles, "suspect": suspects_named(suspect, sensors)})
