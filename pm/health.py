import numpy as np
from sklearn.covariance import LedoitWolf

from .features import unit_bounds


class HealthMonitor:
    """Anomaly detector: Hotelling T² of each engine's deviation from its own early-life
    baseline. Fitted on early (healthy) cycles only, so it needs no failure labels. The
    alarm threshold is a quantile of healthy scores on held-out engines, which fixes the
    per-cycle false-alarm rate; per-sensor terms explain every alarm."""

    def __init__(self, healthy_until=50, skip_first=10, quantile=0.995, persistence=3):
        self.healthy_until = healthy_until
        self.skip_first = skip_first
        self.quantile = quantile
        self.persistence = persistence

    def _healthy(self, cycles):
        return (cycles > self.skip_first) & (cycles <= self.healthy_until)

    def fit(self, D, cycles):
        lw = LedoitWolf().fit(D[self._healthy(cycles)])
        self.mu_, self.precision_ = lw.location_, lw.precision_
        return self

    def contributions(self, D):
        d = D - self.mu_
        return d * (d @ self.precision_)

    def score(self, D):
        return self.contributions(D).sum(axis=1)

    def calibrate(self, D, cycles):
        self.threshold_ = float(np.quantile(self.score(D[self._healthy(cycles)]), self.quantile))
        return self

    def ratio(self, D):
        """Score relative to the alarm threshold: above 1 means abnormal."""
        return self.score(D) / self.threshold_

    def alarms(self, ratio, units):
        """Persistent alarm: ratio above 1 for `persistence` consecutive cycles."""
        out = np.zeros(len(ratio), dtype=bool)
        for s, e in unit_bounds(units):
            run = 0
            for t in range(s, e):
                run = run + 1 if ratio[t] > 1 else 0
                out[t] = run >= self.persistence
        return out
