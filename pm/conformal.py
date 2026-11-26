import numpy as np

EDGES = np.array([25.0, 50.0, 75.0, 100.0])


class MondrianConformal:
    """Split-conformal RUL interval, calibrated separately per band of predicted RUL
    (errors shrink near failure, so one global width would be too wide where it matters)."""

    def __init__(self, alpha, min_per_bin=50):
        self.alpha = alpha
        self.min_per_bin = min_per_bin

    def fit(self, pred, y):
        bins = np.digitize(pred, EDGES)
        resid = y - pred
        lo, hi = [], []
        for b in range(len(EDGES) + 1):
            r = resid[bins == b] if (bins == b).sum() >= self.min_per_bin else resid
            n = len(r)
            lo.append(np.quantile(r, max(0.0, np.floor((n + 1) * self.alpha / 2) / n)))
            hi.append(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - self.alpha / 2)) / n)))
        self.lo_, self.hi_ = np.array(lo), np.array(hi)
        return self

    def interval(self, pred):
        bins = np.digitize(pred, EDGES)
        return np.clip(pred + self.lo_[bins], 0, None), pred + self.hi_[bins]
