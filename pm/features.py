import numpy as np
import pandas as pd

WINDOWS = (10, 30)
FEATURE_PREFIXES = ["z", "ewm", "dev"] + [f"{k}{w}" for w in WINDOWS for k in ("mean", "std", "slope")]


def unit_bounds(units):
    """(start, end) row ranges of each engine; rows must be sorted by unit, cycle."""
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    return list(zip(starts, np.r_[starts[1:], len(units)]))


def ewma(X, span):
    a = 2.0 / (span + 1)
    out = np.empty_like(X)
    out[0] = X[0]
    for t in range(1, len(X)):
        out[t] = a * X[t] + (1 - a) * out[t - 1]
    return out


def _trailing_sum(A, w):
    c = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(A, axis=0)])
    hi = np.arange(1, len(A) + 1)
    lo = np.maximum(0, hi - w)
    return c[hi] - c[lo], (hi - lo)[:, None].astype(float)


def rolling_stats(X, w):
    """Trailing mean, std and least-squares slope over the last w cycles."""
    t = np.arange(len(X), dtype=float)[:, None]
    sx, n = _trailing_sum(X, w)
    sxx, _ = _trailing_sum(X * X, w)
    st, _ = _trailing_sum(t, w)
    stt, _ = _trailing_sum(t * t, w)
    stx, _ = _trailing_sum(t * X, w)
    mean = sx / n
    std = np.sqrt(np.maximum(sxx / n - mean ** 2, 0.0))
    denom = n * stt - st ** 2
    slope = np.divide(n * stx - st * sx, denom, out=np.zeros_like(sx), where=denom > 0)
    return mean, std, slope


def own_baseline(X, n_base):
    """Mean of the engine's first n_base cycles (expanding until then). Subtracting it
    removes unit-to-unit manufacturing variation and initial wear."""
    k = np.minimum(np.arange(1, len(X) + 1), n_base)
    return np.cumsum(X, axis=0)[k - 1] / k[:, None]


def build_features(units, cycles, Z, sensors, span=10, n_base=10):
    """Causal features per engine: every value uses only the current and past cycles,
    so the same code serves batch training and cycle-by-cycle streaming."""
    blocks = []
    for s, e in unit_bounds(units):
        X = Z[s:e]
        smooth = ewma(X, span)
        parts = [X, smooth, smooth - own_baseline(X, n_base)]
        for w in WINDOWS:
            parts.extend(rolling_stats(X, w))
        blocks.append(np.hstack(parts))
    names = [f"{p}_{s}" for p in FEATURE_PREFIXES for s in sensors]
    feats = pd.DataFrame(np.vstack(blocks), columns=names)
    feats["cycle"] = cycles
    return feats


def sequence_input(Z, cycles):
    """Channels the CNN-GRU sees: the cleaned sensors plus engine age."""
    return np.hstack([Z, cycles[:, None] / 200.0])


def make_windows(units, Z, window):
    """Last `window` cycles ending at every row; engines with shorter history are
    padded by repeating their first reading."""
    out = []
    for s, e in unit_bounds(units):
        X = Z[s:e]
        padded = np.vstack([np.repeat(X[:1], window - 1, axis=0), X])
        out.append(np.lib.stride_tricks.sliding_window_view(padded, window, axis=0).transpose(0, 2, 1))
    return np.ascontiguousarray(np.concatenate(out), dtype=np.float32)
