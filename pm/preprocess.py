import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score

from .config import SEED, SENSORS, SETTINGS


class DataContractError(ValueError):
    """The input breaks the data contract; nothing downstream may run on it."""


def validate(df):
    """Schema and integrity checks that run before anything else touches the data. Missing sensor readings are
    allowed (the cleaner and the data-quality gate handle them); anything that breaks identity, time order or
    the operating settings is an issue."""
    absent = [c for c in ["unit", "cycle", *SETTINGS, *SENSORS] if c not in df]
    if absent:
        return {"rows": len(df), "units": None, "missing_values": None, "issues": [f"missing columns {absent}"]}
    issues = []
    numeric = df[["unit", "cycle", *SETTINGS, *SENSORS]].apply(pd.to_numeric, errors="coerce")
    bad_text = int((numeric.isna() & df[["unit", "cycle", *SETTINGS, *SENSORS]].notna()).sum().sum())
    if bad_text:
        issues.append(f"{bad_text} non-numeric values")
    if numeric[["unit", "cycle", *SETTINGS]].isna().any().any():
        issues.append("unit, cycle or operating settings missing")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        issues.append("infinite values")
    if (numeric["cycle"] < 1).any():
        issues.append("cycle numbers below 1")
    dead = [s for s in SENSORS if numeric[s].isna().all()]
    if dead:
        issues.append(f"sensors with no readings at all {dead}")
    if df.duplicated(["unit", "cycle"]).any():
        issues.append("duplicate (unit, cycle) rows")
    steps = df.groupby("unit")["cycle"].diff().dropna()
    if (steps != 1).any():
        issues.append(f"{int((steps != 1).sum())} non-consecutive cycle steps")
    return {
        "rows": len(df),
        "units": int(df["unit"].nunique()),
        "missing_values": int(numeric[SENSORS].isna().sum().sum()),
        "issues": issues,
    }


def enforce(df, name):
    """Validate and stop with a clear message if the contract is broken; returns the report otherwise."""
    report = validate(df)
    if report["issues"]:
        raise DataContractError(f"{name}: " + "; ".join(report["issues"]))
    return report


def inject_faults(df, regimes, missing_rate, spike_rate, spike_sigma, rng):
    """Corrupt sensor readings to test robustness: random dropouts and spikes sized
    in units of each sensor's within-regime standard deviation."""
    out = df.copy()
    X = out[SENSORS].to_numpy(dtype=float)
    scale = np.zeros_like(X)
    for r in np.unique(regimes):
        scale[regimes == r] = X[regimes == r].std(axis=0)
    spikes = rng.random(X.shape) < spike_rate
    X = np.where(spikes, X + rng.choice([-1, 1], X.shape) * spike_sigma * scale, X)
    X[rng.random(X.shape) < missing_rate] = np.nan
    out[SENSORS] = X
    return out


class Cleaner:
    """Causal per-engine cleaning on regime-normalised sensors (raw values jump whenever
    the operating regime changes). Readings outside the plausible range seen in training
    become gaps, gaps are filled forward, then spikes are replaced with a trailing median.
    Only past cycles are used, so batch and streaming behave alike."""

    def __init__(self, window=7, n_sigmas=6.0, range_margin=0.5, max_bad_share=0.3, min_bad=3,
                 hard_margin=10.0, max_stale=3):
        self.window = window
        self.n_sigmas = n_sigmas
        self.range_margin = range_margin
        # a cycle is not trusted when more than max_bad_share of its sensors are missing or implausible, and at
        # least min_bad of them (so a fleet with few sensors is not flagged for two coincidental gaps)
        self.max_bad_share = max_bad_share
        self.min_bad = min_bad
        # ... or when a single sensor is impossible: more than hard_margin training ranges outside the training
        # range. Real wear stays far inside it (a new fault mode, FD003 engines on the FD001 model, reaches 2.9
        # ranges), so a reading that far out is a broken sensor or bus, not the engine, and is never guessed past.
        self.hard_margin = hard_margin
        # ... or when one sensor has been missing for max_stale cycles in a row: its filled value is then stale
        self.max_stale = max_stale

    def hard_bounds(self):
        """The limits beyond which a reading is impossible for this fleet (see hard_margin)."""
        margin, k = self.range_margin, getattr(self, "hard_margin", 10.0)  # models fitted before it: same default
        span = (self.hi_ - self.lo_) / (1 + 2 * margin)  # the training range itself
        return self.lo_ + (margin - k) * span, self.hi_ - (margin - k) * span

    @staticmethod
    def missing_run(missing, units):
        """Per cycle and sensor, how many cycles in a row (this one included) the sensor has been missing."""
        m = pd.DataFrame(missing.astype(np.int32))
        blocks = (m == 0).groupby(units).cumsum()  # a new block starts at every reading that arrived
        out = np.zeros(missing.shape, dtype=np.int32)
        for c in m.columns:
            out[:, c] = m[c].groupby([units, blocks[c].to_numpy()]).cumsum().to_numpy()
        return out

    def _fill(self, Z, units):
        # a gap before an engine's first reading takes the regime mean (0 after scaling), never a future value
        return pd.DataFrame(Z).groupby(units).ffill().fillna(0.0).to_numpy()

    def _rolling_median(self, Z, units):
        frame = pd.DataFrame(Z)
        rolled = frame.groupby(units).rolling(self.window, min_periods=3).median()
        return rolled.reset_index(level=0, drop=True).sort_index().to_numpy()

    def fit(self, Z, units):
        lo, hi = np.nanmin(Z, axis=0), np.nanmax(Z, axis=0)
        self.lo_ = lo - self.range_margin * (hi - lo)
        self.hi_ = hi + self.range_margin * (hi - lo)
        Z = self._fill(Z, units)
        resid = Z - self._rolling_median(Z, units)
        self.sigma_ = np.nanstd(resid, axis=0) + 1e-9
        return self

    def trust(self, Z, units, replaced=None):
        """Per-cycle trust flag, plus the per-sensor flags behind it (missing or implausible, impossible, stale).
        replaced: per cycle, the index of a sensor the cross-sensor check has already named and replaced by its
        estimate (-1 for none); that sensor no longer counts against the cycle, any other bad sensor still does."""
        flagged = np.isnan(Z) | (Z < self.lo_) | (Z > self.hi_)
        hard_lo, hard_hi = self.hard_bounds()
        impossible = ~np.isnan(Z) & ((Z < hard_lo) | (Z > hard_hi))
        stale = self.missing_run(np.isnan(Z), units) >= getattr(self, "max_stale", 3)
        if replaced is not None and (replaced >= 0).any():
            rows = np.flatnonzero(replaced >= 0)
            counted = np.ones(Z.shape, dtype=bool)
            counted[rows, replaced[rows]] = False
            flagged_, impossible, stale = flagged & counted, impossible & counted, stale & counted
        else:
            flagged_ = flagged
        bad = flagged_.sum(axis=1)
        ok = ~((bad > self.max_bad_share * Z.shape[1]) & (bad >= getattr(self, "min_bad", 1)))
        ok &= ~impossible.any(axis=1) & ~stale.any(axis=1)
        return ok, flagged, impossible, stale

    def clean(self, Z, units):
        """Cleaned values, the per-cycle trust flag and the per-sensor flags (missing or implausible), all
        returned rather than stored, so concurrent requests on one model never see each other's data."""
        Z = Z.copy()
        ok, flagged, impossible, stale = self.trust(Z, units)
        implausible = flagged & ~np.isnan(Z)
        report = {"missing_filled": int(np.isnan(Z).sum()), "out_of_range": int(implausible.sum()),
                  "impossible": int(impossible.sum()), "stale_cycles": int(stale.any(axis=1).sum())}
        Z[implausible] = np.nan
        Z = self._fill(Z, units)
        med = self._rolling_median(Z, units)
        spikes = np.abs(Z - med) > self.n_sigmas * self.sigma_
        report.update(spikes_replaced=int(spikes.sum()), cycles_untrusted=int((~ok).sum()))
        return np.where(spikes, med, Z), ok, flagged, report

    def transform(self, Z, units):
        Z, self.row_ok_, _, self.last_report_ = self.clean(Z, units)  # pipeline use: single-threaded
        return Z


class RegimeDetector:
    """Discovers discrete operating conditions from the settings (all three, or the ones a fleet's mapping
    names as duty set-points). k is chosen by silhouette; settings that are only noise around one condition
    give k = 1."""

    def __init__(self, columns=None):
        self.columns = list(columns) if columns else list(SETTINGS)

    def fit(self, df, k_max=8, min_silhouette=0.8):
        X = df[self.columns].to_numpy(dtype=float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        rng = np.random.default_rng(SEED)
        sample = Z[rng.choice(len(Z), min(len(Z), 4000), replace=False)]
        self.k_, self.silhouette_ = 1, None
        for k in range(2, k_max + 1):
            with warnings.catch_warnings():  # set-points repeat, so k above the number of duty levels warns
                warnings.simplefilter("ignore", ConvergenceWarning)
                labels = KMeans(k, n_init=4, random_state=SEED).fit_predict(sample)
            if len(np.unique(labels)) < k:
                break  # fewer distinct conditions than k: larger k only splits identical points
            score = silhouette_score(sample, labels)
            if score >= min_silhouette and (self.silhouette_ is None or score > self.silhouette_ + 1e-3):
                self.k_, self.silhouette_ = k, float(score)
        self.km_ = KMeans(self.k_, n_init=10, random_state=SEED).fit(Z) if self.k_ > 1 else None
        return self

    def predict(self, df):
        if self.km_ is None:
            return np.zeros(len(df), dtype=int)
        columns = getattr(self, "columns", SETTINGS)  # bundles saved before regime columns were configurable
        return self.km_.predict((df[columns].to_numpy(dtype=float) - self.mu_) / self.sd_)


def sensor_scores(df, regimes, span=10):
    """Per-sensor prognostic quality on regime-normalised, smoothed signals:
    - rel_spread: within-regime variation (0 means the sensor is a constant)
    - trendability: mean |corr(signal, engine age)| per engine; magnitude per engine,
      so sensors that degrade in opposite directions under different fault modes count
    - direction_agreement: |mean signed corr| / trendability (1 = same direction in every engine)"""
    rows = []
    units = df["unit"].to_numpy()
    for s in SENSORS:
        x = df[s].to_numpy(dtype=float)
        z = np.zeros_like(x)
        spread = 0.0
        for r in np.unique(regimes):  # NaN-safe: real fleets have gaps in their readings
            m = regimes == r
            sd, mean = np.nanstd(x[m]), np.nanmean(x[m])
            spread = max(spread, sd / (abs(mean) + 1e-9))
            z[m] = (x[m] - mean) / (sd + 1e-12)
        smoothed = pd.Series(z).groupby(units).transform(lambda v: v.ewm(span=span).mean())
        frame = pd.DataFrame({"u": units, "c": df["cycle"].to_numpy(), "z": smoothed.to_numpy()})
        per_unit = frame.groupby("u")[["c", "z"]].apply(lambda g: g["c"].corr(g["z"]) if g["z"].std() > 0 else 0.0).fillna(0)
        trend = float(per_unit.abs().mean())
        rows.append({
            "sensor": s,
            "rel_spread": spread,
            "trendability": trend,
            "direction_agreement": float(abs(per_unit.mean()) / trend) if trend > 0 else 0.0,
        })
    return pd.DataFrame(rows).set_index("sensor")


def select_sensors(df, regimes, min_spread=1e-7, min_trend=0.5, min_keep=3):
    """Non-constant sensors with trendability >= min_trend; a fleet whose wear shows only late in life (so no
    sensor reaches the bar over a whole life) keeps its min_keep most trendable sensors instead."""
    scores = sensor_scores(df, regimes)
    live = scores[scores["rel_spread"] > min_spread]
    keep = live[live["trendability"] >= min_trend].index.tolist()
    if len(keep) < min_keep:
        keep = live["trendability"].nlargest(min_keep).index.tolist()
    return [s for s in SENSORS if s in keep], scores


class RegimeNormalizer:
    """z-scores every sensor against the statistics of its own operating regime. Continuous conditions named as
    covariates (e.g. ambient temperature) are first regressed out per regime, so weather is not read as wear."""

    def fit(self, df, regimes, sensors, covariates=()):
        self.sensors, self.covariates = list(sensors), list(covariates)
        X = df[self.sensors].to_numpy(dtype=float)
        self.coef_ = {}
        if self.covariates:
            design = self._design(df)
            for r in np.unique(regimes):
                m = regimes == r
                betas = []
                for x in X[m].T:  # one least-squares fit per sensor, on its non-missing readings
                    ok = np.isfinite(x)
                    betas.append(np.linalg.lstsq(design[m][ok], x[ok], rcond=None)[0])
                self.coef_[r] = np.column_stack(betas)
            X = self._adjust(X, df, regimes)
        self.stats_ = {r: (np.nanmean(X[regimes == r], 0), np.nanstd(X[regimes == r], 0) + 1e-9) for r in np.unique(regimes)}
        return self

    def _design(self, df):
        return np.column_stack([np.ones(len(df)), df[self.covariates].to_numpy(dtype=float)])

    def _adjust(self, X, df, regimes):
        design = self._design(df)
        X = X.copy()
        for r, beta in self.coef_.items():
            m = regimes == r
            X[m] = X[m] - design[m] @ beta
        return X

    def transform(self, df, regimes):
        X = df[self.sensors].to_numpy(dtype=float).copy()
        if getattr(self, "covariates", None):
            X = self._adjust(X, df, regimes)
        for r, (mu, sd) in self.stats_.items():
            m = regimes == r
            X[m] = (X[m] - mu) / sd
        return X


class Preprocessor:
    """Fit on training engines only: regimes -> sensor selection -> per-regime scaling ->
    cleaning. transform() is causal and is reused unchanged for streaming inference."""

    def __init__(self, regimes=True, regime_columns=None, covariate_columns=()):
        self.use_regimes = regimes  # False treats every cycle as one operating condition (ablation only)
        self.regime_columns = regime_columns  # settings that define duty regimes (default: all three)
        self.covariate_columns = list(covariate_columns)  # continuous conditions to regress out (e.g. ambient)

    def fit(self, df):
        df = df.sort_values(["unit", "cycle"])
        self.regimes = RegimeDetector(self.regime_columns).fit(df, k_max=8 if self.use_regimes else 1)
        r = self.regimes.predict(df)
        self.sensors, self.sensor_scores = select_sensors(df, r)
        self.normalizer = RegimeNormalizer().fit(df, r, self.sensors, self.covariate_columns)
        self.cleaner = Cleaner().fit(self.normalizer.transform(df, r), df["unit"].to_numpy())
        return self

    def transform(self, df):
        r = self.regimes.predict(df)
        Z = self.cleaner.transform(self.normalizer.transform(df, r), df["unit"].to_numpy())
        return Z, r

    def transform_with_quality(self, df):
        """As transform, plus the trust flag per cycle and the flagged (missing or implausible) sensors."""
        r = self.regimes.predict(df)
        Z, ok, flagged, _ = self.cleaner.clean(self.normalizer.transform(df, r), df["unit"].to_numpy())
        return Z, r, ok, flagged
