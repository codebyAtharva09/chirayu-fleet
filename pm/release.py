"""Release tools for a served fleet model (a FleetModel bundle): retrain it on new run-to-failure engines, score it
exactly as the service does, and check a new release without waiting for failure labels."""
import copy

import numpy as np

from .conformal import MondrianConformal
from .fault_modes import FaultModeFingerprint
from .health import HealthMonitor
from .config import ALPHA, N_FOLDS, RUL_CAP, SEED
from .features import build_features

# A new release's model must make the same call at the CRITICAL threshold as the one it replaces on engines whose
# behaviour has not changed, on the cycles that matter (the old estimate within 60 cycles of failure). It compares
# the models' estimates, not the 90% bands: a retrain recalibrates the band on purpose, and comparing lower edges
# made genuine retrains disagree on ~5% of cycles. Measured on FD001 guard engines: retrains that differ only in
# their seed disagree on 0.7-1.1%; a retrain on FD001 + FD003 on 1.7%-2.9% over three splits; two
# swapped feature columns or a sensor scaled x10 on 10-11%; all columns shifted on 32%. A one-sensor offset of one
# standard deviation moves only ~1.4% of calls and passes: the canary on the next failures has to catch it.
# The limit sits at about twice the largest genuine retrain.
# The guard engines were in the champion's training data but are unseen by a challenger, so part of a genuine
# retrain's disagreement is that gap: the check errs on the side of blocking.
NEAR_FAILURE = 60            # cycles: the old release's estimate at or below this
MAX_CRITICAL_DISAGREEMENT = 0.05
# The band cannot be judged by comparing it with the old model's: a genuine retrain on new data shifts the band's
# CRITICAL calls as much as narrowing it by 10-20% does (measured on three splits). So the band is checked where its
# answer is known: on engines whose failures are on record (the guard engines; their labels are history, not the new
# fleet's future) that the new release never trained on. Rule: coverage at least the band's target (90%) minus 5
# points. Not against the old release: those engines were in its training data, so its coverage there is inflated.
# On 20 engines the engine-level 95% interval of a coverage figure is about +/-6 points, so this check reliably
# catches gross miscalibration (a band at half its width); bands 10-25% too narrow (0.9x-0.75x) are within sampling
# noise. A block holds the release for a person to review; it is not discarded. Coverage rules used across the release, all with this one tolerance:
#   gate:          challenger's coverage on the new fleet's held-out engines >= champion's - COVERAGE_DROP
#   release check: coverage on unseen engines with recorded failures >= NOMINAL_COVERAGE - COVERAGE_DROP
#   canary:        coverage on the next failures >= min(NOMINAL_COVERAGE, previous model's) - COVERAGE_DROP
#                  (so an old model that was badly calibrated on the new fleet sets a low bar: disclosed)
NOMINAL_COVERAGE = 0.90
COVERAGE_DROP = 0.05

def features(bundle, df):
    """The bundle's own preprocessing and features for a multi-engine frame (each step is causal per engine)."""
    Z, _ = bundle.prep.transform(df)
    return build_features(df["unit"].to_numpy(), df["cycle"].to_numpy(), Z, bundle.prep.sensors)


def served_predictions(bundle, df):
    """RUL, band lower and upper edge for every cycle of every engine, through FleetModel.predict exactly as the
    API serves one engine (its whole history, oldest first)."""
    out = []
    for _, engine in df.groupby("unit", sort=True):
        _, _, _, pred, lo, hi, _, _ = bundle.predict(engine.drop(columns=[c for c in ("unit", "rul") if c in engine]))
        out.append(np.c_[pred, lo, hi])
    return np.vstack(out)


def retrain(champion, train, fit_lgb, params=None, seed=SEED):
    """A challenger bundle: the champion's preprocessing kept, its LightGBM
    fold models refit on `train` (engines grouped into folds), its 90% band recalibrated on their out-of-fold
    errors, its health monitor and fault fingerprint refit on old and new engines. The CNN-GRU is not retrained, so the challenger
    serves LightGBM only (w = 1). The kept preprocessing and the
    tuned LightGBM settings were fitted on the champion's whole fleet, including any guard engines held out later: they
    are unsupervised or hyperparameters, so this flatters the guard comparison only slightly."""
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    F, y = features(champion, train), np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    units = train["unit"].to_numpy()
    order = np.random.default_rng(seed).permutation(np.unique(units))
    fold_of = dict(zip(order, np.arange(len(order)) % N_FOLDS))
    folds = np.array([fold_of[u] for u in units])
    oof, models, monitors = np.zeros(len(y)), [], []
    D = F[[f"dev_{s}" for s in champion.prep.sensors]].to_numpy()
    cycles = train["cycle"].to_numpy()
    for k in range(N_FOLDS):
        val = folds == k
        rest = np.unique(units[~val])
        stop = np.isin(units, np.random.default_rng(seed + k).choice(rest, max(8, round(0.12 * len(rest))), replace=False))
        fit = ~val & ~stop
        m = fit_lgb(F[fit], y[fit], F[stop], y[stop], params)
        oof[val] = np.clip(m.predict(F[val]), 0, RUL_CAP)
        models.append(m)
        # the health monitor too, from each engine's own early healthy cycles: no labels needed
        monitors.append(HealthMonitor().fit(D[fit], cycles[fit]).calibrate(D[stop], cycles[stop]))
    challenger = copy.deepcopy(champion)
    challenger.lgb_models, challenger.w = models, 1.0
    challenger.conformal = MondrianConformal(ALPHA).fit(oof, y)
    challenger.health_folds = monitors
    rest = np.random.default_rng(seed + 99).choice(np.unique(units), max(8, round(0.12 * len(np.unique(units)))), replace=False)
    inner = np.isin(units, rest)
    challenger.health = HealthMonitor().fit(D[~inner], cycles[~inner]).calibrate(D[inner], cycles[inner])
    # the suspected fault on each work order: refit on the end-of-life deviations of every training engine, old and
    # new, so a new fault mode gets its own name; the old fleet's single direction tells which cluster is which
    end = train.groupby("unit").cumcount(ascending=False).to_numpy() == 0
    old = champion.fault  # its HPC direction names the clusters, so HPC and Fan never swap on a later retrain
    names = list(map(str, old.names_))
    reference = dict(zip(old.sensors, old.centroids_[names.index("HPC")])) if "HPC" in names else None
    challenger.fault = FaultModeFingerprint().fit(D[end], champion.prep.sensors, reference)
    return challenger, float(np.sqrt(np.mean((oof - y) ** 2)))


def attach_check_set(bundle, engines):
    """Ship the release with its check set: engines with recorded histories it never trained on. The service reruns
    the release check on them after any promotion (api.post_promotion_check), so a release forced past the pipeline's
    checks is still caught. Copies of the bundle (the release drills) keep it."""
    bundle.check_engines = engines.sort_values(["unit", "cycle"]).reset_index(drop=True)
    return bundle


def _columns(bundle, reorder, label):
    broken = copy.deepcopy(bundle)
    for m in broken.lgb_models:
        m.__dict__["_serving_columns"] = reorder(list(m.feature_name_))
    broken.version += f"-drill-{label}"
    return broken


def misaligned(bundle):
    """A release drill: every feature column shifted by one (a stale-schema bug)."""
    return _columns(bundle, lambda c: c[1:] + c[:1], "misaligned")


def drills(bundle):
    """Release defects to test the checks against, from gross to subtle."""
    m0 = bundle.lgb_models[0]
    names = list(m0.feature_name_)
    top = [names[i] for i in np.argsort(-m0.feature_importances_)[:2]]

    def swap(c):
        c = list(c)
        a, b = c.index(top[0]), c.index(top[1])
        c[a], c[b] = c[b], c[a]
        return c

    def stats(scale=1.0, shift=0.0):
        broken = copy.deepcopy(bundle)
        st = broken.prep.normalizer.stats_
        first = np.arange(len(next(iter(st.values()))[0])) == 0
        broken.prep.normalizer.stats_ = {r: (m + np.where(first, shift * s, 0.0), s * np.where(first, scale, 1.0))
                                         for r, (m, s) in st.items()}
        return broken

    def narrow(factor):
        broken = copy.deepcopy(bundle)
        broken.conformal.lo_, broken.conformal.hi_ = broken.conformal.lo_ * factor, broken.conformal.hi_ * factor
        broken.version += f"-drill-band-x{factor}"
        return broken

    return {"all feature columns shifted by one": misaligned(bundle),
            "the two most important feature columns swapped": _columns(bundle, swap, "swap"),
            "one sensor's scale wrong (x10)": stats(scale=10.0),
            "one sensor's offset wrong (+1 standard deviation)": stats(shift=1.0),
            "the 90% band at 0.9x its width": narrow(0.9),
            "the 90% band at 0.75x its width": narrow(0.75),
            "the 90% band at half its width": narrow(0.5)}


def coverage(model, engines, interval=False, boots=1000, seed=0):
    """Share of cycles whose truth (capped at 125) lies inside the 90% band, on engines with a recorded failure; with
    interval=True also an engine-level bootstrap 95% interval (cycles of one engine are correlated)."""
    p = served_predictions(model, engines)
    e = engines.sort_values(["unit", "cycle"])
    y = np.minimum(e["rul"].to_numpy(), RUL_CAP)
    hit = (y >= p[:, 1]) & (y <= p[:, 2])
    if not interval:
        return float(hit.mean())
    units = e["unit"].to_numpy()
    rows = {u: np.flatnonzero(units == u) for u in np.unique(units)}
    keys, rng = list(rows), np.random.default_rng(seed)
    boot = [hit[np.concatenate([rows[keys[i]] for i in rng.choice(len(keys), len(keys))])].mean() for _ in range(boots)]
    return float(hit.mean()), [round(float(np.percentile(boot, q)), 3) for q in (2.5, 97.5)], np.asarray(boot)


def calibration_check(new, old, engines, nominal=NOMINAL_COVERAGE, drop=COVERAGE_DROP):
    """The new release's 90% band on engines whose failures are on record and that it never trained on: coverage at
    least `nominal - drop`. The old release's coverage is reported for context only (it may have trained on them)."""
    (a, ci, boot), b = coverage(new, engines, interval=True), coverage(old, engines)
    return {"band_coverage": round(a, 4), "band_coverage_95ci": ci, "previous_band_coverage": round(b, 4),
            # how often engine sampling alone would put this release below the bar: the chance of a false block
            "bootstrap_share_below_minimum": round(float(np.mean(boot < nominal - drop)), 3),
            "minimum": round(nominal - drop, 4), "engines": int(engines["unit"].nunique()), "passed": bool(a >= nominal - drop)}


def label_free_check(new, old, engines, critical=20, near=NEAR_FAILURE, limit=MAX_CRITICAL_DISAGREEMENT):
    """Agreement of a new release's RUL estimates with the old release's on known-good engines, from readings alone (no
    failure labels): every estimate finite, and the same side of the CRITICAL threshold on the point estimate on all but
    `limit` of the cycles where the old release puts the engine within `near` cycles of failure. It checks the model,
    not the band (the agent's rule uses the band's lower edge): the band is checked by calibration_check, because a
    genuine retrain recalibrates the band and lower-edge agreement cannot tell it from a defect."""
    a, b = served_predictions(new, engines), served_predictions(old, engines)
    finite = bool(np.isfinite(a).all())
    close = b[:, 0] <= near
    if not close.any():  # nothing to compare: no evidence is not agreement
        return {"critical_call_disagreement": None, "limit": limit, "all_finite": finite, "near_failure_cycles": 0,
                "mean_abs_rul_difference_near_failure": None, "p95_abs_rul_difference_near_failure": None,
                "passed": False}
    disagree = float(np.mean((a[close, 0] <= critical) != (b[close, 0] <= critical))) if finite else 1.0
    diff = np.abs(a[close, 0] - b[close, 0]) if finite else np.array([np.inf])
    return {"critical_call_disagreement": round(disagree, 4), "limit": limit, "all_finite": finite,
            "near_failure_cycles": int(close.sum()), "mean_abs_rul_difference_near_failure": round(float(diff.mean()), 2),
            "p95_abs_rul_difference_near_failure": round(float(np.percentile(diff, 95)), 2),
            "passed": bool(finite and disagree <= limit)}


def release_check(new, old, engines):
    """Both checks a release must pass before promotion: label-free agreement, and band calibration on history."""
    lf, cal = label_free_check(new, old, engines), calibration_check(new, old, engines)
    return {**lf, "calibration": cal, "passed": bool(lf["passed"] and cal["passed"])}
