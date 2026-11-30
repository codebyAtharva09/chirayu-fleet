"""Release tools for a served fleet model (a FleetModel bundle): retrain it on new run-to-failure engines, score it
exactly as the service does, and check a new release without waiting for failure labels."""
import copy

import numpy as np

from .conformal import MondrianConformal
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
# The agent acts on the band's lower edge, so the band is checked too: the same CRITICAL call from the lower edge.
# A retrain recalibrates the band, so genuine retrains differ more here (4.7-5.2% over three splits); a band made
# too narrow, or a defect in the model, moves far more. The limit sits about 1.5x above the largest genuine one.
MAX_BAND_DISAGREEMENT = 0.08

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
    """A challenger bundle: the champion's preprocessing, health monitor and fault fingerprint kept, its LightGBM
    fold models refit on `train` (engines grouped into folds), its 90% band recalibrated on their out-of-fold
    errors. The CNN-GRU is not retrained, so the challenger serves LightGBM only (w = 1)."""
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    F, y = features(champion, train), np.minimum(train["rul"].to_numpy(), RUL_CAP).astype(float)
    units = train["unit"].to_numpy()
    order = np.random.default_rng(seed).permutation(np.unique(units))
    fold_of = dict(zip(order, np.arange(len(order)) % N_FOLDS))
    folds = np.array([fold_of[u] for u in units])
    oof, models = np.zeros(len(y)), []
    for k in range(N_FOLDS):
        val = folds == k
        rest = np.unique(units[~val])
        stop = np.isin(units, np.random.default_rng(seed + k).choice(rest, max(8, round(0.12 * len(rest))), replace=False))
        fit = ~val & ~stop
        m = fit_lgb(F[fit], y[fit], F[stop], y[stop], params)
        oof[val] = np.clip(m.predict(F[val]), 0, RUL_CAP)
        models.append(m)
    challenger = copy.deepcopy(champion)
    challenger.lgb_models, challenger.w = models, 1.0
    challenger.conformal = MondrianConformal(ALPHA).fit(oof, y)
    return challenger, float(np.sqrt(np.mean((oof - y) ** 2)))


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

    def narrow():
        broken = copy.deepcopy(bundle)
        broken.conformal.lo_, broken.conformal.hi_ = broken.conformal.lo_ / 2, broken.conformal.hi_ / 2
        broken.version += "-drill-narrow-band"
        return broken

    return {"all feature columns shifted by one": misaligned(bundle),
            "the two most important feature columns swapped": _columns(bundle, swap, "swap"),
            "one sensor's scale wrong (x10)": stats(scale=10.0),
            "one sensor's offset wrong (+1 standard deviation)": stats(shift=1.0),
            "the 90% band half as wide (miscalibrated)": narrow()}


def label_free_check(new, old, engines, critical=20, near=NEAR_FAILURE, limit=MAX_CRITICAL_DISAGREEMENT,
                     band_limit=MAX_BAND_DISAGREEMENT):
    """Agreement of a new release with the one it replaces on known-good engines, from readings alone (no failure
    labels): every estimate finite, and the same side of the CRITICAL threshold (estimate at or below `critical`) on
    all but `limit` of the cycles where the old release puts the engine within `near` cycles of failure; and the same
    call from the band's lower edge (what the agent acts on) on all but `band_limit` of them."""
    a, b = served_predictions(new, engines), served_predictions(old, engines)
    finite = bool(np.isfinite(a).all())
    close = b[:, 0] <= near
    disagree = float(np.mean((a[close, 0] <= critical) != (b[close, 0] <= critical))) if finite else 1.0
    band = float(np.mean((a[close, 1] <= critical) != (b[close, 1] <= critical))) if finite else 1.0
    diff = np.abs(a[close, 0] - b[close, 0]) if finite else np.array([np.inf])
    return {"critical_call_disagreement": round(disagree, 4), "limit": limit, "all_finite": finite,
            "band_call_disagreement": round(band, 4), "band_limit": band_limit,
            "near_failure_cycles": int(close.sum()), "mean_abs_rul_difference_near_failure": round(float(diff.mean()), 2),
            "p95_abs_rul_difference_near_failure": round(float(np.percentile(diff, 95)), 2),
            "passed": bool(finite and disagree <= limit and band <= band_limit)}
