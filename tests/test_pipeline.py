"""Data contract, causality (no peeking at future cycles), metrics, calibration and the model registry."""
import numpy as np
import pandas as pd
import pytest

from pm.conformal import MondrianConformal
from pm.config import COLUMNS, SENSORS
from pm.data import load_subset
from pm.features import build_features
from pm.metrics import nasa_score, psi
from pm.preprocess import Cleaner, validate


def fleet(n_units=3, n_cycles=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, n_cycles + 1):
            rows.append([u, c, 0.0, 0.0, 100.0, *(rng.normal(size=len(SENSORS)) + 0.02 * c)])
    return pd.DataFrame(rows, columns=COLUMNS)


def test_validate_flags_duplicates_and_gaps():
    df = fleet()
    assert validate(df)["issues"] == []
    broken = pd.concat([df, df.iloc[[5]]]).drop(index=10)
    issues = validate(broken)["issues"]
    assert any("duplicate" in i for i in issues) and any("non-consecutive" in i for i in issues)


def test_contract_stops_bad_data_and_allows_missing_sensor_readings():
    from pm.preprocess import DataContractError, enforce
    df = fleet()
    holes = df.copy()
    holes.loc[3, "s7"] = np.nan                       # a missing reading is the cleaner's job, not a violation
    assert enforce(holes, "holes")["missing_values"] == 1
    for breakage in (lambda d: d.drop(columns="s2"),
                     lambda d: d.assign(op1=d["op1"].where(d.index != 4)),          # settings must be present
                     lambda d: d.assign(s5=d["s5"].astype(object).where(d.index != 9, "err")),
                     lambda d: d.assign(s9=np.nan),                                  # a dead sensor
                     lambda d: d.assign(s3=d["s3"].where(d.index != 2, np.inf))):
        with pytest.raises(DataContractError):
            enforce(breakage(df.copy()), "broken")


def test_features_never_use_future_cycles():
    df = fleet(n_units=1)
    Z = df[SENSORS[:4]].to_numpy()
    before = build_features(df["unit"].to_numpy(), df["cycle"].to_numpy(), Z, SENSORS[:4])
    Z2 = Z.copy()
    Z2[30:] += 50.0  # change only the future
    after = build_features(df["unit"].to_numpy(), df["cycle"].to_numpy(), Z2, SENSORS[:4])
    pd.testing.assert_frame_equal(before.iloc[:30], after.iloc[:30])


def test_cleaning_never_uses_future_cycles_and_flags_untrusted_cycles():
    Z = np.random.default_rng(1).normal(size=(60, 10))
    units = np.ones(60, dtype=int)
    cleaner = Cleaner().fit(Z, units)
    Z_gap = Z.copy()
    Z_gap[0, 0] = np.nan          # a gap before any earlier reading exists
    Z_gap[40:, :] += 100.0        # a future change
    Z_gap[50, :4] = np.nan        # 40% of sensors missing in one cycle
    out = cleaner.transform(Z_gap, units)
    row_ok = cleaner.row_ok_
    ref = cleaner.transform(Z.copy(), units)
    np.testing.assert_allclose(out[1:40, 1:], ref[1:40, 1:])
    assert out[0, 0] == 0.0       # filled with the regime mean, not a future value
    assert not row_ok[50] and row_ok[:40].all()


def test_one_broken_sensor_or_a_stale_one_makes_the_cycle_untrusted():
    """Wear moves readings a little past the training range and stays trusted; an impossible reading (a broken
    sensor or bus) or a sensor missing three cycles in a row is not guessed past. One isolated gap still is."""
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(80, 10))
    units = np.ones(80, dtype=int)
    cleaner = Cleaner().fit(Z, units)
    span = Z.max(axis=0) - Z.min(axis=0)
    W = Z.copy()
    W[20, 3] = Z[:, 3].max() + 2.5 * span[3]   # new wear, 2.5 training ranges out (FD003 on FD001 reaches 2.9)
    W[30, 3] = 1e6                              # one broken sensor
    W[40, 5] = np.nan                           # one isolated gap
    W[60:, 7] = np.nan                          # a dead sensor from cycle 60 on
    _, ok, flagged, report = cleaner.clean(W, units)
    assert ok[20] and flagged[20, 3]            # flagged and filled, but trusted: this is the engine, not the sensor
    assert not ok[30] and flagged[30, 3]
    assert ok[40] and ok[60] and ok[61]         # one or two missing cycles are filled
    assert not ok[62:].any()                    # the third missing cycle in a row, and every one after
    assert report["impossible"] == 1 and report["stale_cycles"] == 18
    assert ok[[i for i in range(80) if i not in (30, *range(62, 80))]].all()


def test_rul_labels_from_files(tmp_path):
    df = fleet(n_units=2, n_cycles=10)
    for name in ("train_FD000.txt", "test_FD000.txt"):
        df.to_csv(tmp_path / name, sep=" ", header=False, index=False)
    (tmp_path / "RUL_FD000.txt").write_text("7\n3\n")
    train, test = load_subset(tmp_path, "FD000")
    assert train.groupby("unit")["rul"].min().tolist() == [0, 0]
    assert test.loc[test["cycle"] == 10, "rul"].tolist() == [7, 3]
    assert test.loc[test["cycle"] == 1, "rul"].tolist() == [16, 12]


def test_nasa_score_punishes_late_more_than_early():
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0
    assert nasa_score([50], [50]) == 0


def test_psi_is_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(loc=1.5, size=5000)) > 0.2


def test_conformal_band_reaches_its_coverage():
    rng = np.random.default_rng(3)
    y = rng.uniform(0, 125, 20000)
    pred = y + rng.normal(scale=5 + 0.1 * y)
    cp = MondrianConformal(0.10).fit(pred[:10000], y[:10000])
    lo, hi = cp.interval(pred[10000:])
    coverage = ((y[10000:] >= lo) & (y[10000:] <= hi)).mean()
    assert 0.87 <= coverage <= 0.93


def test_registry_promotes_and_rolls_back(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    import lightgbm as lgb
    from pm import registry

    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    client = registry.setup("test")
    X = pd.DataFrame(np.random.default_rng(4).normal(size=(200, 3)), columns=["a", "b", "c"])
    model = lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(X, X["a"])
    with mlflow.start_run():
        v1 = registry.register(model, "rul-test", X, {"role": "first"})
        registry.promote(client, "rul-test", v1)
        v2 = registry.register(model, "rul-test", X, {"role": "second"})
        assert registry.promote(client, "rul-test", v2) == v1
    assert registry.alias_version(client, "rul-test", "previous") == v1
    bad, good = registry.rollback(client, "rul-test", "test")
    assert (bad, good) == (v2, v1)
    assert registry.alias_version(client, "rul-test", "champion") == v1
    assert client.get_model_version("rul-test", v2).tags["rolled_back"] == "test"
    registry.load_champion("rul-test")
