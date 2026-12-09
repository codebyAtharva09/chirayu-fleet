"""Cross-sensor check for slow sensor faults (pm/sensor_check.py) on a synthetic fleet: sensors that all follow one
hidden wear state plus noise, as C-MAPSS sensors do."""
import numpy as np
import pytest

from pm.sensor_check import SensorCheck, inject_slow_fault


def fleet(n_units=40, life=150, m=8, seed=0):
    physics = np.random.default_rng(99)  # how each sensor responds to wear: the same for every engine of the fleet
    load = physics.uniform(0.6, 1.4, m) * physics.choice([-1, 1], m)
    rng = np.random.default_rng(seed)
    units, cycles, Z = [], [], []
    for u in range(1, n_units + 1):
        t = np.arange(1, life + 1)
        wear = np.maximum(0, (t - 50) / (life - 50)) ** 1.5 * 3
        Z.append(np.outer(wear, load) + rng.normal(0, 1, (life, m)))
        units.append(np.full(life, u))
        cycles.append(t)
    Z = np.vstack(Z)
    raw = np.round(100 + 5 * Z, 3)  # as read: a sensor scale plus quantisation
    return np.concatenate(units), np.concatenate(cycles), Z, raw


@pytest.fixture(scope="module")
def fitted():
    units, cycles, Z, raw = fleet()
    return SensorCheck().fit(Z, units, raw)


def test_clean_engines_are_not_flagged(fitted):
    units, cycles, Z, raw = fleet(n_units=20, seed=1)
    suspect, fixed = fitted.check(Z, units, raw)
    assert (suspect >= 0).mean() < 0.005
    assert np.allclose(fixed[suspect < 0], Z[suspect < 0])


def test_a_biased_sensor_is_named_and_replaced(fitted):
    units, cycles, Z, raw = fleet(n_units=10, seed=2)
    onset = 100
    Zb = Z.copy()
    Zb[(cycles >= onset), 3] += 3.0  # a bias of three noise sigmas from cycle 100
    suspect, fixed = fitted.check(Zb, units, raw)
    ends = np.r_[np.flatnonzero(np.diff(units)), len(units) - 1]
    assert (suspect[ends] == 3).mean() >= 0.9
    late = (cycles >= onset + 30) & (suspect == 3)
    # the backup value is much closer to the true reading than the biased one
    assert np.abs(fixed[late, 3] - Z[late, 3]).mean() < 0.5 * np.abs(Zb[late, 3] - Z[late, 3]).mean()
    assert not (suspect[cycles < onset] >= 0).any()  # causal: nothing is flagged before the fault starts


def test_a_stuck_sensor_is_caught_from_its_raw_readings(fitted):
    units, cycles, Z, raw = fleet(n_units=5, seed=3)
    stuck = raw.copy()
    m = cycles >= 120
    for u in np.unique(units):
        rows = np.flatnonzero((units == u) & m)
        stuck[rows, 5] = stuck[rows[0], 5]
    suspect, _ = fitted.check(Z, units, stuck)
    first = [cycles[np.flatnonzero((units == u) & (suspect == 5))[0]] for u in np.unique(units)]
    assert all(120 <= c < 120 + 12 for c in first)


def test_fault_injection_hides_wear_in_the_requested_direction():
    import pandas as pd
    df = pd.DataFrame({"cycle": np.arange(1, 11), "s2": np.full(10, 100.0)})
    scale = np.ones(10)
    bias = inject_slow_fault(df, "s2", "bias", 6, 2.5, 0.1, scale, -1)["s2"].to_numpy()
    drift = inject_slow_fault(df, "s2", "drift", 6, 2.5, 0.1, scale, 1)["s2"].to_numpy()
    assert (bias[:5] == 100).all() and np.allclose(bias[5:], 97.5)
    assert np.allclose(drift[5:], 100 + 0.1 * np.arange(1, 6))


def test_the_served_model_names_a_stuck_sensor_and_keeps_its_estimate():
    """With the check attached, FleetModel.predict lists the stuck sensor among the suspects and the estimate
    stays close to the one from healthy readings."""
    from pathlib import Path

    from pm.data import default_data_dir, load_subset
    from pm.serving import FleetModel
    bundle, data = Path("serving/FD001.pkl"), default_data_dir()
    if not bundle.exists() or not (data / "train_FD001.txt").exists():
        pytest.skip("needs the FD001 serving bundle and NASA's data")
    fm = FleetModel.load(bundle)
    train, test = load_subset(data, "FD001")
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    Ztr, _ = fm.prep.transform(train)
    fm.sensor_check = SensorCheck().fit(Ztr, train["unit"].to_numpy(), train[fm.prep.sensors].to_numpy(dtype=float))
    engine = test[test["unit"] == 31].drop(columns="rul").reset_index(drop=True)  # 196 cycles of history
    stuck = engine.copy()
    stuck["s11"] = stuck["s11"].astype(float)
    stuck.loc[stuck["cycle"] >= 150, "s11"] = stuck.loc[stuck["cycle"] == 150, "s11"].iloc[0]
    clean_pred = fm.predict(engine, last_only=True)[3][0]
    out = fm.predict(stuck, last_only=True, suspects=True)
    assert "s11" in out[-1][0]
    assert abs(out[3][0] - clean_pred) < 5


def test_a_replaced_sensor_no_longer_makes_the_cycle_untrusted():
    """A reading frozen in one operating regime looks impossible in the next, so the cleaner distrusts the cycle.
    Once the check has named that sensor and replaced it, only the other sensors decide the cycle's trust."""
    from pm.preprocess import Cleaner
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(60, 6))
    units = np.ones(60, dtype=int)
    cleaner = Cleaner().fit(Z, units)
    W = Z.copy()
    W[40:, 2] = 1e3    # sensor 2 impossible from cycle 40 on
    W[50, 4] = 1e3     # and a second, unrelated broken reading at cycle 50
    replaced = np.full(60, -1)
    replaced[45:] = 2  # the check named sensor 2 at cycle 45
    ok = cleaner.trust(W, units)[0]
    again = cleaner.trust(W, units, replaced=replaced)[0]
    assert not ok[40:].any()
    assert not again[40:45].any() and again[45:50].all() and not again[50] and again[51:].all()
