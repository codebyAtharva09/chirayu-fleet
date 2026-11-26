"""Onboarding a new machine fleet from its own export and a mapping file, and the preprocessing behaviour a
real fleet needs: gaps in the readings, duty regimes from chosen settings, wear that shows only late in life."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleets"))

import onboard  # noqa: E402
from compressor_sim import machine  # noqa: E402
from pm.data import load_subset  # noqa: E402
from pm.preprocess import Preprocessor, select_sensors  # noqa: E402

MAPPING = ROOT / "fleets" / "compressor.json"


@pytest.fixture
def export(tmp_path):
    rng = np.random.default_rng(0)
    train = pd.concat([machine(u, rng)[0] for u in (101, 205, 307, 412, 518, 622, 731, 845)])  # native ids
    test, truth = [], []
    for u in (900, 950, 990):
        full, life, _ = machine(u, rng)
        test.append(full[full["cycle"] <= life // 2])
        truth.append({"unit": u, "rul": life - life // 2})
    paths = {k: tmp_path / f"{k}.csv" for k in ("train", "test", "rul")}
    train.to_csv(paths["train"], index=False)
    pd.concat(test).to_csv(paths["test"], index=False)
    pd.DataFrame(truth).to_csv(paths["rul"], index=False)
    return paths, train


def test_round_trip_into_the_pipeline_layout(export, tmp_path):
    paths, native = export
    name, n_train, n_test = onboard.onboard(MAPPING, paths["train"], paths["test"], paths["rul"], tmp_path / "out")
    assert (name, n_train, n_test) == ("COMP", 8, 3)
    train, test = load_subset(tmp_path / "out", "COMP")
    assert sorted(train["unit"].unique()) == list(range(1, 9))          # machine ids renumbered 1..N
    assert train["s1"].isna().sum() == native["vibration_rms_mm_s"].isna().sum()   # gaps survive as gaps
    assert (train["s21"] == 0).all()                                   # unmapped slots are constants
    assert test.groupby("unit")["rul"].min().tolist() == pd.read_csv(paths["rul"])["rul"].tolist()


def test_mapping_errors_are_caught(export, tmp_path):
    paths, _ = export
    good = json.loads(MAPPING.read_text())
    for broken, message in [({**good, "sensors": {**good["sensors"], "s30": "x"}}, "unknown slots"),
                            ({**good, "sensors": {**good["sensors"], "s10": "not_a_column"}}, "not in the export"),
                            ({**good, "regime_settings": ["op1", "op9"]}, "regime_settings"),
                            ({**good, "fleet": "my fleet!"}, "alphanumeric")]:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(broken))
        with pytest.raises(onboard.MappingError, match=message):
            onboard.onboard(bad, paths["train"], paths["test"], paths["rul"], tmp_path / "out")
    pd.read_csv(paths["rul"]).iloc[:2].to_csv(tmp_path / "short_rul.csv", index=False)
    with pytest.raises(onboard.MappingError, match="every machine"):
        onboard.onboard(MAPPING, paths["train"], paths["test"], tmp_path / "short_rul.csv", tmp_path / "out")


def test_regimes_from_duty_setpoints_and_sensors_despite_gaps(export, tmp_path):
    paths, _ = export
    onboard.onboard(MAPPING, paths["train"], paths["test"], paths["rul"], tmp_path / "out")
    train, _ = load_subset(tmp_path / "out", "COMP")
    prep = Preprocessor(regime_columns=["op1", "op3"]).fit(train)
    assert prep.regimes.k_ == 3                       # three duty levels, ambient temperature left out
    assert "s1" in prep.sensors                       # vibration kept although ~1% of its readings are missing


def test_late_wear_keeps_the_most_trendable_sensors():
    rng = np.random.default_rng(1)
    rows = []
    for u in range(1, 21):
        life = 200
        t = np.arange(1, life + 1)
        wear = np.clip((t - 170) / 30, 0, None) ** 3  # only the last 30 cycles move
        rows.append(pd.DataFrame({"unit": u, "cycle": t, "op1": 0.0, "op2": 0.0, "op3": 100.0,
                                  **{f"s{i}": rng.normal(size=life) + (5 * wear if i <= 2 else 0) for i in range(1, 22)}}))
    df = pd.concat(rows, ignore_index=True)
    kept, scores = select_sensors(df, np.zeros(len(df), dtype=int))
    assert len(kept) == 3 and {"s1", "s2"} <= set(kept)  # no sensor reaches 0.5, the best three are kept
