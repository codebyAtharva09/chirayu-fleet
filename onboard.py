"""Onboard a new machine fleet from its own export and one mapping file, with no code changes: named columns
are mapped onto the pipeline's canonical layout (3 operating settings, up to 21 sensors), machine ids are
renumbered 1..N, and the files the pipeline reads are written. Unmapped sensor slots stay constant and are
dropped by sensor selection.

    python onboard.py --mapping fleets/compressor.json --train fleets/compressor_data/compressors_train.csv \
        --test fleets/compressor_data/compressors_test.csv --rul fleets/compressor_data/compressors_rul.csv \
        --out ../data/fleets/COMP
    python run_experiments.py --data ../data/fleets/COMP --subsets COMP --out artifacts/fleets/COMP
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from pm.config import COLUMNS, SENSORS, SETTINGS


class MappingError(ValueError):
    """The mapping file does not describe the export."""


def load_mapping(path):
    m = json.loads(Path(path).read_text())
    if not str(m.get("fleet", "")).isalnum():
        raise MappingError("'fleet' must be a short alphanumeric name, e.g. COMP")
    unknown = set(m["settings"]) - set(SETTINGS) | set(m["sensors"]) - set(SENSORS)
    if unknown:
        raise MappingError(f"unknown slots {sorted(unknown)}; settings use {SETTINGS}, sensors s1..s21")
    if not m["sensors"]:
        raise MappingError("map at least one sensor")
    if not set(m.get("regime_settings", [])) <= set(m["settings"]):
        raise MappingError("'regime_settings' must name mapped setting slots (duty set-points such as load or speed)")
    if not set(m.get("covariate_settings", [])) <= set(m["settings"]) - set(m.get("regime_settings", [])):
        raise MappingError("'covariate_settings' must name mapped setting slots that are not regime settings "
                           "(continuous conditions such as ambient temperature)")
    return m


def canonical(df, m, units=None):
    """The export in the pipeline's layout; `units` maps native machine ids to 1..N (built if None)."""
    needed = [m["unit_column"], m["cycle_column"], *m["settings"].values(), *m["sensors"].values()]
    missing = [c for c in needed if c not in df]
    if missing:
        raise MappingError(f"columns {missing} named in the mapping are not in the export")
    units = units or {u: i + 1 for i, u in enumerate(sorted(df[m["unit_column"]].unique()))}
    out = pd.DataFrame({"unit": df[m["unit_column"]].map(units), "cycle": df[m["cycle_column"]]})
    for slot in SETTINGS:
        out[slot] = df[m["settings"][slot]] if slot in m["settings"] else 0.0
    for slot in SENSORS:
        out[slot] = df[m["sensors"][slot]] if slot in m["sensors"] else 0.0
    return out[COLUMNS].sort_values(["unit", "cycle"]), units


def onboard(mapping, train, test, rul, out):
    m = load_mapping(mapping)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, _ = canonical(pd.read_csv(train), m)
    test_df = pd.read_csv(test)
    te, units = canonical(test_df, m)
    truth = pd.read_csv(rul).set_index(m["unit_column"])["rul"]
    if set(truth.index) != set(units):
        raise MappingError("the RUL file must give one value for every machine in the test export")
    name = m["fleet"]
    tr.to_csv(out / f"train_{name}.txt", sep=" ", header=False, index=False, na_rep="nan")
    te.to_csv(out / f"test_{name}.txt", sep=" ", header=False, index=False, na_rep="nan")
    pd.Series([truth[u] for u in sorted(units, key=units.get)]).to_csv(out / f"RUL_{name}.txt", header=False, index=False)
    (out / f"{name}_mapping.json").write_text(json.dumps({**m, "test_units": {str(k): v for k, v in units.items()}}, indent=2))
    return name, tr["unit"].nunique(), te["unit"].nunique()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--train", required=True, help="machines that ran to failure")
    ap.add_argument("--test", required=True, help="machines still running")
    ap.add_argument("--rul", required=True, help="true remaining life of the running machines (for evaluation)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name, n_train, n_test = onboard(a.mapping, a.train, a.test, a.rul, a.out)
    print(f"onboarded fleet {name}: {n_train} machines run to failure, {n_test} running -> {a.out}")
