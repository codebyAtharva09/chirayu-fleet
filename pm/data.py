import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COLUMNS


def default_data_dir():
    """Where NASA's C-MAPSS text files are: $TELIPORT_DATA if set (run_all.py sets it to the folder it unpacked),
    otherwise the first of data/CMAPSSData (the repository's own copy, unpacked), ../data/CMAPSS, ../data/CMAPSSData or
    ../data/raw/CMAPSSData that holds them."""
    if os.environ.get("TELIPORT_DATA"):
        return Path(os.environ["TELIPORT_DATA"])
    base = Path(__file__).resolve().parents[2] / "data"
    for candidate in (Path(__file__).resolve().parents[1] / "data" / "CMAPSSData", base / "CMAPSS", base / "CMAPSSData",
                      base / "raw" / "CMAPSSData"):
        if (candidate / "train_FD001.txt").exists():
            return candidate
    return base / "CMAPSS"


def _read(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load_run_to_failure(path):
    """A batch of engines that ran to failure (C-MAPSS training format): RUL follows from each one's last cycle."""
    df = _read(path)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def load_subset(data_dir, subset):
    """Train engines run to failure; test engines stop early and RUL_FDxxx.txt
    gives the true remaining life after each test engine's last cycle."""
    data_dir = Path(data_dir)
    train = _read(data_dir / f"train_{subset}.txt")
    test = _read(data_dir / f"test_{subset}.txt")
    rul_end = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    if len(rul_end) != test["unit"].nunique():
        raise ValueError(f"{subset}: {len(rul_end)} RUL values for {test['unit'].nunique()} test units")

    train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    last = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = rul_end[test["unit"].to_numpy() - 1] + last - test["cycle"]
    return train, test
