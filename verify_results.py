"""Recomputes the accuracy numbers (RMSE, NASA score, band coverage) from NASA's own answer files, without any of the pipeline's code, so anyone
can check the claims in one command:

    python verify_results.py --data ../data/CMAPSS

For each subset it checks that the saved test predictions cover exactly NASA's test engines, that their true RUL
equals NASA's RUL_FDxxx.txt, and recomputes RMSE (truth capped at 125 and uncapped), the summed NASA score and
the 90% band's coverage; each must match what the pipeline reported. The input files' SHA-256 must match the
hashes the run recorded, so the numbers are tied to the exact NASA files.
"""
import argparse
import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CAP = 125



def default_data_dir():
    """$TELIPORT_DATA, else the first of data/CMAPSSData, ../data/CMAPSS, ../data/CMAPSSData, ../data/raw/CMAPSSData with the files
    (the same rule as pm/data.py, repeated so this check imports none of the pipeline's code)."""
    if os.environ.get("TELIPORT_DATA"):
        return Path(os.environ["TELIPORT_DATA"])
    base = Path(__file__).resolve().parent.parent / "data"
    for candidate in (Path(__file__).resolve().parent / "data" / "CMAPSSData", base / "CMAPSS", base / "CMAPSSData",
                      base / "raw" / "CMAPSSData"):
        if (candidate / "train_FD001.txt").exists():
            return candidate
    return base / "CMAPSS"

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(data_dir, artifacts):
    data_dir, artifacts = Path(data_dir), Path(artifacts)
    reported = json.loads((artifacts / "results.json").read_text())["subsets"]
    rows, problems = [], []
    for subset, res in reported.items():
        answers = np.loadtxt(data_dir / f"RUL_{subset}.txt", ndmin=1)  # NASA's true RUL at each test engine's last cycle
        test = np.loadtxt(data_dir / f"test_{subset}.txt")
        units = np.unique(test[:, 0].astype(int))
        pred = pd.read_csv(artifacts / f"test_predictions_{subset}.csv").sort_values("unit")
        if list(pred["unit"]) != list(units) or len(units) != len(answers):
            problems.append(f"{subset}: predictions do not cover exactly NASA's {len(answers)} test engines")
            continue
        if not np.array_equal(pred["true_rul"].to_numpy(), answers.astype(int)):
            problems.append(f"{subset}: the true RUL used differs from NASA's RUL_{subset}.txt")
        for name in (f"test_{subset}.txt", f"RUL_{subset}.txt"):
            recorded = res["data"]["sha256"].get(name)
            if recorded and not sha256(data_dir / name).startswith(recorded):  # the run keeps a 16-character prefix
                problems.append(f"{subset}: {name} differs from the file the run hashed")
        p, t = pred["pred"].to_numpy(), answers
        capped = np.minimum(t, CAP)
        d = p - capped
        mine = {"rmse": float(np.sqrt(np.mean(d ** 2))),
                "rmse_uncapped_truth": float(np.sqrt(np.mean((p - t) ** 2))),
                "nasa_score": float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))),
                "coverage": float(np.mean((capped >= pred["lo90"].to_numpy()) & (capped <= pred["hi90"].to_numpy())))}
        theirs = {"rmse": res["test"]["ens"]["rmse"], "rmse_uncapped_truth": res["test"]["ens"]["rmse_uncapped_truth"],
                  "nasa_score": res["test"]["ens"]["nasa_score"], "coverage": res["conformal"]["coverage_test_last_cycle"]}
        tol = {"rmse": 0.01, "rmse_uncapped_truth": 0.01, "nasa_score": 0.01 * theirs["nasa_score"] + 0.5, "coverage": 0.006}
        for k in mine:  # predictions are saved to 2 decimals, hence the small tolerances
            if abs(mine[k] - theirs[k]) > tol[k]:
                problems.append(f"{subset}: {k} recomputed {mine[k]:.3f} vs reported {theirs[k]:.3f}")
        rows.append((subset, len(units), mine))
    return rows, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()), help="folder with NASA's C-MAPSS files")
    ap.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    args = ap.parse_args()
    if not (Path(args.artifacts) / "results.json").exists() and (ROOT / "reference_results" / "results.json").exists():
        print("no pipeline run yet: checking the reference results kept in reference_results/")
        args.artifacts = str(ROOT / "reference_results")
    rows, problems = check(args.data, args.artifacts)
    print(f"{'subset':<7} {'engines':>7} {'RMSE (cap 125)':>15} {'RMSE uncapped':>14} {'NASA score':>11} {'band coverage':>14}")
    for subset, n, m in rows:
        print(f"{subset:<7} {n:>7} {m['rmse']:>15.2f} {m['rmse_uncapped_truth']:>14.1f} {m['nasa_score']:>11.0f} {m['coverage']:>14.2f}")
    if problems:
        print("\nNOT VERIFIED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("\nverified: RMSE, NASA score and band coverage recomputed from NASA's answer files match the pipeline's report")


if __name__ == "__main__":
    main()
