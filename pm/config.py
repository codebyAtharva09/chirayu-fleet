from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

RUL_CAP = 125      # piecewise-linear target: flat while healthy, then linear decay to failure
WINDOW = 30        # cycles of history the sequence model sees
N_FOLDS = 5
SEED = 42
ALPHA = 0.10       # conformal miscoverage -> 90 % interval, i.e. a 95 % one-sided lower bound
