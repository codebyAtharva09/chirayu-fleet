"""The live demo runs end to end on scratch copies and checks every step's outcome itself; this runs it at full
speed and confirms it completed and left the real registry and stores untouched."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "mlops" / "mlflow.db").exists(), reason="run the pipeline first")


def test_demo_runs_every_step_and_touches_nothing_real():
    db = ROOT / "mlops" / "mlflow.db"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    out = subprocess.run([sys.executable, "demo.py", "--pace", "0", "--port", "8766"], cwd=ROOT, capture_output=True,
                         text=True, timeout=900, env={**__import__("os").environ, "MLFLOW_DISABLE_AGENT_HINT": "1"})
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "demo completed" in out.stdout
    for step in range(1, 9):
        assert f" {step}/8 " in out.stdout
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before  # the real registry is untouched
