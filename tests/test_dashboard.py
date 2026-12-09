"""The dashboard renders every fleet from the pipeline's artifacts without an exception, and its technician
console drives a live API: work orders appear, and closing one from the console reaches the API."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
from pm.data import default_data_dir

DATA = default_data_dir()


SUBSETS_CMAPSS = ["FD001", "FD002", "FD003", "FD004"]
ONBOARDED = ["COMP"]  # the simulated compressor fleet (run_all.py --fleet-demo); skipped until it is onboarded


@pytest.mark.skipif(not (ROOT / "artifacts" / "results.json").exists(), reason="run the pipeline first")
@pytest.mark.parametrize("subset", ["FD001", "FD002", "FD003", "FD004", *ONBOARDED])
def test_dashboard_renders(subset):
    if subset not in SUBSETS_CMAPSS and not (ROOT / "artifacts" / "fleets" / subset / "results.json").exists():
        pytest.skip("onboard the fleet first: python run_all.py --data data/CMAPSSData.zip --fleet-demo")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=120).run()
    at.sidebar.selectbox[0].set_value(subset).run()
    assert not at.exception, [e.value for e in at.exception]
    headers = [h.value for h in at.subheader]
    assert any("open work orders" in h for h in headers)
    assert any("drills" in h for h in headers)
    assert any("Deployed fleet models" in h for h in headers)
    assert subset in at.caption[0].value  # the page says which fleet it shows
    engine = next(s for s in at.selectbox if s.label in ("Test engine", "Test machine"))
    engine.set_value(int(engine.options[-1])).run()  # another engine than the default one
    assert not at.exception, [e.value for e in at.exception]
    if subset in ("FD001", "FD002", "FD003", "FD004"):
        assert any("registry" in h for h in headers)  # the retraining scenario runs on C-MAPSS


@pytest.mark.skipif(not (ROOT / "mlops" / "mlflow.db").exists(), reason="run the pipeline first")
def test_technician_console_against_a_live_api(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pm.data import load_subset

    port = 8791
    env = {**os.environ, "CMMS_STORE": str(tmp_path / "closures.json"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--port", str(port), "--log-level", "warning"],
                              cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        _, test = load_subset(DATA, "FD001")
        shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD001.csv")
        unit = int(shipped.loc[shipped["level"] == "CRITICAL", "unit"].iloc[0])
        for row in test[test["unit"] == unit].drop(columns=["unit", "rul"]).to_dict("records"):
            body = json.dumps({k: (None if v != v else v) for k, v in row.items()}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{base}/fleets/FD001/engines/{unit}/readings", body,
                                                          {"Content-Type": "application/json"}))
        monkeypatch.setenv("TELIPORT_API", base)
        at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=120).run()
        assert not at.exception, [e.value for e in at.exception]
        wo_id = f"WO-FD001-{unit:03d}-L1"

        def by_label(widgets, label):
            return next(w for w in widgets if w.label == label)

        assert by_label(at.metric, "Open work orders").value == "1"
        assert wo_id in by_label(at.selectbox, "Work order").options
        by_label(at.text_input, "Technician or engineer").input("A. Sarde")
        by_label(at.text_input, "Finding").input("HPC blade erosion confirmed")
        by_label(at.button, "Submit").click().run()  # the default action: close as repaired
        closed = json.loads(urllib.request.urlopen(f"{base}/work-orders/{wo_id}").read())
        assert closed["status"] == "closed" and closed["closure"]["technician"] == "A. Sarde"
    finally:
        from demo import stop_tree
        stop_tree(server)
        server.wait(timeout=30)
