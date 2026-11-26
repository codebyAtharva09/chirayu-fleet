"""The onboarded compressor fleet, served by its registered model: work orders on held-out machines name the
true failure mode (ground truth the simulator keeps), and the API discovers and triages its machines like any fleet."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "serving" / "COMP.pkl").exists(), reason="run the fleet demo first")


def test_fault_fingerprint_names_the_true_failure_mode():
    sys.path.insert(0, str(ROOT / "fleets"))
    import json
    import check_fault_modes
    check_fault_modes.main()
    out = json.loads((ROOT / "artifacts" / "fleets" / "COMP" / "fault_mode_check.json").read_text())
    assert set(out["cluster_names_from_training"].values()) == {"bearing", "valve"}
    assert out["held_out_work_orders"] >= 20 and out["accuracy"] >= 0.9


def test_api_serves_the_onboarded_fleet_like_any_other(tmp_path, monkeypatch):
    """The compressor fleet is discovered from the registry and triaged by the same endpoints: the API's verdict
    on held-out machines equals the pipeline's, and a streamed machine gets its own work order."""
    from collections import deque
    import pandas as pd
    from fastapi.testclient import TestClient
    import api
    from pm.data import load_subset
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_events", deque(maxlen=500))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    client = TestClient(api.app)
    assert "COMP" in client.get("/health").json()["champion_versions"]

    _, test = load_subset(ROOT.parent / "data" / "fleets" / "COMP", "COMP")
    shipped = pd.read_csv(ROOT / "artifacts" / "fleets" / "COMP" / "test_predictions_COMP.csv").set_index("unit")
    rows = lambda g: [{k: (None if pd.isna(v) else v) for k, v in r.items()}
                      for r in g.drop(columns=["unit", "rul"]).to_dict("records")]
    picks = list(shipped.sort_values("pred").index[:3]) + list(shipped.sort_values("pred").index[-2:])
    for unit in picks:
        out = client.post("/fleets/COMP/assess", json={"unit": int(unit),
                                                       "readings": rows(test[test["unit"] == unit])}).json()
        assert abs(out["rul_estimate"] - shipped.loc[unit, "pred"]) < 0.06, unit
        assert out["level"] == shipped.loc[unit, "level"], unit

    unit = picks[0]  # the machine nearest failure, streamed one reading at a time
    for r in rows(test[test["unit"] == unit]):
        last = client.post(f"/fleets/COMP/engines/{unit}/readings", json=r)
        assert last.status_code == 200
    state = last.json()
    assert state["level"] == shipped.loc[unit, "level"] and state["work_order"]["wo_id"].startswith(f"WO-COMP-{unit:03d}")
