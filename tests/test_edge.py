"""The NumPy-only edge pack gives exactly the deployed model's LightGBM answer and health score, cycle by
cycle, on a single-regime fleet and on the hardest one (FD004: six operating regimes, two fault modes)."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "serving" / "FD001.pkl").exists(), reason="run the pipeline first")


@pytest.mark.parametrize("fleet", ["FD001", "FD004"])
def test_edge_pack_matches_the_deployed_model(fleet, tmp_path):
    sys.path.insert(0, str(ROOT / "edge"))
    import export
    fm, test, out = export.export(fleet, tmp_path / f"pack_{fleet}")
    sys.path.insert(0, str(out))
    import edge_rul
    edge_rul = importlib.reload(edge_rul)  # the copy inside this pack
    sys.path.remove(str(out))
    edge = edge_rul.EdgeModel(out / "fleet.json")
    for unit in test["unit"].unique()[:4]:
        df = test[test["unit"] == unit].drop(columns=["unit", "rul"])
        _, F, _, _, _, _, ratio, _ = fm.predict(df, check_sensors=False)
        expected = np.mean([np.clip(m.predict(F), 0, 125) for m in fm.lgb_models], axis=0)
        edge.reset()
        states = [edge.step(row) for row in df.to_dict("records")]
        np.testing.assert_array_equal([s["rul"] for s in states], expected)
        np.testing.assert_allclose([s["health"] for s in states], ratio, rtol=1e-9)


def test_the_edge_pack_decides_like_the_server():
    """Recorded by edge/export.py: the edge pack's level equals the server's on (almost) every test cycle."""
    import json
    files = [p / "verification.json" for p in sorted((ROOT / "edge").glob("pack_FD00*")) if (p / "verification.json").exists()]
    if not files:
        pytest.skip("run edge/export.py first (the packs are built by run_all.py, not kept in git)")
    for path in files:
        v = json.loads(path.read_text())
        assert v["same_level"] >= 0.99 and v["critical_call_differs"] <= 0.005 and v["max_abs_edge_minus_lightgbm"] < 1e-6, path
