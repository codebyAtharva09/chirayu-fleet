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
        _, F, _, _, _, _, ratio, _ = fm.predict(df)
        expected = np.mean([np.clip(m.predict(F), 0, 125) for m in fm.lgb_models], axis=0)
        edge.reset()
        states = [edge.step(row) for row in df.to_dict("records")]
        np.testing.assert_array_equal([s["rul"] for s in states], expected)
        np.testing.assert_allclose([s["health"] for s in states], ratio, rtol=1e-9)
