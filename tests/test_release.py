"""Release checks on the served bundle: a stale-schema release is caught from readings alone, an identical one
passes, and the served-model retraining loop's recorded outcome is consistent."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "serving" / "FD001.pkl").exists(), reason="run the pipeline first")


def engines(n=3, unseen=False):
    """FD001 engines with their remaining life known: training engines, or test engines the models never saw."""
    from pm.data import default_data_dir, load_subset
    train, test = load_subset(default_data_dir(), "FD001")
    pool = test if unseen else train
    return pool[pool["unit"].isin(sorted(pool["unit"].unique())[:n])]


def test_label_free_check_catches_a_misaligned_release_and_passes_the_same_one():
    from pm import release
    from pm.serving import FleetModel
    bundle = FleetModel.load(ROOT / "serving" / "FD001.pkl")
    sample = engines()
    same = release.label_free_check(bundle, bundle, sample)
    assert same["passed"] and same["critical_call_disagreement"] == 0
    bad = release.label_free_check(release.misaligned(bundle), bundle, sample)
    assert not bad["passed"] and bad["critical_call_disagreement"] > release.MAX_CRITICAL_DISAGREEMENT
    # the band is checked where its answer is known: a band half as wide loses coverage on engines with a recorded failure
    narrow = release.drills(bundle)["the 90% band at half its width"]
    unseen = engines(20, unseen=True)
    assert release.coverage(narrow, unseen) < release.coverage(bundle, unseen) - 0.1


def test_served_retraining_outcome_is_consistent():
    """The recorded run: every decision follows from its own numbers."""
    path = ROOT / "artifacts" / "served_retrain.json"
    if not path.exists():
        pytest.skip("run python served_retrain.py first")
    out = json.loads(path.read_text())
    g = out["gate"]
    assert out["gate_passed"] == (g["FD003_held_out"]["challenger"] < g["FD003_held_out"]["champion"]
                                  and g["FD001_guard"]["challenger"] <= g["FD001_guard"]["tolerance"] * g["FD001_guard"]["champion_out_of_fold"])
    assert out["promoted"] == (out["gate_passed"] and out["label_free_check"]["passed"] and out["shadow"]["all_answers_finite"])
    for d in out["release_drills"].values():
        cal = d["calibration"]
        assert d["blocked_before_promotion"] == (d["critical_call_disagreement"] > d["limit"] or not d["all_finite"]
                                                 or cal["band_coverage"] < cal["minimum"])
    c = out["canary"]
    assert c["passed"] == (c["new_champion"] <= 1.05 * c["previous"] and c["band_coverage"] >= c["minimum_coverage"])
    assert out["seed_only_variation"]["passed"]  # two retrains differing only in their seed must agree
    f = out["forced_drill"]
    assert f["rolled_back"] and f["api_served_after_rollback"] == out["registry"]["challenger"] != f["api_served_bad_release"]
    assert all(o["model_event"] for o in out["orders_carried_across_switch"] if o["before"])


def test_served_retraining_flow_runs_end_to_end():
    """The served-model loop itself, with few engines: the retrained bundle is checked before promotion, served by
    the API, and every gross defect is blocked; a defect forced past the checks is rolled back."""
    import served_retrain
    from pm.data import default_data_dir
    out = served_retrain.run(default_data_dir(), None, {"reference_guard": 20, "incoming_gate": 8, "incoming_post": 8,
                                                         "shadow": 1, "carried": 1}, seed=3, test_engines=5,
                             learning_curve=())
    assert out["drift"]["fired"] and out["gate_passed"] and out["label_free_check"]["passed"] and out["promoted"]
    assert out["api_served_after_promotion"] == out["registry"]["challenger"]
    drills = out["release_drills"]
    assert drills["all feature columns shifted by one"]["blocked_before_promotion"]
    assert drills["the two most important feature columns swapped"]["blocked_before_promotion"]
    forced = out["forced_drill"]
    assert forced["rolled_back"] and forced["api_served_after_rollback"] == out["registry"]["challenger"]
