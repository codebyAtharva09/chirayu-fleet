"""The headline numbers are recomputed from NASA's own answer files, independently of the pipeline's code."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from pm.data import default_data_dir

DATA = default_data_dir()
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "results.json").exists(), reason="run the pipeline first")


def test_headline_numbers_recompute_from_nasa_answer_files():
    import verify_results
    rows, problems = verify_results.check(DATA, ROOT / "artifacts")
    assert not problems, problems
    assert [r[0] for r in rows] == ["FD001", "FD002", "FD003", "FD004"]
    assert [r[1] for r in rows] == [100, 259, 100, 248]  # every NASA test engine, none dropped
