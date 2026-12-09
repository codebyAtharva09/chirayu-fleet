"""Retraining on arrival: a good batch dropped in the watch folder runs the flow by itself; a batch that
breaks the data contract is rejected with its reason and never reaches a model."""
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from pm.data import default_data_dir

DATA = default_data_dir()


@pytest.mark.skipif(not (DATA / "train_FD003.txt").exists(), reason="NASA C-MAPSS data not found (see README)")
def test_watch_folder(tmp_path, monkeypatch):
    from pm import registry
    import retrain
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    shutil.copy(DATA / "train_FD003.txt", inbox / "fleet_batch_fd003.txt")
    rows = (DATA / "train_FD003.txt").read_text().splitlines()
    (inbox / "broken_batch.txt").write_text("\n".join(rows[:300] + rows[299:600]))  # a duplicated cycle
    outcomes = retrain.process_inbox(inbox, DATA, "FD001", "rul-fleet-test")
    assert outcomes["broken_batch.txt"]["status"] == "rejected"
    assert "duplicate" in outcomes["broken_batch.txt"]["reason"]
    good = outcomes["fleet_batch_fd003.txt"]
    assert good["status"] == "processed" and good["trigger"]["fired"] and good["promoted"]
    assert (inbox / "processed" / "fleet_batch_fd003.txt").exists()
    assert (inbox / "rejected" / "broken_batch.txt.reason.txt").exists()
    assert not any(p.is_file() for p in inbox.iterdir())
