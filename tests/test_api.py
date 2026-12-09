"""Maintenance API: registry-backed serving that follows promotions and rollbacks, streaming triage with
automatic work orders, technician closure, the snapshot work-order lifecycle and input validation."""
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm.config import SENSORS
from pm.data import load_subset

ROOT = Path(__file__).resolve().parents[1]
from pm.data import default_data_dir

DATA = default_data_dir()
pytestmark = pytest.mark.skipif(not (ROOT / "mlops" / "mlflow.db").exists(), reason="run the pipeline first")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_events", deque(maxlen=500))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    return TestClient(api.app)


def rows(engine):
    return [{k: (None if pd.isna(v) else v) for k, v in r.items()}
            for r in engine.drop(columns=["unit", "rul"]).to_dict("records")]


def critical_engine():
    """The test engine of FD001 that the pipeline left CRITICAL with the shortest history."""
    _, test = load_subset(DATA, "FD001")
    shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD001.csv")
    lengths = test.groupby("unit")["cycle"].max()
    crit = shipped[shipped["level"] == "CRITICAL"].assign(n=lambda d: d["unit"].map(lengths)).sort_values("n").iloc[0]
    return test[test["unit"] == crit["unit"]], crit


def test_health_reports_the_champions(client):
    body = client.get("/health").json()
    assert set(body["champion_versions"]) >= {"FD001", "FD002", "FD003", "FD004"}  # plus any onboarded fleet
    assert client.get("/fleets").json()["FD001"]["engines"] == 100


def test_assess_reproduces_the_pipeline_on_every_engine(client):
    _, test = load_subset(DATA, "FD001")
    shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD001.csv").set_index("unit")
    for unit, engine in test.groupby("unit"):
        out = client.post("/fleets/FD001/assess", json={"readings": rows(engine)}).json()
        assert abs(out["rul_estimate"] - shipped.loc[unit, "pred"]) < 0.06, unit
        assert out["level"] == shipped.loc[unit, "level"], unit


def test_assess_reproduces_the_pipeline_on_the_hardest_fleet(client):
    """FD004: six operating regimes and two fault modes, served exactly as the pipeline evaluated it."""
    _, test = load_subset(DATA, "FD004")
    shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD004.csv").set_index("unit")
    picks = list(shipped.index[:6]) + list(shipped.index[shipped["level"] == "CRITICAL"][:4])
    for unit in picks:
        out = client.post("/fleets/FD004/assess", json={"readings": rows(test[test["unit"] == unit])}).json()
        assert abs(out["rul_estimate"] - shipped.loc[unit, "pred"]) < 0.06, unit
        assert out["level"] == shipped.loc[unit, "level"], unit


def test_stream_raises_the_work_order_and_closure_starts_a_new_life(client):
    engine, crit = critical_engine()
    state = None
    for reading in rows(engine):
        state = client.post(f"/fleets/FD001/engines/{int(crit['unit'])}/readings", json=reading).json()
    assert state["level"] == "CRITICAL" and state["life"] == 1
    wo = state["work_order"]
    assert wo["severity"] == "CRITICAL" and wo["status"] == "open" and wo["registry_version"]
    closed = client.post(f"/work-orders/{wo['wo_id']}/close",
                         json={"technician": "A. Sarde", "finding": "HPC blade erosion"}).json()
    assert closed["status"] == "closed"
    live = {e["unit"]: e for e in client.get("/fleets/FD001/live").json()}
    assert live[int(crit["unit"])]["life"] == 2 and live[int(crit["unit"])]["cycles"] == 0


def test_streamed_engines_keep_their_own_work_orders(client):
    """Two engines streamed together: each gets its own order; closing one leaves the other open."""
    _, test = load_subset(DATA, "FD001")
    shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD001.csv")
    units = shipped.loc[shipped["level"] == "CRITICAL", "unit"].head(2).tolist()
    histories = {u: rows(test[test["unit"] == u]) for u in units}
    states = {}
    for i in range(max(len(h) for h in histories.values())):
        for u, h in histories.items():
            if i < len(h):
                states[u] = client.post(f"/fleets/FD001/engines/{u}/readings", json=h[i]).json()
    a, b = (states[u]["work_order"] for u in units)
    assert a["wo_id"] == f"WO-FD001-{units[0]:03d}-L1" and b["wo_id"] == f"WO-FD001-{units[1]:03d}-L1"
    client.post(f"/work-orders/{a['wo_id']}/close", json={"technician": "t", "finding": "f"})
    assert client.get(f"/work-orders/{b['wo_id']}").json()["status"] == "open"


def test_incremental_stream_equals_full_replay():
    """EngineStream (models on the newest cycle only) gives exactly what replaying the history gives."""
    from pm.serving import EngineStream, FleetModel
    fm = FleetModel.load(ROOT / "serving" / "FD001.pkl")
    engine, crit = critical_engine()
    history = rows(engine)
    stream = EngineStream(fm, int(crit["unit"]))
    for i, row in enumerate(history):
        live = stream.add(row)
        if i % 10 == 0 or i == len(history) - 1:
            full = fm.assess(pd.DataFrame(history[:i + 1]), unit=int(crit["unit"]))
            for key in ("level", "rul_estimate", "rul_interval_90", "health_ratio", "data_ok", "work_order"):
                assert live[key] == full[key], (i, key)
    rebuilt = EngineStream(fm, int(crit["unit"]))  # the batch rebuild used after a restart or a new champion
    assert rebuilt.replay(history) == live and rebuilt.alarm_run == stream.alarm_run
    assert rebuilt.agent.export() == stream.agent.export() and rebuilt.agent.reviews == stream.agent.reviews


def test_restart_restores_engines_lives_and_work_orders(client):
    """Every accepted reading is stored: after a restart the API rebuilds each engine (including a serviced one
    in its second life) and its work orders, refuses readings it already has and continues the stream exactly."""
    import api
    from fastapi.testclient import TestClient
    from pm.serving import FleetModel
    _, test = load_subset(DATA, "FD001")
    shipped = pd.read_csv(ROOT / "artifacts" / "test_predictions_FD001.csv")
    a, b = (int(u) for u in shipped.loc[shipped["level"] == "CRITICAL", "unit"].head(2))
    ha, hb = rows(test[test["unit"] == a]), rows(test[test["unit"] == b])
    for r in ha:
        wo = client.post(f"/fleets/FD001/engines/{a}/readings", json=r).json()["work_order"]
    client.post(f"/work-orders/{wo['wo_id']}/close", json={"technician": "t", "finding": "f"})
    for r in ha[:3]:  # engine a, serviced, starts its second life
        assert client.post(f"/fleets/FD001/engines/{a}/readings", json=r).json()["life"] == 2
    for r in hb[:-1]:  # engine b is mid-life when the process dies
        client.post(f"/fleets/FD001/engines/{b}/readings", json=r)
    snapshot = lambda c: {"live": c.get("/fleets/FD001/live").json(),
                          "orders": sorted(c.get("/live/work-orders?status=all").json(), key=lambda w: w["wo_id"])}
    before = snapshot(client)
    assert len(before["orders"]) == 2

    api._live.clear(), api._live_orders.clear(), api._served.clear()  # restart: only the stores remain
    with TestClient(api.app) as restarted:  # startup replays the stored readings
        assert snapshot(restarted) == before
        state = restarted.post(f"/fleets/FD001/engines/{b}/readings", json=hb[-1]).json()
        reference = FleetModel.load(ROOT / "serving" / "FD001.pkl").assess(pd.DataFrame(hb), unit=b)  # no restart
        for key in ("level", "rul_estimate", "rul_interval_90", "health_ratio", "data_ok"):
            assert state[key] == reference[key], key
        expected = json.loads(json.dumps(reference["work_order"]))  # as JSON carries it (tuples become lists)
        assert {k: state["work_order"][k] for k in expected if k != "wo_id"} ==             {k: v for k, v in expected.items() if k != "wo_id"}
        assert restarted.post(f"/fleets/FD001/engines/{b}/readings", json=hb[-1]).status_code == 409  # stored
        assert restarted.post(f"/fleets/FD001/engines/{a}/readings", json=ha[3]).json()["life"] == 2


def test_alerts_reach_a_webhook_and_the_technician_queue(client, monkeypatch):
    """A real HTTP receiver gets 'opened', 'escalated' and 'closed' as the engine degrades and is serviced."""
    received = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("TELIPORT_WEBHOOK_URL", f"http://127.0.0.1:{server.server_port}/alerts")
    engine, crit = critical_engine()
    for reading in rows(engine):
        state = client.post(f"/fleets/FD001/engines/{int(crit['unit'])}/readings", json=reading).json()
    queue = client.get("/live/work-orders").json()
    assert [wo["wo_id"] for wo in queue] == [state["work_order"]["wo_id"]]
    client.post(f"/work-orders/{state['work_order']['wo_id']}/close", json={"technician": "t", "finding": "f"})
    deadline = time.time() + 10
    while len(received) < 3 and time.time() < deadline:
        time.sleep(0.05)
    server.shutdown()
    events = [(e["event"], e["work_order"]["severity"]) for e in received]
    assert events == [("work_order.opened", "HIGH"), ("work_order.escalated", "CRITICAL"),
                      ("work_order.closed", "CRITICAL")]
    assert [e["event"] for e in client.get("/notifications").json()][:3] == [
        "work_order.closed", "work_order.escalated", "work_order.opened"]
    assert client.get("/live/work-orders").json() == []


def test_stream_rejects_out_of_order_cycles(client):
    engine, _ = critical_engine()
    first, second, third = rows(engine)[:3]
    assert client.post("/fleets/FD001/engines/7/readings", json=first).status_code == 200
    assert client.post("/fleets/FD001/engines/7/readings", json=third).status_code == 409


def test_lifecycle_acknowledge_no_fault_found_reraise_and_restart(client):
    """CMMS lifecycle on a streamed engine: acknowledge, close as no fault found (the engine stays in service and
    its order is muted), raised again as <id>-R when the engine reaches CRITICAL, closed as repaired (new life),
    and every order and life restored after a restart."""
    import api
    from fastapi.testclient import TestClient
    _, test = load_subset(DATA, "FD001")
    snapshot = json.loads((ROOT / "artifacts" / "work_orders_FD001.json").read_text())
    pick = next(o for o in snapshot if [e[2] for e in o["history"]] == ["HIGH", "CRITICAL"])
    unit, (opened, escalated) = pick["unit"], [e[0] for e in pick["history"]]
    history = rows(test[test["unit"] == unit])
    post = lambda c, r: c.post(f"/fleets/FD001/engines/{unit}/readings", json=r).json()
    for r in history:
        state = post(client, r)
        if r["cycle"] == opened:
            break
    base = f"WO-FD001-{unit:03d}-L1"
    wo = state["work_order"]
    assert wo["wo_id"] == base and wo["severity"] == "HIGH" and wo["status"] == "open"
    assert wo["equipment_id"] == f"FD001-{unit:03d}" and wo["required_by_cycle"] >= opened
    taken = client.post(f"/work-orders/{base}/acknowledge", json={"technician": "t"}).json()
    assert taken["status"] == "acknowledged"
    assert client.post(f"/work-orders/{base}/acknowledge", json={"technician": "t"}).status_code == 409
    nff = client.post(f"/work-orders/{base}/close", json={"technician": "t", "finding": "borescope clean",
                                                         "outcome": "no_fault_found"}).json()
    assert nff["status"] == "closed" and nff["closure"]["outcome"] == "no_fault_found"
    for r in [r for r in history if opened < r["cycle"] < escalated]:  # muted: still HIGH, nothing new
        state = post(client, r)
        assert state["life"] == 1 and state["work_order"]["wo_id"] == base and state["work_order"]["status"] == "closed"
    state = post(client, next(r for r in history if r["cycle"] == escalated))
    assert state["work_order"]["wo_id"] == base + "-R" and state["work_order"]["severity"] == "CRITICAL"
    assert ("work_order.opened", base + "-R") in [(e["event"], e["work_order"]["wo_id"]) for e in api._events]
    assert client.post(f"/work-orders/{base}-R/close", json={"technician": "t", "finding": "HPC erosion"}).json()[
        "closure"]["outcome"] == "repaired"
    before = {"orders": client.get("/live/work-orders?status=all").json(), "live": client.get("/fleets/FD001/live").json()}
    assert [o["wo_id"] for o in before["orders"]] == [base + "-R", base] and before["live"][0]["life"] == 2

    api._live.clear(), api._live_orders.clear(), api._served.clear()  # restart
    with TestClient(api.app) as restarted:
        assert {"orders": restarted.get("/live/work-orders?status=all").json(),
                "live": restarted.get("/fleets/FD001/live").json()} == before


def test_exceptions_wait_in_the_human_review_queue(client):
    _, test = load_subset(DATA, "FD001")
    engine = test[test["unit"] == 1].copy()
    engine.loc[engine.index[-1], SENSORS[:12]] = np.nan  # the bus fails on the latest cycle
    for r in rows(engine):
        client.post("/fleets/FD001/engines/1/readings", json=r)
    queue = client.get("/live/reviews").json()
    assert queue[0]["code"] == "E0" and queue[0]["unit"] == 1 and queue[0]["cycle"] == int(engine["cycle"].max())
    named = queue[0]["suspect_sensors"]  # the blank sensors are named for the technician
    assert len(named) >= 5 and set(named) <= set(SENSORS[:12])


def test_a_non_finite_model_output_is_never_acted_on(client, monkeypatch):
    """A model returning NaN is treated as unavailable (E3): no estimate is reported and nothing crashes."""
    import pm.serving
    _, test = load_subset(DATA, "FD001")
    history = rows(test[test["unit"] == 1])[:12]
    for r in history[:-1]:
        client.post("/fleets/FD001/engines/1/readings", json=r)
    monkeypatch.setattr(pm.serving, "lgb_predict", lambda model, F, **kw: np.full(len(F), np.nan))
    state = client.post("/fleets/FD001/engines/1/readings", json=history[-1]).json()
    assert state["rul_estimate"] is None and state["rul_interval_90"] is None and state["work_order"] is None
    assert any(r["code"] == "E3" for r in client.get("/live/reviews").json())


def test_streaming_latency_stays_within_budget(client):
    """A regression guard on computing performance: the median streamed reading stays well under a second on
    a laptop (it is about 0.1 s), including the 'why' computed for HIGH/CRITICAL engines."""
    engine, crit = critical_engine()
    times = []
    for r in rows(engine):
        t0 = time.perf_counter()
        client.post(f"/fleets/FD001/engines/{int(crit['unit'])}/readings", json=r)
        times.append(time.perf_counter() - t0)
    assert np.median(times[5:]) < 0.5 and np.percentile(times[5:], 95) < 1.5, (np.median(times), max(times))


def test_untrusted_data_goes_to_a_human(client):
    _, test = load_subset(DATA, "FD001")
    engine = test[test["unit"] == 1].copy()
    engine.loc[engine.index[-1], SENSORS[:12]] = np.nan  # a sensor-bus failure on the latest cycle
    out = client.post("/fleets/FD001/assess", json={"readings": rows(engine)}).json()
    assert not out["data_ok"] and any(r.startswith("E0") for r in out["reviews"])


def test_one_impossible_reading_goes_to_a_human(client):
    """One broken sensor is enough: s11 (FD001's strongest RUL driver) reading 1,000,000 is never guessed past.
    The cycle is untrusted, the agent holds the engine and an E0 review names s11 for the technician."""
    _, test = load_subset(DATA, "FD001")
    engine = test[test["unit"] == 81].copy()
    history = rows(engine)
    for r in history[:-1]:
        client.post("/fleets/FD001/engines/81/readings", json=r)
    before = client.get("/fleets/FD001/live").json()
    state = client.post("/fleets/FD001/engines/81/readings", json={**history[-1], "s11": 1e6}).json()
    assert not state["data_ok"] and state["suspect_sensors"] == ["s11"]
    assert state["level"] == next(e["level"] for e in before if e["unit"] == 81)  # held, not re-estimated
    review = next(r for r in client.get("/live/reviews").json() if r["unit"] == 81)
    assert review["code"] == "E0" and review["suspect_sensors"] == ["s11"]


def test_a_single_gap_is_filled_but_a_stale_sensor_is_not(client):
    """A sensor missing for one cycle is filled from its last reading and the cycle stays trusted; missing three
    cycles in a row, its filled value is stale, so the cycle goes to a human."""
    _, test = load_subset(DATA, "FD001")
    history = rows(test[test["unit"] == 1])[:20]
    states = []
    for i, r in enumerate(history):
        gap = i == 10 or i >= 15  # one isolated gap, then s11 dead from cycle 16 on
        states.append(client.post("/fleets/FD001/engines/1/readings", json={**r, "s11": None} if gap else r).json())
    assert all(s["data_ok"] for s in states[:17]) and states[10]["suspect_sensors"] == ["s11"]
    assert not any(s["data_ok"] for s in states[17:])  # the third missing cycle in a row and after


def test_snapshot_work_order_lifecycle(client):
    critical = client.get("/fleets/FD001/work-orders", params={"severity": "critical"}).json()
    assert critical and all(wo["severity"] == "CRITICAL" and wo["status"] == "open" for wo in critical)
    wo_id = critical[0]["wo_id"]
    assert client.post(f"/work-orders/{wo_id}/close", json={"technician": "x", "finding": "y"}).json()["status"] == "closed"
    assert client.post(f"/work-orders/{wo_id}/close", json={"technician": "x", "finding": "y"}).status_code == 409


def test_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("TELIPORT_API_KEY", "s3cret")
    assert client.get("/health").status_code == 200                       # liveness stays open
    assert client.get("/fleets").status_code == 401
    assert client.get("/fleets", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/fleets", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_input_validation(client):
    assert client.get("/fleets/FD009/work-orders").status_code == 404
    reading = {"cycle": 1, "op1": 0.0, "op2": 0.0, "op3": 100.0}
    assert client.post("/fleets/FD001/assess", json={"readings": [reading, reading]}).status_code == 422
    assert client.post("/fleets/FD001/assess", json={"readings": []}).status_code == 422
    assert client.post("/fleets/FD001/engines/1/readings", json={**reading, "cycle": 0}).status_code == 422
    # bounded state: engine ids out of range and unknown fleets are refused before anything is stored
    assert client.post("/fleets/FD001/engines/0/readings", json=reading).status_code == 422
    assert client.post("/fleets/FD001/engines/100000/readings", json=reading).status_code == 422
    assert client.post("/fleets/FD009/engines/1/readings", json=reading).status_code == 404


def test_the_engine_limit_protects_the_process(client, monkeypatch):
    import api
    monkeypatch.setattr(api, "MAX_LIVE_ENGINES", 1)
    _, test = load_subset(DATA, "FD001")
    first = rows(test[test["unit"] == 1])[0]
    assert client.post("/fleets/FD001/engines/1/readings", json=first).status_code == 200
    assert client.post("/fleets/FD001/engines/2/readings", json=first).status_code == 429
    assert client.get("/health").json()["auth_required"] is False


def test_served_model_follows_promotion_and_rollback(tmp_path, monkeypatch):
    """In a scratch registry: a second version promoted is served at once, and a rollback restores the first."""
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")  # its readings go to a scratch store too
    for cache in ("_served", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)  # production re-reads the alias every 5 s; here at once
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {})
        registry.promote(client, "fleet-FD001", v1)
        http = TestClient(api.app)
        assert http.get("/health").json()["champion_versions"]["FD001"] == v1
        v2 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {})
        registry.promote(client, "fleet-FD001", v2)
    engine, crit = critical_engine()
    first = rows(engine)[0]
    assert http.post("/fleets/FD001/engines/1/readings", json=first).json()["work_order"] is None
    assert api._served["FD001"][1] == v2
    registry.rollback(client, "fleet-FD001", "test")
    http.post("/fleets/FD001/engines/2/readings", json=first)
    assert api._served["FD001"][1] == v1
    # the registered model also works through MLflow's standard pyfunc interface
    out = mlflow.pyfunc.load_model("models:/fleet-FD001@champion").predict(rows(engine))
    assert out[0]["level"] == crit["level"] and abs(out[0]["rul_estimate"] - crit["pred"]) < 0.06


def test_challenger_scores_in_shadow_before_promotion(tmp_path, monkeypatch):
    """In a scratch registry: a version given the 'challenger' alias scores every reading beside the champion,
    only the champion's answer is served, the comparison is reported, and promotion ends the shadow."""
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_served", "_shadow", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {})
        registry.promote(client, "fleet-FD001", v1)
        v2 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {"role": "challenger"})
    registry.set_challenger(client, "fleet-FD001", v2)
    http = TestClient(api.app)
    engine, _ = critical_engine()
    for r in rows(engine)[:15]:
        state = http.post("/fleets/FD001/engines/5/readings", json=r).json()
    assert state["model_version"] and api._served["FD001"][1] == v1  # the champion answers
    report = http.get("/fleets/FD001/shadow").json()[v2]
    assert report["champion"] == v1 and report["readings"] == 15
    assert report["mean_abs_rul_difference"] == 0.0 and report["same_level_share"] == 1.0  # the same weights
    registry.promote(client, "fleet-FD001", v2)  # out of shadow into service
    assert registry.alias_version(client, "fleet-FD001", "challenger") is None
    http.post("/fleets/FD001/engines/5/readings", json=rows(engine)[15])
    assert http.get("/fleets/FD001/shadow").json()[v2]["readings"] == 15  # no longer shadowed


def test_model_age_flags_a_champion_due_for_revalidation(client, monkeypatch):
    import json as _json
    from datetime import datetime
    import api
    from pm import registry
    fresh = client.get("/fleets/FD001/model-age").json()
    assert fresh["version"] and fresh["age_days"] >= 0 and fresh["confirmed_failures_since"] == 0
    assert client.get("/health").json()["model_age"]["FD001"]["version"] == fresh["version"]
    # confirmed failures (orders closed as repaired) after the promotion count towards a re-gate
    now = datetime.now().isoformat(timespec="seconds")
    store = {f"WO-FD001-{u:03d}-L1": {"outcome": "repaired", "closed_at": now} for u in range(1, 4)}
    store["WO-FD001-004-L1"] = {"outcome": "no_fault_found", "closed_at": now}   # a false alarm is not a label
    store["WO-FD002-001-L1"] = {"outcome": "repaired", "closed_at": now}          # another fleet
    with api._store_lock:
        api.write_store(api.CLOSURES, store)
    monkeypatch.setattr(registry, "REVALIDATE_AFTER_FAILURES", 3)
    due = client.get("/fleets/FD001/model-age").json()
    assert due["confirmed_failures_since"] == 3 and due["stale"] and "re-gate" in due["reasons"][0]
    assert "FD001" in client.get("/health").json()["stale_models"]
    monkeypatch.setattr(registry, "REVALIDATE_AFTER_FAILURES", 30)
    monkeypatch.setattr(registry, "MAX_MODEL_AGE_DAYS", -1)   # any age is over the limit
    assert client.get("/fleets/FD001/model-age").json()["stale"]
    assert client.get("/fleets/NOPE/model-age").status_code == 404


def test_an_order_awaiting_approval_is_approved_or_rejected_by_an_engineer(client, monkeypatch):
    import api
    order = {"wo_id": "WO-FD001-777-L1", "unit": 777, "fleet": "FD001", "severity": "CRITICAL",
             "approval_required": "E2 interval too wide for an automatic call (cycle 150)"}
    plain = {**order, "wo_id": "WO-FD001-778-L1", "unit": 778, "approval_required": ""}
    monkeypatch.setitem(api._live_orders, order["wo_id"], order)
    monkeypatch.setitem(api._live_orders, plain["wo_id"], plain)
    assert client.get("/work-orders/WO-FD001-777-L1").json()["status"] == "awaiting approval"
    # approval is enforced in the backend: nobody can take the order before an engineer decides
    assert client.post("/work-orders/WO-FD001-777-L1/acknowledge", json={"technician": "T"}).status_code == 409
    assert client.post("/work-orders/WO-FD001-777-L1/close",
                       json={"technician": "T", "finding": "f", "outcome": "repaired"}).status_code == 409
    assert client.post("/work-orders/WO-FD001-778-L1/approve", json={"engineer": "A"}).status_code == 409
    ok = client.post("/work-orders/WO-FD001-777-L1/approve", json={"engineer": "A", "note": "band wide, sensors agree"}).json()
    assert ok["status"] == "open" and ok["approval"]["engineer"] == "A"
    assert client.post("/work-orders/WO-FD001-777-L1/approve", json={"engineer": "B"}).status_code == 409  # decided once
    # the order escalates on another uncertain call: the earlier approval does not cover it, an engineer is asked again
    api._live_orders["WO-FD001-777-L1"] = {**order, "approval_required": "E2 interval too wide for an automatic call (cycle 170)"}
    assert client.get("/work-orders/WO-FD001-777-L1").json()["status"] == "awaiting approval"
    assert client.post("/work-orders/WO-FD001-777-L1/approve", json={"engineer": "B"}).json()["status"] == "open"
    other = {**order, "wo_id": "WO-FD001-779-L1", "unit": 779}
    monkeypatch.setitem(api._live_orders, other["wo_id"], other)
    rejected = client.post("/work-orders/WO-FD001-779-L1/approve", json={"engineer": "A", "decision": "reject"}).json()
    assert rejected["status"] == "closed" and rejected["closure"]["outcome"] == "no_fault_found"


def test_an_overdue_order_is_flagged_and_a_webhook_is_retried(client, monkeypatch):
    import api
    late = {"wo_id": "WO-FD001-018-L1", "unit": 18, "fleet": "FD001", "severity": "CRITICAL", "required_by_cycle": 130,
            "overdue_by": 3, "approval_required": ""}
    monkeypatch.setitem(api._live_orders, late["wo_id"], late)
    body = client.get("/work-orders/WO-FD001-018-L1").json()
    assert body["overdue"] is True and body["overdue_by"] == 3
    assert any(r["code"] == "OD" and "WO-FD001-018-L1" in r["reason"] for r in client.get("/live/reviews").json())
    calls = []

    def flaky(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise OSError("receiver down")
        return type("R", (), {"close": lambda self: None})()
    monkeypatch.setattr(api.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    api.push("http://127.0.0.1:9/hook", {"work_order": late})
    assert len(calls) == 3 and not any(e["event"] == "webhook.failed" for e in api._events)


def test_model_switch_never_lowers_an_open_order():
    """Re-scoring after a promotion or rollback updates the estimate, but never lowers the severity, never moves a
    CRITICAL deadline later, and keeps the opening cycle and the version that opened the order."""
    from api import carry_forward
    before = {"wo_id": "WO-FD001-001-L1", "severity": "CRITICAL", "priority": "P1", "action": "replace", "rule": "R1",
              "problem": "p", "required_by_cycle": 150, "due_in_cycles": 10, "approval_required": "", "opened_cycle": 120,
              "registry_version": "1", "opened_by_version": "1", "history": [(120, "OPENED", "HIGH"), (135, "ESCALATED", "CRITICAL")]}
    lower = {**before, "severity": "HIGH", "priority": "P2", "required_by_cycle": 170, "opened_cycle": 131,
             "registry_version": "2", "history": [(131, "OPENED", "HIGH")]}
    out = carry_forward(before, lower, 160)
    assert out["severity"] == "CRITICAL" and out["required_by_cycle"] == 150 and out["opened_cycle"] == 120
    assert out["opened_by_version"] == "1" and out["registry_version"] == "2" and out["overdue_by"] == 10
    assert (160, "MODEL", "v1 -> v2") in out["history"] and (131, "OPENED", "HIGH") not in out["history"]
    earlier = carry_forward(before, {**lower, "severity": "CRITICAL", "required_by_cycle": 140}, 141)
    later = carry_forward(before, {**lower, "severity": "CRITICAL", "required_by_cycle": 190}, 141)
    assert earlier["required_by_cycle"] == 140 and later["required_by_cycle"] == 150


def test_switch_to_a_different_model_keeps_the_open_order(tmp_path, monkeypatch):
    """Through the API, with two genuinely different registered models: the order an engine has when the champion
    changes is carried over, never weakened, and the switch is in its history."""
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry
    from pm.agent import LEVELS
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_served", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_events", deque(maxlen=500))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {})
        v2 = registry.register_bundle(ROOT / "serving" / "FD003.pkl", "fleet-FD001", {})  # another fleet's model
        registry.promote(client, "fleet-FD001", v1)
    http = TestClient(api.app)
    engine, crit = critical_engine()
    history, unit = rows(engine), int(crit["unit"])
    order = None
    for i, reading in enumerate(history):
        order = http.post(f"/fleets/FD001/engines/{unit}/readings", json=reading).json()["work_order"]
        if order:
            break
    assert order and i < len(history) - 1
    registry.promote(client, "fleet-FD001", v2)
    after = http.post(f"/fleets/FD001/engines/{unit}/readings", json=history[i + 1]).json()["work_order"]
    assert after["wo_id"] == order["wo_id"] and after["opened_cycle"] == order["opened_cycle"]
    assert LEVELS.index(after["severity"]) >= LEVELS.index(order["severity"])
    assert after["opened_by_version"] == v1 and after["registry_version"] == v2
    assert any(h[1] == "MODEL" for h in after["history"])
    if order["severity"] == "CRITICAL":
        assert after["required_by_cycle"] <= order["required_by_cycle"]


def test_an_order_whose_engine_recovers_goes_to_a_person(client):
    """The model never closes an order; when the engine now reads healthier than its open order, the review queue
    asks a person to confirm it or close it as no fault found (RV)."""
    import api
    engine, crit = critical_engine()
    unit = int(crit["unit"])
    for reading in rows(engine):
        state = client.post(f"/fleets/FD001/engines/{unit}/readings", json=reading).json()
    assert state["work_order"]["severity"] == "CRITICAL"
    assert not [r for r in client.get("/live/reviews").json() if r["code"] == "RV"]
    api._live[("FD001", unit)]["state"]["level"] = "WATCH"  # as if the latest readings had recovered
    rv = [r for r in client.get("/live/reviews").json() if r["code"] == "RV"]
    assert rv and rv[0]["unit"] == unit and state["work_order"]["wo_id"] in rv[0]["reason"]
    assert client.get(f"/work-orders/{state['work_order']['wo_id']}").json()["status"] == "open"


def test_a_new_life_after_repair_starts_at_cycle_one(client):
    """Engine age is a model input: after a repair the next life must start at cycle 1, never continue a counter."""
    engine, crit = critical_engine()
    unit, history = int(crit["unit"]), rows(engine)
    for reading in history:
        wo = client.post(f"/fleets/FD001/engines/{unit}/readings", json=reading).json()["work_order"]
    client.post(f"/work-orders/{wo['wo_id']}/close", json={"technician": "t", "finding": "f", "outcome": "repaired"})
    assert client.post(f"/fleets/FD001/engines/{unit}/readings", json={**history[0], "cycle": 250}).status_code == 409
    assert client.post(f"/fleets/FD001/engines/{unit}/readings", json=history[0]).json()["life"] == 2


def test_an_undecided_approval_is_escalated(client, monkeypatch):
    import api
    order = {"wo_id": "WO-FD001-555-L1", "unit": 555, "fleet": "FD001", "life": 1, "severity": "CRITICAL",
             "approval_required": "E2 interval too wide for an automatic call (cycle 100)"}
    monkeypatch.setitem(api._live_orders, order["wo_id"], order)
    monkeypatch.setitem(api._live, ("FD001", 555), {"life": 1, "stream": None, "state": {"cycle": 103, "level": "CRITICAL"}})
    assert not [r for r in client.get("/live/reviews").json() if r["code"] == "AP"]
    api._live[("FD001", 555)]["state"]["cycle"] = 100 + api.APPROVAL_SLA_CYCLES
    ap = [r for r in client.get("/live/reviews").json() if r["code"] == "AP"]
    assert ap and order["wo_id"] in ap[0]["reason"]


def test_a_critical_closed_as_no_fault_found_comes_back_if_the_engine_keeps_failing(client):
    """A closure as no fault found (or a rejected approval) never silences an engine for the rest of its life: if its
    cautious failure estimate falls to half of what it was at the closure, the order is raised again (-R)."""
    train, _ = load_subset(DATA, "FD001")
    unit = 1  # a training engine, recorded all the way to its failure
    history = rows(train[train["unit"] == unit])
    closed_at, lo_then, reraised = None, None, None
    for i, reading in enumerate(history):
        state = client.post(f"/fleets/FD001/engines/{unit}/readings", json=reading).json()
        wo = state["work_order"]
        if wo and wo["severity"] == "CRITICAL" and closed_at is None:
            client.post(f"/work-orders/{wo['wo_id']}/close",
                        json={"technician": "t", "finding": "borescope clean", "outcome": "no_fault_found"})
            closed_at, lo_then = i, state["rul_interval_90"][0]
        elif closed_at is not None and wo and wo["wo_id"].endswith("-R"):
            reraised = state["rul_interval_90"][0]
            break
    assert closed_at is not None and reraised is not None  # it ran to failure: it must have come back
    assert reraised <= min(lo_then / 2, max(lo_then - 10, 0)) or reraised <= 0


def test_a_second_no_fault_found_is_raised_again_too(client):
    """-R closed as no fault found as well: the engine keeps failing, so it comes back once more as -R2, and the open
    order stays the one carried forward."""
    train, _ = load_subset(DATA, "FD001")
    history = rows(train[train["unit"] == 1])  # recorded all the way to its failure
    closed = []
    for reading in history:
        wo = client.post("/fleets/FD001/engines/1/readings", json=reading).json()["work_order"]
        if wo and wo["severity"] == "CRITICAL" and wo["wo_id"] not in closed and len(closed) < 2:
            client.post(f"/work-orders/{wo['wo_id']}/close",
                        json={"technician": "t", "finding": "borescope clean", "outcome": "no_fault_found"})
            closed.append(wo["wo_id"])
    assert closed == ["WO-FD001-001-L1", "WO-FD001-001-L1-R"]
    assert wo["wo_id"] == "WO-FD001-001-L1-R2" and wo["status"] == "open"


def test_the_service_rolls_back_a_forced_release_by_itself(tmp_path, monkeypatch):
    """No script checks or rolls back: once the API serves a newly promoted version, it reruns the release check on the
    release's own check set and rolls a broken release back by itself."""
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry, release
    from pm.serving import FleetModel
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_served", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db", "_trusted"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_release_checks", deque(maxlen=100))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    _, test = load_subset(DATA, "FD001")
    check_set = test[test["unit"].isin(sorted(test["unit"].unique())[:20])]
    good = FleetModel.load(ROOT / "serving" / "FD001.pkl")
    broken = release.attach_check_set(release.misaligned(good), check_set)
    broken.save(tmp_path / "broken.pkl")
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(ROOT / "serving" / "FD001.pkl", "fleet-FD001", {})
        v2 = registry.register_bundle(tmp_path / "broken.pkl", "fleet-FD001", {})
        registry.promote(client, "fleet-FD001", v1)
    http = TestClient(api.app)
    first = rows(test[test["unit"] == 1])
    http.post("/fleets/FD001/engines/1/readings", json=first[0])  # the service serves v1
    registry.promote(client, "fleet-FD001", v2)  # forced, past every pipeline check
    http.post("/fleets/FD001/engines/1/readings", json=first[1])  # the service loads v2 and starts its own check
    for _ in range(240):
        done = [r for r in http.get("/fleets/FD001/release-checks").json() if r["to"] == v2]
        if done:
            break
        time.sleep(0.5)
    assert done and done[0]["result"] == "failed" and done[0]["rolled_back_to"] == v1
    assert registry.alias_version(client, "fleet-FD001", "champion") == v1
    assert any(e["event"] == "model.rolled_back" for e in http.get("/notifications").json())


def test_the_service_checks_a_promotion_without_traffic(tmp_path, monkeypatch):
    """No reading arrives after a forced promotion: the service's release watch still loads the new version, checks
    it on the replaced release's check set (the forced one carries none) and rolls it back by itself."""
    import mlflow
    from fastapi.testclient import TestClient
    import api
    from pm import registry, release
    from pm.serving import FleetModel
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_served", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db", "_trusted"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_release_checks", deque(maxlen=100))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.2)
    _, test = load_subset(DATA, "FD001")
    check_set = test[test["unit"].isin(sorted(test["unit"].unique())[:20])]
    good = release.attach_check_set(FleetModel.load(ROOT / "serving" / "FD001.pkl"), check_set)
    good.save(tmp_path / "good.pkl")
    release.misaligned(FleetModel.load(ROOT / "serving" / "FD001.pkl")).save(tmp_path / "broken.pkl")
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(tmp_path / "good.pkl", "fleet-FD001", {})
        v2 = registry.register_bundle(tmp_path / "broken.pkl", "fleet-FD001", {})
        registry.promote(client, "fleet-FD001", v1)
    with TestClient(api.app) as http:
        http.post("/fleets/FD001/engines/1/readings", json=rows(test[test["unit"] == 1])[0])  # the service serves v1
        registry.promote(client, "fleet-FD001", v2)  # forced; no reading follows
        done = []
        for _ in range(240):
            done = [r for r in http.get("/fleets/FD001/release-checks").json() if r["to"] == v2]
            if done:
                break
            time.sleep(0.5)
    assert done and done[0]["result"] == "failed" and done[0]["check_set"] == "the replaced release's"
    assert done[0]["rolled_back_to"] == v1 and registry.alias_version(client, "fleet-FD001", "champion") == v1


def release_service(tmp_path, monkeypatch, good, bad):
    """A scratch registry with `good` (v1) as champion and `bad` (v2) registered, and a fresh service on it."""
    import mlflow
    import api
    from pm import registry
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    monkeypatch.setattr(api, "CLOSURES", tmp_path / "closures.json")
    for cache in ("_served", "_live", "_live_orders", "_aliases", "_fleets", "_clients", "_db", "_trusted"):
        monkeypatch.setattr(api, cache, {})
    monkeypatch.setattr(api, "_release_checks", deque(maxlen=100))
    monkeypatch.setattr(api, "_events", deque(maxlen=500))
    monkeypatch.setattr(api, "ALIAS_TTL", 0.0)
    good.save(tmp_path / "good.pkl"), bad.save(tmp_path / "bad.pkl")
    client = registry.setup("teliport-pm")
    with mlflow.start_run():
        v1 = registry.register_bundle(tmp_path / "good.pkl", "fleet-FD001", {})
        v2 = registry.register_bundle(tmp_path / "bad.pkl", "fleet-FD001", {})
    registry.promote(client, "fleet-FD001", v1)
    return client, v1, v2


def wait_for_check(api, version):
    for _ in range(240):
        done = [r for r in api._release_checks if r["to"] == version]
        if done:
            return done[0]
        time.sleep(0.5)
    raise AssertionError("no release check was recorded")


def release_bundles():
    from pm import release
    from pm.serving import FleetModel
    _, test = load_subset(DATA, "FD001")
    check_set = test[test["unit"].isin(sorted(test["unit"].unique())[:20])]
    return (release.attach_check_set(FleetModel.load(ROOT / "serving" / "FD001.pkl"), check_set),
            release.misaligned(FleetModel.load(ROOT / "serving" / "FD001.pkl")))


def test_a_bad_promotion_made_while_the_service_was_down_is_checked_at_start(tmp_path, monkeypatch):
    import api
    from pm import registry
    client, v1, v2 = release_service(tmp_path, monkeypatch, *release_bundles())
    registry.promote(client, "fleet-FD001", v2)  # the service has not served anything yet
    api.fleet_model("FD001")
    check = wait_for_check(api, v2)
    assert check["result"] == "failed" and check["rolled_back_to"] == v1
    assert api.fleet_model("FD001")[1] == v1
    time.sleep(5)  # the restored release is never judged against the broken one it replaces
    assert [r["to"] for r in api._release_checks] == [v2]
    assert not any(e["event"] == "model.rollback_failed" for e in api._events)


def test_an_operator_going_back_to_an_older_release_is_not_overruled(tmp_path, monkeypatch):
    import api
    from pm import registry
    good, broken = release_bundles()
    client, v1, v2 = release_service(tmp_path, monkeypatch, good, broken)
    registry.promote(client, "fleet-FD001", v2)
    registry.promote(client, "fleet-FD001", v1)  # 'previous' is now the broken v2
    assert api.fleet_model("FD001")[1] == v1
    time.sleep(5)  # neither has a service record: no verdict, a person is told
    assert [r["result"].split(":")[0] for r in api._release_checks] == ["unchecked"]
    assert registry.alias_version(client, "fleet-FD001", "champion") == v1


def test_a_check_without_near_failure_cycles_is_no_evidence():
    from pm import release
    good, broken = release_bundles()
    assert not release.label_free_check(good, broken, good.check_engines[good.check_engines["cycle"] <= 5])["passed"]


def test_a_release_that_crashes_the_check_is_rolled_back_but_a_broken_check_blames_nobody(tmp_path, monkeypatch):
    import api
    from pm import registry, release
    client, v1, v2 = release_service(tmp_path, monkeypatch, *release_bundles())
    api.fleet_model("FD001")
    real = release.served_predictions

    def crash(bundle, engines):
        if broken == "both" or getattr(bundle, "check_engines", None) is None:  # v2 carries no check set
            raise RuntimeError("cannot score")
        return real(bundle, engines)

    monkeypatch.setattr(release, "served_predictions", crash)
    broken = "both"
    registry.promote(client, "fleet-FD001", v2)
    api.fleet_model("FD001")
    assert wait_for_check(api, v2)["result"].startswith("unchecked")
    assert registry.alias_version(client, "fleet-FD001", "champion") == v2
    assert any(e["event"] == "model.unchecked" for e in api._events)
    broken = "new"
    registry.rollback(client, "fleet-FD001", "reset")
    api.fleet_model("FD001")
    api._release_checks.clear()
    registry.promote(client, "fleet-FD001", v2)
    api.fleet_model("FD001")
    check = wait_for_check(api, v2)
    assert check["result"] == "failed" and check["rolled_back_to"] == v1 and "cannot score" in check["error"]


def test_a_release_that_cannot_be_loaded_is_withdrawn_and_serving_continues(tmp_path, monkeypatch):
    import api
    from pm import registry
    client, v1, v2 = release_service(tmp_path, monkeypatch, *release_bundles())
    api.fleet_model("FD001")
    real = registry.load_fleet
    monkeypatch.setattr(registry, "load_fleet", lambda name, alias="champion", version=None: (_ for _ in ()).throw(
        RuntimeError("corrupt bundle")) if version == v2 else real(name, alias, version))
    registry.promote(client, "fleet-FD001", v2)
    assert api.fleet_model("FD001")[1] == v1
    assert registry.alias_version(client, "fleet-FD001", "champion") == v1
    assert api._release_checks[-1]["rolled_back_to"] == v1


def test_a_broken_challenger_in_shadow_never_touches_readings_or_orders(tmp_path, monkeypatch):
    import api
    from fastapi.testclient import TestClient
    from pm import registry
    client, v1, v2 = release_service(tmp_path, monkeypatch, *release_bundles())
    monkeypatch.setattr(api, "_shadow", {})
    real, tries = registry.load_fleet, []

    def load(name, alias="champion", version=None):
        if version == v2:
            tries.append(version)
            raise RuntimeError("challenger cannot be loaded")
        return real(name, alias, version)

    monkeypatch.setattr(registry, "load_fleet", load)
    registry.set_challenger(client, "fleet-FD001", v2)
    http = TestClient(api.app)
    engine, crit = critical_engine()
    for r in rows(engine):
        answer = http.post(f"/fleets/FD001/engines/{int(crit['unit'])}/readings", json=r)
        assert answer.status_code == 200
    assert answer.json()["work_order"]["severity"] == "CRITICAL"
    assert tries == [v2]  # not retried on every reading
    assert sum(e["event"] == "shadow.failed" for e in api._events) == 1
    monkeypatch.setattr(registry, "load_fleet", real)  # it loads now, but crashes on scoring
    api._shadow.clear()
    challenger = api.challenger_model("FD001")[0]
    monkeypatch.setattr(challenger, "predict", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cannot score")))
    for r in rows(engine)[:5]:
        assert http.post("/fleets/FD001/engines/900/readings", json=r).status_code == 200


def test_a_hotfix_promoted_while_a_bad_release_is_being_checked_is_judged_against_the_trusted_one(tmp_path, monkeypatch):
    import mlflow
    import api
    from pm import registry, release
    good, broken = release_bundles()
    client, v1, v2 = release_service(tmp_path, monkeypatch, good, broken)
    with mlflow.start_run():
        v3 = registry.register_bundle(tmp_path / "good.pkl", "fleet-FD001", {})
    real, hold = release.release_check, threading.Event()

    def slow(new, old, engines):
        if getattr(new, "check_engines", None) is None:  # v2, the bad one: its check is still running ...
            hold.wait(120)
        return real(new, old, engines)

    monkeypatch.setattr(release, "release_check", slow)
    api.fleet_model("FD001")
    registry.promote(client, "fleet-FD001", v2)
    assert api.fleet_model("FD001")[1] == v2
    registry.promote(client, "fleet-FD001", v3)  # ... when the hotfix goes live ('previous' is now the bad v2)
    assert api.fleet_model("FD001")[1] == v3
    check = wait_for_check(api, v3)
    assert check["result"] == "passed" and check["from"] == v1
    hold.set()
    late = wait_for_check(api, v2)
    assert late["result"] == "failed" and "superseded" in late and "rolled_back_to" not in late
    assert api.fleet_model("FD001")[1] == v3 and registry.alias_version(client, "fleet-FD001", "champion") == v3
    assert v2 not in api._trusted["FD001"]
    tags = client.get_model_version("fleet-FD001", v2).tags
    assert tags["service_check"] == "failed"
    assert api.replaced_release("FD001", api.fleet_model("FD001")[0], v3)[1] == v1  # after a restart too: never against v2


def test_a_registry_outage_keeps_serving_and_a_failed_release_is_refused_until_it_can_be_rolled_back(tmp_path, monkeypatch):
    import api
    from pm import registry
    client, v1, v2 = release_service(tmp_path, monkeypatch, *release_bundles())
    api.fleet_model("FD001")
    alias, roll = registry.alias_version, registry.rollback

    def down(*a, **k):
        raise registry.MlflowException("database is locked")

    monkeypatch.setattr(registry, "alias_version", down)
    for _ in range(3):
        assert api.fleet_model("FD001")[1] == v1  # in memory: an outage is not 'no model deployed'
    assert sum(e["event"] == "registry.unreachable" for e in api._events) == 1
    api._aliases.clear(), api._served.clear()
    with pytest.raises(api.HTTPException) as err:
        api.fleet_model("FD001")
    assert err.value.status_code == 503
    monkeypatch.setattr(registry, "alias_version", alias)
    api.fleet_model("FD001")
    monkeypatch.setattr(registry, "rollback", down)  # readable, but the rollback cannot be written
    registry.promote(client, "fleet-FD001", v2)
    api.fleet_model("FD001")
    for _ in range(240):
        if any(e["event"] == "model.rollback_failed" for e in api._events):
            break
        time.sleep(0.5)
    assert alias(client, "fleet-FD001", "champion") == v2
    assert api.fleet_model("FD001")[1] == v1  # the service already answers with the trusted release
    monkeypatch.setattr(registry, "rollback", roll)
    assert wait_for_check(api, v2)["rolled_back_to"] == v1
    assert alias(client, "fleet-FD001", "champion") == v1 and api.fleet_model("FD001")[1] == v1


def test_a_reading_that_could_not_be_stored_can_be_sent_again(client, monkeypatch):
    import api
    _, test = load_subset(DATA, "FD001")
    history = rows(test[test["unit"] == 1])[:4]
    for r in history[:3]:
        client.post("/fleets/FD001/engines/1/readings", json=r)
    real = api.record
    monkeypatch.setattr(api, "record", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        client.post("/fleets/FD001/engines/1/readings", json=history[3])
    monkeypatch.setattr(api, "record", real)
    assert client.post("/fleets/FD001/engines/1/readings", json=history[3]).status_code == 200


def test_an_older_release_that_never_served_is_checked_when_forced_live(tmp_path, monkeypatch):
    """A lower version number is no proof of a service record: v2 (broken, never served) forced live after v3."""
    import mlflow
    import api
    from pm import registry
    good, broken = release_bundles()
    client, v1, v2 = release_service(tmp_path, monkeypatch, good, broken)
    with mlflow.start_run():
        v3 = registry.register_bundle(tmp_path / "good.pkl", "fleet-FD001", {})
    api.fleet_model("FD001")
    registry.promote(client, "fleet-FD001", v3)
    api.fleet_model("FD001")
    assert wait_for_check(api, v3)["result"] == "passed"
    registry.promote(client, "fleet-FD001", v2)
    api.fleet_model("FD001")
    check = wait_for_check(api, v2)
    assert check["result"] == "failed" and check["rolled_back_to"] == v3
    registry.promote(client, "fleet-FD001", v1)  # v1 did serve cleanly: an operator may go back to it
    assert api.fleet_model("FD001")[1] == v1 and v1 in api._trusted["FD001"]
    assert not [r for r in api._release_checks if r["to"] == v1]


def test_closing_an_order_waits_for_the_reading_in_flight(client, monkeypatch):
    """A repair booked while a reading is being scored: the reading belongs to the old life, the next one to the new."""
    import api
    engine, crit = critical_engine()
    unit, history = int(crit["unit"]), rows(engine)
    for r in history[:-1]:
        state = client.post(f"/fleets/FD001/engines/{unit}/readings", json=r).json()
    wo = state["work_order"]["wo_id"]
    real, scoring = api.EngineStream.add, threading.Event()

    def slow(self, reading):
        scoring.set()
        time.sleep(1.0)
        return real(self, reading)

    monkeypatch.setattr(api.EngineStream, "add", slow)
    answers = []
    reader = threading.Thread(target=lambda: answers.append(
        client.post(f"/fleets/FD001/engines/{unit}/readings", json=history[-1]).json()))
    reader.start()
    assert scoring.wait(30)
    client.post(f"/work-orders/{wo}/close", json={"technician": "t", "finding": "f", "outcome": "repaired"})
    reader.join(60)
    monkeypatch.setattr(api.EngineStream, "add", real)
    assert answers[0]["life"] == 1
    stored = api.telemetry().execute("SELECT DISTINCT life FROM readings WHERE unit = ?", (unit,)).fetchall()
    assert stored == [(1,)] and not [w for w in api._live_orders if w.endswith("-L2")]
    assert client.post(f"/fleets/FD001/engines/{unit}/readings", json=history[0]).json()["life"] == 2


def test_closing_a_snapshot_order_never_silences_the_live_engine(client):
    import api
    engine, crit = critical_engine()
    unit = int(crit["unit"])
    snap = [w for w in client.get("/fleets/FD001/work-orders").json() if w["unit"] == unit][0]["wo_id"]
    assert snap.startswith("SNAP-")
    client.post(f"/work-orders/{snap}/close", json={"technician": "t", "finding": "f", "outcome": "repaired"})
    for r in rows(engine):
        state = client.post(f"/fleets/FD001/engines/{unit}/readings", json=r).json()
    assert state["work_order"]["severity"] == "CRITICAL" and state["work_order"]["status"] == "open"
    assert any(e["event"] == "work_order.opened" for e in api._events)


def test_closures_survive_concurrent_readers(client):
    import api
    errors, stop = [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                api.closures()
            except Exception as err:
                errors.append(err)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for r in readers:
        r.start()
    for i in range(60):
        with api._store_lock:
            api.write_store(api.CLOSURES, {**api.closures(), f"WO-{i}": {"outcome": "repaired"}})
    stop.set()
    for r in readers:
        r.join()
    assert not errors and len(json.loads(api.CLOSURES.read_text())) == 60


def test_an_approval_hold_survives_a_model_switch():
    from api import carry_forward
    held = "E2 interval too wide for an automatic call (cycle 100)"
    before = {"severity": "CRITICAL", "required_by_cycle": 150, "opened_cycle": 90, "registry_version": "1", "history": [],
              "approval_required": held, "approval_severity": "CRITICAL"}
    switched = {**before, "registry_version": "2", "approval_required": ""}
    assert carry_forward(before, switched, 110)["approval_required"] == held  # a surer model does not lift the hold
    again = {**switched, "approval_required": held.replace("100", "104")}
    assert carry_forward(before, again, 110)["approval_required"] == held     # the same question: a decision on it stands
    other = {**switched, "approval_required": "E1 health alarm contradicts RUL model (cycle 110)"}
    assert carry_forward(before, other, 110)["approval_required"].startswith("E1")
