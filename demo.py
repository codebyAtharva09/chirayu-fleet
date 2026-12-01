"""The whole loop live, from one command, on scratch copies of the registry and the stores, so the real
results and registry are never touched. Every step checks its own outcome and stops the demo if it fails.

    python demo.py                    # the story, with pauses to narrate
    python demo.py --dashboard        # ... and the dashboard watching the demo's API
    python demo.py --pace 0           # as fast as it runs (the tests do this)

 1 All green        the API serves each fleet's champion; /health shows versions and code provenance
 2 Engines degrade  readings stream in; work orders open and escalate by themselves, with a deadline,
                    the 90% band and the sensors behind the estimate
 3 No guessing      a sensor-bus failure goes to the human review queue, never into a work order
 4 Technicians act  acknowledge; close one order as repaired (the engine starts a new life) and one as
                    no fault found (muted, raised again only when the engine gets worse)
 5 New fleet        a batch of FD003 engines dropped in the watch folder: drift by two tests -> retrain ->
                    gate on held-out engines -> promote -> canary check on the next failures
 6 Bad release      a deliberately broken model is force-promoted, caught and rolled back automatically
 7 Live switch      a re-release of the served fleet model is promoted; the running API switches to it
                    within seconds, and back again on rollback
 8 Restart          the API process is killed and restarted; engines, lives and orders come back
"""
import argparse
import contextlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from pm.data import default_data_dir

ROOT = Path(__file__).resolve().parent
PACE = 2.5


class DemoFailed(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise DemoFailed(message)


def say(text=""):
    print(text, flush=True)


def step(n, title, pace):
    time.sleep(pace)
    say(f"\n{'=' * 78}\n {n}/8  {title}\n{'=' * 78}")


class Api:
    """The maintenance API as a separate process, the way a gateway or CMMS sees it."""

    def __init__(self, port, env):
        self.base, self.port, self.env, self.proc = f"http://127.0.0.1:{port}", port, env, None

    def start(self):
        import socket
        with socket.socket() as s:  # a leftover API on this port would answer for us: refuse to start on it
            expect(s.connect_ex(("127.0.0.1", self.port)) != 0, f"port {self.port} is already in use; stop it or pass --port")
        t0 = time.perf_counter()
        self.token = os.urandom(8).hex()  # echoed by /health: proves the API answering is the one this demo started
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--port", str(self.port),
                                      "--log-level", "warning"], cwd=ROOT, env={**self.env, "TELIPORT_INSTANCE": self.token})
        for _ in range(240):
            # our own process must be alive: a leftover API on the same port would otherwise answer /health
            expect(self.proc.poll() is None, f"the API process exited during startup (is port {self.port} taken?)")
            try:
                health = self.get("/health")
                expect(health.get("instance") == self.token, "another API process answered on the demo's port")
                return time.perf_counter() - t0
            except (OSError, ValueError):
                time.sleep(0.5)
        raise DemoFailed("the API did not come up")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=30)

    def call(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read() or b"{}")

    def get(self, path):
        return self.call(path)[1]

    def post(self, path, body):
        status, out = self.call(path, body)
        expect(status == 200, f"POST {path} -> {status}: {out}")
        return out


def relocate(db, old, new):
    """Point a copied MLflow store at its own artifacts: MLflow records absolute artifact paths."""
    import sqlite3
    con = sqlite3.connect(db)
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for col in [r[1] for r in con.execute(f"PRAGMA table_info('{table}')")]:
            sql = f'UPDATE "{table}" SET "{col}" = replace("{col}", ?, ?) WHERE typeof("{col}") = ? AND "{col}" LIKE ?'
            con.execute(sql, (old, new, "text", old + "%"))
    con.commit()
    con.close()


def readings(test, unit):
    rows = test[test["unit"] == unit].drop(columns=["unit", "rul"]).to_dict("records")
    return [{k: (None if v != v else v) for k, v in r.items()} for r in rows]  # NaN -> missing


def wait_for_champion(api, fleet, version, limit=30):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < limit:
        if api.get("/health")["champion_versions"].get(fleet) == version:
            return time.perf_counter() - t0
        time.sleep(0.25)
    raise DemoFailed(f"the API never served {fleet} v{version}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(default_data_dir()), help="folder with NASA's C-MAPSS files")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--pace", type=float, default=PACE, help="seconds of pause between steps")
    ap.add_argument("--dashboard", action="store_true", help="also start the dashboard on the demo's API")
    ap.add_argument("--keep", action="store_true", help="keep the scratch folder afterwards")
    args = ap.parse_args()
    expect((ROOT / "mlops" / "mlflow.db").exists() and (ROOT / "artifacts" / "work_orders_FD001.json").exists(),
           "run the pipeline first (python run_all.py --data CMAPSSData.zip)")

    scratch = Path(tempfile.mkdtemp(prefix="teliport-demo-"))
    say(f"scratch copies of the registry and stores: {scratch}")
    shutil.copytree(ROOT / "mlops", scratch / "mlops")
    relocate(scratch / "mlops" / "mlflow.db", (ROOT / "mlops" / "artifacts").as_uri(),
             (scratch / "mlops" / "artifacts").as_uri())
    env = {**os.environ, "TELIPORT_MLOPS": str(scratch / "mlops"), "CMMS_STORE": str(scratch / "cmms" / "closures.json"),
           "MLFLOW_DISABLE_AGENT_HINT": "1"}
    os.environ.update({k: env[k] for k in ("TELIPORT_MLOPS", "CMMS_STORE", "MLFLOW_DISABLE_AGENT_HINT")})
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"  # keep the story readable
    import mlflow  # noqa: E402  (after the environment points at the scratch store)
    from pm import registry  # noqa: E402
    from pm.data import load_subset  # noqa: E402
    import retrain  # noqa: E402
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # after the import, which sets its own level

    api, dash, timings = Api(args.port, env), None, {}
    try:
        # 1 ------------------------------------------------------------------------------------------------
        step(1, "All green: the API serves each fleet's champion from the MLflow registry", 0)
        timings["API startup"] = api.start()
        health = api.get("/health")
        say(f"champions: {health['champion_versions']}   service code version: {health['service_code_version']}")
        expect(health["champion_versions"].get("FD001"), "no FD001 champion")
        if args.dashboard:
            dash = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard.py", "--server.port", "8502",
                                     "--server.headless", "true"], cwd=ROOT, env={**env, "TELIPORT_API": api.base})
            say("dashboard on the demo API: http://127.0.0.1:8502  (Technician console tab)")

        # 2 ------------------------------------------------------------------------------------------------
        step(2, "Engines degrade: work orders open and escalate by themselves", args.pace)
        _, test = load_subset(args.data, "FD001")
        snapshot = json.loads((ROOT / "artifacts" / "work_orders_FD001.json").read_text())
        escalating = [o for o in snapshot if [e[2] for e in o["history"]] == ["HIGH", "CRITICAL"]]
        expect(len(escalating) >= 2, "need two engines that escalate HIGH -> CRITICAL")
        a, b = escalating[0], escalating[1]
        a_rows, b_rows = readings(test, a["unit"]), readings(test, b["unit"])
        b_open = b["history"][0][0]
        t0, sent, seen = time.perf_counter(), 0, {}
        for i in range(max(len(a_rows), len(b_rows))):
            for unit, rows in ((a["unit"], a_rows), (b["unit"], b_rows)):
                if i >= len(rows) or (unit == b["unit"] and rows[i]["cycle"] > b_open):
                    continue  # engine b stops at the cycle its order opens, for step 4
                state = api.post(f"/fleets/FD001/engines/{unit}/readings", rows[i])
                sent += 1
                wo = state["work_order"]
                if wo and seen.get(unit) != wo["severity"]:
                    seen[unit] = wo["severity"]
                    lo, hi = wo["rul_interval_90"]
                    say(f"cycle {state['cycle']:>3}  engine {unit:>3}  {wo['severity']:<8} {wo['wo_id']}  RUL "
                        f"{wo['rul_estimate']} (90% band {lo:.0f}-{hi:.0f})  required by cycle {wo['required_by_cycle']}  "
                        f"why: {', '.join(f'{s} {v:+.0f}' for s, v in wo['rul_drivers'][:3])}")
        timings["mean round trip per reading (ms)"] = 1000 * (time.perf_counter() - t0) / sent
        expect(seen.get(a["unit"]) == "CRITICAL" and seen.get(b["unit"]) == "HIGH", f"unexpected levels {seen}")
        say(f"{sent} readings streamed; one order per engine, escalated in place")

        # 3 ------------------------------------------------------------------------------------------------
        step(3, "No guessing: a sensor-bus failure goes to a human, not into a work order", args.pace)
        c = next(int(u) for u in sorted(test["unit"].unique()) if u not in (a["unit"], b["unit"]))
        c_rows = readings(test, c)[:20]
        for r in c_rows[:-1]:
            api.post(f"/fleets/FD001/engines/{c}/readings", r)
        broken = {**c_rows[-1], **{f"s{i}": None for i in range(1, 22) if i % 3}}  # two thirds of the sensors blank
        state = api.post(f"/fleets/FD001/engines/{c}/readings", broken)
        queue = [r for r in api.get("/live/reviews") if r["unit"] == c]
        expect(not state["data_ok"] and state["work_order"] is None and queue and queue[0]["code"] == "E0",
               "the bus failure was not routed to a human")
        say(f"engine {c}, cycle {broken['cycle']}: data_ok={state['data_ok']}, no work order; review queue -> "
            f"{queue[0]['reason']}; suspect sensors named for the technician: {', '.join(queue[0]['suspect_sensors'])}")

        # 4 ------------------------------------------------------------------------------------------------
        step(4, "Technicians act: acknowledge, repaired (new life), no fault found (muted)", args.pace)
        a_id, b_id = f"WO-FD001-{a['unit']:03d}-L1", f"WO-FD001-{b['unit']:03d}-L1"
        taken = api.post(f"/work-orders/{a_id}/acknowledge", {"technician": "shift lead"})
        say(f"{a_id}: {taken['status']} by {taken['acknowledgement']['technician']}")
        closed = api.post(f"/work-orders/{a_id}/close", {"technician": "shift lead", "finding": "HPC blade erosion",
                                                           "outcome": "repaired"})
        state = api.post(f"/fleets/FD001/engines/{a['unit']}/readings", {**a_rows[0], "cycle": 1})
        expect(closed["status"] == "closed" and state["life"] == 2, "repaired engine did not start a new life")
        say(f"{a_id}: closed as repaired -> engine {a['unit']} streams again in life {state['life']}")
        api.post(f"/work-orders/{b_id}/close", {"technician": "inspector", "finding": "borescope clean",
                                               "outcome": "no_fault_found"})
        say(f"{b_id}: closed as no fault found -> engine {b['unit']} stays in service, its order muted")
        for r in [r for r in b_rows if r["cycle"] > b_open]:
            state = api.post(f"/fleets/FD001/engines/{b['unit']}/readings", r)
            if state["work_order"] and state["work_order"]["wo_id"].endswith("-R"):
                break
        expect(state["work_order"]["wo_id"] == b_id + "-R", "the muted engine was not raised again when it got worse")
        say(f"cycle {state['cycle']}: engine {b['unit']} got worse -> raised again as {state['work_order']['wo_id']} "
            f"{state['work_order']['severity']}")

        # 5 + 6 --------------------------------------------------------------------------------------------
        step(5, "New fleet: a batch dropped in the watch folder retrains, gates and promotes", args.pace)
        inbox = scratch / "inbox"
        inbox.mkdir()
        shutil.copy(Path(args.data) / "train_FD003.txt", inbox / "FD003.txt")
        t0 = time.perf_counter()
        with contextlib.redirect_stderr(io.StringIO()):  # MLflow's own registration chatter
            outcome = retrain.process_inbox(inbox, args.data, "FD001", "rul-fleet")["FD003.txt"]
        timings["batch dropped -> new champion, drill done (s)"] = time.perf_counter() - t0
        expect(outcome["status"] == "processed" and outcome["promoted"] and outcome["post_deployment"]["passed"],
               f"retraining flow: {outcome}")

        # 6 ------------------------------------------------------------------------------------------------
        step(6, "Bad release: a broken model is force-promoted and rolled back automatically", args.pace)
        drill = outcome["release_drill"]
        expect(drill["rolled_back"], "the broken release was not rolled back")
        say(f"broken model (feature columns misaligned): RMSE {drill['new_champion']:.1f} on the next failures vs "
            f"{drill['previous']:.1f} for the champion -> rolled back automatically, "
            f"{outcome['timings_seconds']['bad_release_to_rollback']:.1f} s after the failed canary check")
        timings["bad release -> rolled back (s)"] = outcome["timings_seconds"]["bad_release_to_rollback"]

        # 7 ------------------------------------------------------------------------------------------------
        step(7, "Live switch: a different model scores in shadow, then is promoted while the API runs", args.pace)
        client = registry.setup("teliport-pm")
        before = registry.alias_version(client, "fleet-FD001", "champion")
        # a genuinely different release: the same bundle with only 3 of its 5 fold LightGBM models and no CNN-GRU,
        # so shadow scoring has a real difference to measure
        from pm.serving import FleetModel
        variant = FleetModel.load(ROOT / "serving" / "FD001.pkl")
        variant.lgb_models, variant.w, variant.version = variant.lgb_models[:3], 1.0, variant.version + "-3of5"
        variant_path = scratch / "FD001_variant.pkl"
        variant.save(variant_path)
        with mlflow.start_run(run_name="demo: new release of fleet-FD001"), contextlib.redirect_stderr(io.StringIO()):
            new = registry.register_bundle(variant_path, "fleet-FD001", {"role": "new release (demo): 3 of 5 fold models"})
        registry.set_challenger(client, "fleet-FD001", new)
        time.sleep(5.5)  # the API re-reads aliases every 5 s
        life2 = [{**r, "cycle": i + 1} for i, r in enumerate(a_rows)][1:21]  # engine a, life 2, cycles 2-21
        for r in life2:
            api.post(f"/fleets/FD001/engines/{a['unit']}/readings", r)
        shadow = api.get("/fleets/FD001/shadow").get(new)
        expect(shadow and shadow["readings"] >= len(life2) - 2, f"shadow scoring: {shadow}")
        say(f"v{new} in shadow beside v{before}: {shadow['readings']} live readings scored, mean RUL difference "
            f"{shadow['mean_abs_rul_difference']} cycles, same level {shadow['same_level_share']:.0%} (a different "
            "release: 3 of the 5 fold models, no CNN-GRU)")
        registry.promote(client, "fleet-FD001", new)
        timings["promotion -> API serving it (s)"] = wait_for_champion(api, "FD001", new)
        say(f"fleet-FD001 v{before} -> v{new}: the running API switched in {timings['promotion -> API serving it (s)']:.1f} s")
        registry.rollback(client, "fleet-FD001", "demo: rolled back")
        timings["rollback -> API serving the old one (s)"] = wait_for_champion(api, "FD001", before)
        say(f"rolled back: the API serves v{before} again after {timings['rollback -> API serving the old one (s)']:.1f} s")

        # 8 ------------------------------------------------------------------------------------------------
        step(8, "Restart: kill the API process; engines, lives and orders come back", args.pace)
        orders = sorted((o["wo_id"], o["status"]) for o in api.get("/live/work-orders?status=all"))
        engines = api.get("/fleets/FD001/live")
        api.stop()
        timings["restart with state rebuilt (s)"] = api.start()
        expect(sorted((o["wo_id"], o["status"]) for o in api.get("/live/work-orders?status=all")) == orders
               and api.get("/fleets/FD001/live") == engines, "state differs after the restart")
        say(f"restored {len(engines)} engines and {len(orders)} work orders: " + ", ".join(f"{i} ({s})" for i, s in orders))

        say(f"\n{'=' * 78}\n Timings\n{'=' * 78}")
        for name, value in timings.items():
            say(f"  {name:<45} {value:8.1f}")
        say("\ndemo completed: every step checked its own outcome")
    except DemoFailed as err:
        say(f"\nDEMO STOPPED: {err}")
        sys.exit(1)
    finally:
        api.stop()
        if dash:
            dash.terminate()
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
