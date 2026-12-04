"""Maintenance API: the interface a fleet's telematics gateway, a CMMS (maintenance management system) or a
technician's app calls.

    uvicorn api:app --port 8000          # docs at http://127.0.0.1:8000/docs

- Streaming: a gateway posts each engine's readings one cycle at a time; the agent triages the engine and
  opens or escalates its work order automatically.
- Work-order lifecycle, as in a CMMS: open -> acknowledged -> closed with an outcome code. "repaired" marks the
  engine serviced, and its next readings start a new life; "no_fault_found" records a false alarm, keeps the
  engine monitored and mutes the order, which is raised again (id suffix -R) only if the engine gets worse.
- Shadow scoring: a version given the registry alias "challenger" scores every reading beside the champion;
  only the champion's answer is served, and /fleets/{fleet}/shadow compares the two before any promotion.
- Exceptions the agent will not decide alone (untrusted data, conflicting signals, a band too wide, the model
  unavailable) wait in a human review queue with their reason codes.
- Every accepted reading is stored (SQLite, next to the CMMS closures), so a restarted service rebuilds each
  engine's life, triage state and work order before it takes new readings.
- Fleet snapshot: work orders from the latest pipeline run over the official test fleets.
- Every answer comes from the fleet's champion version in the MLflow registry; a promotion or rollback
  there changes what is served on the next request.
"""
import hmac
import json
import os
import sqlite3
import threading
import time
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from pm import registry
from pm.config import SENSORS, SETTINGS, SUBSETS
from pm.agent import LEVELS
from pm.schema import Reading  # one engine cycle; the registered MLflow models validate the same schema
from pm.serving import EngineStream

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
CLOSURES = Path(os.environ.get("CMMS_STORE", ROOT / "cmms" / "closures.json"))
MAX_UNIT = int(os.environ.get("TELIPORT_MAX_UNIT", 99_999))            # engine ids accepted on the stream
MAX_LIVE_ENGINES = int(os.environ.get("TELIPORT_MAX_LIVE_ENGINES", 20_000))  # bounded memory per process
MAX_CYCLES_PER_LIFE = int(os.environ.get("TELIPORT_MAX_CYCLES_PER_LIFE", 2_000))  # C-MAPSS lives end by ~550 cycles
APPROVAL_SLA_CYCLES = int(os.environ.get("TELIPORT_APPROVAL_SLA", 5))  # an undecided uncertain call is escalated after this

def require_key(request: Request, x_api_key: str | None = Header(default=None)):
    """With TELIPORT_API_KEY set, every endpoint but /health and the API docs needs the X-API-Key header."""
    key = os.environ.get("TELIPORT_API_KEY")
    if key and request.url.path not in ("/health", "/docs", "/redoc", "/openapi.json") and not hmac.compare_digest(
            (x_api_key or "").encode(), key.encode()):  # constant-time: the comparison leaks nothing about the key
        raise HTTPException(401, "missing or wrong X-API-Key")


@asynccontextmanager
async def lifespan(app):
    restore()
    stop = threading.Event()
    threading.Thread(target=watch_releases, args=(stop,), daemon=True).start()
    yield
    stop.set()


def watch_releases(stop):
    """Without any traffic, every fleet this service serves is re-read every ALIAS_TTL s, so a promotion is checked
    (post_promotion_check) and, if broken, rolled back even while no reading arrives."""
    while not stop.wait(ALIAS_TTL):
        for subset in list(_served):
            try:
                fleet_model(subset)
            except Exception as err:  # a registry hiccup must never stop the watch
                _events.append({"event": "watch.failed", "at": datetime.now().isoformat(timespec="seconds"),
                                "work_order": f"fleet-{subset}", "error": str(err)})


app = FastAPI(title="Self-Healing Fleet maintenance API", dependencies=[Depends(require_key)], lifespan=lifespan,
              description="Streaming triage, automatic work orders, technician closure, registry-backed models.")

class Engine(BaseModel):
    unit: int = Field(1, ge=1, le=MAX_UNIT, description="engine id, used in the work order id")
    readings: list[Reading] = Field(min_length=1, max_length=5_000, description="the engine's cycles so far, any order")


class Closure(BaseModel):
    technician: str = Field(min_length=1, max_length=120)
    finding: str = Field(min_length=1, max_length=2000, description="what the inspection found, e.g. 'HPC blade erosion'")
    outcome: Literal["repaired", "no_fault_found"] = Field(
        "repaired", description="close-out code: repaired (the engine was serviced and starts a new life) or "
                                "no_fault_found (a false alarm: the engine stays monitored)")
    action_taken: str = Field("component replaced", max_length=500)


class Acknowledgement(BaseModel):
    technician: str = Field(min_length=1, max_length=120)
    note: str = Field("", max_length=2000)


ALIAS_TTL = 5.0   # seconds between checks of a fleet's champion alias (a rollback is served within this)
_clients = {}     # registry store -> MlflowClient, connected once
_aliases = {}     # (store, fleet) -> (champion version, time checked)
_fleets = {}      # store -> (fleet names, time checked)
_served = {}      # fleet -> (FleetModel, registry version)
_shadow = {}      # fleet -> (FleetModel, registry version) of the challenger scoring in shadow
_live = {}        # (fleet, unit) -> {"life": n, "stream": EngineStream, "state": last assessment}
_live_orders = {}  # wo_id -> work order raised from the stream
_events = deque(maxlen=500)  # recent work-order events, newest last
_model_lock = threading.Lock()  # one model reload (and one post-promotion check) per new version
_store_lock = threading.RLock()  # read-modify-write of the closure / acknowledgement / approval files
_trusted = {}  # fleet -> versions that served without failing the post-promotion check
_baseline = {}  # (store, fleet) -> (FleetModel, version): the last trusted release; every new one is judged against it
_refused = {}  # (store, fleet) -> versions that failed the check while the registry could not be moved off them yet
_load_failed = {}  # (store, fleet, version) -> when it last failed to load with nothing to roll back to
LOAD_RETRY = 30.0  # seconds before that is tried again
SHADOW_RETRY = 300.0  # seconds before a challenger that failed is tried again
_release_checks = deque(maxlen=100)  # the service's own post-promotion checks, newest last
_pushed = set()  # (event, wo_id, detail) already pushed: once each per process (a restart may push one again)
_db, _db_lock = {}, threading.Lock()  # telemetry store path -> SQLite connection


def notify(event, order):
    """Record a work-order event and, with TELIPORT_WEBHOOK_URL set, push it there (Slack, SMS gateway, CMMS)
    from a background thread, so a slow receiver never delays triage."""
    payload = {"event": event, "at": datetime.now().isoformat(timespec="seconds"), "work_order": order}
    _events.append(payload)
    url = os.environ.get("TELIPORT_WEBHOOK_URL")
    if url:
        threading.Thread(target=push, args=(url, payload), daemon=True).start()


def push(url, payload, attempts=3):
    """POST one event, retrying with back-off (0.5 s, 1 s); after the last failure the event is recorded so it can
    be re-sent, and serving is never blocked (this runs in a background thread)."""
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    for attempt in range(attempts):
        try:
            urllib.request.urlopen(request, timeout=3).close()
            return
        except (OSError, ValueError) as err:
            if attempt == attempts - 1:  # unreachable or refused: keep serving, but leave a trace
                _events.append({"event": "webhook.failed", "at": datetime.now().isoformat(timespec="seconds"),
                                "work_order": payload["work_order"]["wo_id"], "error": str(err), "attempts": attempts})
            else:
                time.sleep(0.5 * 2 ** attempt)


def champion_version(subset, alias="champion"):
    """The fleet's champion (or challenger) version: one registry connection per store, the alias re-read
    every ALIAS_TTL s."""
    store = str(registry.STORE)
    if store not in _clients:
        _clients[store] = registry.setup("teliport-pm")
    version, checked = _aliases.get((store, subset, alias), (None, float("-inf")))
    if time.monotonic() - checked >= ALIAS_TTL:
        try:
            version = registry.alias_version(_clients[store], f"fleet-{subset}", alias)
            _pushed.discard((store, "registry"))  # readable (again): the next outage is pushed as a new one
        except Exception as err:  # registry outage: keep serving the version in memory; alias moves wait until it is back
            registry_unreachable(subset, err)
            if version is None and alias == "champion":
                raise HTTPException(503, "model registry unreachable and no model in memory; retry") from err
        _aliases[(store, subset, alias)] = (version, time.monotonic())
    return version


def registry_unreachable(subset, err):
    """Pushed once per outage, so people know that promotions and rollbacks are not being followed."""
    key = (str(registry.STORE), "registry")
    with _store_lock:
        if key in _pushed:
            return
        _pushed.add(key)
    notify("registry.unreachable", {"wo_id": f"fleet-{subset}", "severity": "MODEL", "error": str(err)[:300]})


def challenger_model(subset):
    """The fleet's challenger in shadow, or None (no challenger alias, or it is the champion already)."""
    version = champion_version(subset, "challenger")
    if version is None or version == champion_version(subset):
        return None
    entry = _shadow.get(subset, (None, None, 0.0))
    if entry[1] == version and entry[0] is None and time.monotonic() < entry[2]:
        return None  # failed recently: not retried on every reading
    if entry[1] != version or entry[0] is None:
        registry.setup("teliport-pm")
        _shadow[subset] = (None, version, time.monotonic() + SHADOW_RETRY)
        _shadow[subset] = (registry.load_fleet(f"fleet-{subset}", version=version)[0], version, 0.0)
    return _shadow[subset][:2]


def shadow_score(subset, unit, engine, reading, history, state, version):
    """The challenger sees the same history; its answer is logged, never served. Whatever goes wrong here (it cannot
    load, it crashes, the log cannot be written) is pushed once per version and must never touch the champion's path."""
    c_version = None
    try:
        shadow = challenger_model(subset)
        if not shadow:
            return
        challenger, c_version = shadow
        twin = engine.get("shadow")
        if twin is None or twin.fleet is not challenger or len(twin.rows) != len(history):  # a gap: rebuilt, never scored over
            twin = engine["shadow"] = EngineStream(challenger, unit)
            twin.replay(history)
        guess = twin.add(reading)
        with _db_lock, telemetry() as con:
            con.execute("INSERT INTO shadow VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (subset, unit, engine["life"], reading["cycle"], version, c_version, state["rul_estimate"],
                         guess["rul_estimate"], state["level"], guess["level"]))
    except Exception as err:
        engine.pop("shadow", None)
        c_version = c_version or _aliases.get((str(registry.STORE), subset, "challenger"), (None, 0))[0]
        if not isinstance(err, sqlite3.Error):  # the challenger itself is broken: stop trying it for a while
            _shadow[subset] = (None, c_version, time.monotonic() + SHADOW_RETRY)
        key = ("shadow.failed", str(registry.STORE), subset, c_version)
        with _store_lock:
            if key in _pushed:
                return
            _pushed.add(key)
        notify("shadow.failed", {"wo_id": f"fleet-{subset} v{c_version}", "severity": "MODEL", "error": str(err)[:300]})


def fleet_model(subset):
    """The fleet's champion from the registry, reloaded whenever the champion alias moves. A version this service
    has not served before is checked against the last trusted release, in the background (post_promotion_check)."""
    check_fleet(subset)
    version = champion_version(subset)
    if version is None:
        raise HTTPException(404, f"no deployed model for {subset}; run the pipeline first")
    if _served.get(subset, (None, None))[1] != version:
        with _model_lock:  # a reading and the release watch may both see the new version: load and check it once
            if _served.get(subset, (None, None))[1] != version:
                return adopt(subset, version)
    return _served[subset]


def adopt(subset, version):
    """Load `version` (by number, so the model and its label always agree), serve it, and start its check."""
    key = (str(registry.STORE), subset)
    running = _served.get(subset)
    baseline = _baseline.get(key) if running else None
    if baseline and version in _refused.get(key, ()):  # failed its check; the registry will follow when it is back
        _served[subset] = baseline
        return baseline
    failed = _load_failed.get((*key, version), float("-inf"))
    if time.monotonic() - failed < LOAD_RETRY:  # neither it nor the release before it loads: not retried on every reading
        if baseline:
            return baseline
        raise HTTPException(503, f"no loadable model for {subset}; retry")
    registry.setup("teliport-pm")  # point model loading at the current store (rare: only on a new version)
    try:
        loaded = registry.load_fleet(f"fleet-{subset}", version=version)
    except Exception as err:
        return withdraw_unloadable(subset, version, baseline, err)
    _served[subset] = loaded
    trusted = _trusted.setdefault(subset, set())
    old = baseline or replaced_release(subset, loaded[0], version)  # at start-up: checked against what it replaced
    tags = version_tags(subset, version)
    older = old is not None and int(version) < int(old[1]) and not suspect(tags)
    if older and baseline is None and tags.get("service_check") not in CLEAN:
        # just started, and neither release is known to have served cleanly: no verdict is possible, a person is told
        record = {"fleet": subset, "from": old[1], "to": version, "at": datetime.now().isoformat(timespec="seconds"),
                  "result": "unchecked: an earlier release was promoted back and neither has a service record"}
        _release_checks.append(record)
        notify("model.unchecked", {"wo_id": f"fleet-{subset} v{version}", "severity": "MODEL", **record})
        old = None
    if old is None or version in trusted or (older and tags.get("service_check") in CLEAN):
        trusted.add(version)  # nothing to compare with, or it already served cleanly (an operator went back to it)
        _baseline[key] = loaded
        if old is None and "service_check" not in tags:
            tag_check(subset, version, "served")  # the first release here: the reference a later restart can fall back to
    else:
        _baseline[key] = old
        tag_check(subset, version, "pending")
        threading.Thread(target=post_promotion_check, args=(subset, old[0], old[1], loaded[0], version),
                         daemon=True).start()
    return loaded


def tag_check(subset, version, result):
    """The check's state on the registry version itself, so that after a restart only a release that passed (or that
    nothing speaks against) is used as the reference. Best effort: the check never depends on it."""
    try:
        _clients[str(registry.STORE)].set_model_version_tag(f"fleet-{subset}", version, "service_check", result)
    except Exception as err:
        registry_unreachable(subset, err)


def version_tags(subset, version):
    try:
        return _clients[str(registry.STORE)].get_model_version(f"fleet-{subset}", version).tags
    except Exception as err:
        registry_unreachable(subset, err)
        return {"service_check": "unreadable"}


CLEAN = ("passed", "served")  # the service_check tags of a release that served cleanly


def suspect(tags):
    return "rolled_back" in tags or tags.get("service_check") in ("pending", "failed", "unreadable")


def withdraw_unloadable(subset, version, good, err):
    """A promoted release that cannot even be loaded: if the last trusted one (at start-up: the one it replaced) still
    loads, roll back to it and keep serving. If neither loads the fault is not the release's: nothing is withdrawn, and
    the model in memory keeps serving (with none, the error is raised)."""
    name = f"fleet-{subset}"
    target = good[1] if good else reference_version(subset, version)
    try:
        reloaded = registry.load_fleet(name, version=target) if target else (None, None)
    except Exception:
        reloaded = (None, None)
    if reloaded[0] is None:
        _load_failed[(str(registry.STORE), subset, version)] = time.monotonic()
        if good is None:
            raise HTTPException(503, f"no loadable model for {subset}: {str(err)[:200]}") from err
        key = ("model.load_failed", str(registry.STORE), subset, version)
        with _store_lock:
            first = key not in _pushed
            _pushed.add(key)
        if first:
            notify("model.load_failed", {"wo_id": f"{name} v{version}", "severity": "MODEL", "error": str(err)[:300]})
        return good
    good = good or reloaded
    client = registry.setup("teliport-pm")
    try:
        registry.rollback(client, name, "the service could not load this release", expect=version, to=good[1])
    except Exception:  # the champion moved meanwhile, or the registry failed: the next request looks again
        return good
    finally:
        _aliases.pop((str(registry.STORE), subset, "champion"), None)
    _served[subset] = _baseline[(str(registry.STORE), subset)] = good
    _trusted.setdefault(subset, set()).add(good[1])
    record = {"fleet": subset, "from": good[1], "to": version, "at": datetime.now().isoformat(timespec="seconds"),
              "result": "failed", "passed": False, "error": str(err)[:300], "rolled_back_to": good[1]}
    _release_checks.append(record)
    notify("model.rolled_back", {"wo_id": f"{name} v{version}", "severity": "MODEL", **record})
    return good


def reference_version(subset, version):
    """At start-up: the release the champion replaced (the registry's 'previous'; a rollback clears that alias). If that
    one failed its own check or never finished it, the newest earlier release that served cleanly. None if neither."""
    previous = champion_version(subset, "previous")
    if previous is None or previous == version:
        return None
    if suspect(version_tags(subset, previous)):
        try:
            found = _clients[str(registry.STORE)].search_model_versions(f"name='fleet-{subset}'")
        except Exception as err:
            registry_unreachable(subset, err)
            return None
        good = [int(v.version) for v in found if v.tags.get("service_check") in ("passed", "served") and "rolled_back" not in v.tags
                and int(v.version) < int(version)]
        return str(max(good)) if good else None
    return previous


def replaced_release(subset, new, version):
    """At start-up: that release, loaded, or None when there is none or neither side carries a check set."""
    previous = reference_version(subset, version)
    if previous is None:
        return None
    try:
        old = registry.load_fleet(f"fleet-{subset}", version=previous)
    except Exception:  # an unreadable old release must not stop the service from starting
        return None
    return old if any(getattr(m, "check_engines", None) is not None for m in (new, old[0])) else None


def post_promotion_check(subset, old, old_version, new, new_version):
    """The service's own guard after any promotion, forced or not. A release ships with its check set (engines with
    recorded histories that it never trained on, release.attach_check_set); the service reruns the release check on
    it (estimates agree with the last trusted release's; band still covers) and, if it fails, rolls the champion back
    to that release by itself and pushes the event. A release without a check set is checked on the one the trusted
    release carries; with neither, it is recorded as unchecked and pushed for a person to review, never guessed."""
    from pm import release
    key = (str(registry.STORE), subset)
    record = {"fleet": subset, "from": old_version, "to": new_version, "at": datetime.now().isoformat(timespec="seconds")}

    def unchecked(reason, **more):
        tag_check(subset, new_version, "unchecked")
        record.update(more, result=f"unchecked: {reason}")
        notify("model.unchecked", {"wo_id": f"fleet-{subset} v{new_version}", "severity": "MODEL", **record})
        _release_checks.append(record)

    engines = getattr(new, "check_engines", None)
    if engines is None:
        engines = getattr(old, "check_engines", None)
        record["check_set"] = "the replaced release's"
    if engines is None:
        return unchecked("neither release carries a check set")
    try:
        check = release.release_check(new, old, engines)
    except Exception as err:
        try:  # whose fault? the replaced release must still score the same engines before the new one is blamed
            release.served_predictions(old, engines)
        except Exception:
            return unchecked("the check itself could not run", error=str(err)[:300])
        check = {"passed": False, "error": str(err)[:300]}  # a release that cannot score the check set is broken
    if check.get("near_failure_cycles") == 0:  # no evidence either way: never a pass, never a reason to withdraw
        return unchecked("the replaced release sees no near-failure cycles in the check set", **check)
    record = {**record, "result": "passed" if check["passed"] else "failed", **check}
    tag_check(subset, new_version, record["result"])
    if check["passed"]:
        _trusted.setdefault(subset, set()).add(new_version)
        if _served.get(subset, (None, None))[1] == new_version:  # a later release may already be in service
            _baseline[key] = (new, new_version)
        _release_checks.append(record)
        return
    _refused.setdefault(key, set()).add(new_version)  # from now on this service answers with the trusted release
    with _model_lock:
        if _served.get(subset, (None, None))[1] == new_version:
            _served[subset] = (old, old_version)
    wo = {"wo_id": f"fleet-{subset} v{new_version}", "severity": "MODEL"}
    attempt = 0
    while True:
        try:
            registry.rollback(registry.setup("teliport-pm"), f"fleet-{subset}",
                              "the service's post-promotion check failed", expect=new_version, to=old_version)
            record["rolled_back_to"] = old_version
            _trusted.setdefault(subset, set()).add(old_version)  # never judged against the release it replaces
            notify("model.rolled_back", {**wo, **record})
            break
        except ValueError as err:  # the champion has moved on: nothing to undo
            record["superseded"] = str(err)
            tag_check(subset, new_version, "failed")
            break
        except Exception as err:  # registry unreachable: the trusted release serves meanwhile; keep trying
            if attempt == 0:
                notify("model.rollback_failed", {**wo, **record, "rollback_error": str(err)[:300]})
            attempt += 1
            time.sleep(min(30.0, 0.5 * 2 ** min(attempt, 6)))
        if str(registry.STORE) != key[0]:  # the process was pointed at another registry
            return
    _aliases.pop((key[0], subset, "champion"), None)  # re-read: the alias has moved
    _release_checks.append(record)
    time.sleep(ALIAS_TTL)  # nobody can still hold the old alias: from here a deliberate new promotion is judged afresh
    _refused[key].discard(new_version)


def fleet_names():
    """The C-MAPSS fleets plus every fleet onboarded since (any registered fleet-<name> model), re-read from
    the registry every ALIAS_TTL seconds rather than on every reading."""
    store = str(registry.STORE)
    if store not in _clients:
        _clients[store] = registry.setup("teliport-pm")
    names, checked = _fleets.get(store, (None, float("-inf")))
    if time.monotonic() - checked >= ALIAS_TTL:
        try:
            onboarded = [m.name[len("fleet-"):] for m in _clients[store].search_registered_models("name LIKE 'fleet-%'")]
        except Exception as err:  # registry outage: the fleets known so far
            registry_unreachable("*", err)
            onboarded = names or []
        names = list(dict.fromkeys([*SUBSETS, *sorted(onboarded)]))
        _fleets[store] = (names, time.monotonic())
    return names


def check_fleet(subset):
    if not subset.isalnum() or subset not in fleet_names():
        raise HTTPException(404, f"unknown fleet {subset}; one of {', '.join(fleet_names())}")


def artifacts_of(subset):
    """Where a fleet's pipeline results live: artifacts/ for C-MAPSS, artifacts/fleets/<name>/ once onboarded."""
    return ARTIFACTS if subset in SUBSETS else ARTIFACTS / "fleets" / subset


_stores = {}  # store file -> its content: the file is read once and then only written, so a reader never meets a writer


def read_store(path):
    with _store_lock:
        if path not in _stores:
            _stores[path] = json.loads(path.read_text()) if path.exists() else {}
        return dict(_stores[path])


def closures():
    return read_store(CLOSURES)


def acknowledgements():
    return read_store(CLOSURES.with_name("acknowledgements.json"))


def telemetry():
    """The store of every accepted reading, beside the closures (so CMMS_STORE moves both): one connection per
    store, shared by the request threads under a lock."""
    path = CLOSURES.with_name("telemetry.db")
    if path not in _db:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")  # with synchronous=NORMAL: survives a crash of the service
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("CREATE TABLE IF NOT EXISTS readings (fleet TEXT, unit INTEGER, life INTEGER, cycle INTEGER, "
                    "reading TEXT, PRIMARY KEY (fleet, unit, life, cycle))")
        con.execute("CREATE TABLE IF NOT EXISTS orders (wo_id TEXT PRIMARY KEY, work_order TEXT)")
        con.execute("CREATE TABLE IF NOT EXISTS shadow (fleet TEXT, unit INTEGER, life INTEGER, cycle INTEGER, "
                    "champion TEXT, challenger TEXT, champion_rul REAL, challenger_rul REAL, champion_level TEXT, "
                    "challenger_level TEXT)")
        _db[path] = con
    return _db[path]


def record(subset, unit, life, reading):
    with _db_lock, telemetry() as con:  # commits on leaving
        con.execute("INSERT INTO readings VALUES (?, ?, ?, ?, ?)",
                    (subset, unit, life, reading["cycle"], json.dumps(reading)))


def save_order(order):
    with _db_lock, telemetry() as con:
        con.execute("INSERT OR REPLACE INTO orders VALUES (?, ?)", (order["wo_id"], json.dumps(order)))


REOPEN_SUFFIXES = ("", "-R", "-R2", "-R3", "-R4")


def reraise(nff, order, state):
    """After a no-fault-found closure (or a rejected approval) the order stays muted, unless the engine gets worse:
    a higher severity, or a cautious failure estimate that has since fallen to half of what it was at the closure and at
    least 10 cycles lower, or to zero. An engine is never silenced for the rest of its life (up to four re-raises per life;
    a fifth no-fault-found closure is final and stays in the closure record)."""
    if LEVELS.index(order["severity"]) > LEVELS.index(nff["severity"]):
        return True
    band, lo_then = state.get("rul_interval_90"), nff.get("rul_lower_at_closure")
    if band is None or band[0] is None or lo_then is None:
        return False
    return band[0] <= min(lo_then / 2, max(lo_then - 10, 0)) or band[0] <= 0


def live_order(subset, unit, life, state, version):
    """The streamed engine's work order with its fleet-wide id, or None. After a no-fault-found closure the order
    stays muted; if the engine then gets worse it is raised again as <id>-R (then -R2, ...)."""
    order = state["work_order"]
    if not order:
        return None
    base, closed = f"WO-{subset}-{unit:03d}-L{life}", closures()
    for suffix in REOPEN_SUFFIXES:
        wo_id = base + suffix
        nff = closed.get(wo_id)
        if not (nff and nff.get("outcome") == "no_fault_found" and reraise(nff, order, state)):
            break
    return {**order, "wo_id": wo_id, "fleet": subset, "life": life, "registry_version": version,
            "rul_drivers": state["rul_drivers"]}


def carry_forward(before, order, cycle):
    """An open order continues across a model switch (promotion, rollback, restart on another champion), where the
    engine's history is re-scored by the newly served model. The re-scored call updates the estimate, but it never
    lowers the severity (only a person does that, by closing the order), a CRITICAL deadline never moves later, and
    the order keeps its opening cycle and the version that opened it. The switch is written into its history."""
    if before is None:
        return {**order, "opened_by_version": order["registry_version"]}
    out = {**order, "opened_cycle": before["opened_cycle"],
           "opened_by_version": before.get("opened_by_version", before.get("registry_version"))}
    history = [tuple(h) for h in before.get("history", [])]
    if before.get("registry_version") != order["registry_version"]:
        history.append((int(cycle), "MODEL", f"v{before.get('registry_version')} -> v{order['registry_version']}"))
    history += [tuple(h) for h in order.get("history", []) if tuple(h) not in history and h[0] >= cycle]
    out["history"] = history
    if LEVELS.index(order["severity"]) < LEVELS.index(before["severity"]):
        for key in ("severity", "priority", "action", "rule", "problem", "required_by_cycle", "due_in_cycles",
                    "approval_required"):
            out[key] = before.get(key)
    elif before.get("approval_required") and (not order.get("approval_required") or (
            order["severity"] == before["severity"] and order["approval_required"][:2] == before["approval_required"][:2])):
        # a hold survives a model that is surer of itself, and the same question is not asked twice: only a higher
        # severity or a different reason asks the engineer again
        out["approval_required"], out["approval_severity"] = before["approval_required"], before.get("approval_severity", "")
    if order["severity"] == before["severity"] == "CRITICAL":
        out["required_by_cycle"] = min(before["required_by_cycle"], order["required_by_cycle"])
    if out["severity"] == "CRITICAL" and out.get("required_by_cycle") is not None:
        out["overdue_by"] = max(0, int(cycle) - int(out["required_by_cycle"]))
    return out


def life_over(subset, unit, life, closed):
    """A life ends when a technician closes one of its orders as repaired."""
    base = f"WO-{subset}-{unit:03d}-L{life}"
    return any(closed.get(base + s, {}).get("outcome", "repaired") == "repaired" for s in REOPEN_SUFFIXES if base + s in closed)


def restore():
    """After a restart: replay every stored life of every streamed engine on its fleet's champion, so engines,
    work orders and lives continue where they were. A life whose work order a technician closed is over; the
    engine waits for the first reading of its next life."""
    with _db_lock:
        rows = telemetry().execute("SELECT fleet, unit, life, reading FROM readings "
                                   "ORDER BY fleet, unit, life, cycle").fetchall()
        stored = telemetry().execute("SELECT work_order FROM orders ORDER BY rowid").fetchall()
    for (order,) in stored:  # the orders exactly as they stood, including closed and muted ones
        order = json.loads(order)
        _live_orders[order["wo_id"]] = order
    lives = {}
    for subset, unit, life, reading in rows:
        lives.setdefault((subset, unit), {}).setdefault(life, []).append(json.loads(reading))
    closed = closures()
    for (subset, unit), by_life in lives.items():
        try:
            fleet, version = fleet_model(subset)
        except HTTPException as err:
            if err.status_code != 404:  # registry unreachable: fail the start loudly rather than forget live engines
                raise
            continue  # the fleet is no longer deployed: keep its readings, serve nothing for it
        for life, history in sorted(by_life.items()):
            stream = EngineStream(fleet, unit)
            state = stream.replay(history)
            order = live_order(subset, unit, life, state, version)
            if order:  # a store written before orders were kept: rebuild the order from the replay
                state["work_order"] = with_status(_live_orders.setdefault(order["wo_id"], order))
            _live[(subset, unit)] = {"life": life, "stream": stream, "state": state}
        if life_over(subset, unit, life, closed):
            _live[(subset, unit)] = {"life": life + 1, "stream": None, "state": None}


def save_closure(wo, closure):
    """Close-out records carry the outcome and the severity at closure: the feedback a recalibration needs
    (confirmed failures and false alarms) and what a muted order is compared against."""
    with _store_lock:
        store = closures()
        band = wo.get("rul_interval_90")
        store[wo["wo_id"]] = {**closure.model_dump(), "severity": wo["severity"],
                              "rul_lower_at_closure": band[0] if band and band[0] is not None else None,
                              "closed_at": datetime.now().isoformat(timespec="seconds")}
        write_store(CLOSURES, store)


def write_store(path, store):
    """Write to a temporary file, then replace (a crash never leaves half a file); callers hold _store_lock. The copy in
    memory changes only once the file is written. On Windows another program holding the file (a virus scanner, a
    backup) refuses the replace for a moment, so it is retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2))
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)
    _stores[path] = dict(store)


def with_status(wo):
    closed, acked, approved = closures(), acknowledgements(), approvals()
    # an approval hold comes before ownership: an acknowledged order that escalates on an uncertain call
    # still waits for an engineer
    if wo["wo_id"] in closed:
        status = "closed"
    elif wo.get("approval_required") and approved.get(wo["wo_id"], {}).get("for", wo["approval_required"] if wo["wo_id"] in approved else None) != wo["approval_required"]:
        status = "awaiting approval"  # no decision yet, or the decision was for an earlier, less severe request
    else:
        status = "acknowledged" if wo["wo_id"] in acked else "open"
    overdue = status != "closed" and bool(wo.get("overdue_by"))
    return {**wo, "status": status, "overdue": overdue, "acknowledgement": acked.get(wo["wo_id"]),
            "closure": closed.get(wo["wo_id"]), "approval": approved.get(wo["wo_id"])}


SNAPSHOT = "SNAP-"  # prefix of the pipeline's own orders: closing one never touches the live engine of the same number


def snapshot_orders(subset):
    path = artifacts_of(subset) / f"work_orders_{subset}.json"
    if not path.exists():
        raise HTTPException(404, f"no work orders for {subset}; run the pipeline first")
    return [with_status({**wo, "wo_id": SNAPSHOT + wo["wo_id"]}) for wo in json.loads(path.read_text())]


def wanted(wo, status):
    """status filter: "open" means not yet closed (acknowledged orders included), or "closed", or "all"."""
    return status == "all" or (wo["status"] != "closed" if status == "open" else wo["status"] == status)


def find(wo_id):
    if wo_id in _live_orders:
        return with_status(_live_orders[wo_id])
    for subset in fleet_names():
        if (artifacts_of(subset) / f"work_orders_{subset}.json").exists():
            for wo in snapshot_orders(subset):
                if wo["wo_id"] == wo_id:
                    return wo
    raise HTTPException(404, f"work order {wo_id} not found")


def frame(readings):
    df = pd.DataFrame([r.model_dump() for r in readings])[["cycle", *SETTINGS, *SENSORS]]
    if df["cycle"].duplicated().any():
        raise HTTPException(422, "duplicate cycles in readings")
    return df


CODE_VERSION = registry.code_version()  # hash of the pipeline code this service runs


@app.get("/health")
def health():
    """Liveness plus provenance: the champion version per fleet, the code each served model was built from,
    and the code this service runs."""
    served = {s: champion_version(s) for s in fleet_names()}
    ages = {s: model_age(s) for s, v in served.items() if v}
    return {"status": "ok", "champion_versions": {s: v for s, v in served.items() if v},
            "served_models": {s: m.version for s, (m, _) in _served.items()},
            "serving_versions": {s: v for s, (_, v) in _served.items()}, "service_code_version": CODE_VERSION,
            "model_age": ages, "stale_models": sorted(s for s, a in ages.items() if a and a["stale"]),
            "live_engines": len(_live), "live_work_orders": len(_live_orders),
            "auth_required": bool(os.environ.get("TELIPORT_API_KEY")), "instance": os.environ.get("TELIPORT_INSTANCE", "")}


def model_age(subset):
    """Age of the fleet's champion and the confirmed failures (orders closed as repaired) since it was promoted;
    see registry.model_age for when it counts as stale."""
    store = str(registry.STORE)
    if store not in _clients:
        _clients[store] = registry.setup("teliport-pm")
    client = _clients[store]
    try:
        since = client.get_model_version_by_alias(f"fleet-{subset}", "champion").creation_timestamp
    except Exception:
        return None
    failures = sum(1 for wo_id, c in closures().items()
                   if c.get("outcome", "repaired") == "repaired" and wo_id.split("-")[1:2] == [subset]
                   and c.get("closed_at") and datetime.fromisoformat(c["closed_at"]).timestamp() * 1000 >= since)
    return registry.model_age(client, f"fleet-{subset}", confirmed_failures=failures)


@app.get("/fleets/{subset}/model-age")
def fleet_model_age(subset: str):
    """Whether the fleet's model in service is due for revalidation (age or new confirmed failures)."""
    age = model_age(subset)
    if age is None:
        raise HTTPException(404, f"no champion registered for {subset}")
    return age


@app.get("/fleets")
def fleets():
    out = {}
    for subset in fleet_names():
        path = artifacts_of(subset) / f"test_predictions_{subset}.csv"
        if path.exists():
            preds = pd.read_csv(path)
            out[subset] = {"engines": len(preds), "levels": preds["level"].value_counts().to_dict(),
                           "open_work_orders": sum(wo["status"] != "closed" for wo in snapshot_orders(subset))}
    return out


@app.get("/fleets/{subset}/work-orders")
def list_work_orders(subset: str, severity: str | None = None, status: str = "open"):
    """Work orders on the official test fleet as the latest pipeline run left it."""
    check_fleet(subset)
    return [wo for wo in snapshot_orders(subset) if (severity is None or wo["severity"] == severity.upper())
            and wanted(wo, status)]


@app.get("/work-orders/{wo_id}")
def get_work_order(wo_id: str):
    return find(wo_id)


@app.post("/work-orders/{wo_id}/acknowledge")
def acknowledge_work_order(wo_id: str, ack: Acknowledgement):
    """A technician takes the order: it stays open for the agent (it can still escalate) but is now owned."""
    with _store_lock:  # the status is read and the acknowledgement written together
        wo = find(wo_id)
        if wo["status"] == "awaiting approval":
            raise HTTPException(409, f"{wo_id} needs an engineer's approval first (POST /work-orders/{wo_id}/approve)")
        if wo["status"] != "open":
            raise HTTPException(409, f"{wo_id} is {wo['status']}")
        store = acknowledgements()
        if wo_id in store:
            raise HTTPException(409, f"{wo_id} is acknowledged")
        store[wo_id] = {**ack.model_dump(), "at": datetime.now().isoformat(timespec="seconds")}
        write_store(CLOSURES.with_name("acknowledgements.json"), store)
    taken = find(wo_id)
    notify("work_order.acknowledged", taken)
    return taken


class Approval(BaseModel):
    engineer: str = Field(min_length=1, max_length=120)
    decision: Literal["approve", "reject"] = "approve"
    note: str = Field("", max_length=2000)


def approvals():
    return read_store(CLOSURES.with_name("approvals.json"))


@app.post("/work-orders/{wo_id}/approve")
def approve_work_order(wo_id: str, approval: Approval):
    """An engineer decides an order the agent raised on an uncertain (E2) or contradicted (E1) call. Approved: it is
    executed like any other order. Rejected: it is closed as no fault found, so it stays muted unless the engine gets
    worse. Orders that need no approval are refused (409)."""
    with _store_lock:  # the status is read and the decision written together
        wo = find(wo_id)
        if not wo.get("approval_required"):
            raise HTTPException(409, f"{wo_id} does not need approval")
        store = approvals()
        if wo["status"] == "closed" or (wo_id in store and store[wo_id].get("for", wo["approval_required"]) == wo["approval_required"]):
            raise HTTPException(409, f"{wo_id} is already decided")
        store[wo_id] = {**approval.model_dump(), "for": wo["approval_required"],
                        "at": datetime.now().isoformat(timespec="seconds")}
        write_store(CLOSURES.with_name("approvals.json"), store)
    if approval.decision == "reject":
        return close_work_order(wo_id, Closure(technician=approval.engineer, outcome="no_fault_found",
                                               finding=approval.note or "rejected at approval", action_taken="none"))
    decided = find(wo_id)
    notify("work_order.approved", decided)
    return decided


@app.post("/work-orders/{wo_id}/close")
def close_work_order(wo_id: str, closure: Closure):
    """A technician closes the order with an outcome code. "repaired" marks a streamed engine serviced: its
    next readings start a new life with a fresh history, as after an overhaul. "no_fault_found" leaves the
    engine in service and monitored; its order stays muted unless the engine gets worse."""
    wo = find(wo_id)
    if wo_id not in _live_orders:
        return _close(wo_id, closure)
    with engine_lock(wo["fleet"], wo["unit"]):  # never between a reading's scoring and its storing
        return _close(wo_id, closure)


def _close(wo_id, closure):
    with _store_lock:  # status read and closure written together: a concurrent approve or close cannot interleave
        wo = find(wo_id)
        if wo["status"] == "closed":
            raise HTTPException(409, f"{wo_id} is already closed")
        if wo["status"] == "awaiting approval":  # an uncertain call is decided by an engineer, never closed around them
            raise HTTPException(409, f"{wo_id} needs an engineer's decision first (POST /work-orders/{wo_id}/approve)")
        save_closure(wo, closure)
    if wo_id in _live_orders and closure.outcome == "repaired":
        engine = _live.get((wo["fleet"], wo["unit"]))
        if engine and engine["life"] == wo.get("life", engine["life"]):  # an order of an earlier life ends nothing
            engine.update(life=engine["life"] + 1, stream=None, state=None, shadow=None)
    closed = find(wo_id)
    notify("work_order.closed", closed)
    return closed


@app.post("/fleets/{subset}/assess")
def assess(subset: str, engine: Engine):
    """Triage one engine from its full history, without storing anything."""
    fleet, _ = fleet_model(subset)
    return fleet.assess(frame(engine.readings), unit=engine.unit)


_engine_locks, _engine_locks_guard = {}, threading.Lock()


def engine_lock(subset, unit):
    with _engine_locks_guard:
        return _engine_locks.setdefault((subset, unit), threading.Lock())


@app.post("/fleets/{subset}/engines/{unit}/readings")
def stream_reading(subset: str, unit: int, reading: Reading):
    """The telematics path: one new cycle for one engine. The agent triages the new cycle in the context of
    the engine's whole current life and opens or escalates its work order automatically. Readings of one engine
    are processed one at a time, so two requests can never interleave on the same history."""
    if not 1 <= unit <= MAX_UNIT:
        raise HTTPException(422, f"engine id must be 1-{MAX_UNIT}")
    check_fleet(subset)  # before any per-engine state is created
    if (subset, unit) not in _live and len(_live) >= MAX_LIVE_ENGINES:
        raise HTTPException(429, f"this instance already tracks {MAX_LIVE_ENGINES} engines; add an instance")
    with engine_lock(subset, unit):
        return _stream_reading(subset, unit, reading)


def _stream_reading(subset, unit, reading):
    fleet, version = fleet_model(subset)
    if reading.cycle > MAX_CYCLES_PER_LIFE:  # refused before any engine state is created
        raise HTTPException(422, f"cycle {reading.cycle} is beyond one life ({MAX_CYCLES_PER_LIFE}); close the order and start a new life")
    engine = _live.setdefault((subset, unit), {"life": 1, "stream": None, "state": None})
    stream = engine["stream"]
    if stream is None and engine["life"] > 1 and reading.cycle != 1:
        # after a repair the engine's age restarts: engine age is a model input, so a cumulative counter would make a
        # freshly overhauled engine look old (rebase the telematics counter to the start of the life)
        raise HTTPException(409, f"engine {unit} starts life {engine['life']} after a repair: its first reading must be cycle 1")
    if stream and reading.cycle != stream.rows[-1]["cycle"] + 1:
        raise HTTPException(409, f"expected cycle {stream.rows[-1]['cycle'] + 1} for engine {unit}, got {reading.cycle}")
    if stream is None or stream.fleet is not fleet:  # new life, or a new champion: rebuild on the served model
        history = stream.rows if stream else []
        stream = engine["stream"] = EngineStream(fleet, unit)
        stream.replay(history)
    state = stream.add(reading.model_dump())
    try:
        record(subset, unit, engine["life"], reading.model_dump())
    except Exception:  # not stored, so not taken: forget the cycle (agent state included), so it can be sent again
        history = stream.rows[:-1]
        engine["stream"] = EngineStream(fleet, unit)
        engine["stream"].replay(history)
        raise
    order = live_order(subset, unit, engine["life"], state, version)
    if not order:  # the current call raises nothing, but an order of this life may still be open: it stays open
        base = f"WO-{subset}-{unit:03d}-L{engine['life']}"
        prior = next((_live_orders[base + s] for s in reversed(REOPEN_SUFFIXES) if base + s in _live_orders), None)
        if prior and prior["wo_id"] not in closures():
            order = {**prior, "registry_version": version, "history": [], "rul_estimate": state["rul_estimate"],
                     "rul_interval_90": state["rul_interval_90"], "health_score": state.get("health_score", prior.get("health_score")),
                     "due_in_cycles": max(0, int(prior["required_by_cycle"]) - int(reading.cycle))}
    if order and order["wo_id"] in closures():  # closed as no fault found: muted, kept as it was closed
        state["work_order"] = with_status(_live_orders.get(order["wo_id"], order))
    elif order:
        before = _live_orders.get(order["wo_id"])
        order = carry_forward(before, order, reading.cycle)
        save_order(order)  # first: an order that could not be stored is opened (and pushed) again by the next reading
        _live_orders[order["wo_id"]] = order
        state["work_order"] = with_status(order)
        if before is None:
            notify("work_order.opened", state["work_order"])
        elif LEVELS.index(order["severity"]) > LEVELS.index(before["severity"]):
            notify("work_order.escalated", state["work_order"])
        push_safety_events(state["work_order"], reading.cycle)
    engine["state"] = state
    shadow_score(subset, unit, engine, reading.model_dump(), stream.rows[:-1], state, version)  # last: orders come first
    return {"unit": unit, "life": engine["life"], **state}


def push_safety_events(wo, cycle):
    """Pushed as they happen on the reading path, once each, so nobody has to be polling: an order left open past its
    hard deadline, and an uncertain call no engineer has decided within the approval window."""
    events = []
    if wo.get("overdue"):
        events.append(("work_order.overdue", wo["wo_id"], wo.get("required_by_cycle")))
    if wo.get("status") == "awaiting approval" and "cycle " in wo.get("approval_required", ""):
        asked = int(wo["approval_required"].rsplit("cycle ", 1)[-1].rstrip(")"))
        if int(cycle) - asked >= APPROVAL_SLA_CYCLES:
            events.append(("work_order.approval_overdue", wo["wo_id"], wo["approval_required"]))
    for key in events:
        with _store_lock:
            if key in _pushed:
                continue
            _pushed.add(key)
        notify(key[0], wo)


@app.get("/live/work-orders")
def live_work_orders(status: str = "open"):
    """Work orders raised from the stream, newest first: the technicians' queue."""
    orders = [with_status(wo) for wo in reversed(list(_live_orders.copy().values()))]
    return [wo for wo in orders if wanted(wo, status)]


@app.get("/fleets/{subset}/release-checks")
def release_checks(subset: str):
    """The service's own post-promotion checks for this fleet, newest first."""
    check_fleet(subset)
    return [r for r in reversed(_release_checks) if r["fleet"] == subset]


@app.get("/fleets/{subset}/shadow")
def shadow_report(subset: str):
    """Champion vs challenger on the same live readings, per challenger version scored in shadow."""
    check_fleet(subset)
    with _db_lock:
        rows = telemetry().execute("SELECT champion, challenger, champion_rul, challenger_rul, champion_level, "
                                   "challenger_level FROM shadow WHERE fleet = ?", (subset,)).fetchall()
    report = {}
    for champion, challenger, a, b, la, lb in rows:
        r = report.setdefault(challenger, {"champion": champion, "readings": 0, "diffs": [], "same_level": 0})
        r["readings"] += 1
        r["same_level"] += la == lb
        if a is not None and b is not None:
            r["diffs"].append(abs(a - b))
    return {v: {"champion": r["champion"], "readings": r["readings"],
                "mean_abs_rul_difference": round(sum(r["diffs"]) / len(r["diffs"]), 2) if r["diffs"] else None,
                "max_abs_rul_difference": round(max(r["diffs"]), 2) if r["diffs"] else None,
                "same_level_share": round(r["same_level"] / r["readings"], 3)} for v, r in report.items()}


@app.get("/live/reviews")
def review_queue():
    """The human review queue: every exception the agent refused to decide alone, newest first, with its
    reason code (E0 untrusted data, E1 conflicting signals, E2 band too wide, E3 model unavailable), plus every
    open work order past its deadline (OD) and every open order whose engine now reads healthier (RV)."""
    queue = [{"fleet": fleet, "unit": unit, "life": e["life"], "cycle": cycle, "code": reason[:2], "reason": reason,
              "suspect_sensors": e["stream"].suspects.get(cycle, []) if reason.startswith("E0") else []}
             for (fleet, unit), e in list(_live.items()) if e["stream"] for u, cycle, reason in list(e["stream"].agent.reviews)]
    for wo in (with_status(w) for w in list(_live_orders.values())):  # past its deadline and still open: a person must look now
        if wo["overdue"]:
            now = wo["required_by_cycle"] + wo["overdue_by"]
            queue.append({"fleet": wo["fleet"], "unit": wo["unit"], "life": None, "cycle": now, "code": "OD",
                          "reason": f"OVERDUE {wo['wo_id']} {wo['severity']}: required by cycle {wo['required_by_cycle']}, "
                                    f"{wo['overdue_by']} cycles late", "suspect_sensors": []})
        engine = _live.get((wo["fleet"], wo["unit"]))
        state = engine and engine["life"] == wo["life"] and engine["state"]
        if wo["status"] == "awaiting approval" and state:
            asked = int(wo["approval_required"].rsplit("cycle ", 1)[-1].rstrip(")")) if "cycle " in wo["approval_required"] else state["cycle"]
            if state["cycle"] - asked >= APPROVAL_SLA_CYCLES:  # nobody decided: the engine keeps running, so escalate
                queue.append({"fleet": wo["fleet"], "unit": wo["unit"], "life": wo["life"], "cycle": state["cycle"],
                              "code": "AP", "reason": f"APPROVAL WAITING {wo['wo_id']} {wo['severity']}: asked at cycle {asked}, "
                                                      f"{state['cycle'] - asked} cycles without a decision", "suspect_sensors": []})
        if (wo["status"] != "closed" and state and state.get("level") in LEVELS
                and LEVELS.index(state["level"]) < LEVELS.index(wo["severity"])):
            # the engine now reads healthier than its open order: never closed by the model, a person confirms
            queue.append({"fleet": wo["fleet"], "unit": wo["unit"], "life": wo["life"], "cycle": state["cycle"],
                          "code": "RV", "reason": f"RECOVERED {wo['wo_id']} {wo['severity']}: the engine now reads "
                                                  f"{state['level']}; confirm the order or close it as no fault found",
                          "suspect_sensors": []})
    return sorted(queue, key=lambda r: r["cycle"], reverse=True)


@app.get("/notifications")
def notifications(limit: int = 50):
    """Recent work-order events (opened, escalated, closed), newest first."""
    return list(reversed(_events))[:limit]


@app.get("/fleets/{subset}/live")
def live(subset: str):
    """Every streamed engine of the fleet as it stands now."""
    check_fleet(subset)
    return [{"unit": unit, "life": e["life"], "cycles": len(e["stream"].rows) if e["stream"] else 0,
             **({k: e["state"][k] for k in ("level", "rul_estimate", "rul_interval_90", "data_ok")} if e["state"] else {})}
            for (fleet, unit), e in sorted(_live.items()) if fleet == subset]
