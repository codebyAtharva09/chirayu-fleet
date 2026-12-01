"""Telematics simulator: streams engines of a test fleet to the maintenance API one cycle at a time, the way
a fleet gateway would, and prints every work order the agent raises. Optionally a technician closes each
CRITICAL order, which marks the engine serviced. The API stores every reading, so a second run resumes each
engine where the API's record of it ends, as a gateway does after a reconnect.

    uvicorn api:app --port 8000                          # in one terminal
    python fleet_sim.py --fleet FD001 --engines 5        # in another
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from pm.data import default_data_dir, load_subset

ROOT = Path(__file__).resolve().parent


HEADERS = {"Content-Type": "application/json"}


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), HEADERS)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        raise SystemExit(f"{url} -> {err.code}: {err.read().decode()}")


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    # 127.0.0.1, not "localhost": on Windows "localhost" tries IPv6 first and stalls about 2 s per request
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default=str(default_data_dir()))
    ap.add_argument("--fleet", default="FD001")
    ap.add_argument("--engines", type=int, default=5, help="how many test engines to stream")
    ap.add_argument("--rate", type=float, default=0.0, help="seconds between cycles (0 = as fast as possible)")
    ap.add_argument("--close-critical", action="store_true", help="a technician closes each CRITICAL order")
    ap.add_argument("--api-key", default=os.environ.get("TELIPORT_API_KEY"), help="if the API requires one")
    args = ap.parse_args()
    if args.api_key:
        HEADERS["X-API-Key"] = args.api_key

    _, test = load_subset(args.data, args.fleet)
    # the engines closest to failure at the end of their record, so the stream shows the agent at work
    last = test.groupby("unit").tail(1).sort_values("rul")
    units = last["unit"].head(args.engines).tolist()
    engines = {u: test[test["unit"] == u].drop(columns=["unit", "rul"]).to_dict("records") for u in units}
    start = {row["unit"]: row["cycles"] for row in get(f"{args.api}/fleets/{args.fleet}/live")}  # already received
    for unit, rows in engines.items():
        if start.get(unit, 0) >= len(rows):
            print(f"engine {unit}: all {len(rows)} cycles already streamed (the API keeps them across restarts; "
                  "stop it and delete cmms/telemetry.db to start over)")
        elif start.get(unit):
            print(f"engine {unit}: resuming at cycle {rows[start[unit]]['cycle']}")
    print(f"streaming {len(units)} {args.fleet} engines {units} to {args.api}")
    seen, t0, calls, serviced = {}, time.perf_counter(), 0, set()
    for i in range(max(len(rows) for rows in engines.values())):
        for unit, rows in engines.items():
            if i < start.get(unit, 0) or i >= len(rows) or unit in serviced:
                continue
            reading = {k: (None if v != v else v) for k, v in rows[i].items()}  # NaN -> missing
            state = post(f"{args.api}/fleets/{args.fleet}/engines/{unit}/readings", reading)
            calls += 1
            wo = state["work_order"]
            key = (wo["wo_id"], wo["severity"]) if wo else None
            if key and seen.get(unit) != key:
                seen[unit] = key
                print(f"cycle {state['cycle']:>3} engine {unit:>3}: {wo['severity']:<8} {wo['wo_id']} "
                      f"RUL {state['rul_estimate']} {state['rul_interval_90']} why {state['rul_drivers'][:2]} "
                      f"(model v{wo['registry_version']})")
                if args.close_critical and wo["severity"] == "CRITICAL" and wo.get("status") != "awaiting approval":
                    post(f"{args.api}/work-orders/{wo['wo_id']}/close",
                         {"technician": "fleet technician", "finding": f"{wo['suspected_fault']} degradation confirmed"})
                    serviced.add(unit)  # its recorded life ends here; a new life would start again at cycle 1
                    print(f"           technician closed {wo['wo_id']}: engine serviced and taken out of this replay")
            time.sleep(args.rate)
    elapsed = time.perf_counter() - t0
    if calls:
        print(f"\n{calls} readings in {elapsed:.1f} s ({1000 * elapsed / calls:.0f} ms per reading, round trip)")
    for row in get(f"{args.api}/fleets/{args.fleet}/live"):
        print(f"engine {row['unit']:>3}: life {row['life']}, {row['cycles']} cycles, {row.get('level', 'serviced')}")


if __name__ == "__main__":
    main()
