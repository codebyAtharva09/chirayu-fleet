"""Monitoring dashboard over the pipeline's artifacts: fleet status, the agent's work orders,
an engine replay and model health (accuracy, calibration, false alarms, drift and retraining).

    python run_experiments.py --data ../data/CMAPSS
    streamlit run dashboard.py
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
API = os.environ.get("TELIPORT_API", "http://127.0.0.1:8000")  # the running maintenance API (api.py)
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
ONBOARDED = sorted(p.parent.name for p in (ARTIFACTS / "fleets").glob("*/results.json"))  # added with onboard.py
LEVELS = ["NORMAL", "WATCH", "HIGH", "CRITICAL"]
COLORS = {"NORMAL": "#2E9E6E", "WATCH": "#0096D6", "HIGH": "#E9A21B", "CRITICAL": "#D7263D"}
TRUTH = "#8F9BAD"  # the true-RUL reference line: readable on light and dark themes

st.set_page_config(page_title="Self-Healing Fleet", layout="wide")


def art(subset):
    """Where a fleet's pipeline results live: artifacts/ for C-MAPSS, artifacts/fleets/<name>/ once onboarded."""
    return ARTIFACTS if subset in SUBSETS else ARTIFACTS / "fleets" / subset


@st.cache_data
def load_json(name, subset="FD001"):
    return json.loads((art(subset) / name).read_text())


@st.cache_data(ttl=30)
def registry_versions(name):
    """Versions of the registered fleet model, read live from the MLflow registry."""
    if not (ARTIFACTS.parent / "mlops" / "mlflow.db").exists():
        return None
    from pm import registry
    client = registry.setup("teliport-pm")
    aliases = {}
    for alias, version in client.get_registered_model(name).aliases.items():
        aliases.setdefault(str(version), []).append(alias)
    rows = [{"version": int(v.version), "aliases": ", ".join(aliases.get(str(v.version), [])),
             "role": v.tags.get("role", ""), "trained on": v.tags.get("trained_on", ""),
             "rolled back": v.tags.get("rolled_back", ""), "defect": v.tags.get("defect", "")}
            for v in client.search_model_versions(f"name='{name}'")]
    return pd.DataFrame(rows).sort_values("version", ascending=False)


@st.cache_data(ttl=30)
def deployed_models():
    """The version each fleet's API serves (registry alias 'champion'), read live from MLflow."""
    if not (ARTIFACTS.parent / "mlops" / "mlflow.db").exists():
        return None
    from pm import registry
    client = registry.setup("teliport-pm")
    rows = []
    for s in SUBSETS + ONBOARDED:
        version = registry.alias_version(client, f"fleet-{s}", "champion")
        if version:
            tags = client.get_model_version(f"fleet-{s}", version).tags
            age = registry.model_age(client, f"fleet-{s}")
            rows.append({"fleet": s, "model": f"fleet-{s}", "serving version": int(version),
                         "test RMSE": tags.get("test_rmse"), "code version": tags.get("code_version"),
                         "days in service": age["age_days"] if age else None,
                         "revalidation": ("DUE: " + "; ".join(age["reasons"])) if age and age["stale"] else "ok"})
    return pd.DataFrame(rows) if rows else None


@st.cache_data
def load_fleet(subset):
    return (pd.read_csv(art(subset) / f"test_predictions_{subset}.csv"),
            pd.DataFrame(load_json(f"work_orders_{subset}.json", subset)))


def mark(fig, events):
    """Vertical lines for (cycle, level, label) events, labels staggered so close events stay readable."""
    last = max(max(trace.x) for trace in fig.data)
    for i, (cycle, level, label) in enumerate(events):
        right = cycle > 0.8 * last  # near the right edge the label goes left of its line, clear of the legend
        fig.add_vline(x=cycle, line_color=COLORS[level])
        fig.add_annotation(x=cycle, y=1 - 0.09 * i, yref="paper", text=label, showarrow=False,
                           xanchor="right" if right else "left", xshift=-3 if right else 3,
                           font=dict(color=COLORS[level], size=12))


def paint(df, column):
    """Colour a table's severity column like the charts, one decimal for estimates."""
    return df.style.map(lambda v: f"color: {COLORS[v]}; font-weight: 600" if v in COLORS else "",
                        subset=[column]).format(precision=1)


def call_api(path, body=None):
    """GET (or POST with body) on the maintenance API; None when it is not running. A refused action (4xx, e.g. an
    order awaiting an engineer's approval) is shown to the user with the API's reason instead of failing silently."""
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TELIPORT_API_KEY"):
        headers["X-API-Key"] = os.environ["TELIPORT_API_KEY"]
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(API + path, data, headers), timeout=3) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        if body is not None:  # an action the user asked for: say why it was refused
            try:
                reason = json.loads(err.read()).get("detail", err.reason)
            except ValueError:
                reason = err.reason
            st.error(f"Refused ({err.code}): {reason}")
        return None
    except (OSError, ValueError):
        return None


@st.cache_data
def load_stream(subset):
    """The test fleet cycle by cycle, and how many engines sit at each level as the fleet ages."""
    stream = pd.read_csv(art(subset) / f"stream_{subset}.csv")
    code = stream.pivot(index="cycle", columns="unit", values="level").ffill()  # an engine keeps its last state
    timeline = pd.DataFrame({lvl: (code == lvl).sum(axis=1) for lvl in LEVELS})
    return stream, timeline


subset = st.sidebar.selectbox("Fleet", SUBSETS + ONBOARDED,
                              help="C-MAPSS FD001–FD004, then any machine type onboarded with onboard.py")
results = load_json("results.json", subset)
protocol = results["protocol"]
st.title("Self-Healing Fleet · predictive maintenance monitor")
st.caption(f"{subset} · run {results['created']} · {protocol['test_metric']} · {protocol['folds']}-fold CV grouped "
           "by machine")
preds, orders = load_fleet(subset)
live_tab, console_tab, fleet_tab, orders_tab, engine_tab, health_tab = st.tabs(
    ["Live replay", "Technician console", "Fleet", "Work orders", "Engine replay", "Model health"])

with console_tab:
    @st.fragment(run_every="2s")
    def console():
        health = call_api("/health")
        if health is None:
            st.info(f"The maintenance API is not running at {API}. Start it with `uvicorn api:app --port 8000`, "
                    "then stream engines with `python fleet_sim.py --engines 5`.")
            return
        queue, events = call_api("/live/work-orders") or [], call_api("/notifications?limit=12") or []
        reviews = call_api("/live/reviews") or []
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Live engines", health["live_engines"])
        c2.metric("Open work orders", len(queue))
        c3.metric("CRITICAL", sum(wo["severity"] == "CRITICAL" for wo in queue))
        c4.metric("Waiting for a human", len(reviews))
        st.caption("Serving model versions (MLflow champion): " +
                   ", ".join(f"{f} v{v}" for f, v in health["champion_versions"].items()))
        st.subheader("Open work orders (refreshes every 2 s)")
        if queue:
            st.dataframe(paint(pd.DataFrame([{
                "work order": wo["wo_id"], "severity": wo["severity"],
                "status": wo["status"],
                "engine": wo["unit"],
                "opened at cycle": wo["opened_cycle"],
                "required by cycle": (f"{wo.get('required_by_cycle')} (overdue {wo['overdue_by']})" if wo.get("overdue_by")
                                      else wo.get("required_by_cycle")),
                "RUL": wo["rul_estimate"],
                "90% band": (f"{wo['rul_interval_90'][0]:.0f}–{wo['rul_interval_90'][1]:.0f}"
                             if wo.get("rul_interval_90") and None not in wo["rul_interval_90"] else "model unavailable"),
                "why": ", ".join(f"{s} {v:+.0f}" for s, v in wo.get("rul_drivers") or []),
                "suspected fault": wo["suspected_fault"], "model": f"v{wo['registry_version']}"} for wo in queue]),
                "severity"), hide_index=True)
        else:
            st.write("No open work orders.")
        if reviews:
            st.subheader("Human review queue")
            st.caption("E0 untrusted data · E1 health alarm contradicts the RUL model · E2 band too wide for an "
                       "automatic call · E3 model unavailable · OD open past its deadline · RV engine now reads "
                       "healthier than its open order · AP uncertain call undecided for 5 cycles")
            queue_df = pd.DataFrame(reviews)
            queue_df["suspect sensors"] = queue_df.get("suspect_sensors", pd.Series([[]] * len(queue_df))).map(
                lambda s: ", ".join(s) if isinstance(s, list) else "")
            st.dataframe(queue_df[["fleet", "unit", "cycle", "code", "reason", "suspect sensors"]], hide_index=True)
        st.subheader("Alerts")
        for e in events:
            wo = e["work_order"]
            text = wo if isinstance(wo, str) else f"{wo['wo_id']} :{'red' if wo['severity'] == 'CRITICAL' else 'orange'}[{wo['severity']}]"
            st.write(f"`{e['at']}` **{e['event'].replace('work_order.', 'work order ')}** {text}")

    console()
    st.subheader("Act on a work order")
    open_ids = [wo["wo_id"] for wo in call_api("/live/work-orders") or []]
    actions = {"Close: repaired (engine serviced, starts a new life)": "repaired",
               "Close: no fault found (engine stays in service, order muted)": "no_fault_found",
               "Acknowledge (take ownership, keep it open)": "acknowledge",
               "Engineer: approve an uncertain call (E1/E2)": "approve",
               "Engineer: reject an uncertain call (closed as no fault found)": "reject"}
    with st.form("act"):
        wo_id = st.selectbox("Work order", open_ids, placeholder="none open")
        action = st.radio("Action", list(actions))
        technician = st.text_input("Technician or engineer")
        finding = st.text_input("Finding", placeholder="e.g. HPC blade erosion confirmed")
        if st.form_submit_button("Submit") and wo_id and technician:
            if actions[action] == "acknowledge":
                done = call_api(f"/work-orders/{wo_id}/acknowledge", {"technician": technician, "note": finding})
            elif actions[action] in ("approve", "reject"):
                done = call_api(f"/work-orders/{wo_id}/approve", {"engineer": technician, "decision": actions[action],
                                                                   "note": finding})
            elif finding:
                done = call_api(f"/work-orders/{wo_id}/close", {"technician": technician, "finding": finding,
                                                                 "outcome": actions[action]})
            else:
                done = None
                st.warning("A closure needs the finding.")
            if done:
                st.success(f"{wo_id}: {done['status']}" + (" — the engine's next readings start a new life."
                                                         if actions[action] == "repaired" else ""))

with live_tab:
    if (art(subset) / f"stream_{subset}.csv").exists():
        stream, timeline = load_stream(subset)
        last, code_units = int(stream["cycle"].max()), stream["unit"].unique()
        st.caption("Every test engine of the fleet starts at cycle 1 together and the agent triages it cycle by "
                   "cycle; an engine keeps its last known state after its record ends.")
        speed = st.select_slider("Cycles per second", [10, 20, 40, 80], value=40)
        play = st.button("▶ Play the fleet")
        clock_slot, chart_slot, table_slot = st.empty(), st.empty(), st.empty()

        def draw(t):
            now = stream[stream["cycle"] <= t].groupby("unit").tail(1)
            counts = timeline.loc[t]
            with clock_slot.container():
                cols = st.columns(len(LEVELS) + 1)
                cols[0].metric("Fleet age (cycles)", t)
                for col, level in zip(cols[1:], reversed(LEVELS)):
                    col.metric(level, int(counts[level]))
            order = list(reversed(LEVELS))  # stacked with CRITICAL at the bottom, NORMAL on top
            shown = timeline.loc[:t].reset_index().melt(id_vars="cycle", var_name="level", value_name="engines")
            chart = alt.Chart(shown.assign(rank=shown["level"].map(order.index))).mark_area().encode(
                x=alt.X("cycle:Q", title="fleet age (cycles)", scale=alt.Scale(domain=[1, last])),
                y=alt.Y("engines:Q", stack="zero", title="engines", scale=alt.Scale(domain=[0, len(code_units)])),
                color=alt.Color("level:N", scale=alt.Scale(domain=order, range=[COLORS[l] for l in order]),
                                legend=alt.Legend(orient="top", title=None)),
                order=alt.Order("rank:Q"), tooltip=["cycle", "level", "engines"]).properties(height=330)
            chart_slot.altair_chart(chart)
            urgent = now[now["level"].isin(["HIGH", "CRITICAL"])].sort_values("lo90")
            table_slot.dataframe(paint(urgent[["unit", "cycle", "level", "pred", "lo90", "hi90"]].rename(columns={
                "unit": "engine", "pred": "RUL", "lo90": "lower bound", "hi90": "upper bound"}), "level"),
                hide_index=True)

        if play:
            for t in range(1, last + 1):
                draw(t)
                time.sleep(1 / speed)
        else:
            draw(st.slider("Fleet age (cycle)", 1, last, last))
    else:
        st.info("Run the pipeline to create the live stream.")

with fleet_tab:
    counts = preds["level"].value_counts().reindex(LEVELS, fill_value=0)
    for col, level in zip(st.columns(len(LEVELS)), LEVELS):
        col.metric(level, int(counts[level]))
    fig = go.Figure()
    for level in LEVELS:
        part = preds[preds["level"] == level]
        fig.add_trace(go.Scatter(
            x=part["true_rul"], y=part["pred"], mode="markers", name=level, marker=dict(color=COLORS[level]),
            error_y=dict(type="data", symmetric=False, array=part["hi90"] - part["pred"],
                         arrayminus=part["pred"] - part["lo90"], thickness=0.6, width=0)))
    top = max(float(preds["true_rul"].max()), protocol["rul_cap"])
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect", line=dict(color="gray", dash="dash")))
    fig.update_layout(height=430, xaxis_title="true RUL at the last test cycle", yaxis_title="predicted RUL (90% band)")
    st.plotly_chart(fig)
    st.caption("Each dot is one test engine as it stands today; colour is the agent's level.")
    st.dataframe(paint(preds.sort_values("lo90").rename(columns={
        "unit": "engine", "true_rul": "true RUL", "pred": "predicted RUL", "lo90": "lower bound (90%)",
        "hi90": "upper bound (90%)"}), "level"), hide_index=True)

with orders_tab:
    if orders.empty:
        st.info("No open work orders.")
    else:
        view = orders.assign(
            opened_cycle=orders["history"].map(lambda h: h[0][0]),
            rul_interval_90=orders["rul_interval_90"].map(lambda b: f"{b[0]:.0f}–{b[1]:.0f}"),
            top_sensors=orders["top_sensors"].map(", ".join),
            why=orders["rul_drivers"].map(lambda d: ", ".join(f"{s} {v:+.0f}" for s, v in d)))
        critical = int((view["severity"] == "CRITICAL").sum())
        st.subheader(f"{len(view)} open work orders · {critical} CRITICAL · one per engine")
        st.caption("why = sensors pulling the RUL estimate down the most, in cycles (LightGBM tree contributions)")
        cols = ["wo_id", "unit", "priority", "severity", "opened_cycle", "required_by_cycle", "due_in_cycles",
                "rul_estimate", "rul_interval_90", "why", "top_sensors", "suspected_fault", "action", "rule",
                "model_version"]
        st.dataframe(paint(view[[c for c in cols if c in view.columns]].rename(columns={
            "wo_id": "work order", "unit": "engine", "opened_cycle": "opened at cycle",
            "required_by_cycle": "required by cycle", "due_in_cycles": "due in (cycles)",
            "rul_estimate": "RUL", "rul_interval_90": "90% band", "top_sensors": "health monitor's top sensors",
            "suspected_fault": "suspected fault", "model_version": "model"}), "severity"), hide_index=True)
    drills = results["subsets"][subset].get("agent_drills")
    if drills:
        st.subheader(f"Agent drills on this fleet ({drills['cycles']} cycles each)")
        table = pd.DataFrame({"sensor-bus failure": drills["bus_failure"], "model outage": drills["model_outage"]})
        table = table.dropna(how="all").rename(index={
            "engines": "engines in the drill", "routed_to_human": "routed to a human",
            "never_downgraded": "never downgraded", "orders_from_untrusted_data": "work orders from untrusted data",
            "fallback_orders": "fixed-interval fallback orders"})
        st.dataframe(table.map(lambda v: "—" if pd.isna(v) else str(int(v))))
        st.caption("Bus failure: 60% of sensors blank on 5 engines. Outage: no model answer on 5 engines. The agent must "
                   "send both to a human, never act on untrusted input and never downgrade an engine.")

with engine_tab:
    if (art(subset) / f"stream_{subset}.csv").exists():
        stream, _ = load_stream(subset)
        units = sorted(int(u) for u in stream["unit"].unique())
        nearest = int(preds.sort_values("lo90")["unit"].iloc[0])  # the engine closest to failure by default
        word = "engine" if subset in SUBSETS else "machine"
        unit = st.selectbox(f"Test {word}", units, index=units.index(nearest), help=f"opens on the {word} closest to failure")
        e = stream[stream["unit"] == unit]
        st.caption(f"Test {word} #{unit} of {subset}, triaged cycle by cycle as its readings arrive. Its record ends "
                   "before failure; the true RUL comes from the answer file and is never shown to the models, "
                   f"whose estimates are capped at {protocol['rul_cap']} cycles (the training target).")
        fig = go.Figure([
            go.Scatter(x=e["cycle"], y=e["hi90"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=e["cycle"], y=e["lo90"], fill="tonexty", fillcolor="rgba(0,150,214,0.18)",
                       line=dict(width=0), name="90% band"),
            go.Scatter(x=e["cycle"], y=e["pred"], name="predicted RUL", line=dict(color="#0096D6", width=2)),
            go.Scatter(x=e["cycle"], y=e["true_rul"], name="true RUL", line=dict(color=TRUTH, dash="dash")),
        ])
        reached, events = 0, []  # the first persistent alarm, then the work order's opening and escalation
        for cycle, level in zip(e["cycle"], e["level"]):
            if LEVELS.index(level) > reached:
                events.append((cycle, level, level if level == "WATCH" else
                               ("ESCALATED " if reached >= 2 else "OPENED ") + level))
                reached = LEVELS.index(level)
        mark(fig, events)
        fig.update_layout(height=400, xaxis_title="cycle", yaxis_title="RUL (cycles)")
        st.plotly_chart(fig)
    if subset == "FD001":  # the full-life example is an FD001 engine
        ex = load_json("example_engine.json")
        st.subheader("A full life to failure")
        st.caption(f"Engine #{ex['unit']} (FD001 training engine) replayed cycle by cycle by models that never saw it in "
                   "training, with its work order as the agent opened and escalated it.")
        fig = go.Figure([
            go.Scatter(x=ex["cycle"], y=ex["hi90"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=ex["cycle"], y=ex["lo90"], fill="tonexty", fillcolor="rgba(0,150,214,0.18)", line=dict(width=0),
                       name="90% band"),
            go.Scatter(x=ex["cycle"], y=ex["pred"], name="predicted RUL", line=dict(color="#0096D6", width=2)),
            go.Scatter(x=ex["cycle"], y=ex["true_rul"], name="true RUL", line=dict(color=TRUTH, dash="dash")),
        ])
        mark(fig, [(cycle, severity, f"{event} {severity}") for cycle, event, severity in ex["work_order"]["history"]])
        fig.update_layout(height=430, xaxis_title="cycle", yaxis_title="RUL (cycles)")
        st.plotly_chart(fig)
        with st.expander("The work order as the agent wrote it"):
            st.json(ex["work_order"])

with health_tab:
    rows = []
    for s in results["subsets"]:
        r = results["subsets"][s]
        snap = r["test_fleet_snapshot"]
        rows.append({
            "fleet": s, "RMSE (truth capped at 125)": f"{r['test']['ens']['rmse']:.2f}",
            "RMSE, uncapped truth": f"{r['test']['ens']['rmse_uncapped_truth']:.1f}",
            "NASA score": f"{r['test']['ens']['nasa_score']:.0f}",
            "ridge baseline RMSE": f"{r['test']['ridge']['rmse']:.1f}" if "ridge" in r["test"] else "",
            "90% band coverage": f"{r['conformal']['coverage_test_last_cycle']:.0%}",
            "CRITICAL recall (true RUL ≤ 15)": f"{snap['true_rul_le_15_flagged_critical']}/{snap['true_rul_le_15']}",
            "CRITICAL precision (true RUL ≤ 30)": f"{snap['critical_precision_true_rul_le_30']:.0%}",
            "T² early false alarms": f"{r['health']['false_alarm_engines_first_50_cycles']:.1%}",
            "RMSE with 5% dropouts + spikes": f"{r['robustness']['rmse_corrupted']:.2f}"})
    st.subheader("Accuracy and alarms on the held-out test " + ("engines" if subset in SUBSETS else "machines"))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if (art(subset) / "analysis.json").exists():
        A = load_json("analysis.json", subset)
        if all(k in A["subsets"][s] for s in results["subsets"] for k in ("seed_spread", "control")):
            st.subheader("Results integrity")
            st.dataframe(pd.DataFrame([{
                "fleet": s, "test RMSE (deployed blend)": f"{results['subsets'][s]['test']['ens']['rmse']:.2f}",
                "out-of-fold RMSE (every training cycle)": f"{results['subsets'][s]['oof']['rmse']:.2f}",
                f"LightGBM over {len(A['seeds'])} seeds": "{:.2f} ± {:.2f}".format(
                    A["subsets"][s]["seed_spread"]["mean"], A["subsets"][s]["seed_spread"]["std"]),
                "without engine age": f"{A['subsets'][s]['variants']['no engine age (cycle count)']['rmse']:.2f}",
                "shuffled targets (control)": f"{A['subsets'][s]['control']['rmse']:.1f}"} for s in results["subsets"]]),
                hide_index=True)
            st.caption("Preprocessing, blend weight and band are fit on training engines only; the test answers are "
                       "used once, to score. Engine age (cycles run) is an input any fleet knows; the column without "
                       "it shows its share. The shuffled-target control must be far worse.")
    alarms = {s: r["alarm_management"] for s, r in results["subsets"].items() if "alarm_management" in r}
    if alarms:
        st.subheader("Alarm management (full-life replay of every training engine)")
        st.dataframe(pd.DataFrame([{
            "fleet": s, "notifications per engine life": round(a["notifications_per_engine_life"], 1),
            "level changes asked → raised": f"{a['level_changes_raw_rules']} → {a['level_changes_raised']}",
            "chatter removed": f"{a['chatter_suppressed_share']:.0%}",
            "T² alarm flips raw → with on-delay": f"{a['t2_alarm_flips_raw']} → {a['t2_alarm_flips_with_on_delay']}"}
            for s, a in alarms.items()]), hide_index=True)
    deployed = deployed_models()
    if deployed is not None:
        st.subheader("Deployed fleet models (served by the API)")
        due = deployed[deployed["revalidation"] != "ok"]
        if len(due):
            st.warning("Model due for revalidation: " + ", ".join(due["fleet"]) + " — run retrain.py to re-gate it on "
                       "the latest failures.")
        st.dataframe(deployed, hide_index=True)
    cost = results.get("policy_cost")
    if cost:
        st.subheader("Maintenance cost per 1,000 cycles (out-of-fold replay of every training engine)")
        ratio = st.select_slider("An in-service failure costs this many planned shop visits", list(cost["by_ratio"]),
                                 value=str(cost.get("assumed_ratio", 10)))
        row = cost["by_ratio"][ratio]
        curves = pd.DataFrame({"act on the 90% band's lower bound": row["lower_bound"]["curve"],
                               "act on the point estimate": row["point_estimate"]["curve"]})
        curves.index = curves.index.astype(int)
        curves = curves.sort_index()
        fig = go.Figure([go.Scatter(x=curves.index, y=curves[c], name=c, mode="lines+markers",
                                    line=dict(color=color, width=2.5 if i == 0 else 1.5))
                         for i, (c, color) in enumerate(zip(curves, ["#0096D6", "#E9A21B"]))])
        fig.add_hline(y=row["fixed_interval"], line_dash="dash", line_color=TRUTH,
                      annotation_text=f"fixed-interval servicing {row['fixed_interval']:.2f}")
        best = row["lower_bound"]
        fig.add_trace(go.Scatter(x=[int(best["best_threshold"])], y=[best["best_cost"]], mode="markers",
                                 marker=dict(size=13, color="#2E9E6E", symbol="star"),
                                 name=f"cost-optimal: {best['best_threshold']} cycles, {best['best_cost']:.2f}"))
        fig.update_layout(height=380, xaxis_title="CRITICAL threshold (cycles)", yaxis_title="cost per 1,000 cycles",
                          yaxis_range=[0, min(float(curves.max().max()), 4 * row["fixed_interval"])],
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig)
    served_path = art(subset) / "served_retrain.json"
    if subset == "FD001" and served_path.exists():
        sr = json.loads(served_path.read_text())
        st.subheader("Self-healing on the served model: drift → retrain → gate → release check → promote")
        d, g, lf, ct = sr["drift"], sr["gate"], sr["label_free_check"], sr["test_confirmation_after_decision"]["FD003_test"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Features drifted (PSI > 0.2)", f"{d['psi_over_0.2_share']:.0%}")
        c2.metric("Error on the new fleet", f"×{d['error_ratio']:.2f}", help="vs the served model's own out-of-fold error")
        c3.metric("Release check", "passed" if lf["passed"] else "held",
                  help=f"estimates agree on {1 - lf['critical_call_disagreement']:.0%}; band covers "
                       f"{lf['calibration']['band_coverage']:.0%} of engines with recorded failures")
        c4.metric("Decision", "promoted" if sr["promoted"] else "champion kept")
        st.dataframe(pd.DataFrame({
            "champion (fleet-FD001)": [f"{g['FD003_held_out']['champion']:.1f}", f"{g['FD001_guard']['champion_out_of_fold']:.1f}"],
            "retrained on FD001 + FD003": [f"{g['FD003_held_out']['challenger']:.1f}", f"{g['FD001_guard']['challenger']:.1f}"]},
            index=["RMSE, unseen engines of the new fleet (FD003)", "RMSE, the same 20 unseen FD001 engines"]))
        drills = sr["release_drills"]
        st.markdown(f"**After every decision (NASA test set):** FD003 RMSE {ct['champion']['rmse']:.1f} → "
                    f"{ct['in_service']['rmse']:.1f}; near-failure engines called CRITICAL "
                    f"{ct['champion']['near_failure_flagged_critical']} → {ct['in_service']['near_failure_flagged_critical']} "
                    f"of {ct['in_service']['near_failure']}.\n\n"
                    f"**Release drills:** {sum(v['blocked_before_promotion'] for v in drills.values())} of {len(drills)} "
                    f"defects blocked before promotion; a broken release forced live was rolled back by the service itself in "
                    f"{sr['forced_drill']['seconds_to_rollback']:.0f} s.\n\n"
                    f"**Orders name the new fault:** {sr['suspected_fault_on_orders']['in_service_agrees']} of "
                    f"{sr['suspected_fault_on_orders']['engines']} near-failure FD003 engines agree with an independent "
                    "fingerprint (served_retrain.py).")
    drift = results.get("drift_demo")
    if drift:
        st.subheader("The same loop on a lighter stand-in model (rul-fleet, quick check in every pipeline run)")
        trig = drift["trigger"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Features drifted (PSI > 0.2)", f"{trig['drifted_feature_share']:.0%}",
                  help=f"retrain at {trig['thresholds']['drifted_feature_share']:.0%}")
        c2.metric("Error on new fleet vs own", f"×{trig['error_ratio']:.2f}",
                  help=f"retrain at ×{trig['thresholds']['error_ratio']}")
        c3.metric("Decision", "promoted" if drift["promoted"] else "champion kept")
        if "gate" in drift:
            st.caption("Gate scored on training engines held out of both models; NASA test sets only confirm afterwards.")
            gate = pd.DataFrame(drift["gate"]).T.round(2)
            gate.index = [f"RMSE on held-out {i.split('_')[0]} engines" for i in gate.index]
            st.dataframe(gate)
        psi = pd.Series(drift["top_drifted"]).sort_values()
        fig = go.Figure(go.Bar(x=psi.values, y=psi.index, orientation="h", marker_color="#0096D6"))
        fig.add_vline(x=0.2, line_dash="dash", line_color="#D7263D", annotation_text="drift threshold (PSI 0.2)")
        fig.update_layout(height=60 + 34 * len(psi), margin=dict(t=30), title="Most drifted features (PSI)",
                          xaxis_title="population stability index")
        st.plotly_chart(fig)
        post, drill = drift.get("post_deployment"), drift.get("release_drill")
        if post:
            st.markdown(f"**Canary check** on the next {drift['flow_engines']['incoming_post']} failures: "
                        f"new champion RMSE {post['new_champion']:.1f} vs replaced model {post['previous']:.1f} → "
                        f"{'kept' if post['passed'] else 'rolled back'}.")
        if drill:
            st.markdown(f"**Release drill:** a model with misaligned feature columns was force-promoted: RMSE "
                        f"{drill['new_champion']:.1f} vs {drill['previous']:.1f} → "
                        f"{'caught and rolled back automatically' if drill['rolled_back'] else 'NOT caught'}.")
        tests, timing = drift.get("drift_tests"), drift.get("timings_seconds")
        if tests:
            st.markdown(f"**Second drift test:** Wasserstein distance above 0.1 reference spreads on "
                        f"{tests['wasserstein_over_0.1_share']:.0%} of features (PSI > 0.2 on "
                        f"{tests['psi_over_0.2_share']:.0%}); the RUL predictions themselves shifted by PSI "
                        f"{tests['prediction_psi']:.2f}.")
        if timing:
            st.markdown(f"**Timings:** trigger to new champion {timing['trigger_to_new_champion']:.0f} s (retraining "
                        f"included); bad release rolled back {timing['bad_release_to_rollback']:.1f} s after going live.")
        versions = registry_versions(drift.get("model", "rul-fleet"))
        if versions is not None:
            st.subheader("MLflow model registry (live)")
            st.dataframe(versions, hide_index=True)
            st.caption("Browse every run: mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db")
