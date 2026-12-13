import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { api, ApiError } from "./api";
import type { ApiOrder, Health, LiveEngine, ModelAge, Note, ReleaseCheck, Review, Shadow, StreamState } from "./api";

/* The live service: real NASA readings streamed into the running API, and the API's own answers. */

const FLEET = "FD001";
type Rows = Record<string, number[][]>;
interface Feed { columns: string[]; engines: Rows }

const lvl = (s?: string) => (s ?? "").toLowerCase();
const pad = (n: number) => String(n).padStart(3, "0");
const Badge = ({ children, tone = "neutral" }: { children: ReactNode; tone?: string }) => <span className={`badge badge-${tone}`}>{children}</span>;
const Panel = ({ title, sub, right, children, className = "" }: { title: string; sub?: string; right?: ReactNode; children: ReactNode; className?: string }) => (
  <section className={`panel ${className}`}>
    <div className="panel-heading"><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{right}</div>
    {children}
  </section>
);

export function useHealth() {
  const [health, setHealth] = useState<Health | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try { const h = await api.health(); if (!stop) { setHealth(h); setOnline(true); } }
      catch { if (!stop) setOnline(false); }
    };
    tick();
    const id = setInterval(tick, 4000);
    return () => { stop = true; clearInterval(id); };
  }, []);
  return { health, online };
}

export function Live({ online, health }: { online: boolean | null; health: Health | null }) {
  const [feed, setFeed] = useState<Feed | null>(null);
  const [selected, setSelected] = useState<number[]>([]);
  const [next, setNext] = useState<Record<number, number>>({});
  const [states, setStates] = useState<Record<number, StreamState>>({});
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [person, setPerson] = useState("Technician on duty");
  const [orders, setOrders] = useState<ApiOrder[]>([]);
  const [engines, setEngines] = useState<LiveEngine[]>([]);
  const [reviews, setReviews] = useState<Review[]>([]);
  const [notes, setNotes] = useState<Note[]>([]);
  const [age, setAge] = useState<ModelAge | null>(null);
  const [shadow, setShadow] = useState<Shadow>({});
  const [checks, setChecks] = useState<ReleaseCheck[]>([]);
  const runRef = useRef(false);
  const nextRef = useRef<Record<number, number>>({});

  useEffect(() => {
    fetch("./live_readings.json").then((r) => r.json()).then((f: Feed) => {
      setFeed(f);
      setSelected(Object.keys(f.engines).map(Number));
    }).catch(() => setError("live_readings.json could not be loaded"));
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [o, e, r, n] = await Promise.all([api.liveOrders(), api.live(FLEET), api.reviews(), api.notifications()]);
      setOrders(o); setEngines(e); setReviews(r); setNotes(n);
      const nx = { ...nextRef.current };
      for (const x of e) nx[x.unit] = x.cycles;  // cycles already taken in the engine's current life
      nextRef.current = nx; setNext(nx);
    } catch (err) { setError((err as Error).message); }
  }, []);

  const refreshModel = useCallback(async () => {
    try { setAge(await api.modelAge(FLEET)); } catch { setAge(null); }
    try { setShadow(await api.shadow(FLEET)); } catch { /* none yet */ }
    try { setChecks(await api.releaseChecks(FLEET)); } catch { /* none yet */ }
  }, []);

  useEffect(() => {
    if (!online) return;
    refresh(); refreshModel();
    const a = setInterval(refresh, 2500), b = setInterval(refreshModel, 15000);
    return () => { clearInterval(a); clearInterval(b); };
  }, [online, refresh, refreshModel]);

  /** Send the next real reading of every selected engine that still has data. */
  const step = useCallback(async () => {
    if (!feed) return false;
    let sent = 0;
    for (const unit of selected) {
      const rows = feed.engines[String(unit)];
      const i = nextRef.current[unit] ?? 0;
      if (!rows || i >= rows.length) continue;
      const reading = Object.fromEntries(feed.columns.map((c, k) => [c, rows[i][k]]));
      reading.cycle = i + 1;  // a life starts at cycle 1, also after a repair
      try {
        const s = await api.reading(FLEET, unit, reading);
        nextRef.current = { ...nextRef.current, [unit]: i + 1 };
        setStates((m) => ({ ...m, [unit]: s }));
        sent++;
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) { await refresh(); continue; }  // out of step: resync
        setError(`engine ${unit}: ${(err as Error).message}`);
        return false;
      }
    }
    setNext({ ...nextRef.current });
    return sent > 0;
  }, [feed, selected, refresh]);

  useEffect(() => {
    runRef.current = running;
    if (!running) return;
    let stop = false;
    (async () => {
      setBusy("Streaming (the first reading loads the model, about 15 s)");
      while (!stop && runRef.current) {
        const more = await step();
        if (!more) { setRunning(false); break; }
        await new Promise((r) => setTimeout(r, 60));
      }
      setBusy(""); refresh();
    })();
    return () => { stop = true; };
  }, [running, step, refresh]);

  const act = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label); setError("");
    try { await fn(); await refresh(); } catch (err) { setError((err as Error).message); }
    setBusy("");
  };

  /** A real E0: the next cycle of one engine arrives with most sensors missing. */
  const brokenReading = (unit: number) => act(`Sending a broken reading for engine ${unit}`, async () => {
    if (!feed) return;
    const rows = feed.engines[String(unit)]; const i = nextRef.current[unit] ?? 0;
    if (i >= rows.length) throw new Error(`engine ${unit} has no data left`);
    const reading: Record<string, number | null> = Object.fromEntries(feed.columns.map((c, k) => [c, rows[i][k]]));
    reading.cycle = i + 1;
    for (const s of ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17"]) reading[s] = null;
    const s = await api.reading(FLEET, unit, reading as Record<string, number>);
    nextRef.current = { ...nextRef.current, [unit]: i + 1 }; setNext({ ...nextRef.current });
    setStates((m) => ({ ...m, [unit]: s }));
  });

  if (online === false) return <OfflineHelp />;
  if (online === null || !feed) return <p className="empty">Connecting to the API…</p>;

  const units = Object.keys(feed.engines).map(Number);
  const total = units.reduce((a, u) => a + feed.engines[String(u)].length, 0);
  const done = units.reduce((a, u) => a + Math.min(next[u] ?? 0, feed.engines[String(u)].length), 0);
  const byUnit = new Map(engines.map((e) => [e.unit, e]));

  return <>
    <div className="page-heading">
      <div><div className="eyebrow">Live service · {FLEET}</div><h1>Live operations</h1>
        <p>Real NASA test readings streamed into the running API, one cycle at a time. Every level, order and review below is the service's own answer.</p></div>
      <div className="model-status"><i className="ok" /><span><b>API connected · {FLEET} champion v{health?.champion_versions?.[FLEET] ?? "?"}</b>
        <small>{health?.live_engines ?? 0} live engines · {health?.live_work_orders ?? 0} live orders{health?.stale_models?.length ? ` · stale: ${health.stale_models.join(", ")}` : ""}</small></span></div>
    </div>

    <section className="panel stream-panel">
      <div className="stream-bar">
        <button className="primary-button" onClick={() => setRunning(!running)} disabled={!selected.length || (!running && done >= total)}>{running ? "Pause stream" : done >= total ? "All readings sent" : done ? "Resume stream" : "Start streaming"}</button>
        <button className="ghost-button" onClick={() => act("Sending one cycle", async () => { await step(); })} disabled={running}>Send one cycle</button>
        <div className="progress"><span>{done} of {total} readings sent</span><i><u style={{ width: `${(done / total) * 100}%` }} /></i></div>
        <label className="person">Your name <input value={person} onChange={(e) => setPerson(e.target.value)} maxLength={120} /></label>
      </div>
      {(busy || error) && <div className={`status-line ${error ? "bad" : ""}`}>{error || busy}{error && <button onClick={() => setError("")}>Dismiss</button>}</div>}
      <div className="live-engines">
        {units.map((u) => {
          const s = states[u]; const e = byUnit.get(u); const rows = feed.engines[String(u)].length; const n = next[u] ?? 0;
          const level = s?.level ?? e?.level; const est = s?.rul_estimate ?? e?.rul_estimate; const band = s?.rul_interval_90 ?? e?.rul_interval_90;
          return (
            <div key={u} className={`live-engine ${lvl(level)}`}>
              <label><input type="checkbox" checked={selected.includes(u)} onChange={(ev) => setSelected((x) => ev.target.checked ? [...x, u] : x.filter((y) => y !== u))} /> E-{pad(u)}</label>
              <b>{level ?? "not started"}</b>
              <span>{est != null ? `${Math.round(est)} cycles left` : "no reading yet"}{band ? ` · ${Math.round(band[0])}–${Math.round(band[1])}` : ""}</span>
              <small>cycle {Math.min(n, rows)} of {rows}{e && e.life > 1 ? ` · life ${e.life}` : ""}{s?.data_ok === false ? " · untrusted data" : ""}</small>
              <button className="mini" onClick={() => brokenReading(u)} disabled={running || n >= rows} title="Send the next cycle with most sensors missing">Break sensors</button>
            </div>
          );
        })}
      </div>
    </section>

    <div className="live-grid">
      <Panel title="Work orders from the stream" sub="Opened and escalated by the agent. Actions go to the API, which enforces its own rules." right={<Badge>{orders.filter((o) => o.status !== "closed").length} open</Badge>}>
        <div className="live-orders">
          {orders.length === 0 && <p className="empty">No orders yet. Start streaming: orders open when an engine's lower edge reaches 40 cycles.</p>}
          {orders.map((o) => (
            <div key={o.wo_id} className={`live-order ${o.status === "closed" ? "closed" : ""}`}>
              <div><Badge tone={lvl(o.severity)}>{o.priority} {o.severity}</Badge> <b>{o.wo_id}</b> <Badge>{o.status}</Badge>{o.overdue && <Badge tone="critical">overdue</Badge>}</div>
              <p>{o.action} · due by cycle {o.required_by_cycle} · {o.suspected_fault} suspected · {o.top_sensors?.join(" ")}</p>
              {o.approval_required && o.status === "awaiting approval" && <p className="warn">Needs an engineer: {o.approval_required}</p>}
              {o.closure && <p className="fine">Closed by {o.closure.technician}: {o.closure.outcome.replace(/_/g, " ")}</p>}
              <div className="actions">
                {o.status === "awaiting approval" && <>
                  <button className="row-action" onClick={() => act("Approving", () => api.approve(o.wo_id, person, "approve"))}>Approve</button>
                  <button className="row-action ghost" onClick={() => act("Rejecting", () => api.approve(o.wo_id, person, "reject"))}>Reject</button></>}
                {o.status === "open" && <button className="row-action" onClick={() => act("Acknowledging", () => api.acknowledge(o.wo_id, person))}>Acknowledge</button>}
                {(o.status === "open" || o.status === "acknowledged") && <>
                  <button className="row-action" onClick={() => act("Closing as repaired", () => api.close(o.wo_id, person, "repaired", "Inspected from the Chirayu dashboard"))}>Close: repaired</button>
                  <button className="row-action ghost" onClick={() => act("Closing as no fault found", () => api.close(o.wo_id, person, "no_fault_found", "No fault found at inspection"))}>No fault found</button></>}
              </div>
            </div>
          ))}
        </div>
      </Panel>

      <div className="live-side">
        <Panel title="Review queue" sub="What the agent will not decide alone." right={<Badge>{reviews.length}</Badge>}>
          <div className="mini-list">
            {reviews.length === 0 && <p className="empty">Empty. Press "Break sensors" on an engine to see an E0.</p>}
            {reviews.slice(0, 8).map((r, i) => <div key={i}><Badge tone="primary">{r.code}</Badge> <span>E-{pad(r.unit)} · cycle {r.cycle}</span><p>{r.reason}</p></div>)}
          </div>
        </Panel>
        <Panel title="Events" sub="Order events pushed by the service, newest first.">
          <div className="mini-list">
            {notes.length === 0 && <p className="empty">No events yet.</p>}
            {notes.slice(0, 10).map((n, i) => <div key={i}><b>{String(n.event).replace("work_order.", "").replace("_", " ")}</b> <span>{n.work_order?.wo_id ?? ""}{n.work_order?.severity ? ` · ${n.work_order.severity}` : ""}</span>{n.at && <small> · {String(n.at).slice(11, 19)}</small>}</div>)}
          </div>
        </Panel>
        <Panel title="Model in service" sub="Read from the MLflow registry through the API.">
          <div className="mini-list">
            <div><span>Champion</span> <b>{FLEET} v{health?.champion_versions?.[FLEET] ?? "?"}</b></div>
            {age && <div><span>Age</span> <b>{age.age_days ?? "?"} days</b> · {age.stale ? <Badge tone="high">due for revalidation</Badge> : "within limits"}</div>}
            {Object.entries(shadow).map(([v, s]) => <div key={v}><span>Shadow v{v}</span> <b>{s.readings} readings</b> · same level {Math.round(s.same_level_share * 100)}%</div>)}
            {Object.keys(shadow).length === 0 && <div><span>Shadow</span> no challenger in shadow</div>}
            {checks.slice(0, 3).map((c, i) => <div key={i}><span>Release check</span> <b>v{c.from} → v{c.to}: {c.result}</b></div>)}
          </div>
        </Panel>
      </div>
    </div>
  </>;
}

// The public copy of the console (e.g. chirayu-fleet.vercel.app) has no API behind it: say so plainly.
const HOSTED = typeof window !== "undefined" && !["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);

function OfflineHelp() {
  if (HOSTED) return (
    <section className="panel offline">
      <div className="panel-heading"><div><h2>Live service runs on our machine, not on this website.</h2><p>Tabs 00–04 replay the pipeline's exported results and work here in the browser.</p></div></div>
      <div style={{ padding: "14px 18px 18px", lineHeight: 1.7, fontSize: 14 }}>
        <p>It streams 12 real NASA test engines into the FastAPI service; every level and order is the service's own answer. It's shown working in our demo video.</p>
        <p style={{ marginTop: 6 }}>To run it yourself: <code>python run_all.py --data data/CMAPSSData.zip</code> then <code>.\dashboard\start-backend.ps1</code> (see the README's Quick start).</p>
      </div>
    </section>
  );
  return (
    <section className="panel offline">
      <div className="panel-heading"><div><h2>The API is not running</h2><p>The other tabs replay the pipeline's exported results and work without it.</p></div></div>
      <ol>
        <li>Start the service: in PowerShell, run <code>.\dashboard\start-backend.ps1</code> from the repository folder. It serves on port 8000.</li>
        <li>Serve this dashboard with <code>npm run dev</code> or <code>npx vite preview</code> in the <code>dashboard</code> folder. Both pass /api to the service.</li>
        <li>This page connects by itself within a few seconds.</li>
      </ol>
    </section>
  );
}
