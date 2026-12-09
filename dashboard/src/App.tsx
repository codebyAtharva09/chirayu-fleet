import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import type { PointerEvent } from "react";
import { api } from "./api";
import type { Health } from "./api";
import { Live, useHealth } from "./Live";
import type { CSSProperties, ReactNode } from "react";
import { fleet, LEVELS, orders, results } from "./data";
import type { FleetResult, FleetUnit, Level, WorkOrder } from "./data";
import { glow } from "./xray/attribution";
import { EngineBlueprint } from "./xray/EngineBlueprint";
import { sensorById } from "./xray/sensors";

/* ---------- data: FD001 test engines, replayed from the pipeline's exported run ---------- */

type Tab = "home" | "overview" | "xray" | "console" | "mlops" | "live";
type Filter = "all" | "critical" | "high" | "watch";
type OrderState = "Open" | "Acknowledged" | "Closed: repaired" | "Closed: no fault found";

export type FleetName = "FD001" | "FD002" | "FD003" | "FD004";
const FLEETS: { name: FleetName; label: string }[] = [
  { name: "FD001", label: "1 condition, 1 fault" }, { name: "FD002", label: "6 conditions, 1 fault" },
  { name: "FD003", label: "1 condition, 2 faults" }, { name: "FD004", label: "6 conditions, 2 faults" },
];

/** One NASA test fleet as the pipeline left it: every engine cycle by cycle, and the agent's orders. */
interface FleetData {
  name: FleetName; units: Record<string, FleetUnit>; orders: WorkOrder[]; ids: number[]; maxLen: number;
  orderByUnit: Map<number, WorkOrder>; kept: string[]; result: FleetResult; worst: number;
}
function makeFleet(name: FleetName, units: Record<string, FleetUnit>, list: WorkOrder[]): FleetData {
  const ids = Object.keys(units).map(Number).sort((a, b) => a - b);
  const lastLo = (id: number) => { const u = units[String(id)]; return u.lo[u.lo.length - 1]; };
  return {
    name, units, orders: list, ids, maxLen: Math.max(...ids.map((id) => units[String(id)].pred.length)),
    orderByUnit: new Map(list.map((o) => [o.unit, o])), kept: results.sensors[name].kept, result: results.fleets[name],
    worst: ids.reduce((a, b) => (lastLo(b) < lastLo(a) ? b : a)),  // the engine closest to failure at the end
  };
}
const FD001_DATA = makeFleet("FD001", fleet, orders);  // built in; the other fleets load on demand from public/fleets
const lvlName = (i: number): Level => LEVELS[i];
const cls = (l: Level) => l.toLowerCase();
const pad = (n: number) => String(n).padStart(3, "0");

/** One engine at fleet age t (every engine's record starts at cycle 1; a record ends where NASA's test file ends). */
function engineAt(fd: FleetData, id: number, t: number) {
  const u = fd.units[String(id)];
  const k = Math.min(t, u.pred.length - 1);
  const order = fd.orderByUnit.get(id);
  const cycle = k + 1;
  return {
    id, k, cycle, ended: t >= u.pred.length - 1,
    level: lvlName(u.lvl[k]), pred: u.pred[k], lo: u.lo[k], hi: u.hi[k], truth: u.true[k], health: u.h[k],
    order: order && cycle >= order.opened_cycle ? order : undefined,
  };
}

/* ---------- small pieces ---------- */

const Icon = ({ name, size = 18 }: { name: string; size?: number }) => {
  const p: Record<string, ReactNode> = {
    play: <path d="m8 5 11 7-11 7V5Z" />,
    pause: <path d="M9 5v14M15 5v14" />,
    step: <path d="m5 5 9 7-9 7V5ZM19 5v14" />,
    replay: <path d="M4 12a8 8 0 1 0 2.3-5.7M4 4v5h5" />,
    arrow: <path d="M5 12h14m-5-5 5 5-5 5" />,
    overview: <><rect x="4" y="4" width="6" height="6" rx="1" /><rect x="14" y="4" width="6" height="6" rx="1" /><rect x="4" y="14" width="6" height="6" rx="1" /><rect x="14" y="14" width="6" height="6" rx="1" /></>,
    activity: <path d="M3 12h4l2-6 4 12 2-6h6" />,
    orders: <><path d="M7 4h10v4H7z" /><path d="M5 6H3v15h18V6h-2M8 13h8M8 17h5" /></>,
    model: <><circle cx="12" cy="12" r="3" /><path d="M12 3v6M12 15v6M3 12h6M15 12h6" /></>,
    close: <path d="m6 6 12 12M18 6 6 18" />,
    check: <path d="m5 12 4 4L19 6" />,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v6M12 7h.01" /></>,
    spark: <path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z" />,
    chevron: <path d="m6 9 6 6 6-6" />,
    live: <><circle cx="12" cy="12" r="2" /><path d="M8.5 8.5a5 5 0 0 0 0 7M15.5 8.5a5 5 0 0 1 0 7M5.6 5.6a9 9 0 0 0 0 12.8M18.4 5.6a9 9 0 0 1 0 12.8" /></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>{p[name]}</svg>;
};
const Badge = ({ children, tone = "neutral" }: { children: ReactNode; tone?: string }) => <span className={`badge badge-${tone}`}>{children}</span>;
const Panel = ({ children, className = "" }: { children: ReactNode; className?: string }) => <section className={`panel ${className}`}>{children}</section>;
const Heading = ({ title, sub, right }: { title: string; sub?: string; right?: ReactNode }) => (
  <div className="panel-heading"><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{right}</div>
);

/* ---------- magnifier ---------- */

/** The lens's refraction map: red follows x and green follows y (a uniform pull outwards), faded to neutral in the
 *  middle, so only the rim bends the picture, as a curved glass drop does. */
const LIQUID_MAP = "data:image/svg+xml," + encodeURIComponent(
  "<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><defs>" +
  "<linearGradient id='x'><stop offset='0' stop-color='#000'/><stop offset='1' stop-color='#f00'/></linearGradient>" +
  "<linearGradient id='y' x2='0' y2='1'><stop offset='0' stop-color='#000'/><stop offset='1' stop-color='#0f0'/></linearGradient>" +
  "<radialGradient id='c'><stop offset='0.58' stop-color='#808000'/><stop offset='1' stop-color='#808000' stop-opacity='0'/></radialGradient>" +
  "</defs><rect width='200' height='200' fill='url(#x)'/><rect width='200' height='200' fill='url(#y)' style='mix-blend-mode:screen'/>" +
  "<rect width='200' height='200' fill='url(#c)'/></svg>");

/** A liquid-glass lens that follows the mouse and shows the drawing under it enlarged. The drawing is vector art, so
 *  the lens renders a second copy at the larger scale and stays sharp. The rim refracts, and the lens stretches along
 *  its motion and springs back when it stops. Mouse and pen only: touch has no hover. */
function Magnifier({ children, zoom = 2.2, size = 150 }: { children: ReactNode; zoom?: number; size?: number }) {
  const box = useRef<HTMLDivElement>(null);
  const last = useRef<{ x: number; y: number; t: number } | null>(null);
  const settle = useRef<number | undefined>(undefined);
  const filterId = "liquid-" + useId().replace(/[^a-zA-Z0-9]/g, "");
  const [at, setAt] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [stretch, setStretch] = useState({ s: 0, a: 0 });
  const move = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" || !box.current) return;
    const r = box.current.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top, t = performance.now();
    if (last.current) {
      const dx = x - last.current.x, dy = y - last.current.y, dt = Math.max(8, t - last.current.t);
      const speed = Math.hypot(dx, dy) / dt;  // pixels per millisecond
      if (speed > 0.05) setStretch({ s: Math.min(0.2, speed * 0.07), a: (Math.atan2(dy, dx) * 180) / Math.PI });
    }
    last.current = { x, y, t };
    window.clearTimeout(settle.current);
    settle.current = window.setTimeout(() => setStretch((v) => ({ ...v, s: 0 })), 70);  // springs back when it stops
    setAt({ x, y, w: r.width, h: r.height });
  };
  const leave = () => { setAt(null); last.current = null; setStretch({ s: 0, a: 0 }); };
  const { s, a } = stretch;
  return (
    <div className="magnifier" ref={box} onPointerMove={move} onPointerLeave={leave}>
      {children}
      <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden>
        <filter id={filterId} x="0" y="0" width="100%" height="100%" colorInterpolationFilters="sRGB">
          <feImage href={LIQUID_MAP} x="0" y="0" width="100%" height="100%" preserveAspectRatio="none" result="map" />
          <feDisplacementMap in="SourceGraphic" in2="map" scale="-34" xChannelSelector="R" yChannelSelector="G" />
        </filter>
      </svg>
      {at && (
        <div className="lens" aria-hidden style={{ width: size, height: size, left: at.x - size / 2, top: at.y - size / 2,
          transform: `rotate(${a}deg) scale(${1 + s}, ${1 - s * 0.6}) rotate(${-a}deg)` }}>
          <div className="lens-glass" style={{ filter: `url(#${filterId})` }}>
            <div className="lens-copy" style={{ width: at.w, height: at.h, transform: `translate(${size / 2 - at.x * zoom}px, ${size / 2 - at.y * zoom}px) scale(${zoom})` }}>
              {children}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/* ---------- charts ---------- */

function RulChart({ id, u, upto }: { id: number; u: FleetUnit; upto: number }) {
  const n = u.pred.length;
  const W = 700, H = 250, L = 44, R = 690, T = 16, B = 222, MAXY = 140;
  const x = (i: number) => L + (n <= 1 ? 0 : (i / (n - 1)) * (R - L));
  const y = (v: number) => B - (Math.max(0, Math.min(MAXY, v)) / MAXY) * (B - T);
  const pts = (arr: number[], to: number) => arr.slice(0, to + 1).map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const band = `${pts(u.hi, upto)} ${u.lo.slice(0, upto + 1).map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).reverse().join(" ")}`;
  const truth = u.true.map((v) => Math.min(v, 125));
  return (
    <svg className="trend-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Remaining useful life of engine ${id} up to cycle ${upto + 1}`}>
      {[0, 20, 40, 80, 120].map((v) => <g key={v}><line x1={L} x2={R} y1={y(v)} y2={y(v)} className="gridline" /><text x={L - 8} y={y(v) + 4} textAnchor="end">{v}</text></g>)}
      <line x1={L} x2={R} y1={y(40)} y2={y(40)} className="thr-high" /><text x={L + 6} y={y(40) - 5} className="t-high">HIGH · lower edge ≤ 40</text>
      <line x1={L} x2={R} y1={y(20)} y2={y(20)} className="thr-critical" /><text x={L + 6} y={y(20) - 5} className="t-critical">CRITICAL · lower edge ≤ 20</text>
      <polygon points={band} className="band" />
      <polyline points={pts(truth, upto)} className="truth" />
      <polyline points={pts(u.pred, upto)} className="prediction" />
      <line x1={x(upto)} x2={x(upto)} y1={T} y2={B} className="cursor" />
      <circle cx={x(upto)} cy={y(u.pred[upto])} r={5} className="point" />
      <text x={L} y={H - 6}>cycle 1</text><text x={R} y={H - 6} textAnchor="end">cycle {n}</text>
    </svg>
  );
}

function HealthChart({ h, upto }: { h: number[]; upto: number }) {
  const n = h.length, W = 560, H = 110, L = 10, R = 550, T = 10, B = 96;
  const max = Math.max(5, ...h);
  const x = (i: number) => L + (n <= 1 ? 0 : (i / (n - 1)) * (R - L));
  const y = (v: number) => B - (v / max) * (B - T);
  const line = h.slice(0, upto + 1).map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="health-chart" role="img" aria-label="Health score over time">
      <line x1={L} x2={R} y1={B} y2={B} className="gridline" />
      <polyline points={line} className="health-line" />
      <line x1={x(upto)} x2={x(upto)} y1={T} y2={B} className="cursor" />
    </svg>
  );
}

/* ---------- header and tabs ---------- */

function Header({ fd, choose, loading, t, playing, setPlaying, step, speed, setSpeed, online, health }: {
  fd: FleetData; choose: (n: FleetName) => void; loading: FleetName | null;
  t: number; playing: boolean; setPlaying: (v: boolean) => void; step: () => void; speed: number; setSpeed: (v: number) => void;
  online: boolean | null; health: Health | null;
}) {
  const MAX_LEN = fd.maxLen;
  return (
    <header className="topbar">
      <div className="brand">
        <img className="brand-logo" src="./logo.png" alt="Chirayu" width={142} height={40} />
        <div className="brand-meta">
          <div className="brand-title">Self-healing fleet</div>
          <div className="connection">{online ? <><i className="ok" /> API connected · FD001 champion v{health?.champion_versions?.FD001 ?? "?"}</> : <><i className="off" /> {online === null ? "Checking the API…" : "API offline · tabs show the exported pipeline run"}</>}</div>
        </div>
      </div>
      <div className="stream-controls" role="group" aria-label="Fleet replay controls">
        <label className="fleet-select" title="Which NASA test fleet to replay">
          <span className="sr-only">Fleet</span>
          <select value={loading ?? fd.name} onChange={(ev) => choose(ev.target.value as FleetName)} disabled={!!loading}>
            {FLEETS.map((f) => <option key={f.name} value={f.name} title={f.label}>{f.name} · {results.fleets[f.name].engines} engines</option>)}
          </select>
          <Icon name="chevron" size={14} />
        </label>
        <div className="control-divider" />
        <button className={`icon-button ${playing ? "active" : ""}`} onClick={() => setPlaying(!playing)} aria-label={playing ? "Pause replay" : "Play replay"}>
          <Icon name={playing ? "pause" : t >= MAX_LEN - 1 ? "replay" : "play"} size={16} />
        </button>
        <button className="step-button" onClick={step} disabled={t >= MAX_LEN - 1}><Icon name="step" size={15} /><span>+1 cycle</span></button>
        <div className="speed-toggle">{[1, 5, 10].map((s) => <button key={s} className={speed === s ? "selected" : ""} onClick={() => setSpeed(s)}>{s}×</button>)}</div>
      </div>
      <div className="header-actions"><span className="cycle-chip">Fleet age <b>cycle {t + 1}</b> / {MAX_LEN}</span></div>
    </header>
  );
}

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "home", label: "Welcome", icon: "spark" },
  { id: "overview", label: "Fleet overview", icon: "overview" },
  { id: "xray", label: "Engine X-ray & replay", icon: "activity" },
  { id: "console", label: "Technician console", icon: "orders" },
  { id: "mlops", label: "Self-healing MLOps", icon: "model" },
  { id: "live", label: "Live service", icon: "live" },
];

/* ---------- 0. welcome ---------- */

const HOW = [
  ["Sensors", "21 sensors and 3 settings per cycle"],
  ["Predict", "remaining life with a 90% range"],
  ["Triage agent", "rules only, no LLM"],
  ["Work order", "opens and escalates itself"],
  ["Self-healing", "drift, retrain, gate, rollback"],
];

/** The turbofan assembling and coming apart, recoloured to the page palette. Plays only while on screen;
 *  with reduced motion it rests on the assembled engine. */
function HeroVideo() {
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const rest = () => { v.pause(); v.currentTime = 6; };
      if (v.readyState >= 1) rest(); else v.addEventListener("loadedmetadata", rest, { once: true });
      return;
    }
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) v.play().catch(() => {}); else v.pause(); });
    io.observe(v);
    return () => io.disconnect();
  }, []);
  return <video ref={ref} className="hero-video" muted loop playsInline preload="auto" poster="media/engine-poster.jpg">
    <source src="media/engine-loop.webm" type="video/webm" />
    <source src="media/engine-loop.mp4" type="video/mp4" />
  </video>;
}

function Home({ playFleet, openEngine }: { playFleet: () => void; openEngine: (id: number) => void }) {
  return <>
    <section className="hero">
      <div className="hero-copy">
        <div className="eyebrow">Case Study 1 · Self-healing machines</div>
        <h1>Chirayu</h1>
        <p className="hero-line">Engines that tell us they are about to fail, and fleets that fix themselves.</p>
        <p className="hero-sub">Every cycle, each engine's remaining life is predicted with a 90% range. A rule-based agent opens and escalates work orders on its own, and a person is asked only when the system is unsure.</p>
        <div className="hero-actions">
          <button className="primary-button" onClick={playFleet}><Icon name="play" size={16} /> Play the fleet from cycle 1</button>
          <button className="ghost-button" onClick={() => openEngine(81)}>Inspect engine 81 <Icon name="arrow" size={15} /></button>
        </div>
      </div>
      <div className="hero-bg" aria-hidden="true"><HeroVideo /></div>
    </section>

    <div className="big-numbers">
      <Panel className="big"><b>{FD001_DATA.orders.length}</b><h3>work orders, no person assigning them</h3><p>Opened and escalated by the agent across the 100 FD001 test engines.</p></Panel>
      <Panel className="big"><b>{results.near_failure_in_time[0]}/{results.near_failure_in_time[1]}</b><h3>engines near failure called CRITICAL in time</h3><p>Every test engine whose record ends within 20 cycles of failure, across all four NASA fleets.</p></Panel>
      <Panel className="big"><b>28–36%</b><h3>lower modelled maintenance cost</h3><p>Than the best fixed-interval schedule (chosen with hindsight), threshold chosen out of sample. A scenario, not a measured saving.</p></Panel>
    </div>

    <Panel className="how">
      <Heading title="How it works" sub="One closed loop: fast decisions every cycle, and a slow loop that looks after the model itself." />
      <ol>{HOW.map(([h, d], i) => <li key={h}><em>0{i + 1}</em><b>{h}</b><span>{d}</span></li>)}</ol>
    </Panel>
  </>;
}

/* ---------- 1. fleet overview ---------- */

function Overview({ fd, t, openEngine }: { fd: FleetData; t: number; openEngine: (id: number) => void }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [previewId, setPreviewId] = useState<number | null>(null);
  // where the summary opens: just below the clicked tile, or just above it near the bottom of the grid
  const [anchor, setAnchor] = useState<{ top: number; above: boolean }>({ top: 0, above: false });
  const panel = useRef<HTMLElement>(null);
  const pop = useRef<HTMLDivElement>(null);
  const openPreview = (id: number, tile: HTMLElement) => {
    const box = panel.current?.getBoundingClientRect(), r = tile.getBoundingClientRect();
    if (box) {
      const below = r.bottom - box.top + 8, above = box.bottom - r.bottom < 240;
      setAnchor(above ? { top: r.top - box.top - 8, above: true } : { top: below, above: false });
    }
    setPreviewId(id);
  };
  useEffect(() => {
    if (previewId === null) return;
    pop.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });  // never off screen
    const esc = (ev: KeyboardEvent) => { if (ev.key === "Escape") setPreviewId(null); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [previewId, anchor]);
  const now = useMemo(() => fd.ids.map((id) => engineAt(fd, id, t)), [fd, t]);
  const counts = { CRITICAL: 0, HIGH: 0, WATCH: 0, NORMAL: 0 } as Record<Level, number>;
  now.forEach((e) => counts[e.level]++);
  const open = now.filter((e) => e.order);
  const visible = now.filter((e) => filter === "all" || cls(e.level) === filter);
  const preview = previewId ? now.find((e) => e.id === previewId) : undefined;
  const feed = fd.orders
    .flatMap((o) => o.history.map(([c, ev, sev]) => ({ c, ev, sev: sev as Level, o })))
    .filter((f) => engineAt(fd, f.o.unit, t).cycle >= f.c)
    .sort((a, b) => b.c - a.c)
    .slice(0, 7);

  return <>
    <div className="page-heading">
      <div><div className="eyebrow">{fd.name} · fleet replay</div><h1>Fleet overview</h1><p>{fd.ids.length} turbofan engines from NASA's {fd.name} test set ({FLEETS.find((f) => f.name === fd.name)?.label}), replayed cycle by cycle from the pipeline's exported results.</p></div>
      <div className="data-trust"><span><Icon name="check" size={14} /></span><div><b>Every number from the pipeline run</b><small>Severity, estimates and orders as the agent produced them</small></div></div>
    </div>

    <div className="kpi-grid">
      <Panel className="kpi-card">
        <div className="kpi-label">Fleet health breakdown</div>
        <div className="health-breakdown">{LEVELS.slice().reverse().map((l) => <div key={l}><b className={`text-${cls(l)}`}>{counts[l]}</b><span>{l}</span></div>)}</div>
        <div className="health-bar">{LEVELS.slice().reverse().map((l) => <i key={l} className={`bg-${cls(l)}`} style={{ flex: counts[l] || 0.0001 }} />)}</div>
      </Panel>
      <Panel className="kpi-card"><div className="kpi-label">Work orders opened by the agent</div><div className="kpi-value">{open.length}</div>
        <div className="kpi-detail">P1 critical {open.filter((e) => e.level === "CRITICAL").length} · P2 high {open.filter((e) => e.level === "HIGH").length} · no person assigned them</div></Panel>
      <Panel className="kpi-card"><div className="kpi-label">Error on the official test set</div><div className="kpi-value primary">{fd.result.rmse.toFixed(2)} <small>cycles</small></div>
        <div className="kpi-detail">{fd.name} RMSE, truth capped at 125 · Ridge baseline {fd.result.ridge.toFixed(1)}</div></Panel>
      <Panel className="kpi-card"><div className="kpi-label">Modelled maintenance cost <span title="A scenario under an assumed failure cost, not a measured saving"><Icon name="info" size={14} /></span></div>
        <div className="kpi-value primary">28–36% <small>lower</small></div><div className="kpi-detail">than the best fixed schedule · threshold chosen out of sample</div></Panel>
    </div>

    <div className="overview-grid">
      <section className="panel fleet-panel" ref={panel}>
        <Heading title="Engine condition matrix" sub="Severity from the lower edge of the 90% range. Click an engine for its summary."
          right={<div className="legend">{LEVELS.slice().reverse().map((l) => <span key={l}><i className={`bg-${cls(l)}`} />{l}</span>)}</div>} />
        <div className="filter-row">
          {([["all", "All engines", now.length], ["critical", "Critical", counts.CRITICAL], ["high", "High", counts.HIGH], ["watch", "Watch", counts.WATCH]] as [Filter, string, number][]).map(([id, label, n]) =>
            <button key={id} onClick={() => setFilter(id)} className={filter === id ? "active" : ""}>{label}<b>{n}</b></button>)}
        </div>
        <div className="engine-grid">
          {visible.map((e) => (
            <button key={e.id} className={`engine-tile ${cls(e.level)} ${previewId === e.id ? "selected" : ""}`} onClick={(ev) => openPreview(e.id, ev.currentTarget)}
              title={`Engine ${e.id}: ${e.level}, ${Math.round(e.pred)} cycles left (90% range ${Math.round(e.lo)} to ${Math.round(e.hi)})`}>
              <span>E-{pad(e.id)}</span>{e.order && <i className="order-dot" title={e.order.wo_id} />}
              <b>{Math.round(e.pred)}</b><small>RUL</small><em>{e.level}</em>
            </button>
          ))}
          {visible.length === 0 && <p className="empty">No engine is at this level at cycle {t + 1}.</p>}
        </div>
        {preview && (
          <div className={`engine-popover ${anchor.above ? "above" : ""}`} ref={pop} style={{ top: anchor.top }} role="dialog" aria-label={`Engine ${preview.id} summary`}>
            <button className="popover-close" onClick={() => setPreviewId(null)} aria-label="Close summary"><Icon name="close" size={16} /></button>
            <div className={`condition-ring ${cls(preview.level)}`}><span><b>{Math.round(preview.pred)}</b><small>cycles left</small></span></div>
            <div className="popover-copy">
              <span>Engine E-{pad(preview.id)} · cycle {preview.cycle}</span>
              <h3>{preview.level === "CRITICAL" ? "Remove at next stop" : preview.level === "HIGH" ? "Plan a shop visit" : preview.level === "WATCH" ? "Health alarm: the agent is watching" : "Operating normally"}</h3>
              <p>90% range {Math.round(preview.lo)} to {Math.round(preview.hi)} cycles.{preview.order ? ` Order ${preview.order.wo_id}, due by cycle ${preview.order.required_by_cycle}.` : " No work order."}</p>
              <div><Badge tone={cls(preview.level)}>{preview.level}</Badge>{preview.order && <Badge tone="primary">{preview.order.priority}</Badge>}</div>
            </div>
            <button className="popover-action" onClick={() => openEngine(preview.id)}>Inspect engine <Icon name="arrow" size={15} /></button>
          </div>
        )}
        <div className="matrix-footer"><span><Icon name="info" size={14} /> A dot marks an engine with a work order. At the last cycle each engine's record ends where NASA's test file ends.</span><span>Showing {visible.length} of {now.length}</span></div>
      </section>

      <Panel className="feed-panel">
        <Heading title="Agent decisions" sub="Rule-based triage, no LLM. Newest first." right={<span className="live-pill"><i /> Cycle {t + 1}</span>} />
        <div className="feed-list">
          {feed.length === 0 && <p className="empty">No orders yet. The agent opens one when an engine's lower edge reaches 40 cycles.</p>}
          {feed.map((f) => (
            <button className="feed-item" key={`${f.o.wo_id}-${f.ev}`} onClick={() => openEngine(f.o.unit)}>
              <div className="feed-time">cycle {f.c}<i className={`bg-${cls(f.sev)}`} /></div>
              <div><span>Engine {pad(f.o.unit)}</span><b>{f.ev === "OPENED" ? `Order opened (${f.sev === "CRITICAL" ? "P1" : "P2"})` : "Escalated to P1 CRITICAL"}</b><small>{f.o.wo_id} · {f.o.rule}</small></div>
            </button>
          ))}
        </div>
      </Panel>
    </div>
  </>;
}

/* ---------- 2. engine x-ray ---------- */

function XRay({ fd, id, setId, t, orderState }: { fd: FleetData; id: number; setId: (n: number) => void; t: number; orderState: Record<string, OrderState> }) {
  const u = fd.units[String(id)];
  const last = u.pred.length - 1;
  const [k, setK] = useState(Math.min(t, last));
  useEffect(() => setK(Math.min(t, last)), [id, t, last]);
  const e = engineAt(fd, id, k);
  const order = fd.orderByUnit.get(id);
  const open = !!e.order;
  const g = open && order ? glow(order.rul_drivers) : {};
  const drivers = open && order?.rul_drivers ? [...order.rul_drivers].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3) : [];
  const maxD = drivers.length ? Math.abs(drivers[0][1]) : 1;
  const stage = order ? [...order.history].reverse().find((h) => h[0] <= e.cycle) : undefined;

  return <>
    <div className="page-heading">
      <div><div className="eyebrow">Diagnostic workspace · {fd.name}</div><h1>Engine E-{pad(id)} X-ray</h1><p>What the system sees at each cycle, and when it acts.</p></div>
      <label className="engine-pick">Engine
        <select value={id} onChange={(ev) => setId(Number(ev.target.value))}>
          {fd.ids.map((n) => { const x = engineAt(fd, n, t); return <option key={n} value={n}>E-{pad(n)} · {x.level}</option>; })}
        </select>
      </label>
    </div>

    <div className="xray-summary">
      <div><span>Triage</span><b className={`text-${cls(e.level)}`}>{e.level}</b><small>at cycle {e.cycle}</small></div>
      <div><span>Predicted remaining life</span><b>{Math.round(e.pred)} cycles</b><small>90% range {Math.round(e.lo)} to {Math.round(e.hi)}</small></div>
      <div><span>True remaining life</span><b>{e.truth} cycles</b><small>from NASA's answer file, never shown to the model</small></div>
      <div><span>Health score</span><b>{e.health.toFixed(1)}</b><small>Hotelling T², label-free</small></div>
      <div><span>Work order</span><b>{open && order ? order.wo_id : "None"}</b><small>{open && order ? `${order.priority} · ${orderState[order.wo_id] ?? "Open"}` : "opens at a lower edge of 40"}</small></div>
    </div>

    <div className="xray-grid">
      <Panel className="schematic-panel">
        <Heading title="Sensors driving the estimate" sub="Highlighted only when an order is open. Not a measure of part health."
          right={open && order ? <Badge tone={cls(e.level)}>{order.suspected_fault} suspected</Badge> : <Badge>No order</Badge>} />
        <div className="blueprint-wrap">
          <Magnifier><EngineBlueprint severity={e.level} glow={g} fault={open && order ? order.suspected_fault : null} kept={fd.kept} /></Magnifier>
        </div>
        <div className="drivers">
          {drivers.length === 0 && <p className="empty">The drivers appear when the agent opens an order.</p>}
          {drivers.map(([sid, c], i) => (
            <div key={sid}><em>{i + 1}</em><span><b>{sid} {sensorById(sid)?.symbol}</b><small>{sensorById(sid)?.name}</small></span>
              <i><u className={`bg-${cls(e.level)}`} style={{ width: `${(Math.abs(c) / maxD) * 100}%` }} /></i><strong>{Math.abs(c).toFixed(1)}</strong></div>
          ))}
          {drivers.length > 0 && <p className="fine">Cycles each sensor pulls the estimate down.</p>}
        </div>
      </Panel>

      <Panel className="trend-panel">
        <Heading title="Remaining useful life" sub="Prediction with its 90% range. Grey dashed: the true remaining life."
          right={<div className="chart-key"><span><i className="k-pred" />Prediction</span><span><i className="k-band" />90% range</span><span><i className="k-true" />True</span></div>} />
        <RulChart id={id} u={u} upto={k} />
        <div className="replay-control">
          <div><span>Cycle replay</span><b>{k + 1} / {last + 1}</b></div>
          <input type="range" min={0} max={last} value={k} onChange={(ev) => setK(Number(ev.target.value))} aria-label="Cycle" />
        </div>
      </Panel>

      <Panel className="health-panel">
        <Heading title="Health monitor" sub="Hotelling T² against the engine's own healthy early life. A persistent alarm gives WATCH." />
        <HealthChart h={u.h} upto={k} />
      </Panel>

      <Panel className="order-card">
        <Heading title="Work order" sub={stage ? (stage[1] === "OPENED" ? "Opened by the agent" : "Escalated to P1") : "None open at this cycle"}
          right={open && order ? <Badge tone={cls(e.level)}>{order.priority}</Badge> : undefined} />
        {open && order ? <>
          <h3>{order.action}</h3>
          <div className="order-meta">
            <span><small>Order</small>{order.wo_id}</span><span><small>Opened</small>cycle {order.opened_cycle}</span>
            <span><small>Required by</small>cycle {order.required_by_cycle}</span><span><small>Rule</small>{order.rule}</span>
            <span><small>Equipment</small>{order.equipment_id}</span><span><small>Model</small>{order.model_version}</span>
          </div>
        </> : <p className="empty">The agent opens an order when the lower edge of the 90% range reaches 40 cycles, and escalates it at 20.</p>}
      </Panel>
    </div>
  </>;
}

/* ---------- 3. technician console ---------- */

const EXCEPTIONS = [
  { code: "E0", name: "Sensor data looks broken", does: "Holds the engine's level and acts on nothing. Nothing is ordered or downgraded." },
  { code: "E1", name: "Signals disagree", does: "Health alarm but the RUL model says fine: any order needs an engineer's approval." },
  { code: "E2", name: "Too uncertain to act", does: "90% range wider than 70 cycles on a HIGH or CRITICAL call: the order waits for approval." },
  { code: "E3", name: "Model unavailable", does: "Holds levels and falls back to a service-age rule until the model returns." },
];

function Console({ fd, t, orderState, setOrderState, sims, addSim, openEngine, online, apiError }: {
  fd: FleetData; t: number; orderState: Record<string, OrderState>; setOrderState: (id: string, s: OrderState) => void; online: boolean; apiError: string;
  sims: { id: number; engine: number; cycle: number }[]; addSim: () => void; openEngine: (id: number) => void;
}) {
  const [prio, setPrio] = useState<"all" | "P1" | "P2">("all");
  const opened = fd.orders.filter((o) => engineAt(fd, o.unit, t).cycle >= o.opened_cycle);
  const rows = opened.filter((o) => {
    const p = engineAt(fd, o.unit, t).level === "CRITICAL" ? "P1" : "P2";
    return prio === "all" || p === prio;
  }).sort((a, b) => engineAt(fd, a.unit, t).lo - engineAt(fd, b.unit, t).lo);
  const d = results.drills;

  return <>
    <div className="page-heading">
      <div><div className="eyebrow">Human in the loop · {fd.name}</div><h1>Technician console</h1><p>People act only where judgement or physical work is needed.</p></div>
      <div className="queue-summary"><span><b>{opened.length}</b>orders opened</span><span><b className="text-critical">{opened.filter((o) => engineAt(fd, o.unit, t).level === "CRITICAL").length}</b>P1 critical</span><span><b>{sims.length}</b>exceptions</span></div>
    </div>
    <div className={`note ${online ? "on" : ""}`}><Icon name="info" size={15} /> {online ? "Connected: these buttons write to the running API, which keeps the pipeline's orders under the SNAP- prefix and enforces its own rules." : "API offline: these buttons change this page only. Start the API to act on the real service."}</div>
    {apiError && <div className="note bad">{apiError}</div>}

    <div className="console-grid">
      <Panel className="console-panel">
        <div className="console-toolbar">
          <h2>Work orders</h2>
          <div className="seg">{(["all", "P1", "P2"] as const).map((p) => <button key={p} className={prio === p ? "active" : ""} onClick={() => setPrio(p)}>{p === "all" ? "All" : p}</button>)}</div>
        </div>
        <div className="operations-table">
          <div className="table-head"><span>Priority</span><span>Order</span><span>Range now</span><span>Due by</span><span>Status</span><span>Action</span></div>
          {rows.length === 0 && <p className="empty">No orders yet at cycle {t + 1}.</p>}
          {rows.map((o) => {
            const e = engineAt(fd, o.unit, t);
            const p = e.level === "CRITICAL" ? "P1" : "P2";
            const st = orderState[o.wo_id] ?? "Open";
            const closed = st.startsWith("Closed");
            return (
              <div className={`table-row ${closed ? "closed" : ""}`} key={o.wo_id}>
                <span><Badge tone={cls(e.level === "CRITICAL" ? "CRITICAL" : "HIGH")}>{p}</Badge></span>
                <span><button className="link" onClick={() => openEngine(o.unit)}>{o.wo_id}</button><small>{o.suspected_fault} suspected · {o.top_sensors.join(" ")}</small></span>
                <span><b>{Math.round(e.lo)} to {Math.round(e.hi)}</b><small>cycles left</small></span>
                <span><b>cycle {o.required_by_cycle}</b></span>
                <span><Badge>{st}</Badge></span>
                <span className="actions">
                  {st === "Open" && <button className="row-action" onClick={() => setOrderState(o.wo_id, "Acknowledged")}>Acknowledge</button>}
                  {!closed && <button className="row-action" onClick={() => setOrderState(o.wo_id, "Closed: repaired")}>Repaired</button>}
                  {!closed && <button className="row-action ghost" onClick={() => setOrderState(o.wo_id, "Closed: no fault found")}>No fault</button>}
                </span>
              </div>
            );
          })}
        </div>
      </Panel>

      <Panel className="exc-panel">
        <Heading title="Exceptions sent to a person" sub="The agent decides alone except in these four cases." />
        <div className="exc-list">{EXCEPTIONS.map((x) => <div key={x.code}><Badge tone="primary">{x.code}</Badge><b>{x.name}</b><p>{x.does}</p></div>)}</div>
        <div className="drill-stats">
          <span><b>{d.bus_failure.routed_to_human}/{d.bus_failure.engines}</b>sensor-bus failures sent to a person</span>
          <span><b>{d.bus_failure.orders_from_untrusted_data}</b>orders from untrusted data</span>
          <span><b>{d.model_outage.routed_to_human}/{d.model_outage.engines}</b>model outages sent to a person</span>
        </div>
        <button className="secondary-button" onClick={addSim}><Icon name="spark" size={15} /> Simulate a sensor-bus failure (E0)</button>
        {sims.map((s) => <div className="sim-item" key={s.id}><Badge tone="primary">E0</Badge> Engine E-{pad(s.engine)} at cycle {s.cycle}: held for review. <em>Simulated in this page.</em></div>)}
      </Panel>
    </div>
  </>;
}

/* ---------- 4. self-healing mlops ---------- */

function MLOps() {
  const D = results.drift;
  const top = Object.entries(D.top_drifted).sort((a, b) => b[1] - a[1]);
  const steps = [
    { n: "Drift", v: `${Math.round(D.trigger.drifted_feature_share * 100)}% of features drifted`, s: `limit ${Math.round(D.trigger.thresholds.drifted_feature_share * 100)}%; error ×${D.trigger.error_ratio.toFixed(2)} (limit ×${D.trigger.thresholds.error_ratio})` },
    { n: "Retrain", v: `${D.flow_engines.incoming_train} new run-to-failure engines`, s: `refit to promotion in ${Math.round(D.timings_seconds.retrain_to_promotion)} s` },
    { n: "Gate", v: `new fleet ${D.gate.FD003_held_out.champion.toFixed(1)} → ${D.gate.FD003_held_out.challenger.toFixed(1)}`, s: `old fleet ${D.gate.FD001_held_out.champion.toFixed(1)} → ${D.gate.FD001_held_out.challenger.toFixed(1)}; must win on both` },
    { n: "Promote", v: `champion label → version ${D.registry.champion_after_flow}`, s: `version ${D.registry.start} kept as "previous"` },
    { n: "Canary", v: `${D.post_deployment.previous.toFixed(1)} old vs ${D.post_deployment.new_champion.toFixed(1)} new`, s: `next ${D.flow_engines.incoming_post} failures · ${D.post_deployment.passed ? "kept" : "rolled back"}` },
    { n: "Rollback drill", v: `broken release: estimates agree ${Math.round(D.release_drill.agreement * 100)}%`, s: D.release_drill.rolled_back ? `rolled back by the service itself in ${D.release_drill.seconds_to_rollback} s, no labels needed` : "not rolled back" },
  ];
  const t3 = D.test_confirmation_after_decision.FD003_test;
  return <>
    <div className="page-heading">
      <div><div className="eyebrow">Model governance · scenario</div><h1>Self-healing MLOps</h1><p>The served FD001 model meets FD003 engines, which have a second fault mode. Nobody starts the loop: the same run the deck reports.</p></div>
      <div className="model-status"><i /><span><b>FD003 test error {t3.initial.toFixed(1)} → {t3.in_service.toFixed(1)}</b><small>official test RMSE, before and after the loop</small></span></div>
    </div>

    <div className="pipeline">{steps.map((s, i) => <Panel key={s.n} className="step-card"><em>0{i + 1}</em><h3>{s.n}</h3><b>{s.v}</b><p>{s.s}</p></Panel>)}</div>

    <div className="mlops-grid">
      <Panel>
        <Heading title="Accuracy on NASA's official test sets" sub="RMSE in cycles at each engine's last cycle, truth capped at 125. Lower is better." />
        <div className="model-table">
          <div className="mrow head"><span>Fleet</span><span>Chirayu</span><span>Ridge baseline</span><span>90% range covers</span><span>CRITICAL recall</span></div>
          {Object.entries(results.fleets).map(([n, f]) => (
            <div className="mrow" key={n}><span><b>{n}</b></span><span>
              <i className="bar"><u style={{ width: `${(f.rmse / 20) * 100}%` } as CSSProperties} /></i><b>{f.rmse.toFixed(2)}</b></span>
              <span><i className="bar base"><u style={{ width: `${(f.ridge / 20) * 100}%` }} /></i>{f.ridge.toFixed(1)}</span>
              <span>{Math.round(f.coverage * 100)}%</span><span>{f.critical_recall[0]}/{f.critical_recall[1]}</span></div>
          ))}
        </div>
        <p className="fine">CRITICAL recall: engines whose record ends within 20 cycles of failure that were CRITICAL in time (every cycle replayed).</p>
      </Panel>
      <Panel>
        <Heading title="Most drifted features" sub="Population stability index on the new fleet; above 0.2 counts as drifted." />
        <div className="drift-list">{top.map(([k, v]) => <span key={k}><b>{k}</b><i><u style={{ width: `${Math.min(1, v) * 100}%` }} /></i><em>{v.toFixed(2)}</em></span>)}</div>
      </Panel>
    </div>
  </>;
}

/* ---------- app ---------- */

export default function App() {
  const [tab, setTab] = useState<Tab>("home");
  const [fd, setFd] = useState<FleetData>(FD001_DATA);
  const [loading, setLoading] = useState<FleetName | null>(null);
  const [fleetError, setFleetError] = useState("");
  const cache = useRef<Partial<Record<FleetName, FleetData>>>({ FD001: FD001_DATA });
  const MAX_LEN = fd.maxLen;
  const [t, setT] = useState(FD001_DATA.maxLen - 1);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(5);
  const [engineId, setEngineId] = useState(81);
  const [orderState, setOrderStateMap] = useState<Record<string, OrderState>>({});
  const [sims, setSims] = useState<{ id: number; engine: number; cycle: number }[]>([]);
  const { online, health } = useHealth();
  const [apiStates, setApiStates] = useState<Record<string, OrderState>>({});
  const [apiError, setApiError] = useState("");

  const loadSnapshot = useCallback(async () => {
    try {
      const m: Record<string, OrderState> = {};
      for (const o of await api.snapshotOrders(fd.name)) {
        const id = o.wo_id.replace(/^SNAP-/, "");
        m[id] = o.status === "closed" ? (o.closure?.outcome === "no_fault_found" ? "Closed: no fault found" : "Closed: repaired") : o.status === "acknowledged" ? "Acknowledged" : "Open";
      }
      setApiStates(m);
    } catch (e) { setApiError((e as Error).message); }
  }, [fd.name]);
  useEffect(() => { if (online) loadSnapshot(); }, [online, tab, loadSnapshot]);

  /** Switch the replayed fleet: FD001 is built in, the others load once from public/fleets. */
  const chooseFleet = async (name: FleetName) => {
    if (name === fd.name) return;
    setPlaying(false); setFleetError("");
    let next = cache.current[name];
    if (!next) {
      setLoading(name);
      try {
        const raw = await (await fetch(`./fleets/${name}.json`)).json() as { units: Record<string, FleetUnit>; orders: WorkOrder[] };
        next = cache.current[name] = makeFleet(name, raw.units, raw.orders);
      } catch { setFleetError(`${name} could not be loaded`); }
      setLoading(null);
      if (!next) return;
    }
    setFd(next); setT(next.maxLen - 1);
    setEngineId(name === "FD001" ? 81 : next.worst);
    setOrderStateMap({}); setSims([]);
  };

  const setOrder = async (id: string, s: OrderState) => {
    if (!online) { setOrderStateMap((m) => ({ ...m, [id]: s })); return; }
    setApiError("");
    try {
      if (s === "Acknowledged") await api.acknowledge("SNAP-" + id, "Technician on duty");
      else await api.close("SNAP-" + id, "Technician on duty", s === "Closed: repaired" ? "repaired" : "no_fault_found",
        s === "Closed: repaired" ? "Inspected from the Chirayu dashboard" : "No fault found at inspection");
    } catch (e) { setApiError(`${id}: ${(e as Error).message}`); }
    loadSnapshot();
  };
  const shownStates = online ? apiStates : orderState;

  useEffect(() => {
    if (!playing) return;
    const h = setInterval(() => setT((v) => {
      if (v >= MAX_LEN - 1) { setPlaying(false); return v; }
      return Math.min(MAX_LEN - 1, v + speed);
    }), 120);
    return () => clearInterval(h);
  }, [playing, speed]);

  const play = (v: boolean) => { if (v && t >= MAX_LEN - 1) setT(0); setPlaying(v); };
  const openEngine = (id: number) => { setEngineId(id); setTab("xray"); };

  return (
    <div className="app-shell">
      <Header fd={fd} choose={chooseFleet} loading={loading} t={t} playing={playing} setPlaying={play} step={() => setT((v) => Math.min(MAX_LEN - 1, v + 1))} speed={speed} setSpeed={setSpeed} online={online} health={health} />
      <nav className="tabbar" aria-label="Views">
        <div className="tabbar-inner">
          {TABS.map((x, i) => (
            <button key={x.id} onClick={() => setTab(x.id)} className={tab === x.id ? "active" : ""} aria-current={tab === x.id ? "page" : undefined}>
              <span className="tab-index">0{i}</span><Icon name={x.icon} size={17} /><b>{x.label}</b>
            </button>
          ))}
        </div>
      </nav>
      <main className="content">
        {fleetError && <div className="note bad">{fleetError}</div>}
        {tab === "home" && <Home playFleet={() => { if (fd.name !== "FD001") { setFd(FD001_DATA); } setT(0); setPlaying(true); setTab("overview"); }}
          openEngine={(id) => { if (fd.name !== "FD001") { setFd(FD001_DATA); setT(FD001_DATA.maxLen - 1); } openEngine(id); }} />}
        {tab === "overview" && <Overview fd={fd} t={t} openEngine={openEngine} />}
        {tab === "xray" && <XRay fd={fd} id={engineId} setId={setEngineId} t={t} orderState={shownStates} />}
        {tab === "console" && <Console fd={fd} t={t} orderState={shownStates} setOrderState={setOrder} online={!!online} apiError={apiError}
          sims={sims} addSim={() => setSims((s) => [{ id: Date.now(), engine: engineId, cycle: engineAt(fd, engineId, t).cycle }, ...s])} openEngine={openEngine} />}
        {tab === "mlops" && <MLOps />}
        {tab === "live" && <Live online={online} health={health} />}
      </main>
      <footer><span>Chirayu · Team Regnum Carya</span><span>NASA C-MAPSS simulation · {fd.name} replay{online ? " · live API connected" : ""}</span><span>Rule-based agent, no LLM</span></footer>
    </div>
  );
}
