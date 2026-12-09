import type { ReactElement } from "react";
import { COLORS } from "../data";
import type { Level } from "../data";
import { CY, VIEW_H, VIEW_W, ZONES } from "./geometry";
import { drawnSensors } from "./sensors";
import type { ZoneId } from "./sensors";

/* Colours from DESIGN.md */
const BG = "var(--bp-bg, #FFFFFF)"; // dashboard theme: light lavender blueprint
const PANEL = "var(--bp-panel, #FFFFFF)";
const GRID_LINE = "var(--bp-grid, #DCE2F0)";
const LINE = "var(--bp-line, #3D52A0)"; // engine parts (theme primary)
const DIM = "var(--bp-dim, #8697C4)"; // casing, leader lines when not lit

const NS = "non-scaling-stroke";
const RAIL_Y = 62;
const BADGE_R = 22;
const RAIL_X0 = 200;
const RAIL_X1 = 1440;
const LABEL_Y = 712;
const FAULT_Y = 742;
const LEGEND_Y = 784;

const casing = { fill: "none", stroke: DIM, strokeWidth: 1.5, vectorEffect: NS, strokeLinejoin: "round" } as const;
const part = { fill: "none", stroke: LINE, strokeWidth: 1.2, vectorEffect: NS, strokeLinejoin: "round", strokeLinecap: "round" } as const;
const fine = { fill: "none", stroke: LINE, strokeWidth: 0.9, vectorEffect: NS, opacity: 0.75 } as const;
const hatching = { fill: "none", stroke: LINE, strokeWidth: 0.7, vectorEffect: NS, opacity: 0.5 } as const;

const r1 = (v: number) => Math.round(v * 10) / 10;

/* ---------- path builders ---------- */

interface Box { x: number; w: number; top: number; bottom: number }

const boxes = (bs: Box[]) => bs.map((b) => `M${r1(b.x)},${r1(b.top)}h${r1(b.w)}V${r1(b.bottom)}h${r1(-b.w)}Z`).join("");

/** Turbine and compressor discs in section: full-width rim, narrow web, full-width bore. */
const discs = (bs: Box[]) => bs.map((b) => {
  const n = b.w * 0.3;
  return `M${r1(b.x)},${r1(b.top)}h${r1(b.w)}l${r1(-n)},6V${r1(b.bottom - 5)}l${r1(n)},5h${r1(-b.w)}l${r1(n)},-5V${r1(b.top + 6)}Z`;
}).join("");

/** 45-degree hatch lines filling each box, as one path. */
function hatch(bs: Box[], gap = 7): string {
  let d = "";
  for (const { x, w, top, bottom } of bs) {
    for (let c = x + top + gap / 2; c < x + w + bottom; c += gap) {
      const xa = Math.max(x, c - bottom);
      const xb = Math.min(x + w, c - top);
      if (xb - xa > 0.5) d += `M${r1(xa)},${r1(c - xa)}L${r1(xb)},${r1(c - xb)}`;
    }
  }
  return d;
}

/** Draw an upper half, then the same half reflected about the axis. */
const MIRROR = `matrix(1 0 0 -1 0 ${2 * CY})`;
const mirrored = (half: ReactElement) => <>{half}<g transform={MIRROR}>{half}</g></>;

const GRID = (() => {
  let d = "";
  for (let x = 20; x <= VIEW_W; x += 40) d += `M${x},0V${VIEW_H}`;
  for (let y = CY % 40; y <= VIEW_H; y += 40) d += `M0,${y}H${VIEW_W}`;
  return d;
})();

/* ---------- fan ---------- */

const FAN_HUB_R = 62;
const FAN_TIP_R = 244;
const FAN_TE = 406;
/** the blades' leading edge bows forward at mid-span */
const fanLeadX = (r: number) => 322 + 0.002 * (r - 150) ** 2;

/** Swept blades seen side-on: each is a leaf whose leading point sits towards its outer end, overlapping the next. */
const FAN_BLADES = (() => {
  const n = 5;
  const step = (FAN_TIP_R - FAN_HUB_R) / n;
  let outline = "";
  let camber = "";
  for (let i = 0; i < n; i++) {
    const rA = FAN_HUB_R + i * step;
    const rB = Math.min(FAN_TIP_R, rA + step * 1.6);
    const rT = rA + 0.7 * (rB - rA);
    const xl = r1(fanLeadX(rT));
    const [yA, yT, yB] = [CY - rB, CY - rT, CY - rA].map(r1);
    outline += `M${FAN_TE},${yB}C${FAN_TE - 40},${r1(yB - 4)} ${r1(xl + 4)},${r1(yT + 30)} ${xl},${yT}`
      + `C${r1(xl + 14)},${r1(yT - 12)} ${FAN_TE - 24},${r1(yA + 2)} ${FAN_TE},${yA}`;
    camber += `M${r1(xl + 7)},${r1(yT + 3)}C${r1(xl + 30)},${r1(yT + 14)} ${FAN_TE - 30},${r1(yT + 22)} ${FAN_TE},${r1(yT + 26)}`;
  }
  return { outline, camber };
})();

const ROOT_SLOTS: Box[] = [345, 356, 367].map((top) => ({ x: 326, w: 8, top, bottom: top + 5 }));

/* ---------- compressors ---------- */

const lpcCasing = (x: number) => 258 + 12 * (1 - (1 - (x - 450) / 87) ** 2);
const lpcHub = (x: number) => 333 - ((x - 406) * 7) / 131;
const LPC_ROTORS: Box[] = [452, 478, 504].map((x) => ({ x, w: 8, top: lpcCasing(x + 4) + 2, bottom: lpcHub(x + 4) - 2 }));
const LPC_VANES: Box[] = [464, 490, 516].map((x) => ({ x, w: 4, top: lpcCasing(x + 2) + 1, bottom: lpcHub(x + 2) - 6 }));

const hpcCasing = (x: number) => 270 + ((x - 537) * 25) / 226;
const hpcHub = (x: number) => 326 + ((x - 537) * 17) / 226;
const HPC_X = Array.from({ length: 11 }, (_, i) => 541 + i * 20.5);
const HPC_ROTORS: Box[] = HPC_X.map((x) => ({ x, w: 9, top: hpcCasing(x + 4.5) + 2, bottom: hpcHub(x + 4.5) - 1 }));
const HPC_VANES: Box[] = HPC_X.map((x) => ({ x: x + 12, w: 5, top: hpcCasing(x + 14.5) + 1, bottom: hpcHub(x + 14.5) - 5 }));
const HPC_DISCS: Box[] = HPC_X.map((x) => ({ x: x + 0.5, w: 8, top: hpcHub(x + 4.5), bottom: 362 }));

/* ---------- combustor ---------- */

const PENCIL_TICKS = Array.from({ length: 10 }, (_, k) => 838 + k * 6)
  .map((x) => `M${x},282L${x + 3},288M${x},315L${x + 3},321`).join("");

/* ---------- turbines ---------- */

const HPT_ROTORS: Box[] = [{ x: 1039, w: 12, top: 298, bottom: 340 }, { x: 1065, w: 12, top: 294, bottom: 339 }];
const HPT_VANES: Box[] = [{ x: 1030, w: 5, top: 299, bottom: 337 }, { x: 1056, w: 5, top: 297, bottom: 336 }];
const HPT_DISCS: Box[] = [{ x: 1039, w: 12, top: 340, bottom: 362 }, { x: 1065, w: 12, top: 339, bottom: 362 }];

const lptShroud = (x: number) => 285 - ((x - 1095) * 33) / 127;
const lptHub = (x: number) => 338 - ((x - 1095) * 22) / 133;
const LPT_X = [1102, 1132, 1162, 1192];
const LPT_ROTORS: Box[] = LPT_X.map((x) => ({ x, w: 13, top: lptShroud(x + 6.5) + 1, bottom: lptHub(x + 6.5) - 1 }));
const LPT_VANES: Box[] = LPT_X.map((x) => ({ x: x + 19, w: 5, top: lptShroud(x + 21.5) + 1, bottom: lptHub(x + 21.5) - 5 }));
const LPT_DISCS: Box[] = LPT_X.map((x) => ({ x, w: 13, top: lptHub(x + 6.5), bottom: 377 }));

/* ---------- static structure: nacelle, bypass duct, core cowl, shafts ---------- */

const INLET_OUTER = "M193,170C191,152 199,141 222,139C300,134 420,131 491,133";
const INLET_INNER = "M193,170C197,161 212,157 240,155C275,152 300,150 330,149L503,149";
const INLET_BAND = `${INLET_OUTER}L491,149L330,149C300,150 275,152 240,155C212,157 197,161 193,170Z`;
const FAN_CASE = "M503,136C512,139 518,142 523,145M503,149C512,150 522,158 535,170";
const FLANGES = "M491,126h12v27h-12ZM523,140h12v32h-12Z";
const AFT_COWL =
  "M535,160C570,178 604,208 652,216C760,222 880,198 995,188C1080,181 1160,179 1218,184C1282,192 1332,222 1361,250"
  + "M535,170C570,192 604,222 652,229C760,235 880,212 995,202C1080,195 1160,193 1215,198C1278,207 1328,231 1361,250";
const CORE_COWL =
  "M450,258C480,254 510,256 537,262L763,288C790,292 800,270 830,262C860,255 940,255 975,262"
  + "C1000,268 1018,288 1045,290C1075,290 1095,272 1125,264C1160,252 1190,243 1215,243C1280,247 1340,268 1386,285";
const CORE_CASING = "M450,258C470,263 500,268 537,270L763,295";
const VANES_AND_STRUTS = "M430,151V331M461,150V256M469,150V256M1112,195L1064,287M1122,195L1074,286M466,331V351M478,331V351";
const SHAFTS = "M338,379H1236M537,362H1082";
const BEARINGS = "M463,351h18v18h-18ZM1083,352h16v16h-16Z";

const STATIC_ART = mirrored(
  <g>
    <path d={hatch([{ x: 190, w: 320, top: 124, bottom: 174 }], 9)} {...hatching} clipPath="url(#bp-cowl)" />
    <path d={`${INLET_OUTER}${INLET_INNER}${FAN_CASE}${AFT_COWL}${CORE_COWL}`} {...casing} />
    <path d={FLANGES} {...fine} />
    <path d={CORE_CASING} {...part} />
    <path d={VANES_AND_STRUTS} {...fine} />
    <path d={SHAFTS} {...part} />
    <path d={BEARINGS} {...fine} />
    <circle cx={472} cy={360} r={6} {...fine} />
    <circle cx={1091} cy={360} r={5} {...fine} />
  </g>,
);

const AIRFLOW = mirrored(
  <g>
    <path className="airflow" vectorEffect={NS}
      d="M418,200C480,204 545,220 600,234C650,246 680,256 720,256C780,256 840,240 900,236C980,232 1080,234 1140,229C1180,225 1200,221 1220,221C1260,222 1300,236 1330,248C1345,254 1355,260 1372,266" />
    <path d="M1368.7,258.3L1378,268L1364.7,269.7" fill="none" stroke="var(--bp-flow, #7091E6)" strokeWidth={1.4} opacity={0.8} vectorEffect={NS} strokeLinejoin="round" />
  </g>,
);

const AXIS = <path d="M215,395H1470" stroke={LINE} strokeWidth={1} strokeDasharray="16 5 3 5" opacity={0.8} vectorEffect={NS} />;

/** Line art for each section, drawn on top of that section's tint. */
const ZONE_ART: Record<ZoneId, ReactElement> = {
  fan: mirrored(
    <g>
      <path d="M239,395C246,366 280,338 337,333H406" {...part} />
      <path d="M262,395C263,384 267,376 274,370" {...fine} />
      <path d={`M340,151C318,200 316,280 337,333M${FAN_TE},151V333`} {...part} />
      <path d={FAN_BLADES.outline} {...part} />
      <path d={FAN_BLADES.camber} {...fine} />
      <path d={boxes(ROOT_SLOTS)} {...fine} />
    </g>,
  ),
  lpc: mirrored(
    <g>
      <path d="M406,333C430,332 460,328 537,326" {...part} />
      <path d={boxes(LPC_ROTORS)} {...part} />
      <path d={hatch(LPC_ROTORS)} {...hatching} />
      <path d={boxes(LPC_VANES)} {...fine} />
    </g>,
  ),
  hpc: mirrored(
    <g>
      <path d="M537,326L763,343" {...part} />
      <path d={boxes(HPC_ROTORS)} {...part} />
      <path d={hatch(HPC_ROTORS)} {...hatching} />
      <path d={boxes(HPC_VANES)} {...fine} />
      <path d={discs(HPC_DISCS)} {...fine} />
    </g>,
  ),
  combustor: mirrored(
    <g>
      <path d="M764,290h6V343h-6ZM770,343H1028" {...part} />
      <path d="M812,273H958C990,273 1008,284 1026,294M812,330H958C990,330 1008,334 1026,338M812,273C797,276 790,290 790,301C790,313 797,327 812,330" {...part} />
      <path d="M800,276V286C800,293 796,297 791,300" {...part} />
      <path d="M832,280h62l16,5l-16,5h-62ZM832,313h62l16,5l-16,5h-62Z" {...fine} />
      <path d={PENCIL_TICKS} {...hatching} />
      <path d="M868,250h10v8h-10ZM952,251h10v8h-10Z" {...fine} />
    </g>,
  ),
  hpt: mirrored(
    <g>
      <path d="M1028,297C1048,298 1075,292 1095,285M1028,341L1095,338" {...part} />
      <path d={boxes(HPT_ROTORS)} {...part} />
      <path d={hatch(HPT_ROTORS)} {...hatching} />
      <path d={boxes(HPT_VANES)} {...fine} />
      <path d={discs(HPT_DISCS)} {...fine} />
    </g>,
  ),
  lpt: mirrored(
    <g>
      <path d="M1095,285C1130,273 1170,261 1222,252M1095,338L1228,316" {...part} />
      <path d={boxes(LPT_ROTORS)} {...part} />
      <path d={hatch(LPT_ROTORS)} {...hatching} />
      <path d={boxes(LPT_VANES)} {...fine} />
      <path d={discs(LPT_DISCS)} {...fine} />
    </g>,
  ),
  nozzle: mirrored(
    <g>
      <path d="M1222,252C1285,257 1340,272 1386,285" {...part} />
      <path d="M1228,316C1300,322 1395,362 1440,388Q1448,393 1449,395" {...part} />
      <path d="M1236,318V395M1240,255V316M1246,256V316" {...fine} />
    </g>,
  ),
};

interface Props {
  severity: Level;
  /** glow per sensor id, 0 to 1 (from attribution.glow); empty before a work order exists */
  glow: Record<string, number>;
  /** suspected fault from the fault fingerprint: only HPC and Fan exist */
  fault: string | null;
  /** sensors the pipeline kept for this fleet */
  kept: string[];
}

export function EngineBlueprint({ severity, glow, fault, kept }: Props) {
  const tint = COLORS[severity];
  const faultZone: ZoneId | null = fault && fault.toLowerCase() === "hpc" ? "hpc" : fault && fault.toLowerCase() === "fan" ? "fan" : null;
  const sensors = drawnSensors(kept);
  const n = sensors.length;
  const railX = (i: number) => (n <= 1 ? VIEW_W / 2 : RAIL_X0 + (i * (RAIL_X1 - RAIL_X0)) / (n - 1));
  const faultBox = ZONES.find((z) => z.id === faultZone);

  return (
    <svg viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} className="blueprint" role="img"
      aria-label={`Turbofan engine blueprint, severity ${severity}${faultBox ? `, suspected fault in the ${faultBox.name}` : ""}`}>
      <defs>
        <filter id="bp-glow" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="8" /></filter>
        <clipPath id="bp-cowl"><path d={INLET_BAND} /></clipPath>
      </defs>
      <path d={GRID} stroke={GRID_LINE} strokeWidth={1} opacity={0.55} vectorEffect={NS} />

      {STATIC_ART}
      {AIRFLOW}

      {/* engine sections: tint, suspected-fault outline, line art, label */}
      {ZONES.map((z) => {
        const isFault = z.id === faultZone;
        return (
          <g key={z.id} id={`bp-zone-${z.id}`} data-zone={z.id}>
            <title>{z.name}</title>
            <path d={z.region} fill={tint} fillOpacity={isFault ? 0.3 : 0.07} stroke={isFault ? tint : "none"}
              strokeWidth={3} strokeLinejoin="round" vectorEffect={NS} />
            {ZONE_ART[z.id]}
            {/* inline style, not the fill attribute: the .bp-zone class colour would override an attribute */}
            <text x={z.labelX} y={LABEL_Y} textAnchor="middle" className={`bp-zone ${isFault ? "fault" : ""}`} style={isFault ? { fill: tint } : undefined}>{z.label}</text>
          </g>
        );
      })}
      {AXIS}

      {faultBox && (
        <text x={faultBox.labelX} y={FAULT_Y} textAnchor="middle" className="bp-fault" fill={tint}>suspected fault</text>
      )}

      {/* sensor callouts */}
      {sensors.map((s, i) => {
        const g = glow[s.id] ?? 0;
        const lit = g > 0;
        const sx = railX(i);
        const px = s.x;
        const py = CY + s.y;
        return (
          <g key={s.id}>
            <title>{`${s.id} ${s.symbol}: ${s.name}`}</title>
            <line x1={sx} y1={RAIL_Y + BADGE_R} x2={px} y2={py} stroke={lit ? tint : DIM} strokeWidth={lit ? 1.8 : 1} opacity={lit ? 0.95 : 0.6} vectorEffect={NS} />
            <circle cx={px} cy={py} r={lit ? 9 : 6} fill={lit ? tint : BG} stroke={lit ? tint : LINE} strokeWidth={1.2} vectorEffect={NS} />
            {lit && <circle cx={sx} cy={RAIL_Y} r={BADGE_R + 18 * g} fill={tint} opacity={0.2 + 0.4 * g} filter="url(#bp-glow)" />}
            <circle cx={sx} cy={RAIL_Y} r={BADGE_R} fill={lit ? tint : PANEL} fillOpacity={1} stroke={lit ? tint : LINE} strokeWidth={lit ? 2.4 : 1.2} vectorEffect={NS} />
            <text x={sx} y={RAIL_Y + 7.5} textAnchor="middle" className="bp-id" fill={lit ? (severity === "HIGH" ? "#1C2340" : "#ffffff") : undefined}>{s.id}</text>
          </g>
        );
      })}
      <text x={VIEW_W / 2} y={LEGEND_Y} textAnchor="middle" className="bp-note">LPC low-pressure compressor · HPC high-pressure compressor · HPT high-pressure turbine · LPT low-pressure turbine</text>
    </svg>
  );
}
