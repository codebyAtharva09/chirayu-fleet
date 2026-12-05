/**
 * Geometry of the engine blueprint, in the drawing's 1640 x 800 viewBox.
 *
 * The engine is drawn as its upper half and mirrored about the axis at y = CY. A radius is a distance
 * from the axis in drawing units (r = CY - y for the upper half). Every number here traces a path
 * drawn in EngineBlueprint.tsx: change the two together.
 */
import type { ZoneId } from "./sensors";

export const VIEW_W = 1640;
export const VIEW_H = 800;
export const CY = 395;

export type Pt = [number, number];

export interface Zone {
  id: ZoneId;
  label: string;
  name: string;
  /** axial extent of the section */
  x0: number;
  x1: number;
  labelX: number;
  /** closed outline of the section, both halves, for the severity tint and the fault outline */
  region: string;
}

/** Close an upper-half outline (axis to axis, left to right) into a full shape mirrored about the axis. */
export function mirrorOutline(top: Pt[]): string {
  const bottom = [...top].reverse().map(([x, y]): Pt => [x, 2 * CY - y]);
  return "M" + [...top, ...bottom].map(([x, y]) => `${x},${y}`).join("L") + "Z";
}

const zone = (id: ZoneId, label: string, name: string, labelX: number, top: Pt[]): Zone => ({
  id, label, name, labelX, x0: top[0][0], x1: top[top.length - 1][0], region: mirrorOutline(top),
});

/** The seven sections, left to right. Each starts where the previous one ends. */
export const ZONES: Zone[] = [
  zone("fan", "Fan", "Fan", 352, [
    [239, 395], [246, 376], [258, 360], [276, 346], [300, 337], [337, 333],
    [327, 295], [322, 245], [324, 215], [330, 180], [340, 151], [410, 151], [410, 395],
  ]),
  zone("lpc", "LPC", "Low-pressure compressor", 474, [[410, 395], [410, 260], [450, 258], [537, 262], [537, 395]]),
  zone("hpc", "HPC", "High-pressure compressor", 650, [[537, 395], [537, 262], [763, 288], [763, 395]]),
  zone("combustor", "Combustor", "Combustor", 896, [
    [763, 395], [763, 288], [778, 286], [795, 280], [815, 268], [830, 262], [870, 257], [900, 257],
    [940, 257], [975, 262], [995, 270], [1009, 278], [1028, 287], [1028, 395],
  ]),
  zone("hpt", "HPT", "High-pressure turbine", 1062, [
    [1028, 395], [1028, 287], [1045, 290], [1066, 287], [1085, 280], [1095, 275], [1095, 395],
  ]),
  zone("lpt", "LPT", "Low-pressure turbine", 1162, [
    [1095, 395], [1095, 275], [1110, 269], [1125, 264], [1150, 256], [1174, 249], [1215, 243], [1228, 243], [1228, 395],
  ]),
  zone("nozzle", "Nozzle", "Nozzle", 1330, [
    [1228, 395], [1228, 244], [1263, 249], [1308, 259], [1349, 272], [1386, 285],
    [1388, 362], [1416, 376], [1433, 384], [1449, 395],
  ]),
];

/** Outer radius of the core (the core cowl) along x, sampled from the drawn cowl path. Ends at the plug tip. */
const CORE_R: Pt[] = [
  [410, 137], [450, 137], [537, 133], [763, 107], [795, 115], [830, 133], [900, 138], [975, 133], [1009, 117],
  [1026, 109], [1045, 105], [1066, 108], [1085, 115], [1096, 120], [1125, 131], [1174, 146], [1215, 152],
  [1263, 146], [1308, 136], [1349, 123], [1386, 110], [1388, 33], [1449, 0],
];

/** Inner radius of the nacelle (inlet wall, fan case, then the outer wall of the bypass duct), sampled from the drawn paths. */
const NACELLE_R: Pt[] = [
  [193, 225], [240, 240], [330, 246], [503, 246], [535, 225], [561, 207], [589, 190], [618, 175], [652, 166],
  [735, 166], [821, 173], [908, 184], [995, 193], [1116, 199], [1215, 197], [1299, 175], [1361, 145],
];

const INLET_X = 193;
const FAN_EXIT_X = 410;
const BYPASS_EXIT_X = 1361;

function interp(points: Pt[], x: number): number {
  if (x <= points[0][0]) return points[0][1];
  for (let i = 1; i < points.length; i++) {
    const [xa, ra] = points[i - 1];
    const [xb, rb] = points[i];
    if (x <= xb) return ra + ((x - xa) / (xb - xa)) * (rb - ra);
  }
  return points[points.length - 1][1];
}

/** Which part of the drawn engine contains the point at axial position x and radius r, if any. */
export function sectionAt(x: number, r: number): ZoneId | "bypass" | null {
  if (r < 0 || x < INLET_X) return null;
  if (x <= FAN_EXIT_X) return r <= interp(NACELLE_R, x) ? "fan" : null;
  if (r <= interp(CORE_R, x)) return ZONES.find((z) => x >= z.x0 && x <= z.x1)?.id ?? null;
  if (x <= BYPASS_EXIT_X && r < interp(NACELLE_R, x)) return "bypass";
  return null;
}
