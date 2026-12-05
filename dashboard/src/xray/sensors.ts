/**
 * The C-MAPSS sensors and where each one sits on a turbofan. Names follow NASA's published sensor table
 * (checked against several papers that reproduce it). Positions are drawing coordinates in the blueprint's
 * 1640 x 800 viewBox, not measurements: `x` is absolute, `y` is the offset from the engine axis (negative is up).
 * `section` is the part of the engine the sensor reads; the tests check that each dot is drawn inside it.
 */
export type ZoneId = "fan" | "lpc" | "hpc" | "combustor" | "hpt" | "lpt" | "nozzle";
export type Section = ZoneId | "bypass";

export interface Sensor {
  id: string;
  symbol: string;
  name: string;
  section: Section;
  x: number;
  y: number;
}

export const SENSORS: Sensor[] = [
  { id: "s1", symbol: "T2", name: "Total temperature at fan inlet", section: "fan", x: 300, y: -190 },
  { id: "s2", symbol: "T24", name: "Total temperature at LPC outlet", section: "lpc", x: 526, y: -95 },
  { id: "s3", symbol: "T30", name: "Total temperature at HPC outlet", section: "hpc", x: 724, y: -84 },
  { id: "s4", symbol: "T50", name: "Total temperature at LPT outlet", section: "lpt", x: 1222, y: -105 },
  { id: "s5", symbol: "P2", name: "Pressure at fan inlet", section: "fan", x: 312, y: -120 },
  { id: "s6", symbol: "P15", name: "Total pressure in bypass duct", section: "bypass", x: 600, y: -160 },
  { id: "s7", symbol: "P30", name: "Total pressure at HPC outlet", section: "hpc", x: 740, y: -70 },
  { id: "s8", symbol: "Nf", name: "Physical fan speed", section: "fan", x: 366, y: -16 },
  { id: "s9", symbol: "Nc", name: "Physical core speed", section: "hpc", x: 596, y: -33 },
  { id: "s10", symbol: "epr", name: "Engine pressure ratio (P50/P2)", section: "nozzle", x: 1290, y: -112 },
  { id: "s11", symbol: "Ps30", name: "Static pressure at HPC outlet", section: "hpc", x: 756, y: -58 },
  { id: "s12", symbol: "phi", name: "Ratio of fuel flow to Ps30", section: "combustor", x: 804, y: -110 },
  { id: "s13", symbol: "NRf", name: "Corrected fan speed", section: "fan", x: 390, y: -16 },
  { id: "s14", symbol: "NRc", name: "Corrected core speed", section: "hpc", x: 676, y: -33 },
  { id: "s15", symbol: "BPR", name: "Bypass ratio", section: "bypass", x: 700, y: -140 },
  { id: "s16", symbol: "farB", name: "Burner fuel-air ratio", section: "combustor", x: 900, y: -100 },
  { id: "s17", symbol: "htBleed", name: "Bleed enthalpy", section: "hpc", x: 640, y: -112 },
  { id: "s18", symbol: "Nf_dmd", name: "Demanded fan speed", section: "fan", x: 290, y: -24 },
  { id: "s19", symbol: "PCNfR_dmd", name: "Demanded corrected fan speed", section: "fan", x: 268, y: -18 },
  { id: "s20", symbol: "W31", name: "HPT coolant bleed", section: "hpt", x: 1045, y: -70 },
  { id: "s21", symbol: "W32", name: "LPT coolant bleed", section: "lpt", x: 1146, y: -80 },
];

const BY_ID = new Map(SENSORS.map((s) => [s.id, s]));

export const sensorById = (id: string): Sensor | undefined => BY_ID.get(id);

/** Sensors to draw: only those the pipeline kept, left to right along the engine so callout lines do not cross. */
export function drawnSensors(kept: string[]): Sensor[] {
  return kept
    .map((id) => BY_ID.get(id))
    .filter((s): s is Sensor => s !== undefined)
    .sort((a, b) => a.x - b.x || a.y - b.y);
}
