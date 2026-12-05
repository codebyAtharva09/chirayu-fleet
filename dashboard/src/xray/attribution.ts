/**
 * Which sensors the glow is drawn on, and how strongly.
 *
 * A work order stores the sensors pulling its RUL estimate down and by how many cycles (`rul_drivers`).
 * A sensor's glow is its share of the largest driver: g = |c| / max |c|, for the top three only.
 * This is attribution of the estimate, not a measured health value for any engine part.
 */
export type Driver = [string, number];

export function glow(drivers: Driver[] | undefined, top = 3): Record<string, number> {
  if (!drivers || drivers.length === 0) return {};
  const ranked = drivers
    .filter(([, c]) => Number.isFinite(c))
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, top);
  const max = ranked.length ? Math.abs(ranked[0][1]) : 0;
  if (max === 0) return {};
  const out: Record<string, number> = {};
  for (const [id, c] of ranked) out[id] = Math.abs(c) / max;
  return out;
}
