/**
 * Client for the Chirayu maintenance API (api.py), reached through the dashboard server's /api proxy.
 * Every call returns parsed JSON or throws an ApiError with the service's own message.
 */
const BASE = "./api";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) } });
  } catch {
    throw new ApiError(0, "the API cannot be reached");
  }
  const text = await res.text();
  let body: unknown = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = text; }
  if (!res.ok) {
    const detail = body && typeof body === "object" && "detail" in body ? (body as { detail: unknown }).detail : body;
    throw new ApiError(res.status, typeof detail === "string" ? detail : `HTTP ${res.status}`);
  }
  return body as T;
}
const post = <T>(path: string, data: unknown) => call<T>(path, { method: "POST", body: JSON.stringify(data) });

export interface Health {
  status: string;
  champion_versions: Record<string, string>;
  serving_versions: Record<string, string>;
  live_engines: number;
  live_work_orders: number;
  stale_models: string[];
  auth_required: boolean;
}

export interface ApiOrder {
  wo_id: string; unit: number; fleet?: string; life?: number; priority: string; severity: string; status: string;
  opened_cycle: number; required_by_cycle: number; due_in_cycles?: number; overdue?: boolean; overdue_by?: number;
  rul_estimate: number; rul_interval_90: [number, number]; suspected_fault: string; action: string; rule: string;
  top_sensors: string[]; approval_required?: string; registry_version?: string; model_version?: string;
  acknowledgement?: { technician: string; at: string } | null; closure?: { technician: string; outcome: string; finding: string } | null;
}

export interface StreamState {
  unit: number; life: number; cycle: number; level: string; rul_estimate: number | null; rul_interval_90: [number, number] | null;
  health_score?: number; data_ok?: boolean; work_order?: ApiOrder | null;
}

export interface LiveEngine { unit: number; life: number; cycles: number; level?: string; rul_estimate?: number; rul_interval_90?: [number, number]; data_ok?: boolean }
export interface Review { fleet: string; unit: number; life: number | null; cycle: number; code: string; reason: string; suspect_sensors: string[] }
export interface Note { event: string; at?: string; work_order?: { wo_id?: string; severity?: string; unit?: number } }
export interface ModelAge { version?: string; age_days?: number; confirmed_failures?: number; stale?: boolean; [k: string]: unknown }
export interface Shadow { [challenger: string]: { champion: string; readings: number; mean_abs_rul_difference: number | null; same_level_share: number } }
export interface ReleaseCheck { fleet: string; from: string | number; to: string | number; at: string; result: string; [k: string]: unknown }

export const api = {
  health: () => call<Health>("/health"),
  snapshotOrders: (fleet: string) => call<ApiOrder[]>(`/fleets/${fleet}/work-orders?status=all`),
  liveOrders: () => call<ApiOrder[]>("/live/work-orders?status=all"),
  live: (fleet: string) => call<LiveEngine[]>(`/fleets/${fleet}/live`),
  reviews: () => call<Review[]>("/live/reviews"),
  notifications: () => call<Note[]>("/notifications?limit=30"),
  modelAge: (fleet: string) => call<ModelAge>(`/fleets/${fleet}/model-age`),
  shadow: (fleet: string) => call<Shadow>(`/fleets/${fleet}/shadow`),
  releaseChecks: (fleet: string) => call<ReleaseCheck[]>(`/fleets/${fleet}/release-checks`),
  reading: (fleet: string, unit: number, reading: Record<string, number>) => post<StreamState>(`/fleets/${fleet}/engines/${unit}/readings`, reading),
  acknowledge: (id: string, technician: string) => post<ApiOrder>(`/work-orders/${encodeURIComponent(id)}/acknowledge`, { technician }),
  approve: (id: string, engineer: string, decision: "approve" | "reject") => post<ApiOrder>(`/work-orders/${encodeURIComponent(id)}/approve`, { engineer, decision }),
  close: (id: string, technician: string, outcome: "repaired" | "no_fault_found", finding: string) =>
    post<ApiOrder>(`/work-orders/${encodeURIComponent(id)}/close`, { technician, outcome, finding, action_taken: outcome === "repaired" ? "component replaced" : "none" }),
};
