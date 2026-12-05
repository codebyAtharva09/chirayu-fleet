import engineRaw from "./data/engine.json";
import fleetRaw from "./data/fleet.json";
import ordersRaw from "./data/orders.json";
import resultsRaw from "./data/results.json";

export const LEVELS = ["NORMAL", "WATCH", "HIGH", "CRITICAL"] as const;
export type Level = (typeof LEVELS)[number];
export const COLORS: Record<Level, string> = {
  NORMAL: "#2e9e6e",
  WATCH: "#0096d6",
  HIGH: "#e9a21b",
  CRITICAL: "#d7263d",
};

export type HistoryEvent = [number, string, string];

export interface WorkOrder {
  wo_id: string;
  unit: number;
  priority: string;
  severity: Level;
  opened_cycle: number;
  due_in_cycles: number;
  required_by_cycle: number;
  rul_estimate: number;
  rul_interval_90: [number, number];
  top_sensors: string[];
  suspected_fault: string;
  action: string;
  rule: string;
  model_version: string;
  equipment_id: string;
  functional_location: string;
  history: HistoryEvent[];
  rul_drivers?: [string, number][];
}

export interface Engine {
  unit: number;
  cycle: number[];
  true_rul: number[];
  pred: number[];
  lo90: number[];
  hi90: number[];
  health: number[];
  level: Level[];
  work_order: WorkOrder;
}

export interface FleetUnit {
  pred: number[];
  lo: number[];
  hi: number[];
  lvl: number[];
  true: number[];
  h: number[];
}

export interface FleetResult {
  rmse: number;
  ridge: number;
  nasa: number;
  coverage: number;
  rmse_uncapped: number;
  critical_recall: [number, number];
  critical_precision: number;
  engines: number;
  detected_before_failure: number;
  median_lead: number;
}

export interface Results {
  near_failure_in_time: [number, number];
  fleets: Record<string, FleetResult>;
  cost: { ratio: number; fixed: number; agent: number; threshold: number };
  sensors: Record<string, { kept: string[]; dropped: string[] }>;
  drills: {
    cycles: number;
    bus_failure: { engines: number; routed_to_human: number; never_downgraded: number; orders_from_untrusted_data: number };
    model_outage: { engines: number; routed_to_human: number; never_downgraded: number; fallback_orders: number };
  };
  drift: {
    trigger: { drifted_feature_share: number; error_ratio: number; thresholds: { drifted_feature_share: number; error_ratio: number }; fired: boolean };
    gate: Record<string, { champion: number; challenger: number }>;
    post_deployment: { new_champion: number; previous: number; passed: boolean };
    release_drill: { defect: string; rolled_back: boolean; agreement: number; seconds_to_rollback: number };
    timings_seconds: { retrain_to_promotion: number };
    flow_engines: { incoming_train: number; incoming_gate: number; reference_guard: number; incoming_post: number };
    registry: { start: string; challenger: string; drill: string; champion_after_flow: string };
    top_drifted: Record<string, number>;
    test_confirmation_after_decision: Record<string, { initial: number; in_service: number }>;
  };
}

export const engine = engineRaw as unknown as Engine;
export const fleet = (fleetRaw as unknown as { units: Record<string, FleetUnit> }).units;
export const orders = ordersRaw as unknown as WorkOrder[];
export const results = resultsRaw as unknown as Results;

export const levelName = (i: number): Level => LEVELS[Math.max(0, Math.min(3, i))];
