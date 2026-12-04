from dataclasses import asdict, dataclass, field

LEVELS = ["NORMAL", "WATCH", "HIGH", "CRITICAL"]

ACTIONS = {
    "HIGH": "Plan shop visit before due cycle; reserve parts and slot",
    "CRITICAL": "Remove from service at next stop; inspect for the suspected fault",
}


@dataclass
class AgentConfig:
    critical_rul: float = 20      # lower edge of the 90% band at or below this -> pull the engine now. The replay's cost sweep
                                  # makes 20 the cheapest threshold once an in-service failure costs >= 30 planned
                                  # visits (safety-critical engines); 15 would be cheaper only below that
    high_rul: float = 40          # -> schedule maintenance and order parts
    conflict_health: float = 15.0 # health score typical of < 30 cycles left while the RUL model says healthy -> human
    conflict_rul: float = 100
    max_width: float = 70         # interval this wide on a HIGH/CRITICAL call -> human
    deescalate_after: int = 5     # consecutive calmer cycles before stepping down a level
    fixed_interval: float = None  # fallback service age (cycles), used only while the engine cannot be scored: no model
                                  # answer (E3), or untrusted data (E0) for blind_after consecutive cycles
    blind_after: int = 3
    review_repeat: int = 20       # an engine still unscored this many cycles after its review is queued again


@dataclass
class WorkOrder:
    wo_id: str
    unit: int
    priority: str
    severity: str
    opened_cycle: int
    due_in_cycles: int
    rul_estimate: float
    rul_interval_90: tuple
    health_score: float
    top_sensors: list
    suspected_fault: str
    action: str
    rule: str
    model_version: str
    history: list = field(default_factory=list)
    # CMMS-shaped fields (the intersection of SAP PM notifications, IBM Maximo and ISO 14224 records)
    equipment_id: str = ""
    functional_location: str = ""
    # HIGH: a planning target, the cycle the cautious estimate reaches the CRITICAL threshold (it follows the latest
    # estimate). CRITICAL: a hard deadline, the cycle of the cautious failure estimate (lower edge of the band),
    # set when the order turns CRITICAL and from then on only moved earlier.
    required_by_cycle: int = None
    problem: str = ""
    cause: str = "suspected; to be confirmed at inspection"
    # set when the call behind the order was too uncertain (E2) or contradicted (E1): the order is a
    # recommendation that an engineer must approve (acknowledge) before it is executed
    approval_required: str = ""
    # cycles past the deadline while the order is still open: the deadline never moves later, so an order nobody
    # has acted on shows how late it is instead of a fresh deadline
    overdue_by: int = 0
    # the severity the current approval request was raised at: an escalation on another uncertain call asks again
    approval_severity: str = ""


class TriageAgent:
    """Rule-based triage, no LLM. Reads model outputs every cycle, keeps exactly one work
    order per engine, escalates at once, steps down only after a stable run (never out of
    CRITICAL without a human) and routes contradictory or low-confidence calls to a human."""

    def __init__(self, cfg=None, model_version="v1", fleet="fleet", life=1):
        """life: which life of the engines this agent watches (an overhaul starts the next one)."""
        self.cfg = cfg or AgentConfig()
        self.model_version = model_version
        self.fleet, self.life = fleet, life
        self.state = {}
        self.work_orders = {}
        self.reviews = []
        # alarm-management counters (ISA-18.2 style): level changes the raw rules asked for vs those raised
        self.stats = {"cycles": 0, "raw_level_changes": 0, "level_changes": 0, "downgrades_held": 0}

    def classify(self, rul_lo, alarm):
        c = self.cfg
        if rul_lo <= c.critical_rul:
            return "CRITICAL", f"R1 RUL lower bound <= {c.critical_rul:g}"
        if rul_lo <= c.high_rul:
            return "HIGH", f"R2 RUL lower bound <= {c.high_rul:g}"
        if alarm:
            return "WATCH", "R3 persistent health alarm"
        return "NORMAL", "R4 within limits"

    REVIEW_QUIET = 3  # cycles without an exception before the same exception may be queued again

    def _review(self, unit, cycle, reason, repeat=False):
        """Queue an exception for a human once per episode, per exception code: two exceptions that hold together (E1
        and E2) are each queued once, and a code is queued again only after REVIEW_QUIET cycles without it. With
        `repeat` (an engine that cannot be scored) it is queued again every review_repeat cycles while it lasts."""
        st = self.state[unit]
        code = reason[:2]
        active = st.setdefault("active_reviews", {})
        queued = st.setdefault("queued_at", {})
        if code not in active:
            self.reviews.append((unit, cycle, reason))
            queued[code] = int(cycle)
        elif repeat and int(cycle) - queued[code] >= self.cfg.review_repeat:
            self.reviews.append((unit, cycle, f"{reason} (unresolved, cycle {int(cycle)})"))
            queued[code] = int(cycle)
        active[code] = int(cycle)

    def step(self, unit, cycle, rul_hat, rul_lo, rul_hi, health, alarm, top_sensors=(), fault=None, data_ok=True):
        """rul_hat=None means the model service gave no answer this cycle."""
        c = self.cfg
        st = self.state.setdefault(unit, {"level": "NORMAL", "calm": 0})
        active = st.get("active_reviews", {})
        for code in [k for k, last in active.items() if int(cycle) - last > self.REVIEW_QUIET]:
            del active[code]  # quiet long enough: the episode is over
        if not data_ok or rul_hat is None:
            # untrustworthy input is never acted on and an outage gives nothing to act on: the level is held and a
            # person is asked. The engine's age needs neither, so the fixed-interval schedule still protects old engines.
            st["blind"] = st.get("blind", 0) + 1
            self._review(unit, cycle, "E0 data-quality check failed" if not data_ok else "E3 model unavailable",
                         repeat=True)
            waited = data_ok or st["blind"] >= c.blind_after  # a few bad readings are normal; a dead bus is not
            if (c.fixed_interval and waited and cycle >= c.fixed_interval
                    and LEVELS.index(st["level"]) < LEVELS.index("HIGH")):
                st["level"], st["calm"] = "HIGH", 0
                score, sensors, cause = (health, top_sensors, fault) if data_ok else (0.0, (), None)  # nothing untrusted
                self._upsert(unit, cycle, "HIGH", f"R5 fixed-interval fallback at {c.fixed_interval:g} cycles",
                             None, None, None, score, sensors, cause)
            return st["level"]
        st["blind"] = 0
        level, rule = self.classify(rul_lo, alarm)
        self.stats["cycles"] += 1
        if level != st.get("raw", "NORMAL"):
            self.stats["raw_level_changes"] += 1
        st["raw"] = level
        before = st["level"]
        hold = None
        if health >= c.conflict_health and rul_hat >= c.conflict_rul:
            hold = "E1 health alarm contradicts RUL model"
            self._review(unit, cycle, hold)
        if LEVELS.index(level) >= 2 and rul_hi - rul_lo > c.max_width:
            hold = "E2 interval too wide for an automatic call"
            self._review(unit, cycle, hold)

        cur = LEVELS.index(st["level"])
        new = LEVELS.index(level)
        if new > cur:
            st["level"], st["calm"] = level, 0
        elif new < cur and st["level"] != "CRITICAL":
            st["calm"] += 1
            if st["calm"] >= c.deescalate_after:
                st["level"], st["calm"] = level, 0
        else:
            if st["calm"]:  # a calmer spell ended before the step-down: the hysteresis held the level
                self.stats["downgrades_held"] += 1
            st["calm"] = 0
        if st["level"] != before:
            self.stats["level_changes"] += 1

        if st["level"] in ("HIGH", "CRITICAL"):
            self._upsert(unit, cycle, st["level"], rule, rul_hat, rul_lo, rul_hi, health, top_sensors, fault)
            wo = self.work_orders[unit]
            if hold and (not wo.approval_required
                         or LEVELS.index(st["level"]) > LEVELS.index(wo.approval_severity or "NORMAL")):
                # never an automatic removal on a call the agent itself flagged: the order waits for an engineer, and
                # an approval given for a HIGH call does not carry over to a later uncertain CRITICAL one
                wo.approval_required, wo.approval_severity = f"{hold} (cycle {int(cycle)})", st["level"]
        return st["level"]

    def _upsert(self, unit, cycle, severity, rule, rul_hat, rul_lo, rul_hi, health, top_sensors, fault):
        """rul_* are None for a fallback order raised while the model was unavailable."""
        if severity == "CRITICAL":  # act before the cautious failure estimate
            due = 1 if rul_lo is None else max(1, int(rul_lo))
        else:  # plan the visit before the cautious estimate reaches the CRITICAL threshold
            due = 1 if rul_lo is None else max(1, int(rul_lo - self.cfg.critical_rul))
        deadline = int(cycle) + due
        estimate = None if rul_hat is None else round(float(rul_hat), 1)
        band = None if rul_lo is None else (round(float(rul_lo), 1), round(float(rul_hi), 1))
        wo = self.work_orders.get(unit)
        if wo is None:
            wo = WorkOrder(
                wo_id=f"WO-{self.fleet}-{unit:03d}-L{self.life}", unit=unit,
                priority="P1" if severity == "CRITICAL" else "P2", severity=severity,
                opened_cycle=int(cycle), due_in_cycles=due, rul_estimate=estimate, rul_interval_90=band,
                health_score=round(float(health), 2), top_sensors=list(top_sensors),
                suspected_fault=fault or "unknown",
                action=ACTIONS[severity], rule=rule, model_version=self.model_version,
                equipment_id=f"{self.fleet}-{unit:03d}", functional_location=f"FLEET/{self.fleet}/UNIT-{unit:03d}",
                required_by_cycle=deadline,
            )
            wo.history.append((int(cycle), "OPENED", severity))
            self.work_orders[unit] = wo
        elif LEVELS.index(severity) > LEVELS.index(wo.severity):
            wo.severity, wo.priority, wo.action, wo.rule, wo.due_in_cycles = severity, "P1", ACTIONS[severity], rule, due
            wo.history.append((int(cycle), "ESCALATED", severity))
            wo.required_by_cycle = deadline  # a new, hard deadline starts with the CRITICAL call
        if wo.severity == "CRITICAL":
            wo.required_by_cycle = min(wo.required_by_cycle, deadline)  # a hard deadline is never pushed back
        else:
            wo.required_by_cycle = deadline  # a HIGH planning target follows the latest cautious estimate
        wo.due_in_cycles = max(0, wo.required_by_cycle - int(cycle))
        # only a hard (CRITICAL) deadline can be overdue: the engine is still in service past its cautious failure estimate
        wo.overdue_by = max(0, int(cycle) - wo.required_by_cycle) if wo.severity == "CRITICAL" else 0
        if estimate is not None:
            wo.rul_estimate, wo.rul_interval_90 = estimate, band
        wo.health_score = round(float(health), 2)
        wo.top_sensors = list(top_sensors)
        wo.suspected_fault = fault or wo.suspected_fault
        wo.problem = (f"{wo.suspected_fault} degradation (predicted)" if estimate is not None or wo.rul_estimate is not None
                      else "fixed-interval service due: the engine cannot be scored")

    def export(self):
        return [asdict(w) for w in self.work_orders.values()]
