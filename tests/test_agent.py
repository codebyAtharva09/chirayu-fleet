"""Every triage-agent rule, one test each."""
from pm.agent import AgentConfig, TriageAgent

HEALTHY = dict(rul_hat=120.0, rul_lo=100.0, rul_hi=125.0, health=0.5, alarm=False)


def step(agent, cycle, unit=1, **kw):
    args = {**HEALTHY, **kw}
    return agent.step(unit, cycle, args["rul_hat"], args["rul_lo"], args["rul_hi"], args["health"], args["alarm"],
                      data_ok=kw.get("data_ok", True))


def test_levels_follow_the_lower_bound():
    assert step(TriageAgent(), 1) == "NORMAL"
    assert step(TriageAgent(), 1, alarm=True) == "WATCH"
    assert step(TriageAgent(), 1, rul_hat=60, rul_lo=40, rul_hi=80) == "HIGH"
    assert step(TriageAgent(), 1, rul_hat=25, rul_lo=15, rul_hi=35) == "CRITICAL"


def test_one_work_order_per_engine_escalates_in_place():
    agent = TriageAgent()
    step(agent, 1, rul_hat=60, rul_lo=38, rul_hi=80)
    step(agent, 2, rul_hat=20, rul_lo=12, rul_hi=30)
    step(agent, 3, rul_hat=18, rul_lo=10, rul_hi=28)
    assert len(agent.work_orders) == 1
    wo = agent.work_orders[1]
    assert [event for _, event, _ in wo.history] == ["OPENED", "ESCALATED"]
    # P1: remove at the next stop, at the latest before the cautious failure estimate (cycle 3 + lower bound 10)
    assert (wo.severity, wo.priority, wo.required_by_cycle, wo.due_in_cycles) == ("CRITICAL", "P1", 13, 10)


def test_critical_never_steps_down_without_a_human():
    agent = TriageAgent()
    step(agent, 1, rul_hat=20, rul_lo=10, rul_hi=30)
    for cycle in range(2, 20):
        assert step(agent, cycle) == "CRITICAL"


def test_high_steps_down_only_after_calm_cycles():
    agent = TriageAgent(AgentConfig(deescalate_after=5))
    step(agent, 1, rul_hat=60, rul_lo=38, rul_hi=80)
    levels = [step(agent, cycle) for cycle in range(2, 8)]
    assert levels == ["HIGH"] * 4 + ["NORMAL", "NORMAL"]


def test_untrusted_data_holds_the_level_and_goes_to_a_human():
    agent = TriageAgent()
    step(agent, 1, alarm=True)
    for cycle in range(2, 6):  # the model now says CRITICAL, but on data the gate rejected
        assert step(agent, cycle, rul_hat=5, rul_lo=1, rul_hi=10, data_ok=False) == "WATCH"
    assert not agent.work_orders
    assert [r[2] for r in agent.reviews] == ["E0 data-quality check failed"]  # one review per episode


def test_model_outage_holds_level_and_falls_back_to_the_fixed_interval():
    agent = TriageAgent(AgentConfig(fixed_interval=100))
    assert step(agent, 90) == "NORMAL"
    assert step(agent, 95, rul_hat=None) == "NORMAL"   # outage, engine still young
    assert step(agent, 100, rul_hat=None) == "HIGH"    # outage, engine reached the service age
    wo = agent.work_orders[1]
    assert wo.rule.startswith("R5") and wo.rul_estimate is None
    assert any(r[2].startswith("E3") for r in agent.reviews)


def test_a_dead_sensor_bus_is_asked_about_again_and_the_fixed_interval_still_protects_the_engine():
    agent = TriageAgent(AgentConfig(fixed_interval=100))
    for cycle in range(96, 102):  # blind from cycle 100: two bad readings change nothing
        assert step(agent, cycle, data_ok=cycle < 100) == "NORMAL"
    assert step(agent, 102, data_ok=False) == "HIGH"  # the third in a row, past the service age
    wo = agent.work_orders[1]
    assert wo.rule.startswith("R5") and wo.rul_estimate is None and wo.suspected_fault == "unknown"
    assert wo.top_sensors == [] and "cannot be scored" in wo.problem  # nothing from the untrusted reading is used
    for cycle in range(103, 145):
        step(agent, cycle, data_ok=False)
    assert [c for _, c, r in agent.reviews if r.startswith("E0")] == [100, 120, 140]
    young = TriageAgent(AgentConfig(fixed_interval=100))
    for cycle in range(1, 60):
        assert step(young, cycle, data_ok=False) == "NORMAL"
    assert not young.work_orders


def test_conflicting_or_uncertain_calls_go_to_a_human():
    agent = TriageAgent()
    step(agent, 1, unit=1, rul_hat=110, rul_lo=90, rul_hi=125, health=20.0)  # T² alarming, RUL model calm
    step(agent, 1, unit=2, rul_hat=60, rul_lo=10, rul_hi=95)                  # band 85 cycles wide on a CRITICAL
    reasons = {u: r for u, _, r in agent.reviews}
    assert reasons[1].startswith("E1") and reasons[2].startswith("E2")


def test_a_persistent_exception_is_queued_once_per_episode():
    agent = TriageAgent(AgentConfig())
    for cycle in range(1, 11):  # health alarm vs a healthy RUL estimate, ten cycles running: one review
        agent.step(1, cycle, rul_hat=120, rul_lo=110, rul_hi=125, health=20, alarm=True)
    assert [r[2] for r in agent.reviews] == ["E1 health alarm contradicts RUL model"]
    agent.step(1, 11, rul_hat=120, rul_lo=110, rul_hi=125, health=0.5, alarm=False)  # one calm cycle: a flicker
    agent.step(1, 12, rul_hat=120, rul_lo=110, rul_hi=125, health=20, alarm=True)    # same episode, not re-queued
    assert len(agent.reviews) == 1
    for cycle in range(13, 17):  # calm for longer than REVIEW_QUIET: the episode is over
        agent.step(1, cycle, rul_hat=120, rul_lo=110, rul_hi=125, health=0.5, alarm=False)
    agent.step(1, 17, rul_hat=120, rul_lo=110, rul_hi=125, health=20, alarm=True)    # a new episode
    assert len(agent.reviews) == 2


def test_rollback_without_a_previous_version_keeps_the_champion(tmp_path, monkeypatch):
    import pytest
    from pm import registry
    monkeypatch.setattr(registry, "STORE", tmp_path / "mlops")
    pytest.importorskip("mlflow")

    class Client:  # the two registry calls rollback needs, without an MLflow store
        aliases = {"champion": "3"}
        def get_model_version_by_alias(self, name, alias):
            if alias not in self.aliases:
                raise registry.MlflowException("no alias", error_code=3002)  # INVALID_PARAMETER_VALUE: no such alias
            return type("V", (), {"version": self.aliases[alias]})()
        def set_registered_model_alias(self, *a):
            raise AssertionError("must not move the champion")
    with pytest.raises(ValueError, match="no previous version"):
        registry.rollback(Client(), "fleet-X", "test")


def test_an_uncertain_call_raises_an_order_that_waits_for_approval():
    agent = TriageAgent()
    step(agent, 1, unit=2, rul_hat=60, rul_lo=10, rul_hi=95)   # CRITICAL lower bound, band 85 cycles wide (E2)
    step(agent, 1, unit=3, rul_hat=12, rul_lo=6, rul_hi=20)    # CRITICAL, narrow band: executable at once
    orders = {wo["unit"]: wo for wo in agent.export()}
    assert orders[2]["severity"] == "CRITICAL" and orders[2]["approval_required"].startswith("E2")
    assert orders[3]["approval_required"] == ""


def test_deadlines_never_start_overdue_and_only_a_hard_deadline_can_be_missed():
    agent = TriageAgent()
    step(agent, 100, unit=1, rul_hat=40, rul_lo=30, rul_hi=50)   # HIGH: plan by 100 + (30 - 20) = 110
    assert agent.export()[0]["required_by_cycle"] == 110
    step(agent, 113, unit=1, rul_hat=24, rul_lo=18, rul_hi=30)   # CRITICAL after the plan-by date: a new hard deadline
    wo = agent.export()[0]
    assert wo["severity"] == "CRITICAL" and wo["required_by_cycle"] == 113 + 18 and wo["overdue_by"] == 0
    step(agent, 125, unit=1, rul_hat=20, rul_lo=16, rul_hi=26)   # a later estimate can't push it back (125+16 > 131)
    assert agent.export()[0]["required_by_cycle"] == 131
    step(agent, 134, unit=1, rul_hat=14, rul_lo=10, rul_hi=20)   # still in service past the deadline: overdue
    assert agent.export()[0]["overdue_by"] == 3


def test_fault_names_stay_put_when_the_fingerprint_is_refit():
    """A refit anchored on the old fingerprint's HPC direction never swaps the names, whatever KMeans numbers first."""
    import numpy as np
    from pm.fault_modes import FaultModeFingerprint
    rng = np.random.default_rng(0)
    sensors = [f"s{i}" for i in (2, 3, 4, 7, 11, 12, 15)]
    hpc, fan = np.array([1, 1, 1, -1, 1, -1, 1.0]), np.array([1, -1, 1, 1, -1, 1, 1.0])
    D = np.vstack([hpc + 0.05 * rng.standard_normal((40, 7)), fan + 0.05 * rng.standard_normal((40, 7))])
    first = FaultModeFingerprint().fit(D, sensors, dict(zip(sensors, hpc)))
    names = list(map(str, first.names_))
    again = FaultModeFingerprint().fit(D[::-1], sensors, dict(zip(first.sensors, first.centroids_[names.index("HPC")])))
    assert (first.predict(D) == again.predict(D)).all() and first.predict(hpc[None])[0] == "HPC"


def test_exceptions_are_queued_once_per_episode_per_code():
    """Two exceptions holding together are each queued once (no E1/E2 ping-pong), and a data fault on every other
    cycle is one episode, not one review per bad cycle."""
    from pm.agent import AgentConfig, TriageAgent
    agent = TriageAgent(AgentConfig(), model_version="t", fleet="FD001")
    for cycle in range(1, 11):
        agent.step(1, cycle, 100.0, 90.0, 110.0, 0.1, False)
        agent._review(1, cycle, "E1 health alarm contradicts the RUL model")
        agent._review(1, cycle, "E2 interval too wide for an automatic call")
    assert sorted(r[2][:2] for r in agent.reviews if r[0] == 1) == ["E1", "E2"]
    for cycle in range(1, 13):
        agent.step(2, cycle, 100.0, 90.0, 110.0, 0.1, False, data_ok=cycle % 2 == 0)
    assert [r[2][:2] for r in agent.reviews if r[0] == 2] == ["E0"]
    for cycle in range(20, 26):  # quiet for longer than REVIEW_QUIET: a new fault is a new episode
        agent.step(2, cycle, 100.0, 90.0, 110.0, 0.1, False, data_ok=cycle != 25)
    assert [r[2][:2] for r in agent.reviews if r[0] == 2] == ["E0", "E0"]
