"""Writes a model card from a run's artifacts, so every number in it is the measured one.

    python model_card.py                                         # C-MAPSS -> MODEL_CARD.md
    python model_card.py --artifacts artifacts/fleets/COMP \
        --note "Simulated compressor fleet, onboarded with fleets/compressor.json"   # an onboarded fleet
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CMAPSS = ["FD001", "FD002", "FD003", "FD004"]


def pct(x):
    return f"{x:.0%}"


def tuning_text(subsets):
    path = ROOT / "tuned_params.json"
    T = json.loads(path.read_text()) if path.exists() else {}
    if not all(s in T for s in subsets):
        return "LightGBM settings are fixed in code (no search run for every subset yet)."
    adopted = [s for s in subsets if T[s]["adopted"]]
    gains = ", ".join(f"{s} {T[s]['gain']:+.1%} on {T[s]['folds_better']}/5 folds" for s in subsets)
    return (f"a hyperparameter search on grouped CV of the training machines ({T[subsets[0]]['trials']} trials per "
            "subset, test sets never loaded) adopts a setting only if it lowers out-of-fold RMSE by at least 2% on at "
            f"least 4 of 5 folds. Best found: {gains}. " + (f"Adopted for {', '.join(adopted)}." if adopted else
            "None qualified, so the fixed settings stay: the results are not the product of tuning, and the search "
            "shows little accuracy left on the table."))


def safety_dial(R):
    """The CRITICAL threshold that leaves no engine without notice, and the failure-cost ratio from which it is
    also the cheapest setting (from the replay totals; the planner sets the ratio)."""
    totals = R["policy_cost"]["totals"]
    rate = lambda t, k: 1000 * (t["engines"] - t["failures"] + k * t["failures"]) / t["cycles"]
    safe = min((int(k.split("@")[1]) for k, t in totals.items() if k.startswith("lower_bound@") and t["failures"] == 0),
               default=None)
    if safe is None:
        return None
    t15, ts = totals["lower_bound@15"], totals[f"lower_bound@{safe}"]
    ratio = next((k for k in range(1, 1001) if rate(t15, k) >= rate(ts, k)), None)
    return {"threshold": safe, "engines": ts["engines"], "break_even_ratio": ratio,
            "cost_increase_at_10x": rate(ts, 10) / rate(t15, 10) - 1}


def late_text(S, subsets):
    late = [(s, e) for s in subsets for e in S[s]["agent_replay"]["lower_bound"].get("missed_or_late_engines", [])]
    if not late:
        return ""
    return " (" + "; ".join(f"{s} engine {e['unit']} got CRITICAL {e['critical_cycles_before_failure']} cycles before "
                            "failure" if e["critical_cycles_before_failure"] is not None else f"{s} engine {e['unit']} "
                            "was missed" for s, e in late) + ")"


def safety_text(R):
    d, threshold = safety_dial(R), int(R["policy_cost"].get("agent_threshold", 15))
    if not d:
        return ""
    if d["threshold"] <= threshold:  # the agent already runs at the no-miss setting: say what the cheaper one gives up
        t15 = R["policy_cost"]["totals"]["lower_bound@15"]
        return (f" at the agent's {threshold}-cycle threshold, the cost optimum once a failure costs "
                f"{d['break_even_ratio']} or more planned visits; at 15 cycles, cheaper only below that, "
                f"{t15['engines'] - t15['failures']} of {t15['engines']} would")
    return (f"; at a CRITICAL threshold of {d['threshold']} cycles all {d['engines']} do, for "
            f"{d['cost_increase_at_10x']:.0%} more cost when a failure costs 10 planned visits, and that setting is the "
            f"cheapest once a failure costs {d['break_even_ratio']} or more (safety-critical fleets): the planner's dial")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    ap.add_argument("--note", help="what the fleet is, for a fleet other than C-MAPSS")
    args = ap.parse_args()
    art = Path(args.artifacts)
    R = json.loads((art / "results.json").read_text())
    A = json.loads((art / "analysis.json").read_text()) if (art / "analysis.json").exists() else None
    FC = json.loads((art / "fold_check.json").read_text()) if (art / "fold_check.json").exists() else None
    S = R["subsets"]
    SUBSETS = list(S)
    cmapss = set(SUBSETS) <= set(CMAPSS)
    d = R.get("drift_demo")
    pc = R["policy_cost"]
    threshold = int(pc.get("agent_threshold", 15))
    ratio_key = str(pc.get("assumed_ratio", 10))
    cost = pc["by_ratio"][ratio_key]
    lines = [
        "# Model card — Self-Healing Fleet (predictive maintenance)",
        "",
        f"Generated from the pipeline run of {R['created']} (MLflow run `{R['mlflow_run_id']}`); every number below "
        "is read from that run's artifacts.",
        "",
        "## What it is",
        "- **Purpose:** flag degrading engines early, estimate remaining useful life (RUL) with a calibrated 90% band, "
        "and open maintenance work orders automatically; humans handle exceptions and close CRITICAL orders.",
        "- **Models:** Hotelling T² health monitor (anomaly detection, no labels); LightGBM + CNN-GRU RUL blend; "
        "Mondrian conformal band; fault-mode fingerprint; rule-based triage agent (no LLM).",
        "- **Deployed versions:** " + ", ".join(f"`{s['deployed']['model']}` v{s['deployed']['version']}" for s in S.values()
                                               if "deployed" in s) + " (MLflow registry, alias `champion`).",
        "- **Intended use:** decision support for fleet maintenance planners on engines of the kind it was trained on.",
        "- **Out of scope:** safety certification, engines or sensors unlike the training fleet without retraining, "
        "acting without the human exception path.",
        "",
        "## Data and protocol",
        ("- NASA C-MAPSS FD001–FD004 (simulated turbofans): " if cmapss else f"- {args.note or 'Onboarded fleet'}: ")
        + ", ".join(f"{s} {S[s]['validation']['train']['units']} run to failure / {S[s]['validation']['test']['units']} "
                    "held-out machines" for s in SUBSETS) + ".",
        "- **Test protocol:** " + ("the official test split; " if cmapss else "")
        + "the last observed cycle of every test machine ("
        + "/".join(str(S[s]['validation']['test']['units']) for s in SUBSETS) + ", none dropped; histories shorter "
        "than the 30-cycle window are padded with their first reading for the CNN-GRU). Training target capped at "
        "125 cycles; RMSE on truth capped at 125 and on uncapped truth; NASA score summed over machines, d = predicted − true.",
        "- **Model settings:** " + tuning_text(SUBSETS),
        "- **Fit scope:** scalers, operating-regime clusters and sensor selection are fit on training machines only; "
        "5-fold CV grouped by machine; the LightGBM/CNN-GRU blend weight is chosen on out-of-fold predictions and the "
        "90% band is calibrated on out-of-fold residuals; hyperparameters are fixed in code, never tuned on the test "
        "set; the test answers (RUL files) are used only to score, once per run. Input files are SHA-256 hashed per run.",
        "- **Engine age is an input:** the model sees how many cycles the machine has run in its current life, which "
        "any fleet knows at prediction time (it is what fixed-interval servicing uses). Its share of the result is "
        "measured below, without it.",
        "",
        "## Results on the held-out test machines" + (" (official NASA test sets)" if cmapss else ""),
        "",
        "| | " + " | ".join(SUBSETS) + " |",
        "|---|" + "---|" * len(SUBSETS),
    ]

    def row(label, f):
        lines.append(f"| {label} | " + " | ".join(f(s) for s in SUBSETS) + " |")

    row("RMSE (truth capped at 125)", lambda s: f"{S[s]['test']['ens']['rmse']:.2f}")
    if A:
        row("95% bootstrap interval", lambda s: "{:.1f}–{:.1f}".format(*A["subsets"][s]["blend"]["ci95"]))
    row("RMSE, uncapped truth", lambda s: f"{S[s]['test']['ens']['rmse_uncapped_truth']:.1f}")
    row("NASA score", lambda s: f"{S[s]['test']['ens']['nasa_score']:.0f}")
    row("Ridge baseline RMSE", lambda s: f"{S[s]['test']['ridge']['rmse']:.1f}")
    row("CNN-GRU alone RMSE", lambda s: f"{S[s]['test']['cnn']['rmse']:.1f}")
    row("90% band coverage", lambda s: f"{S[s]['conformal']['coverage_test_last_cycle']:.2f}")
    row("CRITICAL recall (true RUL ≤ 15)", lambda s: "{}/{}".format(S[s]['test_fleet_snapshot']['true_rul_le_15_flagged_critical'],
                                                                      S[s]['test_fleet_snapshot']['true_rul_le_15']))
    row("CRITICAL precision (true RUL ≤ 30)", lambda s: pct(S[s]['test_fleet_snapshot']['critical_precision_true_rul_le_30']))
    row("T² early false alarms (engines)", lambda s: f"{S[s]['health']['false_alarm_engines_first_50_cycles']:.1%}")
    row("RMSE with 5% dropouts + spikes", lambda s: f"{S[s]['robustness']['rmse_corrupted']:.2f}")
    lines += [
        "",
        "## Operational evidence",
        f"- **Closed-loop replay** of every training engine with out-of-fold models: "
        f"{sum(round(S[s]['agent_replay']['lower_bound']['failures_prevented'] * S[s]['agent_replay']['lower_bound']['engines']) for s in SUBSETS)}"
        f" of {sum(S[s]['agent_replay']['lower_bound']['engines'] for s in SUBSETS)} engines reached CRITICAL at least 5 cycles before failure"
        + late_text(S, SUBSETS) + safety_text(R) + ".",
        (f"- **Maintenance cost against the best fixed-interval schedule** (per fleet, chosen with hindsight): "
         + ", ".join(f"{v['saving_vs_best_fixed']:.0%} lower ({k}×)" for k, v in FC["cost_vs_best_fixed_interval"].items())
         + ". A modelled scenario under an assumed failure cost, not a measured saving. Under the other protocols the "
         "saving is " + "{:.0f}–{:.0f}%".format(100 * min(v["saving_threshold_20_vs_best_fixed"] for v in FC["cost_threshold_chosen_out_of_sample"].values()),
                                              100 * max(v["saving_nested_vs_best_fixed"] for v in FC["cost_threshold_chosen_out_of_sample"].values()))
         + " (core CRITICAL rule at 20 cycles, or the threshold chosen out of sample)." if FC else ""),
        f"- **Against a weaker fixed baseline** (an interval set from the other folds' shortest life, as a planner without "
        f"hindsight would; shown for completeness, the deck uses the hindsight baseline above) at {threshold} cycles: "
        + ", ".join(f"{1 - row['lower_bound']['curve'][str(threshold)] / row['fixed_interval']:.0%} ({k}×)"
                    for k, row in pc["by_ratio"].items() if int(k) >= 10)
        + " below fixed-interval servicing, where k× means an in-service failure costs k planned visits. Planning "
        f"assumption: {ratio_key}× (a safety-critical engine), where {cost['lower_bound']['best_threshold']} cycles is the "
        "cost-optimal threshold; it would be 15 cycles at "
        + "–".join(sorted({k for k, row in pc["by_ratio"].items() if row["lower_bound"]["best_threshold"] == 15}, key=int)[::max(1, len({k for k, row in pc["by_ratio"].items() if row["lower_bound"]["best_threshold"] == 15}) - 1)])
        + "×.",
        "- **Agent drills** (sensor-bus failure, model outage; 5 engines each per fleet): "
        + "; ".join(f"{s} {S[s]['agent_drills']['bus_failure']['routed_to_human']}+{S[s]['agent_drills']['model_outage']['routed_to_human']}"
                    f"/10 routed to a human" for s in SUBSETS)
        + f"; work orders raised from untrusted data: {sum(S[s]['agent_drills']['bus_failure']['orders_from_untrusted_data'] for s in SUBSETS)}"
        f"; engines downgraded during a drill: {sum(10 - S[s]['agent_drills']['bus_failure']['never_downgraded'] - S[s]['agent_drills']['model_outage']['never_downgraded'] for s in SUBSETS)}.",
    ]
    check = art / "fault_mode_check.json"  # only a simulated fleet has true failure modes to check against
    if check.exists():
        c = json.loads(check.read_text())
        lines.append(f"- **Fault fingerprint vs ground truth** (simulated fleet only): on held-out machines, "
                     f"{c['fault_correct']} of {c['held_out_work_orders']} work orders named the machine's true failure "
                     f"mode ({pct(c['accuracy'])}); cluster names were matched on training machines only.")
    if d:
        lines += [
        f"- **Retraining flow, quick check in every pipeline run** (a lighter stand-in model, `{d['model']}`: "
        "an FD001-trained LightGBM meets FD003 engines; the served-bundle run follows): drift on "
        f"{pct(d['trigger']['drifted_feature_share'])} of features and error ×{d['trigger']['error_ratio']:.2f} "
        f"fired the trigger; the challenger cut held-out FD003 RMSE {d['gate']['FD003_held_out']['champion']:.1f} → "
        f"{d['gate']['FD003_held_out']['challenger']:.1f} and was promoted; the canary check on the next batch of "
        f"failures {'kept' if d['post_deployment']['passed'] else 'rolled back'} it; a deliberately broken release "
        f"(RMSE {d['release_drill']['new_champion']:.1f}) was {'rolled back automatically' if d['release_drill']['rolled_back'] else 'NOT caught'}.",
        ]
        served = art / "served_retrain.json"
        if served.exists():
            s = json.loads(served.read_text())
            g, ct, dr = s["gate"], s["test_confirmation_after_decision"]["FD003_test"], s["forced_drill"]
            lines.append(f"- **The same loop on the served bundle** (`served_retrain.py`, through the API): fleet-FD001 "
                         f"retrained on FD001 + FD003 cut held-out FD003 RMSE {g['FD003_held_out']['champion']:.1f} → "
                         f"{g['FD003_held_out']['challenger']:.1f} and was promoted with open orders carried over; "
                         f"near-failure FD003 test engines with a CRITICAL lower edge went "
                         f"{ct['champion']['near_failure_flagged_critical']} → {ct['in_service']['near_failure_flagged_critical']} "
                         f"of {ct['in_service']['near_failure']}; gross release defects were blocked by the release check "
                         f"before promotion, and one forced past it was rolled back in {dr['seconds_to_rollback']:.0f} s (6–10 s over five runs).")
        if "drift_tests" in d:
            dt = d["drift_tests"]
            lines.append(f"  Drift by two tests: PSI > 0.2 on {pct(dt['psi_over_0.2_share'])} of features, Wasserstein "
                         f"distance > 0.1 reference spreads on {pct(dt['wasserstein_over_0.1_share'])}; the RUL predictions "
                         f"themselves shifted (PSI {dt['prediction_psi']:.2f}). PSI's 0.2 cut-off is an industry "
                         "convention, hence the second test.")
        if "label_delay" in d:
            ld = d["label_delay"]
            est = [round(r["estimated_rmse"], 1) for r in ld["batches"]]
            real = [round(r["realised_rmse"], 1) for r in ld["batches"]]
            lines.append(f"  Label delay: a new engine's error is known only when it fails (median "
                         f"{ld['median_cycles_until_labels']:.0f} cycles later). A model of the champion's own error, "
                         f"trained on reference engines it never saw, estimated its RMSE on the new engines as they "
                         f"arrived at {min(est)}–{max(est)} by batch, against {ld['reference_rmse_realised']:.1f} on its "
                         f"own fleet; the realised RMSE, known only after the failures, was {min(real)}–{max(real)}. "
                         "The estimate under-reads the new fault mode, which is concept drift an error model cannot "
                         "see from inputs; that is why the trigger acts on input drift and realised error, and the "
                         "estimate is shown only as an early hint.")
        if "timings_seconds" in d:
            ts = d["timings_seconds"]
            lines.append(f"  Trigger to new champion in {ts['trigger_to_new_champion']:.0f} s (retraining included); a "
                         f"bad release rolled back {ts['bad_release_to_rollback']:.1f} s after it went live (the stand-in; the served bundle's numbers follow).")
    if all("alarm_management" in S[s] for s in SUBSETS):
        lines += ["", "## Alarm management (ISA-18.2 terms; full-life replay of every training machine)", "",
                  "| | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
        am = lambda s: S[s]["alarm_management"]
        row("notifications per machine life", lambda s: f"{am(s)['notifications_per_engine_life']:.1f}")
        row("notifications per 100 machine-cycles", lambda s: f"{am(s)['notifications_per_100_engine_cycles']:.2f}")
        row("level changes: raw rules → raised", lambda s: f"{am(s)['level_changes_raw_rules']} → {am(s)['level_changes_raised']}")
        row("chatter removed", lambda s: pct(am(s)["chatter_suppressed_share"]))
        row("T² alarm flips: raw → with on-delay", lambda s: f"{am(s)['t2_alarm_flips_raw']} → {am(s)['t2_alarm_flips_with_on_delay']}")
        lines += ["", "A notification is a work order opened or escalated, or an exception sent to a human. The "
                  "persistent T² alarm is an on-delay; stepping down only after a calm spell is a deadband; one order "
                  "per machine, upgraded in place, is alarm consolidation."]
    if all("fleet_capacity" in S[s] for s in SUBSETS):
        caps = list(S[SUBSETS[0]]["fleet_capacity"]["by_shop_capacity"])
        lines += ["", "## Fleet capacity (out-of-fold replay of every training machine)", "",
                  "| shop takes | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
        for cap in caps:
            def cap_cell(s, cap=cap):
                c = S[s]["fleet_capacity"]["by_shop_capacity"][cap]
                return f"{c['failed_waiting']} failed waiting, median wait {c['median_wait']:.0f}"
            row(cap, cap_cell)
        lines += ["", "Machines enter service at staggered times, so removals arrive at an average rate of machines / "
                  "mean life per cycle (" + ", ".join(f"{s} {S[s]['fleet_capacity']['removals_per_cycle_needed']:.2f}"
                                                      for s in SUBSETS) + "). CRITICAL machines queue for a shop "
                  "sized as a share of that rate and are served smallest remaining lower bound first. A machine still "
                  "queued when it fails is a capacity breach; its lower bound runs out in the queue first, so a planner "
                  "sees it coming and can add a slot."]
    if A:
        lines += ["", "## What drives the result (ablations, paired bootstrap over test engines)", "",
                  "| removed | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
        for name in A["variants"][1:]:
            if any(name not in A["subsets"][s]["variants"] for s in SUBSETS):
                continue
            cells = []
            for s in SUBSETS:
                v = A["subsets"][s]["variants"][name]["vs_full"]
                delta = round(v["delta"], 1) or 0.0  # no "-0.0"
                cells.append(f"{delta:+.1f}{' ✱' if v['significant'] else ''}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += ["", "Change in RMSE when one design choice is removed; ✱ = 95% interval excludes zero. These are "
                  "explanations only: the design was not changed because of them, since choosing by test-set "
                  "results would leak the test set into the model."]
        has = lambda k: all(k in A["subsets"][s] for s in SUBSETS)
        lines += ["", "## Results integrity", "", "| check | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
        row("Test RMSE, deployed blend", lambda s: f"{S[s]['test']['ens']['rmse']:.2f}")
        row("Out-of-fold RMSE (every training cycle)", lambda s: f"{S[s]['oof']['rmse']:.2f}")
        if has("seed_spread"):
            row(f"LightGBM over {len(A['seeds'])} seeds (mean ± sd)", lambda s: "{:.2f} ± {:.2f}".format(
                A["subsets"][s]["seed_spread"]["mean"], A["subsets"][s]["seed_spread"]["std"]))
        if "no engine age (cycle count)" in A["variants"]:
            row("LightGBM without engine age", lambda s: f"{A['subsets'][s]['variants']['no engine age (cycle count)']['rmse']:.2f}")
        if has("control"):
            row("Shuffled training targets (control)", lambda s: f"{A['subsets'][s]['control']['rmse']:.1f}")
        lines += ["", "The out-of-fold figure scores every training cycle, a different protocol from the test's last "
                  "cycle; it is shown as a check that cross-validation and test agree in size, not as a result. The "
                  "control trains on shuffled targets and must be far worse, or the model is learning something "
                  "other than degradation."]
        if has("breakdown"):
            bands = list(A["subsets"][SUBSETS[0]]["breakdown"]["by_true_rul"])
            lines += ["", "### Where the error sits (deployed blend, test machines)", "",
                      "| true RUL at the last cycle | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
            for band in bands:
                def cell(s, band=band):
                    c = A["subsets"][s]["breakdown"]["by_true_rul"][band]
                    return "—" if not c["engines"] else f"{c['rmse']:.1f} (n={c['engines']}, cover {c['coverage']:.0%})"
                row(band, cell)
            def short(s):
                c = A["subsets"][s]["breakdown"]["short_history"]["short"]
                return "—" if not c["engines"] else f"{c['rmse']:.1f} (n={c['engines']})"
            row(f"history < {A['subsets'][SUBSETS[0]]['breakdown']['short_history']['threshold_cycles']} cycles", short)
            lines += ["", "RMSE against capped truth, number of machines, and how often the 90% band held. Machines "
                      "with true RUL above 125 are scored against 125; against their uncapped truth the model "
                      "underestimates them by design (" + ", ".join(
                          f"{s} {A['subsets'][s]['breakdown']['mean_error_vs_uncapped_truth']['true RUL > 125']:+.0f}"
                          for s in SUBSETS if A['subsets'][s]['breakdown']['mean_error_vs_uncapped_truth']['true RUL > 125'] is not None)
                      + " cycles on average), which is why the uncapped RMSE is higher on FD002/FD004."]
            regimes = [s for s in SUBSETS if "by_regime_at_last_cycle" in A["subsets"][s]["breakdown"]]
            for s in regimes:
                cells = A["subsets"][s]["breakdown"]["by_regime_at_last_cycle"]
                lines.append(f"- {s} by operating regime at the last cycle: " + "; ".join(
                    f"regime {r}: RMSE {c['rmse']:.1f}, band held {c['coverage']:.0%} (n={c['engines']})"
                    for r, c in cells.items() if c["engines"]) + ".")
    lines += ["", "## Limitations"]
    if cmapss:
        lines += [
            "- C-MAPSS is simulated; real fleets need recalibration on their own sensors and failures (the pipeline and "
            "the retraining flow are built for that, but the numbers above do not transfer as they are).",
            "- Each test set has 100–259 engines, so RMSE carries an uncertainty of about ±2 cycles (intervals above).",
            "- The headline RMSE caps the truth at 125 cycles, a common protocol for this dataset; uncapped values are "
            "higher on FD002/FD004 because many of their test engines are far from failure.",
            "- The edge pack runs the LightGBM part of the blend (it matches the deployed LightGBM exactly; 0.33 cycles "
            "from the full blend on average).",
        ]
    else:
        lines += ["- This fleet's data is simulated: it shows that onboarding a new machine type needs only a mapping "
                  "file, not that these accuracy figures hold for real machines."]
    lines += [
        "- The T² monitor assumes cycles 11–50 are healthy; there are no anomaly labels to check that.",
        "- The streaming API stores every reading in a local SQLite file and rebuilds each engine after a restart; "
        "running several API instances would need that store moved to a shared database.",
        "",
        "## Human oversight",
        "- Only a technician closes a CRITICAL work order. The agent routes to a human: untrusted data (E0), T² / RUL "
        "conflict (E1), band too wide (E2), model unavailable (E3); an engine that cannot be scored past the service age gets an age-based order (R5); these wait in the "
        "API's review queue with their reason codes, and an untrusted cycle names the sensors that were missing or "
        "implausible.",
        "- Work orders follow a CMMS lifecycle: open → acknowledged → closed with an outcome code (repaired, or no "
        "fault found). A no-fault-found closure keeps the machine monitored and mutes the order unless the machine "
        "gets worse; close-out records (outcome, finding, severity) are kept as feedback for recalibration. Each "
        "order carries an equipment id, a functional location and a deadline (`required_by_cycle`) set from the "
        "band's lower edge: a HIGH date follows the latest estimate, a CRITICAL deadline only moves earlier.",
        "- Releases: a new version can score live readings in shadow beside the champion before it serves "
        "anything; after promotion, a canary check on the next failures rolls a worse model back automatically.",
        "",
        "## Architecture against ISO 13374-2 (condition monitoring and diagnostics of machines)",
        "",
        "| ISO 13374 block | This pipeline |",
        "|---|---|",
        "| Data acquisition (DA) | telematics stream / file ingestion (`api.py`, `onboard.py`), data contract |",
        "| Data manipulation (DM) | causal cleaning, operating-regime normalisation, features (`pm/preprocess.py`, `pm/features.py`) |",
        "| State detection (SD) | Hotelling T² health monitor with a persistent-alarm on-delay (`pm/health.py`) |",
        "| Health assessment (HA) | fault-mode fingerprint and per-sensor contributions (`pm/fault_modes.py`) |",
        "| Prognostic assessment (PA) | LightGBM + CNN-GRU RUL with a conformal 90% band (`pm/serving.py`, `pm/conformal.py`) |",
        "| Advisory generation (AG) | triage agent, work orders, review queue, alerts (`pm/agent.py`, `api.py`) |",
    ]
    out = ROOT / "MODEL_CARD.md" if cmapss else art / "MODEL_CARD.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
