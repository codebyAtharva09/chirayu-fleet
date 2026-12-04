# Model card — Self-Healing Fleet (predictive maintenance)

Generated from the pipeline run of 2026-11-30T13:06:40 (MLflow run `ae8e486684734c4386da2f7e86732994`); every number below is read from that run's artifacts.

## What it is
- **Purpose:** flag degrading engines early, estimate remaining useful life (RUL) with a calibrated 90% band, and open maintenance work orders automatically; humans handle exceptions and close CRITICAL orders.
- **Models:** Hotelling T² health monitor (anomaly detection, no labels); LightGBM + CNN-GRU RUL blend; Mondrian conformal band; fault-mode fingerprint; rule-based triage agent (no LLM).
- **Deployed versions:** `fleet-FD001` v10, `fleet-FD002` v10, `fleet-FD003` v10, `fleet-FD004` v10 (MLflow registry, alias `champion`).
- **Intended use:** decision support for fleet maintenance planners on engines of the kind it was trained on.
- **Out of scope:** safety certification, engines or sensors unlike the training fleet without retraining, acting without the human exception path.

## Data and protocol
- NASA C-MAPSS FD001–FD004 (simulated turbofans): FD001 100 run to failure / 100 held-out machines, FD002 260 run to failure / 259 held-out machines, FD003 100 run to failure / 100 held-out machines, FD004 249 run to failure / 248 held-out machines.
- **Test protocol:** the official test split; the last observed cycle of every test machine (100/259/100/248, none dropped; histories shorter than the 30-cycle window are padded with their first reading for the CNN-GRU). Training target capped at 125 cycles; RMSE on truth capped at 125 and on uncapped truth; NASA score summed over machines, d = predicted − true.
- **Model settings:** a hyperparameter search on grouped CV of the training machines (24 trials per subset, test sets never loaded) adopts a setting only if it lowers out-of-fold RMSE by at least 2% on at least 4 of 5 folds. Best found: FD001 +2.5% on 3/5 folds, FD002 +0.0% on 0/5 folds, FD003 +1.7% on 5/5 folds, FD004 +0.2% on 3/5 folds. None qualified, so the fixed settings stay: the results are not the product of tuning, and the search shows little accuracy left on the table.
- **Fit scope:** scalers, operating-regime clusters and sensor selection are fit on training machines only; 5-fold CV grouped by machine; the LightGBM/CNN-GRU blend weight is chosen on out-of-fold predictions and the 90% band is calibrated on out-of-fold residuals; hyperparameters are fixed in code, never tuned on the test set; the test answers (RUL files) are used only to score, once per run. Input files are SHA-256 hashed per run.
- **Engine age is an input:** the model sees how many cycles the machine has run in its current life, which any fleet knows at prediction time (it is what fixed-interval servicing uses). Its share of the result is measured below, without it.

## Results on the held-out test machines (official NASA test sets)

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| RMSE (truth capped at 125) | 10.99 | 10.70 | 10.04 | 11.18 |
| 95% bootstrap interval | 9.0–12.9 | 9.3–12.0 | 7.6–12.3 | 9.4–13.0 |
| RMSE, uncapped truth | 12.3 | 23.4 | 11.9 | 24.1 |
| NASA score | 177 | 496 | 207 | 613 |
| Ridge baseline RMSE | 15.8 | 15.3 | 14.3 | 16.5 |
| CNN-GRU alone RMSE | 13.3 | 13.7 | 12.8 | 13.5 |
| 90% band coverage | 0.89 | 0.91 | 0.88 | 0.90 |
| CRITICAL recall (true RUL ≤ 15) | 10/10 | 46/46 | 10/10 | 36/36 |
| CRITICAL precision (true RUL ≤ 30) | 100% | 98% | 95% | 86% |
| T² early false alarms (engines) | 4.0% | 4.2% | 6.0% | 1.6% |
| RMSE with 5% dropouts + spikes | 11.03 | 11.17 | 10.24 | 11.28 |

## Operational evidence
- **Closed-loop replay** of every training engine with out-of-fold models: 709 of 709 engines reached CRITICAL at least 5 cycles before failure at the agent's 20-cycle threshold, the cost optimum once a failure costs 30 or more planned visits; at 15 cycles, cheaper only below that, 708 of 709 would.
- **Maintenance cost against the best fixed-interval schedule** (per fleet, chosen with hindsight): 32% lower (5×), 33% lower (10×), 33% lower (20×), 33% lower (50×), 33% lower (100×). A modelled scenario under an assumed failure cost, not a measured saving. Under the other protocols the saving is 24–36% (core CRITICAL rule at 20 cycles, or the threshold chosen out of sample).
- **Against a weaker fixed baseline** (an interval set from the other folds' shortest life, as a planner without hindsight would; shown for completeness, the deck uses the hindsight baseline above) at 20 cycles: 36% (10×), 40% (20×), 48% (50×), 57% (100×) below fixed-interval servicing, where k× means an in-service failure costs k planned visits. Planning assumption: 50× (a safety-critical engine), where 20 cycles is the cost-optimal threshold; it would be 15 cycles at 5–20×.
- **Agent drills** (sensor-bus failure, model outage; 5 engines each per fleet): FD001 5+5/10 routed to a human; FD002 5+5/10 routed to a human; FD003 5+5/10 routed to a human; FD004 5+5/10 routed to a human; work orders raised from untrusted data: 0; engines downgraded during a drill: 0.
- **Retraining flow, quick check in every pipeline run** (a lighter stand-in model, `rul-fleet`: an FD001-trained LightGBM meets FD003 engines; the served-bundle run follows): drift on 44% of features and error ×1.39 fired the trigger; the challenger cut held-out FD003 RMSE 16.7 → 8.7 and was promoted; the canary check on the next batch of failures kept it; a deliberately broken release (RMSE 35.7) was rolled back automatically.
- **The same loop on the served bundle** (`served_retrain.py`, through the API): fleet-FD001 retrained on FD001 + FD003 cut held-out FD003 RMSE 17.0 → 8.4 and was promoted with open orders carried over; near-failure FD003 test engines with a CRITICAL lower edge went 4 → 14 of 14; gross release defects were blocked by the release check before promotion, and one forced past it was rolled back in 7 s (6–10 s over five runs).
  Drift by two tests: PSI > 0.2 on 44% of features, Wasserstein distance > 0.1 reference spreads on 63%; the RUL predictions themselves shifted (PSI 0.12). PSI's 0.2 cut-off is an industry convention, hence the second test.
  Label delay: a new engine's error is known only when it fails (median 218 cycles later). A model of the champion's own error, trained on reference engines it never saw, estimated its RMSE on the new engines as they arrived at 10.8–11.9 by batch, against 10.5 on its own fleet; the realised RMSE, known only after the failures, was 11.8–15.9. The estimate under-reads the new fault mode, which is concept drift an error model cannot see from inputs; that is why the trigger acts on input drift and realised error, and the estimate is shown only as an early hint.
  Trigger to new champion in 2 s (retraining included); a bad release rolled back 0.4 s after it went live (the stand-in; the served bundle's numbers follow).

## Alarm management (ISA-18.2 terms; full-life replay of every training machine)

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| notifications per machine life | 2.0 | 2.0 | 2.2 | 2.0 |
| notifications per 100 machine-cycles | 0.97 | 0.97 | 0.87 | 0.81 |
| level changes: raw rules → raised | 976 → 406 | 1975 → 1084 | 842 → 412 | 1602 → 907 |
| chatter removed | 58% | 45% | 51% | 43% |
| T² alarm flips: raw → with on-delay | 550 → 234 | 1508 → 650 | 564 → 248 | 887 → 457 |

A notification is a work order opened or escalated, or an exception sent to a human. The persistent T² alarm is an on-delay; stepping down only after a calm spell is a deadband; one order per machine, upgraded in place, is alarm consolidation.

## Fleet capacity (out-of-fold replay of every training machine)

| shop takes | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 75% of the average removal rate | 5 failed waiting, median wait 14 | 21 failed waiting, median wait 14 | 0 failed waiting, median wait 7 | 2 failed waiting, median wait 9 |
| 100% of the average removal rate | 0 failed waiting, median wait 3 | 0 failed waiting, median wait 2 | 0 failed waiting, median wait 2 | 0 failed waiting, median wait 1 |
| 125% of the average removal rate | 0 failed waiting, median wait 2 | 0 failed waiting, median wait 1 | 0 failed waiting, median wait 1 | 0 failed waiting, median wait 1 |
| 150% of the average removal rate | 0 failed waiting, median wait 1 | 0 failed waiting, median wait 0 | 0 failed waiting, median wait 1 | 0 failed waiting, median wait 0 |

Machines enter service at staggered times, so removals arrive at an average rate of machines / mean life per cycle (FD001 0.48, FD002 1.26, FD003 0.40, FD004 1.01). CRITICAL machines queue for a shop sized as a share of that rate and are served smallest remaining lower bound first. A machine still queued when it fails is a capacity breach; its lower bound runs out in the queue first, so a planner sees it coming and can add a slot.

## What drives the result (ablations, paired bootstrap over test engines)

| removed | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| no own-baseline deviation | +0.8 | +2.2 ✱ | +1.9 ✱ | +1.8 ✱ |
| no rolling-window features | -1.1 ✱ | +0.8 ✱ | +0.0 | +0.3 |
| no regime normalisation | +0.0 | +9.2 ✱ | +0.0 | +11.4 ✱ |
| no near-failure weighting | +0.1 | +0.0 | +0.0 | +0.0 |
| no engine age (cycle count) | +2.9 ✱ | +2.0 ✱ | +2.2 ✱ | +2.4 ✱ |

Change in RMSE when one design choice is removed; ✱ = 95% interval excludes zero. These are explanations only: the design was not changed because of them, since choosing by test-set results would leak the test set into the model.

## Results integrity

| check | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Test RMSE, deployed blend | 10.99 | 10.70 | 10.04 | 11.18 |
| Out-of-fold RMSE (every training cycle) | 9.62 | 10.32 | 8.75 | 11.34 |
| LightGBM over 5 seeds (mean ± sd) | 11.04 ± 0.15 | 10.67 ± 0.06 | 10.25 ± 0.09 | 11.26 ± 0.07 |
| LightGBM without engine age | 13.98 | 12.65 | 12.29 | 13.65 |
| Shuffled training targets (control) | 40.7 | 43.0 | 40.8 | 43.2 |

The out-of-fold figure scores every training cycle, a different protocol from the test's last cycle; it is shown as a check that cross-validation and test agree in size, not as a result. The control trains on shuffled targets and must be far worse, or the model is learning something other than degradation.

### Where the error sits (deployed blend, test machines)

| true RUL at the last cycle | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 0-30 | 3.1 (n=25, cover 92%) | 2.6 (n=61, cover 95%) | 2.4 (n=20, cover 95%) | 4.6 (n=53, cover 98%) |
| 31-60 | 4.2 (n=14, cover 100%) | 6.4 (n=41, cover 90%) | 5.1 (n=21, cover 100%) | 9.7 (n=38, cover 97%) |
| 61-125 | 13.8 (n=50, cover 88%) | 15.1 (n=100, cover 85%) | 13.6 (n=44, cover 82%) | 15.0 (n=90, cover 82%) |
| >125 | 13.9 (n=11, cover 73%) | 9.0 (n=57, cover 96%) | 9.3 (n=15, cover 80%) | 9.4 (n=67, cover 90%) |
| history < 50 cycles | 11.2 (n=7) | 12.4 (n=24) | 2.7 (n=3) | 2.1 (n=20) |

RMSE against capped truth, number of machines, and how often the 90% band held. Machines with true RUL above 125 are scored against 125; against their uncapped truth the model underestimates them by design (FD001 -21, FD002 -41, FD003 -18, FD004 -38 cycles on average), which is why the uncapped RMSE is higher on FD002/FD004.
- FD002 by operating regime at the last cycle: regime 0: RMSE 9.4, band held 91% (n=69); regime 1: RMSE 11.9, band held 88% (n=41); regime 2: RMSE 13.1, band held 84% (n=32); regime 3: RMSE 9.9, band held 90% (n=42); regime 4: RMSE 11.4, band held 92% (n=39); regime 5: RMSE 9.2, band held 97% (n=36).
- FD004 by operating regime at the last cycle: regime 0: RMSE 11.5, band held 88% (n=64); regime 1: RMSE 12.1, band held 85% (n=33); regime 2: RMSE 9.7, band held 95% (n=43); regime 3: RMSE 8.4, band held 95% (n=39); regime 4: RMSE 15.2, band held 83% (n=30); regime 5: RMSE 10.0, band held 92% (n=39).

## Limitations
- C-MAPSS is simulated; real fleets need recalibration on their own sensors and failures (the pipeline and the retraining flow are built for that, but the numbers above do not transfer as they are).
- Each test set has 100–259 engines, so RMSE carries an uncertainty of about ±2 cycles (intervals above).
- The headline RMSE caps the truth at 125 cycles, a common protocol for this dataset; uncapped values are higher on FD002/FD004 because many of their test engines are far from failure.
- The edge pack runs the LightGBM part of the blend (it matches the deployed LightGBM exactly; 0.33 cycles from the full blend on average).
- The T² monitor assumes cycles 11–50 are healthy; there are no anomaly labels to check that.
- The streaming API stores every reading in a local SQLite file and rebuilds each engine after a restart; running several API instances would need that store moved to a shared database.

## Human oversight
- Only a technician closes a CRITICAL work order. The agent routes to a human: untrusted data (E0), T² / RUL conflict (E1), band too wide (E2), model unavailable (E3); an engine that cannot be scored past the service age gets an age-based order (R5); these wait in the API's review queue with their reason codes, and an untrusted cycle names the sensors that were missing or implausible.
- Work orders follow a CMMS lifecycle: open → acknowledged → closed with an outcome code (repaired, or no fault found). A no-fault-found closure keeps the machine monitored and mutes the order unless the machine gets worse; close-out records (outcome, finding, severity) are kept as feedback for recalibration. Each order carries an equipment id, a functional location and a deadline (`required_by_cycle`) set from the band's lower edge: a HIGH date follows the latest estimate, a CRITICAL deadline only moves earlier.
- Releases: a new version can score live readings in shadow beside the champion before it serves anything; after promotion, a canary check on the next failures rolls a worse model back automatically.

## Architecture against ISO 13374-2 (condition monitoring and diagnostics of machines)

| ISO 13374 block | This pipeline |
|---|---|
| Data acquisition (DA) | telematics stream / file ingestion (`api.py`, `onboard.py`), data contract |
| Data manipulation (DM) | causal cleaning, operating-regime normalisation, features (`pm/preprocess.py`, `pm/features.py`) |
| State detection (SD) | Hotelling T² health monitor with a persistent-alarm on-delay (`pm/health.py`) |
| Health assessment (HA) | fault-mode fingerprint and per-sensor contributions (`pm/fault_modes.py`) |
| Prognostic assessment (PA) | LightGBM + CNN-GRU RUL with a conformal 90% band (`pm/serving.py`, `pm/conformal.py`) |
| Advisory generation (AG) | triage agent, work orders, review queue, alerts (`pm/agent.py`, `api.py`) |
