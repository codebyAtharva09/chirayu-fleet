# Self-Healing Fleet — predictive maintenance on NASA C-MAPSS

Team Regnum Carya, Universal Ai University · Tata Elxsi TELIPORT Season 4, Case Study 1.

A closed loop from raw sensor readings to maintenance work orders: data contract and causal cleaning →
regime-aware features → anomaly detection, RUL prediction with calibrated uncertainty, fault fingerprint →
rule-based triage agent (no LLM) → work orders, with an MLOps loop that detects drift, retrains, gates,
promotes and rolls back through an MLflow model registry. All four subsets (FD001–FD004), one pipeline.

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt
python run_all.py --data CMAPSSData.zip           # NASA's download as is: pipeline, edge pack, then every test
python run_all.py --data CMAPSSData.zip --serve   # ... then the dashboard and the MLflow UI
```

`--analysis` adds the ablations and confidence intervals (~5 min); `--fleet-demo` also onboards a second machine
type (a simulated compressor fleet) from one mapping file and runs it through the same pipeline (~4 min). A full run takes about 12 minutes on a
laptop GPU (RTX 4050); without a GPU it trains on CPU automatically (`run_experiments.py --device cpu` forces
it). `run_experiments.py --quick` is a smoke test on FD001 that writes to `artifacts/quick` and never replaces
the served models. Results, limitations and oversight are summarised in [MODEL_CARD.md](MODEL_CARD.md),
regenerated from each run by `model_card.py`. Set `TELIPORT_API_KEY` to make the API require an
`X-API-Key` header, and `TELIPORT_WEBHOOK_URL` to have it POST every work order opened, escalated or closed
(e.g. to a CMMS or a chat channel).

Other entry points:

| Command | What it does |
|---|---|
| `python run_experiments.py --data ../data/CMAPSS` | the pipeline alone; `--quick` runs FD001 only as a smoke test |
| `python retrain.py --data ../data/CMAPSS --watch inbox` | retraining on arrival: every batch of run-to-failure engines dropped in `inbox/` is contract-checked, then drift → retrain → gate → promote → rollback |
| `python demo.py` | the whole loop live in about 3 minutes, on scratch copies (the real registry is never touched): engines degrade and work orders open, a sensor-bus failure goes to a human, technicians acknowledge and close, a new fleet triggers retraining and promotion, a broken release is rolled back, the running API switches models, a restart restores every engine; each step checks its own outcome. `--dashboard` shows it in the technician console |
| `python fleet_sim.py --fleet FD001 --engines 5` | telematics simulator: streams engines to the API cycle by cycle; work orders open by themselves |
| `streamlit run dashboard.py` | live fleet replay, technician console (live work orders and alerts from the API, closing an order), fleet status, work orders, engine replay, model health, cost, registry |
| `uvicorn api:app --port 8000` | maintenance API (docs at `/docs`): streaming readings, automatic work orders with a CMMS lifecycle (acknowledge, close as repaired or no fault found), a human review queue, on-demand triage; always serves each fleet's champion from the MLflow registry, and scores a `challenger`-aliased version in shadow beside it (`/fleets/{fleet}/shadow`); stores every reading and order (`cmms/telemetry.db`) and rebuilds engines and work orders after a restart |
| `python verify_results.py --data ../data/CMAPSS` | recomputes every headline number from NASA's own answer files, without the pipeline's code, and checks the input-file hashes the run recorded |
| `python analysis.py --data ../data/CMAPSS` | results integrity: ablations of each design choice (engine age included), a shuffled-target control, the spread over 5 seeds, bootstrap intervals, and the error by remaining life, operating regime and history length |
| `python onboard.py --mapping fleets/compressor.json --train ... --test ... --rul ... --out ../data/fleets/COMP` | onboards a new machine type: a mapping file names its columns; the pipeline, registry, API and dashboard then treat it as one more fleet |
| `python edge/export.py --fleet FD001` | NumPy-only edge pack for a phone or telematics unit, verified against the full model |
| `mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db` | every run's parameters, metrics, data hashes and artifacts |
| `python tune.py --data ../data/CMAPSS` | LightGBM hyperparameter search on grouped CV (training engines only); a setting is adopted per subset only if it beats the current one out of fold (≥ 2% and on 4 of 5 folds) |
| `python -m pytest` | agent rules, causality, data contract, metrics, calibration, registry, API, dashboard, edge, onboarding |

## What runs

1. **Data contract** — schema, numeric types, settings present, no dead sensors or infinities, cycle
   continuity, no duplicates; a violation stops the run with the reason. Missing sensor readings are allowed
   (the cleaner handles them). SHA-256 of every input file is stored with the run.
2. **Preprocessing** (fit on training engines only) — operating regimes found by k-means + silhouette,
   sensor selection by trendability, per-regime scaling, causal cleaning (range check → forward fill →
   trailing spike filter). A cycle with more than 30% of sensors missing or implausible is marked untrusted.
3. **Features** — 127–145 causal features per cycle: EWMA, 10/30-cycle mean · std · slope, deviation from
   the engine's own first 10 cycles, age. The same code serves batch training and cycle-by-cycle streaming.
4. **Models** — Hotelling T² health monitor (label-free anomaly detection); LightGBM + CNN-GRU RUL blend
   chosen on out-of-fold error; Mondrian conformal 90% band per predicted-RUL band; fault-mode fingerprint.
5. **Triage agent** (`pm/agent.py`) — acts on the lower edge of the 90% band: CRITICAL ≤ 20 cycles (the cost
   optimum once an in-service failure costs ≥ 30 planned visits, as for safety-critical engines),
   HIGH ≤ 40, WATCH on a persistent T² alarm. One work order per engine, hysteresis, only a human closes
   CRITICAL. Exceptions go to a human: untrusted data (E0), T²/RUL conflict (E1), band too wide (E2),
   model unavailable (E3, with a fixed-interval fallback); they wait in a review queue with reason codes, and an untrusted cycle names the suspect sensors (missing or implausible) for the technician.
   Every work order carries the sensors driving its RUL estimate (LightGBM tree contributions), an
   equipment id and functional location, and a deadline (`required_by_cycle`) from the band's lower edge
   that only moves earlier. Lifecycle: open → acknowledged → closed as repaired (new engine life) or no
   fault found (engine stays monitored; the order is raised again as `-R` only if the engine gets worse).
6. **Evaluation** — official NASA test sets, last cycle, truth capped at 125 (uncapped also reported);
   5-fold CV grouped by engine; the test sets never touch training, calibration or promotion.
7. **Closed-loop replay** of all 709 training engines with out-of-fold models, a threshold sweep and a
   maintenance-cost model against fixed-interval servicing.
8. **Agent drills** — a sensor-bus failure and a model outage injected on the test fleet, end to end.
9. **MLOps loop** (`drift_demo` in `run_experiments.py`, `pm/registry.py`) — a fleet-expansion scenario on
   the registered model `rul-fleet` (LightGBM; the served `fleet-FD00x` models use the same registry and
   aliases): a model trained on FD001 meets FD003 engines: PSI drift + realised error → retrain trigger → challenger → gate on held-out
   engines → promote (MLflow alias `champion`, old one kept as `previous`) → canary check on the next
   batch of failures → automatic rollback if worse. Drift is measured two ways (PSI and a normalised
   Wasserstein distance) plus the shift of the predictions themselves, and the flow is timed. A release drill force-promotes a model with a
   known defect to prove the rollback fires. The same flow runs on its own for any batch dropped in the
   watch folder.
10. **Deployment** — each fleet's model (preprocessing, models, band, monitors, agent settings) is
   registered in MLflow as `fleet-FD00x`; the API serves the `champion` alias, so a promotion or rollback
   changes what it serves at once. The edge pack runs the same LightGBM path with NumPy only and matches
   it exactly on every test cycle.
11. **New machine types** (`onboard.py`) — a JSON mapping names a fleet's settings and sensors (and which
   settings define operating regimes or act as covariates, such as ambient temperature); the unchanged pipeline
   then trains, evaluates, registers and serves it. Shown on a simulated industrial compressor fleet
   (vibration, temperatures, current, pressure, RPM; bearing and valve failures; a filter-fouling trend unrelated
   to failure as a decoy). Because the simulator knows each machine's true failure mode, it also checks the
   unsupervised fault fingerprint, which C-MAPSS cannot: results in `artifacts/fleets/COMP/MODEL_CARD.md`.
   The simulated data shows that onboarding works, not that its accuracy transfers to real machines.

## Architecture against ISO 13374-2

| ISO 13374 block | Here |
|---|---|
| Data acquisition | telematics stream and file ingestion (`api.py`, `onboard.py`), data contract |
| Data manipulation | causal cleaning, regime normalisation, features (`pm/preprocess.py`, `pm/features.py`) |
| State detection | Hotelling T² health monitor with a persistent-alarm on-delay (`pm/health.py`) |
| Health assessment | fault-mode fingerprint, per-sensor contributions (`pm/fault_modes.py`) |
| Prognostic assessment | LightGBM + CNN-GRU RUL with a conformal 90% band (`pm/serving.py`, `pm/conformal.py`) |
| Advisory generation | triage agent, work orders, review queue, alerts (`pm/agent.py`, `api.py`) |

## Layout

```
run_all.py          one command: pipeline -> edge pack -> model card -> tests -> (dashboard, MLflow UI)
run_experiments.py  the pipeline; writes artifacts/, serving/ and logs to MLflow
retrain.py          retraining flow on demand or on arrival (watch folder)
fleet_sim.py        telematics simulator for the streaming API
demo.py             the scripted live demo of the whole loop
onboard.py          onboarding a new machine type from a mapping file
fleets/             simulated compressor fleet, its mapping file and the fault-mode check against ground truth
analysis.py         ablations and bootstrap confidence intervals
dashboard.py        Streamlit monitoring dashboard
api.py              FastAPI maintenance API
edge/               export.py (edge pack builder) and edge_rul.py (NumPy-only on-device runtime)
pm/                 data, preprocess, features, health, conformal, fault_modes, sequence_model, agent,
                    registry, serving
tests/              pytest suite
artifacts/          results, test predictions, per-cycle streams and work orders per subset
serving/            one deployable FleetModel per subset (preprocessing + models + band + agent settings)
mlops/              MLflow tracking database, artifacts and model registry (created on first run)
cmms/               work-order closures and every streamed reading, recorded through the API
```
