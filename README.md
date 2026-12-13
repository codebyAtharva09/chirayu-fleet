# Chirayu — Self-Healing Fleet

> *Chirāyu* (Sanskrit): long life. Predictive maintenance that lets every engine use its full life, without letting
> it fail in service.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E7D32)
![PyTorch](https://img.shields.io/badge/PyTorch-optional%20CNN--GRU-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-registry-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-102-brightgreen)
[![CI](https://github.com/codebyAtharva09/chirayu-fleet/actions/workflows/ci.yml/badge.svg)](https://github.com/codebyAtharva09/chirayu-fleet/actions/workflows/ci.yml)
[![Full pipeline, all four subsets](https://github.com/codebyAtharva09/chirayu-fleet/actions/workflows/full-pipeline.yml/badge.svg)](https://github.com/codebyAtharva09/chirayu-fleet/actions/runs/48801419258)
![Docker](https://img.shields.io/badge/Docker-CPU%20image-2496ED?logo=docker&logoColor=white)

**Team Regnum Carya · Universal Ai University** — Tata Elxsi TELIPORT Season 4, Case Study 1 (predictive
maintenance on NASA C-MAPSS).

**Live dashboard: [chirayu-fleet.vercel.app](https://chirayu-fleet.vercel.app)**. Tabs 00–04 replay the pipeline's
exported results in the browser; tab 05 (Live service) needs the API running locally (see [Quick start](#quick-start)).

Chirayu turns raw sensor readings into maintenance work orders that open and escalate by themselves (a technician closes them):

- A health monitor watches every engine.
- A model predicts its remaining useful life (RUL) with a calibrated 90% band.
- A rule-based agent (no LLM) acts on the cautious end of that band and writes a CMMS-style work order.
- A person is asked only for exceptions.
- The model looks after itself: it detects drift, retrains, must pass a gate, is promoted, watched as a canary and
  rolled back automatically through an MLflow registry.

It covers all four C-MAPSS subsets with one pipeline, and one command goes from NASA's zip to a running system.

## Results

Official NASA test sets, last cycle per engine, truth capped at 125 cycles (uncapped also reported). The test
sets are used only for scoring.

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Operating regimes / fault modes | 1 / 1 | 6 / 1 | 1 / 2 | 6 / 2 |
| **RMSE** (truth capped at 125) | **10.99** | **10.70** | **10.04** | **11.18** |
| RMSE, uncapped truth | 12.3 | 23.4 | 11.9 | 24.1 |
| NASA score | 177 | 496 | 207 | 613 |
| Ridge baseline RMSE | 15.8 | 15.3 | 14.3 | 16.5 |
| 90% band coverage | 0.89 | 0.91 | 0.88 | 0.90 |
| RMSE near failure (true RUL ≤ 30) | 3.1 | 2.6 | 2.4 | 4.6 |
| Near failure (≤ 20 cycles left) called CRITICAL in time | 16/16 | 53/53 | 14/14 | 40/40 |
| CRITICAL precision (truly ≤ 30 cycles left) | 100% | 98% | 95% | 86% |

**Decisions, not just predictions.**
- **On unseen test engines** (never used to fit or choose anything), followed cycle by cycle: all **123 of 123**
  engines whose record ends within 20 cycles of failure were already CRITICAL. The first CRITICAL came a median 26–32
  cycles before failure, never later than 19.
- **Out-of-fold replay of all 709 training engines:** 709 of 709 reached CRITICAL at least 5 cycles before failure,
  with a median lead of 27–31 cycles and 86–88% of useful life used. The 20-cycle threshold was chosen on this replay
  (the cost optimum once a failure costs 30 or more planned visits), so the test-engine result is the independent one.
- **Modelled maintenance cost: 28–36% lower than the best fixed-interval schedule** for each fleet, even one chosen
  with hindsight, for failure costs of 5–100 planned visits, with the CRITICAL threshold chosen out of sample (nested:
  chosen on four engine folds, scored on the fifth). In sample, where 20 was chosen: 32–33% for the full agent, 24–33% for
  the bare rule (deck Annexure E). It is a scenario under an assumed cost ratio, not a
  measured saving; a pilot measures the real ratio.

**Integrity checks, published with the results:**
- **Shuffled targets** give RMSE 40.7–43.2, so the model learns degradation, not artefacts.
- **Five seeds** move the RMSE by at most ±0.15.
- **Engine age:** cycles run is an input, since any fleet knows it. Without it the RMSE is 14.0 / 12.7 / 12.3 /
  13.6, and both numbers are reported.
- **No test-set leakage:** scalers, regimes, blend weight and band are fit on training engines only.
- **Slow sensor faults:** one sensor per test engine biased, drifting or stuck, in the direction that hides wear. The
  cross-sensor check names the faulty sensor 99% of the time it flags one and swaps in its estimate: with a biased
  sensor, near-failure engines called CRITICAL go from 104/123 to 123/123 (drift: 105 → 121, stuck: 116 → 123);
  3 of 707 clean engines are flagged and the clean RMSE does not move (`sensor_faults.py`, deck Annexure F).
- **Warning detector compared:** an Isolation Forest on the same protocol warns about as early (earlier on FD002 /
  FD004, more false early alarms on FD001); T² is kept because it names the sensors behind each alarm and fits the
  NumPy-only edge pack (`anomaly_compare.py`, deck Annexure G).
- **Independent check:** `verify_results.py` recomputes the accuracy numbers (RMSE, NASA score, band coverage) from NASA's own answer files,
  without the pipeline's code.

## How it works

```mermaid
flowchart LR
    A["Sensor readings<br/>batch or live stream"] --> B["Data contract<br/>causal cleaning"]
    B --> C["Regime-aware<br/>features"]
    C --> D["Health monitor<br/>Hotelling T²"]
    C --> E["RUL: LightGBM (+ CNN-GRU 0–10%)<br/>conformal 90% band"]
    C --> F["Fault fingerprint<br/>HPC vs Fan"]
    D --> G{"Triage agent<br/>rules, no LLM"}
    E --> G
    F --> G
    G -->|CRITICAL / HIGH| H["Work order<br/>CMMS lifecycle"]
    G -->|exceptions E0–E3| I["Human review queue"]
    H --> J["Technician close-out<br/>repaired / no fault found"]
    E -. monitored .-> K["Drift: PSI + Wasserstein<br/>+ realised error"]
    K --> L["Retrain → gate → promote<br/>→ canary → rollback"]
    L -. MLflow champion alias .-> E
```

### The agent

| Level | Rule (on the lower edge of the 90% band) | Action |
|---|---|---|
| CRITICAL | ≤ 20 cycles | P1: remove at next stop, inspect the suspected fault |
| HIGH | ≤ 40 cycles | P2: shop visit before the deadline, reserve parts |
| WATCH | T² alarm persistent for 3 cycles | monitor, no order |
| HUMAN | E0 untrusted data · E1 T²/RUL conflict · E2 band too wide · E3 model unavailable | review queue; age-based order (R5) when an engine past the service age cannot be scored |

The review queue also lists every open order past its deadline (OD), every open order whose engine now reads healthier
(RV: the model never closes an order) and every uncertain call left undecided for 5 cycles (AP); overdue orders and
overdue approvals are also pushed by webhook as they happen. An order closed as no fault found is raised again (-R)
if the engine escalates or its cautious failure estimate halves since the closure, so no engine is silenced. Assumptions for a real
fleet: an engine is first streamed while healthy (the health monitor's baseline is its own early cycles), and after a
repair its next life starts at cycle 1 (engine age is a model input; the API refuses a continuing counter). Approvals
and closures carry a name today; roles and identities come from the CMMS (SAP PM / Maximo) at integration.

Rules for every work order:
- **One order per engine**, escalated in place.
- **Hysteresis**, and only a human closes a CRITICAL order.
- **Contents:** each order names the sensors driving its estimate, an equipment id and functional location, and a
  deadline (HIGH follows the latest estimate; CRITICAL only moves earlier).
- **Lifecycle:** open → acknowledged → closed as *repaired* (the engine starts a new life) or *no fault found*. A
  no-fault-found order stays muted unless the engine gets worse, then it is raised again as `-R`.

### The MLOps loop

Scenario: the model serving FD001 meets FD003 engines that have a second fault mode. (A lighter LightGBM-only
stand-in, `rul-fleet`, runs the same loop as a smoke check inside every pipeline run; its figures differ slightly and
are not the reference. Every MLOps number in the deck, the console and the Q&A is the served model's, below.)

**The loop on the served model** (`python served_retrain.py`): the `fleet-FD001` bundle the API serves is
retrained on FD001 + new FD003 engines, through the running API, in a scratch registry (repeated over 3 engine splits).

| Step | Result |
|---|---|
| Drift on the served model's own features | PSI > 0.2 on 44%; error on the new engines ×1.49 its out-of-fold error |
| Challenger bundle | LightGBM fold models refit in 12 s, 90% band recalibrated; the CNN-GRU is not retrained; health monitor and fault fingerprint refit on old + new engines (no labels needed); preprocessing kept |
| Shadow | 2,601 live readings of 12 new engines beside the champion (the canary uses the other 13, so the two are independent); where their levels differed (441 readings, 12 engines) the challenger was closer to the truth 88% of the time (engine-level bootstrap 95% CI 70%–97%) |
| Gate | FD003 held-out RMSE 17.0 → 8.4 (15.2–17.0 → 8.4–9.0 over the splits), band coverage 76% → 92%; FD001 guard on the same 20 unseen engines 9.9 → 9.3, "no worse" (paired bootstrap 95% CI -1.12 to 0.02) |
| Release check, before promotion | on the registered artifact: the model's RUL estimate on the same side of the CRITICAL threshold as the old model's on all but 1.7% of near-failure cycles of known-good engines (limit 5%; 1.7%–2.9% over the splits; a seed-only retrain 0.7%), and the band holds the truth on 88% of the cycles of 20 engines with recorded failures it never trained on (engine-level 95% CI 81%–93%; minimum 85%; 86.7%–87.8% over the splits; engine sampling alone would hold a release like this one about 21% of the time, for review) |
| Open orders | carried across the switch: never weakened, deadline never later, a `MODEL v1 -> v2` event in their history |
| Canary (simulated: the next failures' labels are scored at once) | on 13 engines the shadow never saw: 8.5 vs 13.6; band coverage 90% (minimum: the target or the old model's, less 5 points; here 78%, because the old model covered only 83% on the new fleet) → kept |
| Release drills | blocked before promotion in every split: all feature columns shifted by one; the two most important feature columns swapped; one sensor's scale wrong (x10); the 90% band at 0.9x its width; the 90% band at 0.75x its width; the 90% band at half its width. With 20 engines a coverage figure carries about ±6 points (engine-level 95% CI): a half-width band (63%) is caught robustly; bands at 0.75× and 0.9× fell below the line in every split but within that noise, so we do not count on catching them. Passes: one sensor's offset wrong (+1 standard deviation) (it moves 1.4% of calls and leaves the error unchanged, 8.2). A defect forced past the checks was rolled back by the service itself (no script involved) 7 s after promotion in the recorded drill |
| Fewer new failures | 10 engines: RMSE 12.0–12.7, 14/14 CRITICAL, 3/3 passed every check; 20 engines: RMSE 10.8–11.9, 14/14 CRITICAL, 3/3 passed every check; 30 engines: RMSE 11.2–11.5, 14/14 CRITICAL, 3/3 passed every check; 50 engines: RMSE 10.1, 14/14 CRITICAL, 1/1 passed every check (all 50: RMSE 9.7–10.5 over the splits). Every draw went through the same gate, release check and canary as the main run. The CRITICAL count is saturated; the RMSE shows what more failures buy |
| Before the retrain | the old model calls 4 of 14 near-failure FD003 test engines CRITICAL and 11 HIGH or CRITICAL, against 0 of 59 engines far from failure; its health monitor (WATCH only: no order) alarms at some point on 34 of 44 engines 61–125 cycles from failure (mostly early warnings) and 10 of 15 beyond 125; after the retrain refits it, 30 and 9; still 0 HIGH or CRITICAL |
| Suspected fault on the orders | the retrained fingerprint finds two modes and agrees with an independent fingerprint (fit only on the FD003 engines the challenger never trained on) on 41 of 41 near-failure FD003 test engines; the old one-mode fingerprint agreed on 18. Agreement, not accuracy: C-MAPSS has no fault label per engine |
| After every decision | FD003 test RMSE 21.6 → 10.1; the agent calls 4 → 14 of 14 near-failure FD003 test engines CRITICAL (3 splits), plus 4–5 early calls, all within 40 cycles of failure; FD001 test 10.99 → 11.11 (LightGBM only) |

**Cost threshold chosen out of sample** (`fold_check.py --nested-only`, fully nested): inside each fleet, for each
fold of engines the CRITICAL threshold is chosen by models and bands refit without that fold, then applied to it;
the saving against the best fixed schedule (chosen with hindsight) is 28–36% for failure costs of 5–100
planned visits, with 1–4 failures in 709 engines (4 when a failure costs only 5 visits; core CRITICAL rule,
LightGBM out of fold; the preprocessing and the LightGBM settings are shared across folds).
The bare CRITICAL rule fixed at 20 cycles, under the same protocol, saves 24–33%. So the saving is 24–36% depending on the
protocol, against the strongest fixed baseline there is.

Other release safeguards:
- **Model age:** a champion is flagged for revalidation after 90 days or 30 confirmed failures since promotion
  (`/fleets/{fleet}/model-age`, `/health`, dashboard).
- **CI on every push** (GitHub Actions): the Docker image builds and starts, and a fresh machine takes NASA's
  data (the public zip, kept in `data/` with its SHA-256 checked, since NASA's link answers 403), runs the 37 tests that need no trained model and an FD001 end-to-end run, and asserts it reproduces the
  LightGBM test RMSE 11.04. The other 65 tests need the trained models and run locally after `run_all.py` (all 102
  pass; the 3 compressor-fleet tests need `--fleet-demo`). Dependabot reports new package versions weekly.
- **Full pipeline on all four subsets** (GitHub Actions, weekly and on demand): a fresh CPU machine runs the whole
  pipeline on FD001–FD004 and checks every subset against `reference_results` (RMSE within 0.15). The run of
  11 Dec 2026 ([run 48801419258](https://github.com/codebyAtharva09/chirayu-fleet/actions/runs/48801419258), 62 min)
  reproduced it to within 0.02: 10.97 / 10.70 / 10.05 / 11.19 against 10.99 / 10.70 / 10.04 / 11.18.
- **Label delay** (measured on the lighter stand-in loop, `results.json` drift_demo): before the new engines fail, their error is estimated without labels; under a new fault mode that
  estimate read 6–30% low (10.8–11.9 vs 11.8–15.9 realised), so the retrain trigger never relies on it.
- **Shadow scoring:** a `challenger` scores live readings beside the champion before it serves anything.
- **Follows the registry:** the running API picks up a promotion within the 5 s alias refresh (4.2 s in the video's demo run, 1.5–5.3 s in others); a release that
  fails its check stops answering at once, and a registry outage leaves the model in memory serving.
- **Guards its own releases:** when the API first serves a new champion it reruns the release check in the background on the check set the release carries, and rolls the champion back by itself if it fails (`GET /fleets/{fleet}/release-checks`). A background watch re-reads each served champion every 5 s, so this happens even with no traffic; a release without a check set is checked on the one it replaces, or pushed as unchecked for a person. The same guard covers a promotion made while the service was down, a release that crashes the check and one that cannot be loaded.

## Quick start

Python 3.11 or newer. NASA's C-MAPSS zip ("Turbofan Engine Degradation Simulation", public data from the
[NASA Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/))
is in `data/CMAPSSData.zip`, SHA-256 `74bef434…a5a34f`, because NASA's download link has answered 403 since 1 Dec 2026.

```bash
pip install -r requirements.txt
python run_all.py --data data/CMAPSSData.zip              # NASA's zip as is: pipeline, edge pack, model card, every test
python run_all.py --data data/CMAPSSData.zip --serve      # ... then the dashboard and the MLflow UI
python demo.py --dashboard                                # the whole loop live, eight self-checking steps
```

- **The data folder:** `run_all.py` extracts the 12 C-MAPSS files into a folder next to the zip. The other commands
  take that folder, `data/CMAPSSData`.
- **Run time:** on a laptop GPU (RTX 4050) the pipeline takes about 11 minutes; `--analysis` adds about 40, served-model
  retraining about 50, the edge checks about 25 and the tests 9–18 (18 min in the final run), so about 2 h 15–25 min in all with `--analysis`
  (fresh-clone run of 3–4 Dec). Without a GPU it trains on CPU automatically, more slowly; CI's FD001 quick run takes
  about 6 minutes on CPU. To check the published numbers without training, run `python verify_results.py --artifacts
  reference_results` (seconds): it recomputes RMSE, NASA score and band coverage from NASA's answer files. `requirements.txt` pins PyTorch 2.7.1 with CUDA 12.8, which runs on RTX 40- and
  50-series GPUs and on the CPU (NVIDIA driver 570 or newer for the GPU). The run without `--analysis`, tests included,
  passes on an RTX 5070 laptop GPU in about 50 minutes.
- **Reproduction tolerance:** LightGBM reproduces exactly on any machine. The CNN-GRU does not: its out-of-fold error
  differs slightly between GPUs and the CPU, so the blend weight chosen from it (in steps of 0.05) can differ, and
  with it the band and a handful of decisions. Measured on the same code:

  | Run | RMSE FD001 / FD002 / FD003 / FD004 | NASA score |
  |---|---|---|
  | RTX 4050, PyTorch 2.6 (the results table above) | 10.99 / 10.70 / 10.04 / 11.18 | 177 / 496 / 207 / 613 |
  | RTX 5070, PyTorch 2.7.1 | 11.04 / 10.70 / 10.05 / 11.17 | 178 / 496 / 208 / 609 |
  | CPU (Core Ultra 9 275HX), PyTorch 2.6 | 10.97 / 10.70 / 10.10 / 11.18 | 179 / 496 / 211 / 607 |

  RMSE stays within about 0.07 of the table above. On FD001 one test engine ends HIGH instead of WATCH on the
  RTX 5070 (the CNN-GRU got no weight there). The drift, gate, canary and rollback numbers are identical on all three.
- **The core is small:** data contract, preprocessing, LightGBM, the band, the health monitor, the agent and the API.
  The CNN-GRU (blend weight 0–10%), MLflow UI, dashboard, analysis and compressor simulation are optional extras.
- **Optional flags:**
  - `--analysis` adds the ablations, controls and confidence intervals.
  - `--fleet-demo` also onboards a simulated compressor fleet from one mapping file.
- **Environment variables:**
  - `TELIPORT_API_KEY` makes the API require an `X-API-Key` header.
  - `TELIPORT_WEBHOOK_URL` has the API POST every work order opened, escalated or closed (for example to a CMMS
    or a chat channel).

| Command | What it does |
|---|---|
| `python run_experiments.py --data data/CMAPSSData` | the pipeline alone; `--quick` is an FD001 smoke test that never replaces the served models |
| `python demo.py --dashboard` | the loop live in about 3 minutes, on scratch copies. Steps: work orders open and escalate; a sensor-bus failure goes to a human; technicians acknowledge and close; a new fleet makes the served model retrain, pass its gate and release check, and score in shadow before the running API switches to it; a broken release forced live is rolled back by the service itself; a restart restores every engine |
| `uvicorn api:app --port 8000` | maintenance API (docs at `/docs`): streaming readings, automatic work orders with a CMMS lifecycle, human review queue, shadow scoring; restart-safe (every reading and order is stored) |
| `streamlit run dashboard.py` | technician console, live fleet replay, work orders, engine replay, model health, cost, registry |
| `dashboard/` (React) | fleet console connected to the API: fleet overview, engine X-ray, technician console, MLOps story, and a live tab that streams NASA test readings to the service (see `dashboard/README.md`) |
| `python fleet_sim.py --fleet FD001 --engines 5` | telematics simulator that streams engines to the API cycle by cycle |
| `python served_retrain.py` | the retraining loop on the served `fleet-FD001` bundle through the API, with a label-free release check and a release drill |
| `python retrain.py --data data/CMAPSSData --watch inbox` | retraining on arrival: a batch dropped in `inbox/` is contract-checked, then drift → retrain → gate → promote → rollback |
| `python verify_results.py --data data/CMAPSSData` | recomputes RMSE, NASA score and band coverage from NASA's answer files and checks the recorded input-file hashes |
| `python anomaly_compare.py` | our T² warning detector against an Isolation Forest on the same protocol: lead time and false early alarms, out of fold |
| `python sensor_faults.py` | slow sensor faults (bias, drift, stuck) on one sensor per test engine: flagged, right sensor named, RMSE and CRITICAL calls with and without the check |
| `python analysis.py --data data/CMAPSSData` | ablations, shuffled-target control, 5-seed spread, bootstrap intervals, error by remaining life, regime and history length |
| `python onboard.py --mapping fleets/compressor.json ...` | onboards a new machine type from a JSON mapping of its columns |
| `python edge/export.py --fleet FD001` | NumPy-only edge pack for a phone or telematics unit, verified against the full model |
| `python tune.py --data data/CMAPSSData` | grouped-CV hyperparameter search; a setting is adopted only if it wins out of fold (≥ 2%, on 4 of 5 folds) |
| `mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db` | every run's parameters, metrics, data hashes, model versions and aliases |
| `python -m pytest` | 102 tests: agent rules, sensor-fault check, causality, data contract, metrics, calibration, registry, API, model age, dashboard, edge, onboarding, demo |
| `docker build -t chirayu-fleet .` | CPU image of the whole system; pipeline then API in one container (the image carries the NASA zip): `docker run -p 8000:8000 chirayu-fleet sh -c "python run_all.py --data data/CMAPSSData.zip --skip-tests && uvicorn api:app --host 0.0.0.0 --port 8000"` |

## What runs

1. **Data contract.** It checks the schema, numeric types and that the settings are present, with no dead sensors
   or infinities, continuous cycles and no duplicates.
   - A violation stops the run with the reason.
   - Missing sensor readings are allowed; the cleaner handles them.
   - The SHA-256 of every input file is stored with the run.
2. **Preprocessing,** fit on training engines only:
   - operating regimes found by k-means with silhouette;
   - sensors selected by trendability, with per-regime scaling;
   - causal cleaning: range check → forward fill → trailing spike filter;
   - a cycle is marked untrusted (held, and sent to a person as E0) when more than 30% of sensors are missing or
     implausible, when **one** reading is impossible (more than 10 training ranges out: a broken sensor, not wear;
     a new fault mode reaches 2.9), or when one sensor has been missing 3 cycles in a row. A single gap is filled;
   - a cross-sensor check (built into each serving bundle by `run_experiments.py`) catches slow faults the cleaner
     cannot see: each sensor is predicted from the others, a bias, drift or frozen reading is named, and the models
     read its estimate instead.
3. **Features:** 127–145 causal features per cycle. They are EWMA, 10/30-cycle mean, std and slope, deviation from
   the engine's own first 10 cycles, and age. The same code serves batch training and cycle-by-cycle streaming.
4. **Models:**
   - a Hotelling T² health monitor (label-free);
   - a LightGBM + CNN-GRU RUL blend, weighted out of fold;
   - a Mondrian conformal 90% band;
   - a fault-mode fingerprint, HPC vs Fan.
5. **Triage agent** (`pm/agent.py`): the rules and work-order lifecycle above. It also has alarm management in
   ISA-18.2 terms: on-delay, deadband and consolidation.
6. **Evaluation:** official test sets, last cycle; 5-fold CV grouped by engine; bootstrap intervals.
7. **Closed-loop replay** of all 709 training engines, with a threshold sweep and a maintenance-cost model against
   fixed-interval servicing.
8. **Agent drills:** a sensor-bus failure and a model outage, injected end to end on every fleet.
9. **MLOps loop** (`run_experiments.py`, `pm/registry.py`, `retrain.py`): drift → retrain → gate → promote →
   canary → rollback, timed, plus a release drill on every run.
10. **Deployment:**
    - each fleet's bundle (preprocessing, models, band, monitors, agent settings) is registered as
      `fleet-FD00x`;
    - the API serves the `champion` alias;
    - the edge pack runs the same LightGBM path with NumPy only and matches it exactly on every test cycle;
    - measured on devices with Python + NumPy in Termux, one pinned core, median time per decision: Samsung Galaxy
      A50s (2019) A73 49–127 ms and A53 123–364 ms across FD001–FD004 (worst p95 611 ms); Lenovo Idea Tab A76 40 ms (FD001); laptop 9 ms.
11. **New machine types** (`onboard.py`): a JSON mapping names a fleet's settings and sensors, and the unchanged
    pipeline trains, evaluates, registers and serves it.
    - Shown on a simulated compressor fleet: RMSE 14.2, band coverage 0.89, and the suspected fault matched the
      true failure mode on 33 of 33 work orders.
    - This demonstrates onboarding, not accuracy on real machines.

Results, limitations and human oversight are summarised in [MODEL_CARD.md](MODEL_CARD.md), which is regenerated
on every run. A production-readiness self-assessment is in [ML_TEST_SCORE.md](ML_TEST_SCORE.md).

## Architecture against ISO 13374-2

| ISO 13374 block | Here |
|---|---|
| Data acquisition | telematics stream and file ingestion (`api.py`, `onboard.py`), data contract |
| Data manipulation | causal cleaning, regime normalisation, features (`pm/preprocess.py`, `pm/features.py`) |
| State detection | Hotelling T² health monitor with a persistent-alarm on-delay (`pm/health.py`) |
| Health assessment | fault-mode fingerprint, per-sensor contributions (`pm/fault_modes.py`) |
| Prognostic assessment | LightGBM + CNN-GRU RUL with a conformal 90% band (`pm/serving.py`, `pm/conformal.py`) |
| Advisory generation | triage agent, work orders, review queue, alerts (`pm/agent.py`, `api.py`) |

## Repository layout

```
run_all.py          one command: pipeline -> edge pack -> model card -> tests -> (dashboard, MLflow UI)
run_experiments.py  the pipeline; writes artifacts/, serving/ and logs to MLflow
demo.py             the scripted live demo of the whole loop
api.py              FastAPI maintenance API
dashboard.py        Streamlit monitoring dashboard and technician console
dashboard/          React fleet console on the same API (npm run dev)
retrain.py          retraining on demand or on arrival (watch folder)
served_retrain.py   the retraining loop on the served fleet model, through the API
fleet_sim.py        telematics simulator for the streaming API
analysis.py         ablations, controls and bootstrap intervals
verify_results.py   independent recomputation of the headline numbers
sensor_faults.py    slow sensor faults (bias, drift, stuck) with and without the cross-sensor check
anomaly_compare.py  the T² warning detector against an Isolation Forest, same protocol
onboard.py          onboarding a new machine type from a mapping file
tune.py             grouped-CV hyperparameter search
model_card.py       generates MODEL_CARD.md from each run
pm/                 data, preprocess, features, health, conformal, fault_modes, sequence_model, agent,
                    registry, serving, schema, sensor_check
edge/               edge pack builder and NumPy-only on-device runtime
fleets/             simulated compressor fleet: mapping file, simulator, fault-mode check
tests/              pytest suite

created by run_all.py (not in the repository):
artifacts/          results, test predictions, per-cycle streams and work orders per subset
serving/            one deployable bundle per fleet
mlops/              MLflow tracking database, artifacts and model registry
cmms/               work orders and every streamed reading recorded by the API
```

## Built with

Python · pandas · NumPy · scikit-learn · LightGBM · PyTorch · MLflow · FastAPI · Streamlit · Altair · Plotly ·
pytest. Open-source only; exact versions are in [requirements.txt](requirements.txt).

## Team

**Regnum Carya**, Universal Ai University:
- Atharva Sarde (team leader)
- Mrudula Gharat
- Sanket Deka

## Usage

This repository was built for Tata Elxsi TELIPORT Season 4 and is made public for judging. All rights reserved; it is
not licensed for reuse (see [LICENSE](LICENSE)). The C-MAPSS data is NASA's public data; the copy in `data/` is unchanged and kept only so the
pipeline and CI run without NASA's download link.
