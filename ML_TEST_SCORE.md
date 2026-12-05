# ML Test Score — self-assessment

Scored against the 28 tests of Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and
Technical Debt Reduction* (Google, 2017). Each test scores 0 (not done), 0.5 (done by hand) or 1 (automated
and repeated on every run). A section's score is the sum of its tests; the overall score is the **lowest**
section, so one weak area cannot be hidden by a strong one.

**Overall: 4.5, limited by Features and data and by Model development.** In the paper's bands, 3–5 means strong
automated testing and monitoring. The gaps are listed at the end; they are the next steps, not hidden.

## Features and data — 4.5

| Test | Score | Evidence |
|---|---|---|
| Feature expectations are captured in a schema | 1 | data contract `pm/preprocess.py: validate/enforce`; request schema `pm/schema.py`; `test_contract_stops_bad_data_and_allows_missing_sensor_readings`, `test_input_validation` |
| All features are beneficial | 0.5 | ablations with paired bootstrap in `analysis.py` (run by hand); rolling-window features hurt FD001 and are reported, not removed, because choosing by test results would leak |
| No feature's cost is too much | 0.5 | edge runtime measured by hand (about 9 ms per cycle on a laptop, NumPy only) |
| Features adhere to meta-level requirements | 1 | every feature and the cleaning are causal: `test_features_never_use_future_cycles`, `test_cleaning_never_uses_future_cycles_and_flags_untrusted_cycles` |
| The data pipeline has appropriate privacy controls | 0 | engine telemetry carries no personal data; an optional API key exists, but no data-access controls |
| New features can be added quickly | 0.5 | a new machine type needs only a mapping file (`onboard.py`, `test_round_trip_into_the_pipeline_layout`); new feature families need code |
| All input feature code is tested | 1 | `test_features_never_use_future_cycles`, `test_incremental_stream_equals_full_replay`, `test_edge_pack_matches_the_deployed_model` |

## Model development — 4.5

| Test | Score | Evidence |
|---|---|---|
| Model specs are reviewed and submitted | 0.5 | `MODEL_CARD.md` generated from each run; no formal review gate |
| Offline and online metrics correlate | 0.5 | the canary check compares the gate's offline error with the realised error on the next failures (`drift_demo`) |
| All hyperparameters have been tuned | 1 | `tune.py`: random search on grouped CV of training engines only (test sets never loaded); adopted only if ≥ 2% better out of fold on 4 of 5 folds; result in `tuned_params.json` (no setting qualified) |
| The impact of model staleness is known | 0.5 | the FD001 → FD003 scenario measures the stale served model's error (×1.49) before retraining |
| A simpler model is not better | 1 | ridge baseline scored on every run (`results.json → test.ridge`) |
| Model quality is sufficient on important data slices | 1 | error and band coverage by remaining life, operating regime and history length (`analysis.py → breakdown`) |
| The model is tested for considerations of inclusion | 0 | not applicable to engines as such, and not assessed beyond the slices above |

## ML infrastructure — 6.5

| Test | Score | Evidence |
|---|---|---|
| Training is reproducible | 1 | one command from NASA's zip (`run_all.py`); fixed seeds; input files SHA-256 hashed; spread over 5 seeds reported |
| Model specs are unit tested | 1 | `tests/test_agent.py`, `test_conformal_band_reaches_its_coverage`, `test_nasa_score_punishes_late_more_than_early` |
| The ML pipeline is integration tested | 1 | `run_all.py` runs the pipeline, then tests what it produced (registry, serving bundles, API, dashboard, edge pack) |
| Model quality is validated before serving | 1 | challenger gate on held-out engines of both fleets before any promotion (`drift_demo`) |
| The model is debuggable | 1 | per-work-order RUL drivers (tree contributions), T² per-sensor contributions, every run in MLflow |
| Models are canaried before serving | 0.5 | gap: the canary on the next failures is simulated (their labels are scored at once); a challenger scores live readings in shadow beside the champion (`/fleets/{fleet}/shadow`, `test_challenger_scores_in_shadow_before_promotion`); after promotion a canary check on the next failures rolls back automatically |
| Serving models can be rolled back | 1 | registry alias rollback, a release drill on every run, the API follows it: `test_served_model_follows_promotion_and_rollback` |

## Monitoring — 6.5

| Test | Score | Evidence |
|---|---|---|
| Dependency changes result in notification | 1 | Dependabot opens a pull request for every new version of a pinned package or CI action, and GitHub Actions CI installs the pinned set and runs the tests on every push; `run_all.py` also names any installed package that differs before it runs |
| Data invariants hold for inputs | 1 | per-cycle quality gate; untrusted cycles never drive a work order and go to a human (E0) |
| Training and serving are not skewed | 1 | API = pipeline on every FD001 engine and on FD004 picks; edge = deployed LightGBM exactly |
| Models are not too stale | 1 | `registry.model_age`: a champion is flagged for revalidation after 90 days or 30 confirmed failures since promotion, in `/health`, `/fleets/{fleet}/model-age` and the dashboard (`test_model_age_flags_a_champion_due_for_revalidation`); drift trigger and watch-folder retraining |
| Models are numerically stable | 1 | outputs clipped to [0, 125]; a non-finite output is never acted on and goes to a human as a model outage (E3): `test_a_non_finite_model_output_is_never_acted_on` |
| Computing performance has not regressed | 1 | `test_streaming_latency_stays_within_budget` on every run (about 0.1 s per streamed reading on a laptop) |
| Prediction quality has not regressed | 0.5 | realised error ratio in the retrain trigger, canary check with automatic rollback; gap: no live alert on a fall in prediction quality before the failures arrive (the label-free estimate reads 6–30% low under a new fault mode) |

## Next steps (the gaps above)

1. Model development: a written model-review step before each release.
2. Monitoring: done — model-age alert, Dependabot and CI on every push.
