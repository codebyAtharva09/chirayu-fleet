# Reference results

The published run's small result files (copied from `artifacts/` after `run_all.py --analysis`), kept so the numbers in the
deck can be checked on a fresh clone without retraining:

    python verify_results.py --artifacts reference_results

recomputes RMSE, NASA score and band coverage on all four NASA test sets from NASA's own answer files and these predictions.
