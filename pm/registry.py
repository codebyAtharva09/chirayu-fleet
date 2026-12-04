"""MLflow experiment tracking and model registry, stored locally next to the code.

Every pipeline run logs its parameters, metrics, input-data hashes, code version and artifacts. RUL models
are registered as versions of one model; the 'champion' alias marks the version in service and 'previous'
the one a rollback returns to.

    mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db     # browse runs and the registry
"""
import hashlib
import os
from pathlib import Path

import lightgbm
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import sklearn
import mlflow.pyfunc
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .schema import Reading

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("TELIPORT_MLOPS", ROOT / "mlops"))  # override to keep side runs out of the real store


def setup(experiment):
    STORE.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(STORE / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(STORE / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    return MlflowClient()


def code_version():
    """Hash of the pipeline's source files: identifies the code that produced a run without needing git."""
    h = hashlib.sha256()
    for p in sorted([ROOT / "run_experiments.py", *(ROOT / "pm").glob("*.py")]):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


class FleetBundle(mlflow.pyfunc.PythonModel):
    """A fleet's FleetModel (pm/serving.py) as an MLflow model: predict() triages one engine's readings."""

    def load_context(self, context):
        from pm.serving import FleetModel
        self.fleet = FleetModel.load(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input: list[Reading], params: dict | None = None):
        """model_input: one engine's readings, one per cycle; MLflow validates each against Reading.
        Returns [the engine's assessment]."""
        rows = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in model_input]
        return [self.fleet.assess(pd.DataFrame(rows))]


def register_bundle(path, name, tags):
    """Log a saved FleetModel, with the pm package it needs, and register it as a new version of `name`."""
    info = mlflow.pyfunc.log_model(name=name, python_model=str(ROOT / "pm" / "mlflow_model.py"),
                                   artifacts={"bundle": str(path)},
                                   code_paths=[str(ROOT / "pm")], pip_requirements=str(ROOT / "requirements.txt"),
                                   registered_model_name=name)
    version = str(info.registered_model_version)
    client = MlflowClient()
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, str(value))
    return version


def load_fleet(name, alias="champion", version=None):
    """The FleetModel a registered fleet version serves, and that version's number. The alias is resolved once and
    that version loaded by number, so the model and its label agree even if the alias moves meanwhile."""
    version = version or alias_version(MlflowClient(), name, alias)
    if version is None:
        return None, None
    return mlflow.pyfunc.load_model(f"models:/{name}/{version}").unwrap_python_model().fleet, version


# a LightGBM model's own requirements, stated rather than inferred (inference scans the whole environment)
LGB_REQUIREMENTS = [f"lightgbm=={lightgbm.__version__}", f"numpy=={np.__version__}", f"pandas=={pd.__version__}",
                    f"scikit-learn=={sklearn.__version__}"]


def register(model, name, X_example, tags):
    """Log a LightGBM model inside the active run and register it as a new version of `name`."""
    info = mlflow.lightgbm.log_model(model, name=name, input_example=X_example.head(3).astype(float),
                                     registered_model_name=name, pip_requirements=LGB_REQUIREMENTS)
    version = str(info.registered_model_version)
    client = MlflowClient()
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, str(value))
    return version


NOT_FOUND = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")  # MLflow's codes for an unknown model / alias


def alias_version(client, name, alias):
    """The version behind an alias, or None if there is none. A registry that cannot be read raises: an outage must
    never look like 'no model deployed'."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException as err:
        if err.error_code in NOT_FOUND:
            return None
        raise


def promote(client, name, version):
    """Make `version` the champion; the old champion becomes 'previous' so one call can undo it. A version
    promoted out of shadow stops being the challenger."""
    current = alias_version(client, name, "champion")
    if current and current != version:
        client.set_registered_model_alias(name, "previous", current)
    client.set_registered_model_alias(name, "champion", version)
    if alias_version(client, name, "challenger") == version:
        client.delete_registered_model_alias(name, "challenger")
    return current


def set_challenger(client, name, version):
    """Put `version` in shadow: the API scores every reading with it beside the champion, serving only the
    champion's answer, so the two can be compared on live traffic before any promotion."""
    client.set_registered_model_alias(name, "challenger", version)


MAX_MODEL_AGE_DAYS = float(os.environ.get("TELIPORT_MAX_MODEL_AGE_DAYS", 90))
REVALIDATE_AFTER_FAILURES = int(os.environ.get("TELIPORT_REVALIDATE_AFTER", 30))


def model_age(client, name, confirmed_failures=0, alias="champion", now_ms=None):
    """How long the model in service has gone without revalidation. A champion is checked against real
    failures only when it is (re)trained and gated, so it is flagged stale when it is older than
    MAX_MODEL_AGE_DAYS, or when REVALIDATE_AFTER_FAILURES confirmed failures (work orders closed as repaired)
    have arrived since it was promoted: enough new labels to re-run the gate on them. None if no champion."""
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None
    import time
    age_days = ((now_ms or time.time() * 1000) - version.creation_timestamp) / 86_400_000
    reasons = []
    if age_days > MAX_MODEL_AGE_DAYS:
        reasons.append(f"in service {age_days:.0f} days (limit {MAX_MODEL_AGE_DAYS:.0f})")
    if confirmed_failures >= REVALIDATE_AFTER_FAILURES:
        reasons.append(f"{confirmed_failures} confirmed failures since promotion (re-gate after "
                       f"{REVALIDATE_AFTER_FAILURES})")
    return {"version": str(version.version), "registered_ms": int(version.creation_timestamp),
            "age_days": round(age_days, 1), "confirmed_failures_since": confirmed_failures,
            "stale": bool(reasons), "reasons": reasons}


def rollback(client, name, reason, expect=None, to=None):
    """Return the champion alias to the previous version (or to `to`) and mark the withdrawn one. With `expect`, only
    if that version is still the champion: a newer promotion is never undone by a verdict on an older one."""
    bad, good = alias_version(client, name, "champion"), to or alias_version(client, name, "previous")
    if expect is not None and bad != expect:
        raise ValueError(f"{name}: champion is v{bad}, not v{expect}; nothing rolled back")
    if good is None or good == bad:
        raise ValueError(f"{name}: no previous version to roll back to (champion v{bad}); keeping the champion")
    client.set_registered_model_alias(name, "champion", good)
    if alias_version(client, name, "previous") is not None:
        client.delete_registered_model_alias(name, "previous")
    client.set_model_version_tag(name, bad, "rolled_back", reason)
    return bad, good


def load_champion(name):
    return mlflow.lightgbm.load_model(f"models:/{name}@champion")
