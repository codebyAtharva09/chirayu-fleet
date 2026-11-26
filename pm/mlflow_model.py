"""Entry point MLflow runs to rebuild a registered fleet model ("models from code"): the model is defined
here, not unpickled from a Python object, and its saved FleetModel is an artifact of the version."""
import mlflow

from pm.registry import FleetBundle

mlflow.models.set_model(FleetBundle())
