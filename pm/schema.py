"""The input contract of one engine cycle, shared by the API and the registered MLflow models."""
from typing import Optional

from pydantic import Field, create_model

from .config import SENSORS, SETTINGS

# Settings are required; a sensor may be missing (the data-quality gate decides whether the cycle is trusted)
Reading = create_model("Reading", cycle=(int, Field(ge=1, le=1_000_000)), **{c: (float, ...) for c in SETTINGS},
                       **{s: (Optional[float], None) for s in SENSORS})
