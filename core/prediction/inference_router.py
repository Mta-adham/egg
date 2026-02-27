import logging

import xarray as xr

from .daniel_infer import infer as daniel_infer
from .patchy_infer import infer as patchy_infer
from .transie_infer import infer as transie_infer

logger = logging.getLogger(__name__)


def infer(ds: xr.Dataset, config_name: str, model_path: str, model_name: str):
    if model_name == "patchy":
        logger.debug("Prediction model: Patchy")
        return patchy_infer(ds, model_path)
    elif model_name == "daniel":
        logger.debug("Prediction model: Daniel")
        return daniel_infer(ds, model_path)
    elif model_name == "transie":
        logger.debug("Prediction model: Transie")
        return transie_infer(ds, config_name, model_path)

    else:
        raise ValueError(f"Unknown prediction model: {model_name}")
