import logging

import numpy as np
import pandas as pd
import torch
import xarray as xr

from ..DL.litmodules.lit_daniel import LitDaniel
from ..DL.litmodules.load_checkpoint import CheckpointLoader
from ..time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from .lib.hoi_feature_extractor import HoiFeatureExtractor

logger = logging.getLogger(__name__)


def infer(ds: xr.Dataset, model_path: str):
    # Interpolate to standard time grids
    t_step_day = 3 / 24
    time_grid_pred = np.arange(4.5, 10.5 + 0.1 / 24, t_step_day)
    da_pred = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid_pred)

    # Extract features
    feature_extractor = HoiFeatureExtractor(False, "NCTW", (2,), False)
    X_pred, _ = feature_extractor.transform_standalone(da_pred.data)
    X_pred_tensor = torch.from_numpy(X_pred).float()

    # Load model
    chkpt_loader = CheckpointLoader(model_path, "wandb")
    model = chkpt_loader.load_checkpoint(LitDaniel, True)

    # Inference
    logits = model(X_pred_tensor)
    y_probs_unadj = torch.sigmoid(logits).detach().numpy().astype(np.float64)

    # Construct output DataFrame
    df_pred = pd.DataFrame(
        {"egg_id": da_pred.egg_id.data, "probs": y_probs_unadj.flatten()}
    )

    return df_pred
