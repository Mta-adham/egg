import logging

import numpy as np
import pandas as pd
import torch
import xarray as xr

from ..DL.litmodules.lit_patchy import LitPatchy
from ..DL.litmodules.load_checkpoint import CheckpointLoader
from ..time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from .lib.hoi_feature_extractor import HoiFeatureExtractor

logger = logging.getLogger(__name__)


def infer(ds: xr.Dataset, model_path: str):
    # Interpolate to standard time grids
    t_step_day = 3 / 24
    time_grid_embed = np.arange(4.3, 6.8 + 0.1 / 24, t_step_day)
    time_grid_pred = np.arange(4.5, 10.5 + 0.1 / 24, t_step_day)
    da_embed = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid_embed)
    da_pred = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid_pred)

    if not np.all(da_embed.egg_id.data == da_pred.egg_id.data):
        raise RuntimeError(
            "Egg ids do not match between embedding and prediction datasets"
        )

    # Extract features
    feature_extractor = HoiFeatureExtractor(False, "NCTW", (2,), False)
    X_embed, _ = feature_extractor.transform_standalone(da_embed.data)
    X_pred, _ = feature_extractor.transform_standalone(da_pred.data)
    X_embed_tensor = torch.from_numpy(X_embed).float()
    X_pred_tensor = torch.from_numpy(X_pred).float()

    # Load model
    chkpt_loader = CheckpointLoader(model_path, "wandb")
    model = chkpt_loader.load_checkpoint(LitPatchy, True)

    # Inference
    logits = model(X_embed_tensor, X_pred_tensor)
    y_probs_unadj = torch.sigmoid(logits).detach().numpy().astype(np.float64)

    # Construct output DataFrame
    df_pred = pd.DataFrame(
        {"egg_id": da_pred.egg_id.data, "probs": y_probs_unadj.flatten()}
    )

    return df_pred
