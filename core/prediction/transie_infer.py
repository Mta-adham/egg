import logging

import pandas as pd
import torch
import xarray as xr
from lightning import Trainer
from torch.utils.data import DataLoader

from ..DL.data.dataset.egg_rnn_dataset import EggRNNInferenceDataset, collate_fn
from ..DL.litmodules.lit_spectra_transformer import LitSpectraTransformer
from ..DL.litmodules.load_checkpoint import CheckpointLoader

logger = logging.getLogger(__name__)


def infer(
    ds: xr.Dataset,
    config_name: str,
    model_path: str,
):
    """
    Args:
        ds (xr.Dataset):
            RNN dataset loaded from "s3://omegga-time-series-data/rnn_data/{config}.zarr".
            Unfertilized eggs should have been filtered out before passing to this function.
        config_name (str):
            Configuration name used for RNN dataset and model.
        model_path (str):
            Wandb Path to the trained model checkpoint.
        adj_per_tray (bool):
            True = apply prior adjustment per tray, False = apply prior adjustment globally.
        plot_prob_hist (bool):
            Whether to plot histograms of predicted probabilities before and after adjustment.
    Returns:
        df_pred (pd.DataFrame):
            DataFrame with columns:
                "egg_id": str, Egg ID. Does not include unfertilized eggs.
                "probs": float64, Predicted probability of the egg being female. Direct model outputs, unadjusted probabilities.



    """
    # Load model
    model_loader = CheckpointLoader(checkpoint_path=model_path, path_type="wandb")
    model = model_loader.load_checkpoint(LitSpectraTransformer, freeze=True)

    # Construct dataset and data loader
    dataset = EggRNNInferenceDataset(
        ds=ds, config_name=config_name, norm_axis=(0,), feature_shape="NCW"
    )
    data_loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    trainer = Trainer(logger=False, accelerator="auto")

    # Infer
    predictions = trainer.predict(model, data_loader)

    # Concatenate all batch predictions
    logits, domains, egg_factorized_ids = zip(*predictions)  # type: ignore
    all_logits = torch.concat(logits)
    all_yprob = model.logit_to_prob(all_logits)
    _ = torch.concat(domains)
    egg_factorized_ids = torch.concat(egg_factorized_ids)

    # Averaging predictions over multiple samples per egg
    _, avg_y_pred, unique_egg_factids = model.average_logits_ytrue(
        torch.zeros_like(all_yprob), all_yprob, egg_factorized_ids
    )

    # Construct prediction DataFrame
    egg_ids_series = pd.Series(unique_egg_factids).replace(dataset.factid_to_strid_map)
    df_pred = pd.DataFrame(
        {
            "egg_id": egg_ids_series,
            "probs": avg_y_pred.numpy(),
        }
    )
    return df_pred
