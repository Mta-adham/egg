import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from ..configs import ConfigRouter
from ..paths import set_env
from ..time_series.processing.main import (
    process_time_series,
)
from ..time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from ..utils import S3Path
from ..utils.exceptions import NotEnoughDataError
from .inference_router import infer
from .lib.adjuster import PriorAdjuster
from .lib.assessor import Assessor
from .lib.hoi_feature_extractor import HoiFeatureExtractor
from .lib.shipper import (
    HatcheryResultsConstructor,
    InferenceResultsConstructor,
)
from .lib.thresholder.main import threshold_prediction
from .lib.umap_unfert_predictor import UMAPUnfertPredictor

logger = logging.getLogger(__name__)


exclude_eggs = []
exclude_eggs = [
    "91_000030_006_006",
    "91_000030_006_007",
    "91_000030_006_008",
    "91_000030_007_001",
    "91_000030_007_002",
    "91_000030_007_003",
    "91_000030_007_004",
    "91_000030_007_005",
    "91_000030_007_006",
    "91_000030_007_007",
    "91_000030_007_008",
    "91_000030_007_009",
    "91_000030_008_001",
    "91_000030_008_002",
    "91_000030_008_003",
    "91_000030_008_004",
    "91_000030_008_005",
    "91_000030_008_006",
    "91_000030_008_008",
    "91_000030_008_009",
    "91_000030_009_001",
    "91_000030_009_002",
    "91_000030_009_003",
    "91_000030_009_004",
    "91_000030_009_005",
    "91_000030_009_006",
    "91_000030_009_007",
    "91_000030_009_008",
    "91_000030_009_009",
    "91_000030_010_001",
    "91_000030_010_002",
    "91_000030_010_003",
    "91_000030_010_004",
    "91_000030_010_005",
    "91_000030_010_006",
    "91_000030_010_007",
    "91_000030_010_008",
    "91_000030_010_009",
    "91_000030_011_001",
    "91_000030_011_002",
    "91_000030_011_003",
    "91_000030_011_004",
    "91_000030_011_005",
    "91_000030_011_006",
    "91_000030_011_007",
    "91_000030_011_008",
    "91_000030_011_009",
    "91_000030_012_001",
    "91_000030_012_002",
    "91_000030_012_003",
    "91_000030_012_004",
    "91_000030_012_005",
    "91_000030_012_006",
    "91_000030_012_007",
    "91_000030_012_008",
    "91_000030_012_009",
    "91_000030_013_001",
    "91_000030_013_002",
    "91_000030_013_003",
    "91_000030_013_004",
    "91_000030_013_005",
    "91_000030_013_006",
    "91_000030_013_007",
    "91_000030_013_008",
    "91_000030_013_009",
    "91_000448_006_001",
    "91_000448_006_002",
    "91_000448_006_003",
    "91_000448_006_004",
    "91_000448_006_005",
    "91_000448_006_006",
    "91_000448_006_007",
    "91_000448_006_008",
    "91_000448_007_001",
    "91_000448_007_002",
    "91_000448_007_003",
    "91_000448_007_004",
    "91_000448_007_005",
    "91_000448_007_006",
    "91_000448_007_007",
    "91_000448_007_008",
    "91_000448_008_001",
    "91_000448_008_002",
    "91_000448_008_003",
    "91_000448_008_004",
    "91_000448_008_005",
    "91_000448_008_006",
    "91_000448_008_007",
    "91_000448_008_008",
    "91_000448_009_001",
    "91_000448_009_002",
    "91_000448_009_003",
    "91_000448_009_004",
    "91_000448_009_005",
    "91_000448_009_006",
    "91_000448_009_007",
    "91_000448_009_008",
    "91_000448_010_001",
    "91_000448_010_002",
    "91_000448_010_003",
    "91_000448_010_004",
    "91_000448_010_005",
    "91_000448_010_006",
    "91_000448_010_007",
    "91_000448_010_008",
    "91_000448_010_009",
    "91_000448_011_001",
    "91_000448_011_002",
    "91_000448_011_003",
    "91_000448_011_004",
    "91_000448_011_005",
    "91_000448_011_006",
    "91_000448_011_007",
    "91_000448_011_008",
    "91_000448_012_001",
    "91_000448_012_002",
    "91_000448_012_003",
    "91_000448_012_004",
    "91_000448_012_005",
    "91_000448_012_006",
    "91_000448_012_007",
    "91_000448_012_008",
    "91_000448_012_009",
    "91_000448_013_001",
    "91_000448_013_002",
    "91_000448_013_003",
    "91_000448_013_004",
    "91_000448_013_005",
    "91_000448_013_006",
    "91_000448_013_007",
    "91_000448_013_008",
    "91_000448_013_009",
    "91_000448_000_000",
    "91_000448_000_001",
    "91_000448_000_008",
    "91_000448_000_009",
    "91_000448_006_000",
    "91_000448_007_000",
    "91_000448_008_000",
    "91_000448_009_000",
    "91_000448_010_000",
    "91_000448_011_000",
    "91_000448_012_000",
    "91_000448_013_000",
    "91_000448_014_000",
    "91_000448_014_001",
    "91_000448_014_002",
    "91_000448_014_003",
    "91_000448_014_004",
    "91_000448_014_005",
    "91_000448_014_006",
    "91_000448_014_007",
    "91_000448_014_008",
    "91_000448_014_009",
    "91_000448_006_009",
    "91_000448_007_009",
    "91_000448_008_009",
    "91_000448_009_009",
    "91_000448_010_009",
    "91_000448_011_009",
    "91_000030_006_009",
    "91_000030_007_000",
    "91_000030_008_000",
    "91_000030_009_000",
    "91_000030_010_000",
    "91_000030_011_000",
    "91_000030_012_000",
    "91_000030_013_000",
    "91_000030_014_000",
    "91_000030_014_001",
    "91_000030_014_002",
    "91_000030_014_003",
    "91_000030_014_004",
    "91_000030_014_005",
    "91_000030_014_006",
    "91_000030_014_007",
    "91_000030_014_008",
    "91_000030_014_009",
    "91_000030_008_007",
]


def reprocess_data(config_name: str) -> xr.Dataset:
    set_env("fargate")
    # Dummy. The kwargs below are ignored.
    config_kwargs = {
        "t_start_day": 4.5,
        "t_end_day": 10.5,
        "t_step_hour": 3,
    }
    config_router = ConfigRouter()

    config = config_router.get_config(config_name, **config_kwargs)
    ds = process_time_series(config)
    return ds


def get_or_process_rnn_dataset(config_name: str) -> xr.Dataset:
    dataset_pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr"
    try:
        ds = xr.open_zarr(dataset_pth).compute()
        logger.debug(f"Loaded RNN dataset from {dataset_pth}")
    except Exception as e:
        logger.debug(f"Failed to load RNN dataset from {dataset_pth}: {e}")
        logger.debug("Reprocessing time-series data to generate RNN dataset...")
        ds = reprocess_data(config_name)
    return ds


def predict_unfertilized(
    ds: xr.Dataset,
    s3_save_dir: str,
    config_name: str,
    push_interpolation_results: bool = False,
) -> tuple[pd.DataFrame, UMAPUnfertPredictor, dict]:
    # Construct time grid
    df_eggs = pd.DataFrame({"egg_id": ds.egg_id.data, "t": ds.t.data})
    grouped = df_eggs.groupby("egg_id")["t"]
    t_start = grouped.min().median()
    t_end = grouped.max().median()
    step = 0.125
    threshold = step * 2
    if (t_end - t_start) < threshold:
        raise NotEnoughDataError(
            f"Not enough data points for unfertilized prediction. t_start: {t_start:0.2f}, t_end: {t_end:0.2f}, at least (t_end - t_start) > {threshold}. Please wait for more measurements to proceed."
        )

    t_start = 4.0
    t_end = 10.5
    time_grid = np.arange(t_start, t_end + 0.1 / 24, step)
    logger.debug(
        f"Time grid for unfertilized prediction: {time_grid[0]:0.2f} to {time_grid[-1]:0.2f} (step_size={step})"
    )

    # Interpolate
    da = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid=time_grid)

    # Predict unfertilized
    feataure_extractor = HoiFeatureExtractor(mode="NF", snv_axis=(2,), norm_deriv=False)
    x_feat, _ = feataure_extractor.transform_standalone(da.data)
    unfert_predictor = UMAPUnfertPredictor()
    unfert_target_pred, X_target_umap = unfert_predictor.predict(x_feat)

    # Override the results
    try:
        # Load override file from s3
        pth = f"s3://omegga-sexed-data/predicted_fertilized_eggs/config={config_name}.zarr/data.parquet"
        logger.debug(f"Trying to load override file from {pth}")
        df_override = pd.read_parquet(pth)
        df_override["predicted_unfert"] = ~df_override["predicted_fertilized"]
        logger.debug(
            f"Loaded unfert rate = {df_override['predicted_unfert'].mean():.2%} from override file"
        )
        # Create dataframe for merging
        df_ori = pd.DataFrame(
            {
                "egg_id": da.egg_id.data,
                "predicted_unfert": unfert_target_pred,
            }
        )
        df_merge = df_ori.merge(
            df_override, on="egg_id", how="left", suffixes=("_ori", "_new")
        )
        df_merge["predicted_unfert"] = (
            df_merge["predicted_unfert_new"]
            .combine_first(df_merge["predicted_unfert_ori"])
            .astype(bool)
        )
        unfert_target_pred = df_merge["predicted_unfert"].to_numpy()
        logger.debug(
            f"Algorithm-provided unfert rate = {df_ori['predicted_unfert'].mean():.2%}"
        )
        unfert_predictor.results["unfert_target_pred"] = unfert_target_pred
        logger.debug(
            f"Final combined unfert rate = {df_merge['predicted_unfert'].mean():.2%}"
        )
    except FileNotFoundError:
        logger.debug(
            "No override unfertilized prediction file found. Using original predictions."
        )

    except Exception as e:
        logger.error(
            f"Error occurred while loading override unfertilized prediction with manual cluster from {pth}: {e}",
            exc_info=True,
        )
        raise Exception(
            f"Error occurred while loading override unfertilized prediction with manual cluster from {pth}: {e}"
        )

    unfert_predictor.plot()
    unfert_predictor.push_fig(
        fig=unfert_predictor.results["umap_fig"], s3_dir=S3Path(s3_save_dir)
    )
    # Construct Prediction DataFrame
    df_unfert = pd.DataFrame(
        {
            "egg_id": da.egg_id.data,
            "predicted_unfert": unfert_target_pred,
            "umap_1": X_target_umap[:, 0],
            "umap_2": X_target_umap[:, 1],
        }
    )

    if push_interpolation_results:
        df_trolley = pd.DataFrame(
            {"egg_id": ds.attrs["egg_ids"], "trolley_id": ds.attrs["trolleys"]}
        )
        df_with_trolleyid = pd.DataFrame({"egg_id": da.egg_id.data}).merge(
            df_trolley, on="egg_id"
        )

        da = da.assign_coords(
            {
                "umap_x1": ("egg_id", X_target_umap[:, 0]),
                "umap_x2": ("egg_id", X_target_umap[:, 1]),
                "predicted_unfert": ("egg_id", unfert_target_pred),
                "trolley_id": ("egg_id", df_with_trolleyid["trolley_id"].to_numpy()),
            }
        )
        ds_to_save = da.to_dataset(name="spectra")
        clustered_data_path = (
            f"s3://omegga-time-series-data/clustered_data/{config_name}.zarr"
        )
        logger.debug(f"Pushing clustered data to {clustered_data_path}")
        ds_to_save.astype(np.float32).to_zarr(clustered_data_path, mode="w")

    # Log statistics
    unfert_count = df_unfert["predicted_unfert"].sum()
    fert_count = len(df_unfert) - unfert_count
    unfert_rate = unfert_count / len(df_unfert)
    msg = f"Unfertilized prediction completed. Unvital eggs: {unfert_count}, Fertilized eggs: {fert_count}, Unvital rate: {unfert_rate:.2%}"
    logger.debug(f"{msg}")

    infos = {
        "msg": msg,
        "unfert_rate": unfert_rate,
        "unfert_count": unfert_count,
        "fert_count": fert_count,
    }

    return df_unfert, unfert_predictor, infos


def select_fertilized_eggs(ds: xr.Dataset, df_unfert: pd.DataFrame) -> xr.Dataset:
    """Select fertilized eggs from the dataset based on unfertilized predictions.

    Args:
        ds (xr.Dataset):
            RNN dataset loaded from "s3://omegga-time-series-data/rnn_data/{config}.zarr".
        df_unfert (pd.DataFrame):
            DataFrame with columns:
                "egg_id": Egg ID
                "predicted_unfert": Boolean indicating if the egg is predicted as unfertilized.

    Returns:
        xr.Dataset:
            Filtered RNN dataset containing only fertilized eggs.
    """
    df_tmp = pd.DataFrame(
        {
            "egg_id": ds.egg_id.data,
        }
    )
    logger.debug(f"df_unfert:\n{df_unfert}")
    fert_egg_ids = df_unfert.loc[df_unfert["predicted_unfert"].eq(False), "egg_id"]
    mask = df_tmp["egg_id"].isin(fert_egg_ids)
    ds_fert = ds.isel(egg_id_lilo_trank=mask)
    return ds_fert


def adjust_probabilities(
    df_pred_in: pd.DataFrame, adj_per_tray: bool, plot_prob_hist: bool
):
    """
    Args:
        df_pred_in (pd.DataFrame):
            DataFrame with columns:
                "egg_id": str, Egg ID
                "probs": float64, Predicted probability of the egg being female. Direct model outputs, unadjusted probabilities.
        adj_per_tray (bool):
            True = apply prior adjustment per tray, False = apply prior adjustment globally.
        plot_prob_hist (bool):
            Whether to plot histograms of predicted probabilities before and after adjustment.
    Returns:
        df_pred_out (pd.DataFrame):
            Same as df_pred_in but with an additional column:
                "probs_adj": float64, Adjusted predicted probability
        fig, ax (plt.Figure, plt.Axes):
            Figure and Axes of the probability histograms if plot_prob_hist is True,
            otherwise (None, None).

    """
    df_pred_out = df_pred_in.copy()

    # Prior adjustment
    df_pred_out["tray"] = df_pred_out["egg_id"].apply(lambda x: int(x.split("_")[1]))
    pa = PriorAdjuster(prior_correction_steps=10)
    if adj_per_tray:
        df_pred_out["probs_adj"] = df_pred_out.groupby("tray")["probs"].transform(
            lambda x: pa.adjust_probability_multi_steps(x)
        )
    else:
        df_pred_out["probs_adj"] = pa.adjust_probability_multi_steps(
            df_pred_out["probs"].to_numpy()
        )

    # Plot probability histograms
    if plot_prob_hist:
        fig, ax = plt.subplots(2, 2, figsize=(15, 10))
        ax = ax.flatten()
        prob_bins = np.linspace(0, 1, 50)
        df_pred_out["probs"].hist(bins=prob_bins, ax=ax[0])  # type: ignore
        df_pred_out["probs_adj"].hist(bins=prob_bins, ax=ax[1])  # type: ignore
        df_pred_out.groupby("tray")["probs"].mean().hist(bins=prob_bins, ax=ax[2])  # type: ignore
        df_pred_out.groupby("tray")["probs_adj"].mean().hist(bins=prob_bins, ax=ax[3])  # type: ignore
        for ax_each in ax:
            ax_each.set_xlabel("Predicted female probability")
            ax_each.set_ylabel("Count")
        ax[0].set_title("Egg-level predicted probabilities")
        ax[1].set_title("Egg-level adjusted probabilities")
        ax[2].set_title("Tray-level mean predicted probabilities")
        ax[3].set_title("Tray-level mean adjusted probabilities")
        plt.tight_layout()
    else:
        fig, ax = None, None
    return df_pred_out, fig, ax


def construct_results_tables(
    all_egg_ids: NDArray,
    all_trolley_ids: NDArray,
    filtered_egg_ids: NDArray,
    filtered_unfert_preds: NDArray[np.bool_],
    sexed_egg_ids: NDArray,
    sexed_egg_female_probabilities: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The sets of the egg IDs should satisfy the following relationship:

    all_egg_ids ⊆ filtered_egg_ids ⊆ sexed_egg_ids

    Args:
        all_egg_ids (1D NDArray[str]):
            All egg IDs from the processed data in s3://omegga-processed-data
        all_trolley_ids (1D NDArray[int]):
            All trolley IDs of the egg in s3://omegga-processed-data
        filtered_egg_ids (1D NDArray[str]):
            Remaining egg IDs after time-series processing, and be used for unfertilized prediction.
            Those that are present here but not in all_egg_ids will be marked as "no_classification".
            Each egg ID here should have a corresponding entry in filtered_unfert_preds.
        filtered_unfert_preds (1D NDArray[bool]):
            Unfertile predictions corresponding to filtered_egg_ids. True = unfertile, False = fertile.
        sexed_egg_ids (1D NDArray[str]):
            Egg IDs that have been sexed.
        sexed_egg_female_probabilities (1D NDArray[float]):
            Probability that the egg in sexed_egg_ids is female.

    Returns:
        inference_results (pd.DataFrame):
            DataFrame containing inference results for unfertilized and sexed eggs.
            Rows = filtered_egg_ids
        hatchery_results (pd.DataFrame):
            DataFrame containing combined results for all eggs with hatchery outcomes.
            Rows = all_egg_ids
    """

    if np.isnan(filtered_unfert_preds).any():
        raise ValueError("There are NaN values in filtered_unfert_preds.")

    if np.isnan(sexed_egg_female_probabilities).any():
        raise ValueError("There are NaN values in sexed_egg_female_probabilities.")

    inference_results_constructor = InferenceResultsConstructor()

    inference_results = inference_results_constructor.construct(
        egg_ids_unfert=filtered_egg_ids,
        unfert_pred=filtered_unfert_preds,
        unfert_probability=None,
        egg_ids_sex=sexed_egg_ids,
        female_probability=sexed_egg_female_probabilities,
    )
    hatchery_results_constructor = HatcheryResultsConstructor()

    hatchery_results = hatchery_results_constructor.construct(
        egg_ids_all=all_egg_ids,
        trolley=all_trolley_ids,
        inference_results=inference_results,
    )

    # Resolving remaining no_classification cases
    mask = hatchery_results["female_probability"].isna() & ~hatchery_results[
        "unfert_outcome"
    ].eq(True)
    hatchery_results.loc[mask, "no_classification"] = True
    hatchery_results.loc[hatchery_results["no_classification"], "predicted_sex"] = (
        np.nan
    )

    return inference_results, hatchery_results


def assess_predictions(inference_results: pd.DataFrame, N_total: int) -> Assessor:
    assessor = Assessor(inference_results, N_total)
    assessor.assess(plot=True)
    return assessor


def push_predictions(
    s3_save_dir: str,
    unfert_predictor: UMAPUnfertPredictor,
    hatchery_results_adj: pd.DataFrame,
    hatchery_results_unadj: pd.DataFrame,
    assessor_adj: Assessor,
    assessor_unadj: Assessor,
):
    s3_output_dir = S3Path(s3_save_dir)

    # Push result_table_unadjusted.csv
    result_table_unadjusted_path = s3_output_dir / "result_table_unadjusted.csv"
    hatchery_results_unadj = hatchery_results_unadj[
        ~hatchery_results_unadj["egg_id"].isin(exclude_eggs)
    ].reset_index(drop=True)
    hatchery_results_unadj.to_csv(str(result_table_unadjusted_path), index=False)

    # Push result_table_adjusted.csv
    result_table_adjusted_path = s3_output_dir / "result_table_adjusted.csv"
    hatchery_results_adj = hatchery_results_adj[
        ~hatchery_results_adj["egg_id"].isin(exclude_eggs)
    ].reset_index(drop=True)
    hatchery_results_adj.to_csv(str(result_table_adjusted_path), index=False)

    # Push reuslt_table_threshold.csv
    result_table_thresholded_path = s3_output_dir / "result_table_thresholded.csv"
    hatchery_results_thresholded = threshold_prediction(
        hatchery_results_adj, threshold=0.5, temperature=1.0
    )
    hatchery_results_thresholded.to_csv(str(result_table_thresholded_path), index=False)

    # Push assessor figures
    assessor_adj.push_figures_to_s3(s3_push_dir=s3_output_dir, suffix="adjusted")
    assessor_unadj.push_figures_to_s3(s3_push_dir=s3_output_dir, suffix="unadjusted")

    # Push unfertilized predictor UMAP figure
    unfert_predictor.plot()
    unfert_predictor.push_fig(
        fig=unfert_predictor.results["umap_fig"], s3_dir=S3Path(s3_save_dir)
    )


def predict_main(config_name: str, s3_save_dir: str, model_path: str, model_name: str):
    if model_name not in ["patchy", "transie"]:
        raise ValueError(
            f"Invalid model_name: {model_name}. Must be 'patchy' or 'transie'."
        )

    dataset_pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr"
    ds = xr.open_zarr(dataset_pth).compute()
    df_unfert, unfert_predictor, unfert_infos = predict_unfertilized(
        ds, s3_save_dir, config_name, push_interpolation_results=True
    )
    ds_fert = select_fertilized_eggs(ds, df_unfert)
    df_pred_tmp = infer(ds_fert, config_name, model_path, model_name=model_name)
    df_pred, _, _ = adjust_probabilities(
        df_pred_tmp, adj_per_tray=True, plot_prob_hist=False
    )

    inference_results_unadj, hatchery_results_unadj = construct_results_tables(
        all_egg_ids=np.array(ds.attrs["egg_ids"]),
        all_trolley_ids=np.array(ds.attrs["trolleys"]),
        filtered_egg_ids=df_unfert["egg_id"].to_numpy(),
        filtered_unfert_preds=df_unfert["predicted_unfert"].to_numpy(),
        sexed_egg_ids=df_pred["egg_id"].to_numpy(),
        sexed_egg_female_probabilities=df_pred["probs"].to_numpy(),
    )
    inference_results_adj, hatchery_results_adj = construct_results_tables(
        all_egg_ids=np.array(ds.attrs["egg_ids"]),
        all_trolley_ids=np.array(ds.attrs["trolleys"]),
        filtered_egg_ids=df_unfert["egg_id"].to_numpy(),
        filtered_unfert_preds=df_unfert["predicted_unfert"].to_numpy(),
        sexed_egg_ids=df_pred["egg_id"].to_numpy(),
        sexed_egg_female_probabilities=df_pred["probs_adj"].to_numpy(),
    )
    assessor_unadj = assess_predictions(
        inference_results=inference_results_unadj, N_total=len(ds.attrs["egg_ids"])
    )
    assessor_adj = assess_predictions(
        inference_results=inference_results_adj, N_total=len(ds.attrs["egg_ids"])
    )
    push_predictions(
        s3_save_dir=s3_save_dir,
        unfert_predictor=unfert_predictor,
        hatchery_results_adj=hatchery_results_adj,
        hatchery_results_unadj=hatchery_results_unadj,
        assessor_adj=assessor_adj,
        assessor_unadj=assessor_unadj,
    )
    return ds, df_unfert, df_pred, hatchery_results_adj, unfert_infos
