"""Main orchestrator for the modularized time series processing pipeline."""

import logging

import polars as pl
import xarray as xr

from core import paths

from ...utils.wrangling import concat_egg_id_pl
from ..peak_finder import find_peak_and_save
from .data.loader import DataLoader
from .filters.pipeline import FilterPipeline
from .lib.construct_meta_infos import construct_meta_infos
from .lib.load_data import load_data
from .lib.post_egg_count_filters import post_egg_count_filters
from .lib.pre_egg_count_filters import pre_egg_count_filters
from .lib.pre_egg_count_fixes import pre_egg_count_fixes
from .lib.process_check import record_egg_ids
from .lib.recalculate_y_trans_avgteflon import (
    recalculate_relative_transmission_avgteflon,
)
from .transforms.convert_to_xarray import (
    append_sex_label,
    construct_xarray,
    organize_to_rnn_time_series,
    save_xr_dataset,
)
from .transforms.wavelength import WavelengthTrimmer

logger = logging.getLogger(__name__)


def process_time_series_pl(config: dict):
    """
    Main entry point for time series processing.

    Args:
        config: Configuration dictionary
        eval_flag: Whether to include evaluation columns

    Returns:
        Processed dataframe and x-axis data
    """
    logger.info("Processing Time Series")
    # Load data
    load_data_path = (
        paths.pathset["DATA_ROOT_DIR"] / config["data_path"] / "**/*.parquet"
    )
    logger.debug(f"Loading parquet from {load_data_path}")
    lf, x_trimmed = load_data(
        data_path=str(load_data_path),
        batch=config["batch"],
        filter_nonzero_offset_error=config["filter_nonzero_offset_error"],
        egg_breed=config["egg_breed"],
        avgteflon_denoising=config["avgteflon_denoising"],
        integration_time_ms=config["integration_time_ms"],
        head=config.get("head", None),
    )
    lf = pre_egg_count_fixes(lf, config["batch"])
    lf = pre_egg_count_filters(lf, config)
    lf = lf.with_columns(egg_id=concat_egg_id_pl())
    lf_count = record_egg_ids(lf)

    # Filter for computation
    lf, lf_count = post_egg_count_filters(lf, lf_count, x_trimmed, config)

    # Computation
    lf = lf.with_columns(t=pl.col("inc_seconds") / 3600 / 24)
    if config["avgteflon_denoising"]:
        lf = recalculate_relative_transmission_avgteflon(lf)
    logger.debug("Collecting LazyFrame to DataFrame")
    df, df_count = pl.collect_all([lf, lf_count], engine="streaming")

    meta_infos = construct_meta_infos(df_count)
    logger.debug(f"Filter results: \n{meta_infos['filter_results']}")

    # Step 4: Transform data
    df = organize_to_rnn_time_series(df.to_pandas())

    # Step 5: Append Sex Labels
    df = append_sex_label(config, df)

    # Step 6: Transform to xarray dataset
    ds = construct_xarray(df, x_trimmed, extra_attrs=meta_infos, config=config)
    ds = ds.sel(
        wavelength=slice(
            config["wl_axis_min_nm"], config["wl_axis_max_nm"]
        )  # Inclusive slicing for both ends
    )

    # Step 7: Save results
    ds = save_xr_dataset(ds, config["config_name"])

    logger.info("Time series processing completed successfully.")

    # Find Peak and save
    find_peak_and_save(ds)

    return ds


def process_time_series(config: dict) -> xr.Dataset:
    """
    Main entry point for time series processing.

    Args:
        config: Configuration dictionary
        eval_flag: Whether to include evaluation columns

    Returns:
        Processed dataframe and x-axis data
    """
    logger.info("Processing Time Series")

    # Step 1: Load data
    data_loader = DataLoader(config)
    df, egg_counts_info, x_axis_trimmed = data_loader.load()

    # Step 2: Apply filters
    filter_pipeline = FilterPipeline(config)
    df, meta_infos = filter_pipeline.apply_all(df)

    # Step 3: Trim Wavelength
    wl_trimmer = WavelengthTrimmer(config["wl_axis_min_nm"], config["wl_axis_max_nm"])
    df, new_wl_axis = wl_trimmer.trim_wavelength(df)

    # Step 4: Transform data
    df = organize_to_rnn_time_series(df)

    # Step 5: Append Sex Labels
    df = append_sex_label(config, df)

    # Step 6: Transform to xarray dataset
    ds = construct_xarray(df, new_wl_axis, extra_attrs=meta_infos, config=config)

    # Step 7: Save results
    ds = save_xr_dataset(ds, config["config_name"])

    logger.info("Time series processing completed successfully.")

    # Find Peak and save
    find_peak_and_save(ds)
    return ds
