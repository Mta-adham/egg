import logging

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ....utils.wrangling import concat_egg_id_pl

logger = logging.getLogger(__name__)


def get_required_columns(
    batch: int,
    filter_nonzero_offset_error: bool,
    avgteflon_denoising: bool,
):
    required_columns = [
        "valid_transmission_range_flag",
        "no_valid_integrations_flag",
        "low_auc_flag",
        "is_high_500_flag",
        "datetime",
        "inc_seconds",
        "batch",
        "cycle_id",
        "integration_time_ms",
        "egg_breed",
        "trolley",
        "tray_id",
        "row",
        "column",
        "y_trans",
        "sub_measure",
        "robot_serial_number",
        "lilo_serial_number",
        # to be removed in the new pipeline
        "x_trimmed",
    ]

    avgteflon_cols = [
        "y_agg_trimmed",
        "y_agg_trimmed_teflon",
        "y_agg_trimmed_teflon_darknoise",
        "y_agg_trimmed_egg_darknoise",
    ]

    if batch >= 40:
        required_columns.append("is_no_measurement")
    if filter_nonzero_offset_error:
        required_columns.append("estimated_measurement_offset")
    if avgteflon_denoising:
        required_columns.extend(avgteflon_cols)
    return required_columns


def filter_egg_breed(lf: pl.LazyFrame, egg_breed: str) -> pl.LazyFrame:
    """Filter the LazyFrame to include only rows with the specified egg_breed."""
    logger.debug(f"Adding filter for egg_breed = {egg_breed}")
    return lf.filter(pl.col("egg_breed") == egg_breed)


def get_x_trimmed(data_path: str) -> NDArray[np.float64]:
    lf = pl.scan_parquet(data_path)
    lf_x_trimmed = lf.select(pl.col("x_trimmed")).head(1)
    x_trimmed = lf_x_trimmed.collect()[0, 0].to_numpy()
    return x_trimmed


def load_data(
    data_path: str,
    batch: int,
    filter_nonzero_offset_error: bool,
    avgteflon_denoising: bool,
    egg_breed: str,
    integration_time_ms: int | None = None,
    head: int | None = None,
) -> tuple[pl.LazyFrame, NDArray[np.float64]]:
    required_cols = get_required_columns(
        batch, filter_nonzero_offset_error, avgteflon_denoising
    )
    lf = pl.scan_parquet(data_path)
    if integration_time_ms is not None:
        lf = lf.filter(
            (pl.col("integration_time_ms") == integration_time_ms)
            | (pl.col("integration_time_ms") == 0.0)
        )
    if head is not None:
        lf = lf.head(head)
    lf = lf.select(required_cols)
    if egg_breed is not None:
        lf = filter_egg_breed(lf, egg_breed)
    x_trimmed = get_x_trimmed(data_path)
    return lf, x_trimmed
