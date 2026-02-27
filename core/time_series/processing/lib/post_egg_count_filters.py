import logging
from re import X

import numpy as np
import polars as pl
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def add_egg_id_filter_indicator(
    lf: pl.LazyFrame, lf_count: pl.LazyFrame, check_key: str
) -> pl.LazyFrame:
    lf_unique_egg_ids = lf.select(pl.col("egg_id")).unique()
    lf_count = lf_count.join(
        lf_unique_egg_ids.with_columns(pl.lit(True).alias(check_key)),
        on="egg_id",
        how="left",
    ).with_columns(pl.col(check_key).fill_null(False))
    return lf_count


def integration_time_filter(
    lf: pl.LazyFrame, lf_check: pl.LazyFrame, integration_time_ms: float
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Filter the LazyFrame to include only rows with the specified integration_time_ms."""
    logger.debug(
        f"integration_time_filter: integration_time_ms = {integration_time_ms}"
    )
    lf = lf.filter(pl.col("integration_time_ms") == integration_time_ms)
    lf_check = add_egg_id_filter_indicator(
        lf, lf_check, check_key="integration_time_filter"
    )
    return lf, lf_check


def is_no_measurement_filter(
    lf_main: pl.LazyFrame, lf_check: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Apply is_no_measurement filter to the LazyFrame."""
    logger.debug("is_no_measurement_filter: filter out is_no_measurement == True")

    lf_main = lf_main.filter(pl.col("is_no_measurement") == False)

    lf_check = add_egg_id_filter_indicator(
        lf_main, lf_check, check_key="no_measurement_filter"
    )

    return lf_main, lf_check


def transmission_filter(
    lf_main: pl.LazyFrame, lf_check: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Apply transmission filter to the LazyFrame."""
    logger.debug("transmission_filter: applying transmission filter")
    mask = (
        pl.col("valid_transmission_range_flag")
        & ~pl.col("no_valid_integrations_flag")
        & ~pl.col("low_auc_flag")
        & ~pl.col("is_high_500_flag")
    )
    lf_main = lf_main.filter(mask)
    lf_check = add_egg_id_filter_indicator(
        lf_main, lf_check, check_key="transmission_filter"
    )

    return lf_main, lf_check


def offset_error_filter(
    lf_main: pl.LazyFrame,
    lf_check: pl.LazyFrame,
    filter_nonzero_offset_error: str,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Apply offset error filter to the LazyFrame."""

    logger.debug(
        f"offset_error_filter: filter_nonzero_offset_error = {filter_nonzero_offset_error}"
    )

    assert filter_nonzero_offset_error in ["zero", "nonzero"]
    if filter_nonzero_offset_error == "zero":
        lf_main = lf_main.filter(
            (pl.col("estimated_measurement_offset").list.get(0) == 0.0)
            & (pl.col("estimated_measurement_offset").list.get(1) == 0.0)
        )
    elif filter_nonzero_offset_error == "nonzero":
        lf_main = lf_main.filter(
            (pl.col("estimated_measurement_offset").list.get(0) != 0.0)
            | (pl.col("estimated_measurement_offset").list.get(1) != 0.0)
        )
    lf_check = add_egg_id_filter_indicator(
        lf_main, lf_check, check_key="offset_error_filter"
    )

    return lf_main, lf_check


def max_inc_days_filter(
    lf_main: pl.LazyFrame, lf_check: pl.LazyFrame, max_inc_days: float
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Apply max incubation days filter to the LazyFrame."""
    logger.debug(f"max_inc_days_filter: max_inc_days = {max_inc_days}")
    lf_main = lf_main.filter(pl.col("inc_seconds") <= max_inc_days * 3600 * 24)
    lf_check = add_egg_id_filter_indicator(
        lf_main, lf_check, check_key="max_inc_days_filter"
    )

    return lf_main, lf_check


def auc_filter(
    lf: pl.LazyFrame,
    lf_check: pl.LazyFrame,
    min_auc: float,
    max_auc: float,
    trim_auc_start_nm: float,
    trim_auc_end_nm: float,
    x_trimmed: NDArray[np.float64],
):
    logger.debug(
        f"auc_filter: min_auc = {min_auc}, max_auc = {max_auc}, trim_auc_start_nm = {trim_auc_start_nm}, trim_auc_end_nm = {trim_auc_end_nm}"
    )
    mask = (x_trimmed >= trim_auc_start_nm) & (x_trimmed <= trim_auc_end_nm)
    start_idx = np.where(mask)[0][0].item()
    end_idx = np.where(mask)[0][-1].item()

    lf = lf.filter(
        pl.col("y_trans")
        .list.slice(start_idx, end_idx - start_idx + 1)
        .list.sum()
        .is_between(min_auc, max_auc)
    )

    lf_check = add_egg_id_filter_indicator(lf, lf_check, check_key="auc_filter")

    return lf, lf_check


def measurement_count_filter(
    lf: pl.LazyFrame,
    lf_check: pl.LazyFrame,
    min_number_of_measurements: int,
    grouping_column: list[str],  # e.g., ["egg_id", "sub_measure", "lilo_serial_number"]
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    logger.debug(
        f"measurement_count_filter: min_number_of_measurements = {min_number_of_measurements}, grouping_column = {grouping_column}"
    )
    lf_measurement_count = (
        lf.group_by(grouping_column)
        .agg(pl.len().alias("measurement_count"))
        .with_columns(
            too_few_measurements_flag=pl.col("measurement_count")
            < min_number_of_measurements
        )
    )

    lf = (
        lf.join(lf_measurement_count, on=grouping_column, how="left")
        .filter(pl.col("too_few_measurements_flag") == False)
        .drop("measurement_count", "too_few_measurements_flag")
    )

    lf_check = add_egg_id_filter_indicator(
        lf, lf_check, check_key="measurement_count_filter"
    )

    return lf, lf_check


def post_egg_count_filters(
    lf: pl.LazyFrame,
    lf_check: pl.LazyFrame,
    x_trimmed: NDArray[np.float64],
    config: dict,
):
    """
    Args:
        lf: LazyFrame containing the data to be filtered
        lf_check: LazyFrame for tracking which eggs pass which filters
        x_trimmed: 1D numpy array of the wavelength axis
        config: Dictionary containing filter configuration parameters. It contains the following keys:
            - integration_time_ms
            - filter_is_no_measurement
            - skip_transmission_filter
            - filter_nonzero_offset_error
            - max_inc_days
            - min_auc
            - max_auc
            - trim_auc_start_nm
            - trim_auc_end_nm
            - min_number_of_measurements
    Returns:
        lf: Filtered LazyFrame
        lf_check: Updated LazyFrame for tracking which eggs pass which filters


    """
    # if config["integration_time_ms"] is not None:
    #     lf, lf_check = integration_time_filter(
    #         lf, lf_check, integration_time_ms=config["integration_time_ms"]
    #     )

    if not config["filter_is_no_measurement"]:
        lf, lf_check = is_no_measurement_filter(lf, lf_check)

    if not config["skip_transmission_filter"]:
        lf, lf_check = transmission_filter(lf, lf_check)

    if config["filter_nonzero_offset_error"] is not None:
        lf, lf_check = offset_error_filter(
            lf, lf_check, config["filter_nonzero_offset_error"]
        )

    lf, lf_check = max_inc_days_filter(lf, lf_check, config["max_inc_days"])

    lf, lf_check = auc_filter(
        lf,
        lf_check,
        config["min_auc"],
        config["max_auc"],
        config["trim_auc_start_nm"],
        config["trim_auc_end_nm"],
        x_trimmed=x_trimmed,
    )
    lf, lf_check = measurement_count_filter(
        lf,
        lf_check,
        config["min_number_of_measurements"],
        grouping_column=["egg_id", "sub_measure", "lilo_serial_number"],
    )

    return lf, lf_check
