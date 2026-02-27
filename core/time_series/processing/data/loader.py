"""Data loading and initial processing."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
import polars as pl
from numpy.typing import NDArray

from .... import paths
from ....utils.wrangling import concat_egg_id_pl
from ..fixes.batch_fixes import BatchFixManager
from ..lib.load_data import load_data
from ..lib.process_check import record_egg_ids
from .preprocessing_transform import recalculate_relative_transmission_avgteflon
from .schema import ColumnSchemaManager

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles data loading and initial processing."""

    def __init__(self, config: dict):
        self.config = config
        self.schema_manager = ColumnSchemaManager(config)
        self.batch_fix_manager = BatchFixManager()

    def load(self) -> Tuple[pd.DataFrame, dict, NDArray]:
        """Load and perform initial processing of data."""

        # Load data
        load_data_path = (
            paths.pathset["DATA_ROOT_DIR"] / self.config["data_path"] / "**/*.parquet"
        )
        logger.debug(f"Loading parquet from {load_data_path}")
        lf, _ = load_data(
            data_path=str(load_data_path),
            batch=self.config["batch"],
            filter_nonzero_offset_error=self.config["filter_nonzero_offset_error"],
            avgteflon_denoising=self.config["avgteflon_denoising"],
            egg_breed=self.config["egg_breed"],
            integration_time_ms=self.config["integration_time_ms"],
            head=None,
        )
        lf = lf.with_columns(egg_id=concat_egg_id_pl())
        lf_check = record_egg_ids(lf)

        df, df_check = pl.collect_all([lf, lf_check], engine="streaming")
        df = df.to_pandas()
        df_check = df_check.to_pandas()
        egg_counts_info = {
            "egg_ids": df_check["egg_id"].to_list(),
            "trolley": df_check["trolley"].to_list(),
        }

        # Step 3.2: Average Teflon Denoising (if enabled)
        if self.config["avgteflon_denoising"]:
            logger.debug("Applying avgteflon denoising preprocessing transform")
            df = recalculate_relative_transmission_avgteflon(df)

        # Apply batch-specific fixes
        df = self.batch_fix_manager.apply_fixes(df, self.config["batch"])

        # Extract x-axis data (assuming it's consistent across rows)
        if "x_trimmed" in df.columns:
            x_axis_trimmed = df.iloc[0]["x_trimmed"]
        else:
            raise ValueError("x_trimmed column not found in the dataframe!")

        logger.info(f"Unique egg number = {df['egg_id'].unique().shape[0]}")

        return df, egg_counts_info, x_axis_trimmed
