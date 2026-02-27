"""Filter pipeline that manages the application of all filters."""

import logging
from typing import List

import numpy as np
import pandas as pd

from .base import BaseFilter
from .measurement import (
    GetEggNumberFilter,
    NoMeasurementFilter,
)
from .quality import (
    AUCFilter,
    IncubationTimeFilter,
    MeasurementCountFilter,
    OffsetErrorFilter,
)
from .select import SelectFilter
from .select_trolley import SelectTrolleysFilter
from .transmission import TransmissionFilter

logger = logging.getLogger(__name__)


class FilterPipeline:
    """Manages the application of all filters in sequence."""

    def __init__(self, config: dict):
        self.config = config
        self.info_collector = GetEggNumberFilter()
        self.filters = self._create_filters()

    def _create_filters(self) -> List[BaseFilter]:
        """Create filter instances in the correct order."""
        filters = []

        filters.append(SelectFilter(self.config["select"]))
        filters.append(SelectTrolleysFilter(self.config["select_trolleys"]))

        filters.append(self.info_collector)

        if self.config["filter_is_no_measurement"]:
            filters.append(NoMeasurementFilter())

        # Quality filters
        if not self.config["skip_transmission_filter"]:
            filters.append(TransmissionFilter())

        if self.config["filter_nonzero_offset_error"] is not None:
            filters.append(
                OffsetErrorFilter(self.config["filter_nonzero_offset_error"])
            )

        filters.append(IncubationTimeFilter(self.config["max_inc_days"]))
        if not self.config["skip_transmission_filter"]:
            filters.append(
                AUCFilter(
                    self.config["min_auc"],
                    self.config["max_auc"],
                    self.config["trim_auc_start_nm"],
                    self.config["trim_auc_end_nm"],
                )
            )
        filters.append(
            MeasurementCountFilter(
                self.config["min_number_of_measurements"],
                "egg_id+sub_measure+lilo_serial_number",
            )
        )
        # filters.append(TimeGapFilter(self.config["time_grid"], 2.0))

        return filters

    def apply_all(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply all filters in sequence."""
        df = self._add_derived_columns(df)

        logger.debug(df.columns)  # Debug: show DataFrame columns

        # Apply each filter
        for filter_instance in self.filters:
            df = filter_instance.apply(df)

        meta_infos = {
            "filter_results": BaseFilter.filter_results,
            "egg_ids": self.info_collector.egg_ids,
            "N_eggs": self.info_collector.N_eggs,
            "trolleys": self.info_collector.trolleys,
        }

        return df, meta_infos

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add commonly used derived columns."""
        # Rename columns
        column_rename = {"egg_number": "egg_sexing_id"}
        df.rename(columns=column_rename, inplace=True)

        transmission_group_columns = ["egg_id", "sub_measure", "lilo_serial_number"]
        transmission_group_key = "+".join(transmission_group_columns)

        # Add derived columns
        df[transmission_group_key] = (
            df[transmission_group_columns].astype(str).agg("+".join, axis=1)
        )
        df["t_days"] = df["inc_seconds"] / 3600 / 24
        df["present"] = True

        return df
