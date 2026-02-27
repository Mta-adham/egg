"""Quality-based filters."""

import logging
import pandas as pd
import numpy as np
from .base import BaseFilter

logger = logging.getLogger(__name__)


class LooseEggFilter(BaseFilter):
    """Filter out loose eggs."""

    def __init__(self):
        super().__init__("LooseEggFilter")

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for loose egg filtering."""
        logger.debug("Filtering loose eggs")
        return ~df["is_loose_flag"]


class IncubationTimeFilter(BaseFilter):
    """Filter by maximum incubation time."""

    def __init__(self, max_inc_days: float):
        super().__init__("IncubationTimeFilter")
        self.max_inc_days = max_inc_days

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for incubation time filtering."""
        logger.debug(f"Filtering by maximum incubation day < {self.max_inc_days}")
        return df["t_days"] <= self.max_inc_days


class AUCFilter(BaseFilter):
    """Filter by Area Under Curve (AUC) range."""

    def __init__(
        self,
        min_auc: float,
        max_auc: float,
        trim_auc_start_nm: float,
        trim_auc_end_nm: float,
    ):
        super().__init__("AUCFilter")
        self.min_auc = min_auc
        self.max_auc = max_auc
        self.trim_auc_start_nm = trim_auc_start_nm
        self.trim_auc_end_nm = trim_auc_end_nm

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for AUC filtering."""
        logger.debug(f"Filtering by AUC {self.min_auc} - {self.max_auc}")

        # Apply AUC calculation (same as original)
        x_axis_trimmed = df.iloc[0]["x_trimmed"]
        trim_mask = (x_axis_trimmed >= self.trim_auc_start_nm) & (
            x_axis_trimmed <= self.trim_auc_end_nm
        )
        trimmed_x_axis = x_axis_trimmed[trim_mask]
        df["y_trim"] = df["y_trans"].apply(lambda y: y[trim_mask])
        df = df.copy()  # Make a copy to modify
        df["auc"] = [np.trapezoid(y, trimmed_x_axis) for y in df["y_trim"]]

        lower_extrema = df.auc.lt(self.min_auc)
        upper_extrema = df.auc.gt(self.max_auc)

        logger.info(f"y shape: {df['y_trim'].iloc[0].shape}")

        return ~(lower_extrema | upper_extrema)


class MeasurementCountFilter(BaseFilter):
    """Filter out eggs with too few measurements."""

    def __init__(self, min_number_of_measurements: int, grouping_column: str):
        super().__init__("MeasurementCountFilter")
        self.min_number_of_measurements = min_number_of_measurements
        self.grouping_column = grouping_column

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for measurement count filtering."""
        logger.debug(
            f"Filtering out too-few measurements (n < {self.min_number_of_measurements})"
        )

        measurement_count = df.groupby(self.grouping_column).count()["present"]
        too_few_measurements = measurement_count[
            measurement_count.lt(self.min_number_of_measurements)
        ].index.to_list()

        return ~df[self.grouping_column].isin(too_few_measurements)


class OffsetErrorFilter(BaseFilter):
    """Filter out eggs with non-zero offset error."""

    def __init__(self, filter_nonzero_offset_error: str | None):
        super().__init__("OffsetErrorFilter")

        self.filter_nonzero_offset_error = filter_nonzero_offset_error

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for zero offset error filtering."""
        logger.debug("Filtering out zero offset errors")

        logger.debug(f"Filtering mode: {self.filter_nonzero_offset_error}")

        assert self.filter_nonzero_offset_error in ["zero", "nonzero", None]

        if self.filter_nonzero_offset_error is None:
            return pd.Series([True] * len(df))

        else:
            offset_x = df["estimated_measurement_offset"].apply(lambda x: x[0])
            offset_y = df["estimated_measurement_offset"].apply(lambda x: x[1])
            zero_mask = (offset_x == 0.0) & (offset_y == 0.0)

            if self.filter_nonzero_offset_error == "zero":
                return zero_mask
            elif self.filter_nonzero_offset_error == "nonzero":
                return ~zero_mask
            else:
                raise ValueError(
                    f"Unknown filter_nonzero_offset_error value: {self.filter_nonzero_offset_error}"
                )


class TimeGapFilter(BaseFilter):
    """Filter out eggs with too few measurements."""

    def __init__(self, time_grid: list[float], min_time_gap_days: float):
        super().__init__("TimeGapFilter")
        self.min_time = min(time_grid) * 3600
        self.max_time = max(time_grid) * 3600
        self.min_time_gap_days = min_time_gap_days

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for time gap filtering."""
        logger.debug(
            f"Filtering out time gaps (min gap: {self.min_time_gap_days:0.2f} days). Walled by interpolation start {self.min_time / 3600 / 24:0.2f} and end {self.max_time / 3600 / 24:0.2f} days."
        )

        def max_time_gap(group, min_time, max_time):
            times = [min_time] + group.sort_values().to_list() + [max_time]
            max_gap = np.max(np.diff(times))
            return max_gap

        max_gap_days = (
            df.groupby("egg_id")["inc_seconds"].apply(
                lambda x: max_time_gap(x, self.min_time, self.max_time)
            )
            / 3600
            / 24
        )
        accepted_egg_ids = max_gap_days[max_gap_days.lt(self.min_time_gap_days)].index
        mask = df["egg_id"].isin(accepted_egg_ids)

        return mask
