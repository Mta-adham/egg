import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class WavelengthTrimmer:
    """Filter out unneeded wavelengths."""

    def __init__(self, wl_start: int = 510, wl_end: int = 725):
        self.wl_start = wl_start
        self.wl_end = wl_end

    def trim_wavelength(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Create mask for wavelength filtering."""
        logger.debug(
            f"Trimming wavelength axis to {self.wl_start:0.1g} nm - {self.wl_end:0.1g} nm"
        )
        wl_axis = df.iloc[0]["x_trimmed"]
        logger.debug(
            f"Original wavelength axis: min {wl_axis.min()} nm, max {wl_axis.max()} nm"
        )
        wl_mask = np.logical_and(wl_axis >= self.wl_start, wl_axis <= self.wl_end)
        df["y_trans"] = df["y_trans"].apply(lambda x: x[wl_mask])
        new_wl_axis = wl_axis[wl_mask]
        logger.debug(
            f"Trimmed wavelength axis: min {new_wl_axis.min()} nm, max {new_wl_axis.max()} nm"
        )
        return df, new_wl_axis
