"""Transmission quality filters."""

import logging
import pandas as pd
from .base import BaseFilter

logger = logging.getLogger(__name__)


class TransmissionFilter(BaseFilter):
    """Filter by transmission quality flags."""

    def __init__(self):
        super().__init__("TransmissionFilter")

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for transmission filtering."""
        logger.debug("Filtering by transmission quality")

        return (
            df["valid_transmission_range_flag"]
            & (~df["no_valid_integrations_flag"])
            & (~df["low_auc_flag"])
            & (~df["is_high_500_flag"])
        )
