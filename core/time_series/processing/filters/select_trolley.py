from .base import BaseFilter
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class SelectTrolleysFilter(BaseFilter):
    """Filter out eggs with Trolley Selection flag."""

    def __init__(
        self,
        trolleys: list[int] | None = None,
    ):
        super().__init__("SelectTrolleysFilter")
        self.trolleys = trolleys

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for no measurement filtering."""
        logger.debug(f"Filtering by Trolley Selection flag {self.trolleys}")

        if self.trolleys is None:
            mask = self._create_identify_mask(df)
        elif isinstance(self.trolleys, list):
            mask = df["trolley"].isin(self.trolleys)
        else:
            raise ValueError(f"Unknown select option: {self.trolleys}")
        return mask
