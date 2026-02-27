from .base import BaseFilter
from typing import Literal
from .bio_conven import bio_tray_ids, conven_tray_ids, conven_smaller_tray_ids
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class SelectFilter(BaseFilter):
    """Filter out eggs with Tray Selection flag."""

    def __init__(
        self,
        select: Literal[
            "bio",
            "conven",
            "convensmaller",
            "remove_trolley_18",
            "remove_trolley_5_and_10",
        ]
        | None,
    ):
        super().__init__("SelectFilter")
        self.select = select

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for no measurement filtering."""
        logger.debug(f"Filtering by Tray Selection flag {self.select}")

        if self.select is None:
            mask = self._create_identify_mask(df)
        elif self.select == "bio":
            mask = df["tray_id"].isin(bio_tray_ids)
        elif self.select == "conven":
            mask = df["tray_id"].isin(conven_tray_ids)
        elif self.select == "convensmaller":
            mask = df["tray_id"].isin(conven_smaller_tray_ids)
        elif self.select == "remove_trolley_18":
            mask = df["trolley"] != 18
        elif self.select == "b53_special_trays":
            special_trays = [31, 133, 216, 220, 334, 336, 243, 244, 241]
            mask = df["tray_id"].isin(special_trays)
        elif self.select == "remove_trolley_5_and_10":
            mask = ~df["trolley"].isin([5, 10])
        else:
            raise ValueError(f"Unknown select option: {self.select}")
        return mask
