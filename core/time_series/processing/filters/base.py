"""Base filter class for all data filters."""

import logging
from abc import ABC, abstractmethod

import pandas as pd

logger = logging.getLogger(__name__)


def filter_info(mask: pd.Series) -> str:
    """Given a boolean mask, return a string with the number of removed and filtered elements when the mask is applied.
    Useful for logging the number of removed and filtered elements in a dataset.

    Example:
    >>> mask = pd.Series([True, False, True, False])
    >>> filter_info(mask)
    'Original: 4, Removed: 2 (50.00%)), Filtered: 2'

    Args:
        mask (pd.Series): 1d array/sequence of boolean values.

    Returns:
        str: A string with the number of removed and filtered elements when the mask is applied.
    """
    Nori = mask.shape[0]
    Nfiltered = mask.sum()
    Nremoved = Nori - Nfiltered
    return f"Original: {Nori}, Removed: {Nremoved} ({Nremoved / Nori:.2%}), Filtered: {Nfiltered}"


class BaseFilter(ABC):
    """Base class for all data filters."""

    filter_results: list = []
    apply_order: int = 0

    def __init__(self, filter_name: str | None = None):
        self.filter_name = filter_name or self.__class__.__name__

    @abstractmethod
    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create boolean mask for filtering."""
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the filter to the dataframe."""
        mask = self._create_mask(df)
        n_eggs_before = df["egg_id"].nunique()

        df_filtered = df[mask].copy()
        n_eggs_after = df_filtered["egg_id"].nunique()

        self._log_filter_results(mask, n_eggs_before, n_eggs_after)

        self.__class__.filter_results.append(
            (
                self.__class__.apply_order,
                self.filter_name,
                n_eggs_before,
                n_eggs_after,
            )
        )
        self.__class__.apply_order += 1

        return df_filtered

    def _log_filter_results(
        self,
        mask: pd.Series,
        n_eggs_before: int,
        n_eggs_after: int,
    ):
        """Log filter results."""

        logger.info(f"{self.filter_name}: {filter_info(mask)}")
        logger.info(
            f"Number of eggs before and after filtering: {n_eggs_before} -> {n_eggs_after}"
        )

    def _create_identify_mask(self, df):
        return pd.Series([True] * len(df), index=df.index)
