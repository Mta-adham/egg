"""Measurement type and related filters."""

import logging
import pandas as pd
from .base import BaseFilter


logger = logging.getLogger(__name__)


class MeasurementTypeFilter(BaseFilter):
    """Filter by measurement type."""

    def __init__(self, measurement_type: str):
        super().__init__("MeasurementTypeFilter")
        self.measurement_type = measurement_type

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for measurement type filtering."""
        logger.debug(f"Filtering by measurement type: {self.measurement_type}")
        return df["measurement_type_name"] == self.measurement_type


class IntegrationTimeFilter(BaseFilter):
    """Filter by integration time."""

    def __init__(self, integration_time_ms: int):
        super().__init__("IntegrationTimeFilter")
        self.integration_time_ms = integration_time_ms

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for integration time filtering."""
        logger.debug(f"Filtering by integration time: {self.integration_time_ms}")
        return df["integration_time_ms"] == self.integration_time_ms


class EggBreedFilter(BaseFilter):
    """Filter by egg breed."""

    def __init__(self, egg_breed: str):
        super().__init__("EggBreedFilter")
        self.egg_breed = egg_breed

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for egg breed filtering."""
        logger.debug(f"Filtering by egg breed: {self.egg_breed}")
        return df["egg_breed"] == self.egg_breed


class GetEggNumberFilter(BaseFilter):
    """A fake filter to get egg number."""

    def __init__(self):
        super().__init__("GetEggNumberFilter")
        self.N_eggs = None
        self.egg_ids = None
        self.trolleys = None

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for check number filtering."""

        trolley_counts = df.groupby("egg_id")["trolley"].nunique()
        if not (trolley_counts == 1).all():
            raise ValueError("Each egg_id must have exactly one unique trolley value.")

        groups = df.groupby("egg_id")[["trolley"]].first().reset_index()
        self.egg_ids = groups["egg_id"].tolist()
        self.N_eggs = len(self.egg_ids)
        self.trolleys = groups["trolley"].tolist()
        success = True if self.egg_ids is not None else False
        logger.debug(f"Egg_ids extraction: {success}. Number of eggs: {self.N_eggs}")

        return pd.Series([True] * len(df), index=df.index)


class NoMeasurementFilter(BaseFilter):
    """Filter out eggs with is_no_measurement flag."""

    def __init__(self):
        super().__init__("NoMeasurementFilter")

    def _create_mask(self, df: pd.DataFrame) -> pd.Series:
        """Create mask for no measurement filtering."""
        logger.debug("Filtering by is_no_measurement flag")
        return ~df["is_no_measurement"]
