"""Data saving functionality."""

import logging
import xarray as xr
import warnings

logger = logging.getLogger(__name__)


class DataSaver:
    """Handles saving processed data and configuration."""

    def __init__(self, config):
        self.config = config

    def save(self, ds: xr.Dataset) -> None:
        """Save processed xarray dataset and configuration."""
        # Import here to avoid circular imports
        from .... import paths

        # Time-series path definitions
        TS_DIR = paths.pathset["TS_DIR"]

        save_data_path = TS_DIR / f"{self.config.batch}" / f"{self.config.tag}.zarr"

        # Save data
        logger.debug(f"Saving data to {save_data_path}")
        save_data_path.parent.mkdir(exist_ok=True, parents=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Consolidated metadata is currently not part in the Zarr format 3 specification",
            )

            chunk_sizes = {dim: -1 for dim, size in ds.sizes.items()}
            ds_chunked = ds.chunk(chunk_sizes)
            ds_chunked.to_zarr(str(save_data_path), mode="w")

        # Save a duplicate copy without tag for development convenience (accessing the latest processed dataset)
        duplicated_copy_path = str(
            TS_DIR / "egg_ds" / f"{self.config.config_name}.zarr"
        )
        logger.debug(f"Saving duplicate copy to {duplicated_copy_path}")
        ds_chunked.to_zarr(duplicated_copy_path, mode="w")
        logger.info("Data saved successfully")
