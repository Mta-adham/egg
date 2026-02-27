import logging

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .processing.transforms.interpolate import interpolate_aggregate_from_RNN_dataset

logger = logging.getLogger(__name__)


def create_time_grid(
    t_start_day: float, t_end_day: float, t_step_hour: float
) -> NDArray:
    time_grid = np.arange(
        t_start_day,
        t_end_day + t_step_hour / 24,
        t_step_hour / 24,
    )
    return time_grid


class TimeSeriesDataManager:
    def __init__(self, post_processing=None):
        self.domain_map = {}
        self.post_processing = post_processing

    def get_multiple_datasets(self, config_names: list[str], **ts_kwarg) -> xr.Dataset:
        time_grid = create_time_grid(
            ts_kwarg["t_start_day"],
            ts_kwarg["t_end_day"],
            ts_kwarg["t_step_hour"],
        )

        ds_list = []
        domain_map = {}
        for i, config_name in enumerate(config_names):
            pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr/"
            logger.debug(f"Loading RNN dataset from: {pth}")

            ds = xr.open_zarr(pth, consolidated=True).compute()

            da = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid)

            ds2 = da.to_dataset(name="eggs")
            ds2 = ds2.assign_coords(
                domain=("egg_id", np.array([i] * ds2.sizes["egg_id"]))
            )
            ds2.attrs["config"] = ds.attrs["config"]
            if self.post_processing is not None:
                ds2 = self.post_processing(ds2)

            ds_list.append(ds2)
            domain_map[i] = config_name
        logger.debug(f"Combining {len(ds_list)} datasets into one.")
        ds_combined = xr.concat(ds_list, dim="egg_id")

        self.domain_map = domain_map
        logger.debug("XR dataset combination complete.")
        return ds_combined
