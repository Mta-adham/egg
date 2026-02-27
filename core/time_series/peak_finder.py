import logging
from typing import cast

import numpy as np
import xarray as xr
import zarr
from numpy.typing import NDArray
from scipy.signal import find_peaks, savgol_filter

from core.utils import get_time_id

from .processing.transforms.interpolate import interpolate_aggregate_from_RNN_dataset

logger = logging.getLogger(__name__)


def find_round_peaks(
    x: NDArray[np.float64],
    smooth_window: int = 11,
    smooth_poly: int = 3,
    curvature_thresh: float = -0.01,
    prominence: float = 0.3,
) -> list[int]:
    """
    Detect smooth, round peaks in a 1D signal.

    Parameters
    ----------
    x : NDArray[np.float64]
        Input signal.
    smooth_window : int
        Window size for Savitzky-Golay smoothing (must be odd).
    smooth_poly : int
        Polynomial order for smoothing.
    curvature_thresh : float
        Maximum allowed second derivative at peak (negative).
    prominence : float
        Minimum prominence of peaks.

    Returns
    -------
    list of int
        Indices of detected round peaks. Empty if none found.
    """

    # ---------- Step 1: normalize & smooth ----------
    if x.size < smooth_window:
        return []

    x_smooth = savgol_filter(
        x,
        window_length=smooth_window,
        polyorder=smooth_poly,
    )
    x_smooth = cast(NDArray[np.float64], x_smooth)

    # ---------- Step 2: find candidate peaks ----------
    peaks, props = find_peaks(
        x_smooth,
        prominence=prominence,
    )

    if len(peaks) == 0:
        return []

    # ---------- Step 3A: curvature (roundness) ----------
    second_derivative = np.gradient(np.gradient(x_smooth))

    round_peaks = [int(p) for p in peaks if second_derivative[p] < curvature_thresh]

    return round_peaks


def find_round_peaks_from_rnn_dataset(
    ds: xr.Dataset,
) -> tuple[list[int], NDArray[np.float64], NDArray[np.float64]]:
    step = 3 / 24
    t_start = 3.0
    t_end = 7.0
    t_ax = np.arange(t_start, t_end + step + step, step).astype(np.float64)
    da_interp = interpolate_aggregate_from_RNN_dataset(ds.eggs, t_ax)
    x = da_interp.sel(wavelength=630).mean(dim="egg_id").data
    x_norm = (x - x.mean()) / x.std()
    peak_idxs = find_round_peaks(x_norm, curvature_thresh=-0.01, prominence=0.08)
    return peak_idxs, t_ax, x_norm


def create_da(
    peak_idxs: list[int],
    t_ax: NDArray[np.float64],
    x_norm: NDArray[np.float64],
) -> xr.DataArray:
    da = xr.DataArray(
        data=x_norm,
        coords={"t": t_ax},
        dims=["t"],
    )
    da.attrs["peak_idxs"] = peak_idxs
    da.attrs["last_updated"] = get_time_id()
    logger.debug(f"\nDataArray attributes: {da.attrs}")
    return da


def find_peak_and_save(rnn_ds: xr.Dataset) -> dict:
    config_name = rnn_ds.attrs["config"]["config_name"]
    logger.debug(f"Finding peaks for config: {config_name}")
    peak_idxs, t_ax, x_norm = find_round_peaks_from_rnn_dataset(rnn_ds)
    # save_zarr_path = "s3://omegga-time-series-data/assets/peak_data.zarr"

    save_zarr_group_dir = (
        f"s3://omegga-time-series-data/assets/peak_data/{config_name}.zarr"
    )
    zs = zarr.open_group(save_zarr_group_dir, mode="w")
    for var_name, data in [("RT", x_norm), ("t_ax", t_ax)]:
        a = zs.create_array(
            name=var_name,
            shape=data.shape,
            chunks=(data.shape[0],),
            dtype=data.dtype,
        )
        a[:] = data
    egg_breed = rnn_ds.attrs["config"]["egg_breed"]
    last_updated = get_time_id()
    zs.attrs["egg_breed"] = egg_breed
    zs.attrs["peak_idxs"] = peak_idxs
    zs.attrs["last_updated"] = last_updated
    data = {
        "RT": x_norm,
        "t_ax": t_ax,
        "peak_idxs": peak_idxs,
        "egg_breed": egg_breed,
        "config_name": config_name,
        "last_updated": last_updated,
    }
    return data


def process_find_peaks_all_configs():
    configs = [
        "b31_8ms_avgteflon",  # SANDY, EARLY
        "b32_8ms_avgteflon",  # SANDY, EARLY
        "b33_8ms_avgteflon",  # SANDY, E
        "b34_8ms_avgteflon",
        "b35_8ms_avgteflon",
        "b36_8ms_avgteflon",
        "b38_8ms_avgteflon",  # DKW, EARLY
        "b37_8ms_avgteflon",
        "b40_8ms_avgteflon",
        "b41_8ms_avgteflon",
        "b42_8ms_DKW_avgteflon",
        "b42_8ms_LSL_CLASSIC_avgteflon",
        "b43_8ms_LSL_CLASSIC_zero_avgteflon",
        "b44_8ms_SANDY_zero_avgteflon",
        "b47_8ms_avgteflon",  # SANDY, EARLY
        "b48_8ms_avgteflon",  # SANDY, EARLY
        "b49_8ms_avgteflon",  # SANDY, EARLY
        "b50_8ms_avgteflon",  # DKW, EARLY
        "b51_8ms_avgteflon",  # DKW, EARLY
        "b54_8ms_combined_avgteflon",  # SANDY, EARLY
        "b59_8ms_avgteflon",  # SANDY, EARLY
        "b60_8ms_avgteflon",  # SANDY, EARLY
        "b63_8ms_avgteflon",  # SANDY, EARLY
        "b65_8ms_avgteflon",
        "b66_8ms_avgteflon",
        "b67_8ms_avgteflon",
        "b68_8ms_avgteflon",
        "b70_8ms_avgteflon",
        "b72_8ms_avgteflon",
        "b73_8ms_avgteflon",
        "b75_8ms_avgteflon",
        "b76_8ms_avgteflon",
        "b77_8ms_avgteflon",
        "b78_8ms_avgteflon",
        "b79_8ms_avgteflon",
        "b80_8ms_avgteflon",
        "b81_8ms_avgteflon",
        "b82_8ms_avgteflon",
        "b83_8ms_avgteflon",
        "b84_8ms_avgteflon",
        "b85_8ms_avgteflon",
        "b86_8ms_avgteflon",
        "b87_30ms_avgteflon",
        "b88_30ms_avgteflon",
        "b89_30ms_avgteflon",
    ]
    for config in configs:
        logger.debug(f"Processing peak finding for config: {config}")
        pth = f"s3://omegga-time-series-data/rnn_data/{config}.zarr/"
        ds = xr.open_zarr(pth)
        find_peak_and_save(ds)
    logger.info("Completed processing peak finding for all configs.")


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    process_find_peaks_all_configs()
