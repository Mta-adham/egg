from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from core.prediction.lib.hoi_feature_extractor import HoiFeatureExtractor, downsample
from core.time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from core.utils.io import push_fig
from core.utils.s3_path import S3Path


def set_time_ticks(ax):
    ax.axvspan(4, 12, color="lightgray", alpha=0.1, zorder=0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.25))
    ax.grid(which="major", axis="x", linewidth=0.75, color="black")
    ax.grid(which="minor", axis="x", linewidth=0.25, color="gray", linestyle="--")
    return ax


def set_wavelength_ticks(ax):
    ax.axvspan(
        510, 725, color="lightgray", alpha=0.5, zorder=0, label="Used for prediction"
    )
    ax.xaxis.set_major_locator(plt.MultipleLocator(50))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.grid(which="major", axis="x", linewidth=0.75, color="black")
    ax.grid(which="minor", axis="x", linewidth=0.25, color="gray", linestyle="--")
    ax.set_xlabel("Wavelength (nm)")
    return ax


class DataCacher:
    def __init__(self):
        self.data_dict = {}

    def _get_ds(self, batch: int, inttime: int):
        name = f"b{batch}_{inttime}ms"
        pth = f"s3://omegga-time-series-data/rnn_data/b{batch}_{inttime}ms_long.zarr"
        print(
            f"Loading dataset for batch {batch} and inttime {inttime}ms from {pth}..."
        )
        ds = xr.open_zarr(pth, consolidated=True).compute()
        return ds, name

    def pull_or_load_cached_ds(self, batch: int, inttime: int):
        if (batch, inttime) in self.data_dict:
            ds, name = self.data_dict[(batch, inttime)]
        else:
            ds, name = self._get_ds(batch, inttime)
            self.data_dict[(batch, inttime)] = (ds, name)
        return ds, name


def get_data_and_interpolate(ds, time_grid):
    # Filter unfert and bad data
    config_name = ds.attrs.get("config_name", None)

    fm_mask = ds.sex.isin(["m", "f"]).data
    if "89" in config_name:
        lilo_mask = ~pd.Series(ds.lilo_serial_number.data).isin(
            ["lilo14", "lilo18", "lilo20"]
        )
        filtered_eggs_by_lilos = pd.unique(ds.egg_id.data[~lilo_mask])
        print(f"Filtered eggs by LILOs: N={len(filtered_eggs_by_lilos)}")
        mask = fm_mask & lilo_mask

    else:
        mask = fm_mask
    ds_subset = ds.isel(egg_id_lilo_trank=mask)

    # Interpolate
    da_interp = interpolate_aggregate_from_RNN_dataset(ds_subset.eggs, time_grid)
    zero_mask = da_interp.sum(dim=["time", "wavelength"]) == 0.0
    zero_sample_num = zero_mask.data.sum()
    print(
        f"{config_name}: {zero_sample_num} samples with all-zero values across time and wavelength."
    )
    da_interp = da_interp.where(~zero_mask, drop=True)

    return da_interp


def compute_snr_and_cohen_d(da_interp):
    # Wavelength axis downsampling
    wl_full = da_interp.wavelength.data
    w_ax_down = downsample(wl_full.reshape(1, 1, -1), 4, True).squeeze()
    time = da_interp.time.data
    # Feature extraction and normalization
    feature_extractor = HoiFeatureExtractor()
    X_feat = feature_extractor.transform_standalone(da_interp.data)[0]
    X_feat = (X_feat - X_feat.mean(axis=0, keepdims=True)) / (
        X_feat.std(axis=0, keepdims=True) + 1e-9
    )

    # Male and Female separation
    m_mask = da_interp.sex.data == "m"
    f_mask = da_interp.sex.data == "f"
    X_feat_m = X_feat[m_mask]
    X_feat_f = X_feat[f_mask]
    X_feat_m_mean = X_feat_m.mean(axis=0)
    X_feat_m_std = X_feat_m.std(axis=0)
    X_feat_f_mean = X_feat_f.mean(axis=0)
    X_feat_f_std = X_feat_f.std(axis=0)
    snr = (X_feat_m_mean - X_feat_f_mean) / np.sqrt(
        (X_feat_m_std**2 + X_feat_f_std**2) / 2
    )

    coords = {
        "channel": ["SNV", "1st Derivative"],
        "time": time,
        "wavelength": w_ax_down,
    }

    da_snr = xr.DataArray(snr, coords=coords, dims=["channel", "time", "wavelength"])

    da_m = xr.DataArray(
        X_feat_m_mean, coords=coords, dims=["channel", "time", "wavelength"]
    )
    da_f = xr.DataArray(
        X_feat_f_mean, coords=coords, dims=["channel", "time", "wavelength"]
    )
    da_m_std = xr.DataArray(
        X_feat_m_std, coords=coords, dims=["channel", "time", "wavelength"]
    )
    da_f_std = xr.DataArray(
        X_feat_f_std, coords=coords, dims=["channel", "time", "wavelength"]
    )
    ds_snr = xr.Dataset(
        {
            "snr": da_snr,
            "m_mean": da_m,
            "f_mean": da_f,
            "m_std": da_m_std,
            "f_std": da_f_std,
        }
    )
    return ds_snr


def compute_snr(loops: list[tuple[int, int]]) -> dict[tuple[int, int], xr.Dataset]:
    cacher = DataCacher()

    snr_dict = {}
    for batch, inttime in tqdm(loops):
        ds, name = cacher.pull_or_load_cached_ds(batch, inttime)

        # Time grid
        min_t = np.around(ds.t.data.min(), 2)
        max_t = np.around(ds.t.data.max(), 2)
        time_grid = np.arange(min_t, max_t + 0.25, 0.25).astype(float)

        da_interp = get_data_and_interpolate(ds, time_grid)
        ds_snr = compute_snr_and_cohen_d(da_interp)

        snr_dict[(batch, inttime)] = ds_snr

        ds_snr.attrs["config_name"] = name
        save_pth = f"s3://omegga-testdata/tmp_data/snr_analysis_results/snr_ds/b{batch}_{inttime}ms_long_snr.zarr"
        ds_snr.to_zarr(
            save_pth,
            mode="w",
            consolidated=True,
        )

    return snr_dict


def plot_snr_shaded_traces(snr_dict, batch, inttime, save_dir: str):
    key = (batch, inttime)
    name = f"b{batch}_{inttime}ms"
    ds_snr = snr_dict[key]
    print(f"Plotting SNR traces for {name}...")

    for channel in ds_snr.channel.data:
        time_grid = np.sort(np.unique(np.around(ds_snr.time.data)))
        n_cols = 3
        n_rows = time_grid.shape[0] // n_cols + int(time_grid.shape[0] % n_cols > 0)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = axes.flatten()
        abssnr = np.abs(ds_snr.snr.data)
        min_abs_snr = np.abs(ds_snr.snr.data).min()
        max_abs_snr = np.abs(ds_snr.snr.data).max()
        for i, t in enumerate(time_grid):
            ds_sub = ds_snr.sel(channel=channel).sel(time=t, method="nearest")
            m_mean = ds_sub.m_mean.data
            f_mean = ds_sub.f_mean.data
            m_std = ds_sub.m_std.data
            f_std = ds_sub.f_std.data
            wl = ds_sub.wavelength.data
            abssnr = np.abs(ds_sub.snr.data)
            axes[i].plot(wl, m_mean, label="Male Mean", color="tab:blue")
            axes[i].fill_between(
                wl, m_mean - m_std, m_mean + m_std, color="tab:blue", alpha=0.3
            )
            axes[i].plot(wl, f_mean, label="Female Mean", color="tab:red")
            axes[i].fill_between(
                wl, f_mean - f_std, f_mean + f_std, color="tab:red", alpha=0.3
            )
            axes[i] = set_wavelength_ticks(axes[i])
            axes[i].set_title(f"Time: {t:.2f} days")

            ax2 = axes[i].twinx()
            ax2.plot(wl, abssnr, label="Absolute SNR", color="k")
            ax2.set_ylim(min_abs_snr * 0.9, max_abs_snr * 1.1)
            if i == 0:
                axes[i].set_xlabel("Wavelength (nm)")
                axes[i].set_ylabel("Feature Value")
                ax2.set_ylabel("Absolute SNR")
        axes[0].legend()
        fig.suptitle(f"{name} - {channel}", fontsize=14)
        fig.tight_layout()
        push_fig(fig, f"{name}_{channel}_snr_traces.png", save_dir)
        plt.close(fig)


def main():
    loops = [
        (87, 30),
        (87, 59),
        (87, 148),
        (87, 223),
        (88, 30),
        (88, 59),
        (88, 148),
        (88, 223),
        (89, 30),
        (89, 59),
        (89, 148),
        (89, 223),
        (90, 30),
        (90, 59),
        (90, 148),
        (90, 223),
    ]
    save_dir = "s3://omegga-testdata/tmp_data/snr_analysis_results/snr_shaded_traces/"
    snr_dict = compute_snr(loops)
    # for batch, inttime in loops:
    #     plot_snr_shaded_traces(snr_dict, batch, inttime, save_dir)

    print("Done")


if __name__ == "__main__":
    main()
