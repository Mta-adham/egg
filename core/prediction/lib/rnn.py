import logging

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


def downsample_1d(X: NDArray[np.float64], n_down: int = 4) -> NDArray[np.float64]:
    wl_len = X.shape[1]
    K = wl_len // n_down
    slice_len = K * n_down
    remain = wl_len % n_down
    X_sliced = X[:, :slice_len]

    # Use reshape to downsample
    X_sliced_rs = X_sliced.reshape(X_sliced.shape[0], K, n_down)

    X_sliced_down = X_sliced_rs.mean(axis=2)
    if remain > 0:  # if there are remaining values, average them and append
        remainder_arr = X[:, slice_len:]
        remainder_val = remainder_arr.mean(axis=1, keepdims=True)
        X_sliced_down = np.concatenate([X_sliced_down, remainder_val], axis=1)

    return X_sliced_down


def extract_spectra(spectra: NDArray[np.float64], shape="NCW") -> NDArray[np.float64]:
    if len(spectra.shape) != 2:
        raise ValueError(f"Expected spectra to have 2 dimensions, got {spectra.shape}")

    means = spectra.mean(axis=1, keepdims=True)
    stds = spectra.std(axis=1, keepdims=True) + 1e-10
    spectra_norm = (spectra - means) / stds

    # Temporal Derivative
    t1 = savgol_filter(spectra_norm, 17, polyorder=2, deriv=0, axis=1)

    # Spectral Derivative
    s1 = savgol_filter(spectra, 17, polyorder=2, deriv=1, axis=1)

    # Downsample all features by a factor of 4
    t1_ds = downsample_1d(t1, n_down=4)
    s1_ds = downsample_1d(s1, n_down=4)

    if shape == "NCW":
        X_feat = np.stack((t1_ds, s1_ds), axis=1)  # (N, 2, W // 4)
    elif shape == "NF":
        X_feat = np.concatenate([t1_ds, s1_ds], axis=1)  # (N, F)
    return X_feat


def process_rnn_dataset_1d(
    ds: xr.Dataset, filter_sex: bool, domain: int = 0, feature_shape="NF"
) -> xr.Dataset:
    num_unique_eggs_old = np.unique(ds.egg_id).shape[0]
    logger.debug(
        f"Processing RNN dataset: Number of unique eggs loaded = {num_unique_eggs_old}"
    )
    if filter_sex:
        ds = ds.isel(egg_id_lilo_trank=ds.sex.isin(["f", "m"]))
        num_unique_eggs_new = np.unique(ds.egg_id).shape[0]
        logger.debug(
            f"Filtered for sexed eggs. Number of unique eggs: {num_unique_eggs_old} -> {num_unique_eggs_new}"
        )

    X = ds.eggs.data
    X_feat = extract_spectra(X, shape=feature_shape)
    nan_mask = ~ds["sex"].isin(["f", "m"])
    y = (ds["sex"] == "f").data.astype(float)
    y[nan_mask] = np.nan

    coords = {
        "egg_id_lilo_trank": ds.eggs.egg_id_lilo_trank,
        "egg_id": ("egg_id_lilo_trank", ds.eggs.egg_id.data),
        "egg_id_lilo": ("egg_id_lilo_trank", ds.eggs.egg_id_lilo.data),
        "lilo_serial_number": (
            "egg_id_lilo_trank",
            ds.eggs.lilo_serial_number.data,
        ),
        "sex": ("egg_id_lilo_trank", ds.eggs.sex.data),
        "sex_annotation": ("egg_id_lilo_trank", ds.eggs.sex_annotation.data),
        "t": ("egg_id_lilo_trank", ds.eggs.t.data),
        "t_rank": ("egg_id_lilo_trank", ds.eggs.t_rank.data),
        "y": ("egg_id_lilo_trank", y),
        "domain": ("egg_id_lilo_trank", np.ones(y.shape) * domain),
    }

    if feature_shape == "NF":
        data_vars = {"eggs": (("egg_id_lilo_trank", "feature"), X_feat)}
        coords["feature"] = np.arange(X_feat.shape[1])

    elif feature_shape == "NCW":
        data_vars = {"eggs": (("egg_id_lilo_trank", "channel", "wavelength"), X_feat)}
        wl_ax_down = downsample_1d(ds.wavelength.data[None, :], n_down=4)[0, :]
        channel_labels = ["snv", "1st_deriv"]
        coords["channel"] = channel_labels
        coords["wavelength"] = wl_ax_down

    ds_processed = xr.Dataset(
        data_vars=data_vars,
        coords=coords,
    )
    logger.debug(f"Processed RNN dataset: {dict(ds_processed.sizes)}\n{ds_processed}")

    return ds_processed
