import logging
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from ....constants import load_fetched_sex_labels

logger = logging.getLogger(__name__)


def organize_to_rnn_time_series(df: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {
        "y_trans": "mean",
    }
    df["t"] = df["inc_seconds"] / 3600 / 24
    group1 = df.groupby(["egg_id", "t", "lilo_serial_number"])
    df2 = group1.agg(agg_dict).reset_index()
    df2["egg_id_lilo"] = df2["egg_id"] + "_" + df2["lilo_serial_number"].astype(str)  # type: ignore
    df2["t_rank"] = df2.groupby("egg_id_lilo")["t"].transform(
        lambda x: pd.factorize(x.sort_values())[0]
    )
    df2["egg_id_lilo_trank"] = df2["egg_id_lilo"] + "_" + df2["t_rank"].astype(str)  # type: ignore

    if not (df2["egg_id_lilo_trank"].value_counts() == 1).all():
        raise ValueError("egg_id_lilo_trank is not unique!")

    return df2


def append_sex_label(config: dict, df: pd.DataFrame) -> pd.DataFrame:
    # Step 6: Append sex labels if in eval mode
    if config["label_exist"]:
        sexing_table = load_fetched_sex_labels(config["batch"])
        df = df.merge(
            sexing_table[
                ["egg_id", "sex", "sex_annotation"]
            ],  # Sex should contain only "f", "m", "unfert", "undefined"
            on="egg_id",
            how="left",
        )
    else:
        df["sex"] = "undefined"
        df["sex_annotation"] = "undefined"

    return df


def construct_xarray(
    df: pd.DataFrame,
    wl_ax: NDArray,
    extra_attrs: dict | None = None,
    config: dict | None = None,
) -> xr.Dataset:
    # Construct xarray dataset
    trank = df["t_rank"].to_numpy()
    t = df["t"].to_numpy()
    egg_id = df["egg_id"].to_numpy()
    lilo = df["lilo_serial_number"].to_numpy()
    egg_id_lilo = df["egg_id_lilo"].to_numpy()
    egg_id_lilo_trank = df["egg_id_lilo_trank"].to_numpy()
    sex = df["sex"].to_numpy()
    sex_annotation = df["sex_annotation"].to_numpy()
    X = np.stack(df["y_trans"].to_list())

    da = xr.DataArray(
        data=X,
        dims=("egg_id_lilo_trank", "wavelength"),
        coords={
            "t": ("egg_id_lilo_trank", t),
            "t_rank": ("egg_id_lilo_trank", trank),
            "egg_id": ("egg_id_lilo_trank", egg_id),
            "egg_id_lilo": ("egg_id_lilo_trank", egg_id_lilo),
            "lilo_serial_number": ("egg_id_lilo_trank", lilo),
            "egg_id_lilo_trank": ("egg_id_lilo_trank", egg_id_lilo_trank),
            "sex": ("egg_id_lilo_trank", sex),
            "sex_annotation": ("egg_id_lilo_trank", sex_annotation),
            "wavelength": ("wavelength", wl_ax),
        },
    )
    ds = da.to_dataset(name="eggs")
    if extra_attrs is not None:
        for k, v in extra_attrs.items():
            ds.attrs[k] = v
    ds.attrs["config"] = config if config is not None else {}
    logger.debug(f"Constructed xarray dataset with dimensions: {dict(ds.sizes)}")
    logger.debug(f"\nXarray dataset:\n{ds}")

    return ds


def save_xr_dataset(ds: xr.Dataset, config_name: str) -> xr.Dataset:
    # Step 8: Save results
    save_data_path = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr"

    ds.attrs["config_name"] = config_name

    # Save data
    logger.debug(f"Saving data to {save_data_path}")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Consolidated metadata is currently not part in the Zarr format 3 specification",
        )

        chunk_sizes = {dim: -1 for dim, size in ds.sizes.items()}
        ds_chunked = ds.chunk(chunk_sizes)
        ds_chunked.to_zarr(str(save_data_path), mode="w")
    return ds_chunked
