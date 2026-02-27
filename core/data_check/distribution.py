import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dask import dataframe as ddf

from ..utils import (
    S3Path,
)
from ..utils.io import push_fig
from ..utils.wrangling import concat_egg_id
from .check_flags import get_ncols_nrows

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def load_and_process(
    load_file_path: str, remove_columns: list[str] | None = None
) -> pd.DataFrame:
    check_columns = [
        "no_valid_integrations_flag",
        "y_agg_trimmed",
        "x_trimmed",
        "inc_seconds",
    ]
    group_columns = [
        "batch",
        "egg_breed",
        "row",
        "column",
        "trolley",
        "tray_id",
        "day_id",
        "cycle_id",
        "sub_measure",
        "lilo_serial_number",
        "measurement_type_name",
        "integration_time_ms",
        "is_no_measurement",
        "estimated_measurement_offset",
    ]

    if remove_columns is not None:
        for col in remove_columns:
            if col in check_columns:
                check_columns.remove(col)
            if col in group_columns:
                group_columns.remove(col)

    required_columns = group_columns + check_columns
    logger.info(f"Loading data from {load_file_path}")
    df = ddf.read_parquet(load_file_path, columns=required_columns).compute()
    logger.debug(f"Loaded dataframe shape: {df.shape}")
    df = df[df["integration_time_ms"] == 8.0]
    df["egg_id"] = concat_egg_id(df)

    # mask = (~df["no_valid_integrations_flag"]) & (~df["is_no_measurement"])
    mask = ~df["no_valid_integrations_flag"]
    logger.info(f"Filtering data: {mask.sum()} valid rows out of {len(df)} total rows")
    df_filt = df[mask]

    return df_filt


def plot_yagg_distribution_per_inttimes_cycle(
    df: pd.DataFrame, save_dir: Path, push_dir: S3Path
):
    logger.debug("Starting to plot y_agg distribution per integration time and cycle")
    quantiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    top_groups = ["integration_time_ms", "cycle_id", "egg_breed"]

    second_groups = ["lilo_serial_number", "sub_measure"]
    wl_axis = df.iloc[0]["x_trimmed"]

    for tgi, (top_group_val, top_group_df) in enumerate(df.groupby(top_groups)):
        logger.debug(
            f"Processing top group {tgi + 1}/{len(df.groupby(top_groups))}: {top_group_val}"
        )
        tmin = top_group_df["inc_seconds"].min() / 3600 / 24
        tmax = top_group_df["inc_seconds"].max() / 3600 / 24
        N_second_groups = top_group_df.groupby(second_groups).groups.keys().__len__()
        n_cols, n_rows = get_ncols_nrows(N_second_groups)
        logger.debug(
            f"Number of groups: {N_second_groups}, n_cols: {n_cols}, n_rows: {n_rows}"
        )
        fig, axs = plt.subplots(
            nrows=n_rows,
            ncols=n_cols,
            figsize=(n_cols * 5, n_rows * 3),
            sharex=True,
            sharey=True,
        )
        fig_offset, axs_offset = plt.subplots(
            nrows=n_rows,
            ncols=n_cols,
            figsize=(n_cols * 5, n_rows * 3),
            sharex=True,
            sharey=True,
        )
        axs = axs.flatten() if n_rows > 1 or n_cols > 1 else [axs]
        axs_offset = axs_offset.flatten() if n_rows > 1 or n_cols > 1 else [axs_offset]
        for sgi, (second_group_val, second_group_df) in enumerate(
            top_group_df.groupby(second_groups)
        ):
            y_agg = np.stack(second_group_df["y_agg_trimmed"].to_list())
            y_agg_all_qs = np.quantile(y_agg, quantiles, axis=0)
            for qi, quantile in enumerate(quantiles):
                axs[sgi].plot(
                    wl_axis,
                    y_agg_all_qs[qi],
                    lw=1,
                    alpha=0.8,
                    label=f"{quantile:.2f} quantile",
                )
            axs[sgi].plot(wl_axis, y_agg.max(axis=0), label="max")
            axs[sgi].plot(wl_axis, y_agg.min(axis=0), label="min")
            axs[sgi].set_title(
                f"{second_groups[0]}: {second_group_val[0]}, {second_groups[1]}: {second_group_val[1]}"
            )

            # offsets = np.stack(
            #     second_group_df["estimated_measurement_offset"].to_list()
            # )
            # axs_offset[sgi].scatter(
            #     offsets[:, 0], offsets[:, 1], marker="o", alpha=0.3, color="gray"
            # )

        for reax in axs[sgi + 1 :]:
            reax.set_visible(False)

        for reax in axs_offset[sgi + 1 :]:
            reax.set_visible(False)

        group_id_str = ""
        for top_group, top_group_val in zip(top_groups, top_group_val):
            group_id_str += f"{top_group}={top_group_val}_"
        group_id_str = group_id_str[:-1]

        fig.suptitle(
            f"{group_id_str} - Filtered aggregated raw transmission data\nFrom {tmin:0.2f} to {tmax:0.2f} days\nQuantiles={quantiles}",
            fontsize=16,
        )
        fig.tight_layout()
        fig.subplots_adjust(top=0.9)

        fig_offset.suptitle(
            f"{group_id_str} - Filtered aggregated raw transmission data\nFrom {tmin:0.2f} to {tmax:0.2f} days\nQuantiles={quantiles}",
            fontsize=16,
        )
        fig_offset.tight_layout()
        fig_offset.subplots_adjust(top=0.9)

        fn = f"filtered_agg_transmission_{group_id_str}.png"
        save_path = save_dir / fn
        logger.debug(f"Saving plot to {save_path}")
        push_fig(fig, fn, push_dir=push_dir)

        # fn2 = f"filtered_measurement_offset_{group_id_str}.png"
        # save_path2 = save_dir / fn2
        # logger.debug(f"Saving plot to {save_path2}")
        # push_fig(fig_offset, fn2, push_dir=push_dir)


def check_distribution_PT5D(batch):
    logger.debug(f"Starting distribution check for batch {batch}")

    save_dir = Path("./")
    load_file_path = (
        f"s3://omegga-processed-data/data/{batch}/relative_transmission/**/*.parquet"
    )
    push_dir = S3Path(
        f"s3://omegga-sexed-data/everything/data_check/batch_{batch}/yagg_distribution_per_inttimes_cycle"
    )
    df = load_and_process(load_file_path)
    plot_yagg_distribution_per_inttimes_cycle(df, save_dir, push_dir=push_dir)


def main():
    check_distribution_PT5D(66)


if __name__ == "__main__":
    main()
