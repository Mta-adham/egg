import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dask import dataframe as ddf

from ..utils import S3Path
from ..utils.io import push_file

logger = logging.getLogger(__name__)


def get_ncols_nrows(N_groups):
    ncols = int(np.ceil(np.sqrt(N_groups)))
    nrows = int(np.ceil(N_groups / ncols))
    return ncols, nrows


def compute_stats_reading_flags(df, flag_columns):
    res_dict = {}
    for flag in flag_columns:
        flags_2d = np.stack(df[flag].to_list())  # (N_measurements, N_readings)
        grand_frac = flags_2d.flatten().mean()

        at_least_one_frac = flags_2d.any(axis=1).mean()
        all_frac = flags_2d.all(axis=1).mean()

        res_dict[flag] = {
            "Reading total": grand_frac,
            ">=1 reading": at_least_one_frac,
            "All readings": all_frac,
        }
    res_df = pd.DataFrame(res_dict).T

    return res_df


def compute_stats_aggregated_reading_flags(df, flag_columns):
    res_dict = {}
    for flag in flag_columns:
        grand_frac = df[flag].mean()

        res_dict[flag] = {
            "Measurement total": grand_frac,
        }
    res_df = pd.DataFrame(res_dict).T
    return res_df


def df_to_table_txt(df, show_percent=False):
    if show_percent:
        table_txt = df.to_string(index=True, float_format=lambda x: f"{x:.2%}")
    else:
        table_txt = df.to_string(index=True, float_format=lambda x: f"{x:.2f}")
    return table_txt


def plot_table_txt(ax, table_txt):
    ax.text(0.5, 0.5, table_txt, va="center", ha="center", family="monospace")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def plot_flags_percentages(df, ax1, ax2, flags_readings, flags_aggregated):
    res_df = compute_stats_reading_flags(df, flags_readings)
    table_txt = df_to_table_txt(res_df, show_percent=True)
    res_df2 = compute_stats_aggregated_reading_flags(df, flags_aggregated)
    table_txt2 = df_to_table_txt(res_df2, show_percent=True)
    ax1 = plot_table_txt(ax1, table_txt)
    ax2 = plot_table_txt(ax2, table_txt2)
    return ax1, ax2, (res_df, res_df2)


def valcounts_to_wrapped_string(valcounts, max_rows=20):
    vals = valcounts.reset_index()
    vals.columns = ["Value", "Count"]
    n = len(vals)
    ncols = int(np.ceil(n / max_rows))
    wrapped = []
    for col in range(ncols):
        start = col * max_rows
        end = min((col + 1) * max_rows, n)
        chunk = vals.iloc[start:end]
        lines = [f"{row['Value']}: {row['Count']}" for _, row in chunk.iterrows()]
        wrapped.append(lines)
    # Pad columns to equal length
    maxlen = max(len(col) for col in wrapped)
    for col in wrapped:
        col += [""] * (maxlen - len(col))
    # Combine columns side by side
    result = "\n".join(["   ".join(row) for row in zip(*wrapped)])
    return result


def plot_grouping_valcounts(df, group_columns, save_dir, push_dir=None):
    logger.info(f"Plotting grouping value counts for columns: {group_columns}")
    N_groupings = len(group_columns)

    ncols, nrows = get_ncols_nrows(N_groupings)
    fig, ax = plt.subplots(ncols, nrows, figsize=(12, 12))
    ax = ax.flatten()

    for gi, group_col in enumerate(group_columns):
        df_valcounts = df[group_col].value_counts(dropna=False).sort_index()

        if len(df_valcounts) < 20:
            table_txt_valcounts = df_valcounts.to_string()
        else:
            table_txt_valcounts = valcounts_to_wrapped_string(df_valcounts, max_rows=20)
            table_txt_valcounts = f"{group_col}\n" + table_txt_valcounts

        plot_table_txt(ax[gi], table_txt_valcounts)
    for remaining_ax in ax[gi + 1 :]:
        remaining_ax.axis("off")

    fig.tight_layout()
    fn = "grouping_valcounts.png"
    save_path = save_dir / fn
    logger.debug(f"Saving plot to {save_path}")
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    push_file(save_path, fn, push_dir=push_dir)


def plot_flag_percents_all_data(
    df, save_dir, flags_readings, flags_aggregated, push_dir=None
):
    logger.info("Plotting flag percentages for all data")
    fig, ax = plt.subplots(2, 1, figsize=(8, 4))
    plot_flags_percentages(df, ax[0], ax[1], flags_readings, flags_aggregated)
    fig.suptitle(f"All data (N={len(df)})")
    fig.tight_layout()
    fn = "all_flags_percentages.png"
    save_path = save_dir / fn
    logger.debug(f"Saving plot to {save_path}")
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    push_file(save_path, fn, push_dir=push_dir)


def plot_flag_percents_per_group(
    df, group_columns, save_dir, flags_readings, flags_aggregated, push_dir=None
):
    logger.info("Plotting flag percentages per group")
    for group_col in group_columns:
        N_groups = len(df[group_col].unique())
        ncols, nrows = get_ncols_nrows(N_groups)
        logger.info(
            f"Groupby: {group_col}, N_groups: {N_groups}, ncols: {ncols}, nrows: {nrows}"
        )

        fig, ax = plt.subplots(nrows * 2, ncols, figsize=(8 * ncols, 2 * nrows * 2))
        # plt.subplots_adjust(wspace=0.2)  # Reduce horizontal space between columns
        ax = ax.flatten()
        for li, (group_val, group_df) in enumerate(df.groupby(group_col)):
            ax_i = li * 2
            ax1 = ax[ax_i]
            ax2 = ax[ax_i + 1]
            ax1, ax2, _ = plot_flags_percentages(
                group_df, ax1, ax2, flags_readings, flags_aggregated
            )
            ax1.set_title(f"{group_col}: {group_val} (N={len(group_df)})")
            if li % 2 == 0:
                ax1.set_facecolor("0.7")
                ax2.set_facecolor("0.9")
        fig.suptitle(f"Grouped by {group_col}")
        fig.tight_layout()

        for remaining_ax in ax[li * 2 + 1 + 1 :]:
            remaining_ax.axis("off")
        fn = f"{group_col}_flags_percentages.png"
        save_path = save_dir / fn
        logger.debug(f"Saving plot to {save_path}")
        fig.savefig(save_path, dpi=200)
        plt.close(fig)
        push_file(save_path, fn, push_dir=push_dir)


def check_flags_PT5D(batch):
    flags_readings = [
        "is_low_intensity_integration",
        "is_high_intensity_integration",
        "is_mad_outlier",
        "is_ibsen_error_integration",
        "is_valid_integration",
    ]

    flags_aggregated = [
        "valid_transmission_range_flag",
        "low_auc_flag",
        "is_no_measurement",
        "is_high_500_flag",
        "no_valid_integrations_flag",
    ]
    group_columns = [
        "trolley",
        "tray_id",
        "day_id",
        "cycle_id",
        "sub_measure",
        "lilo_serial_number",
        "measurement_type_name",
        "integration_time_ms",
    ]
    save_dir = Path("./")

    load_file_path = (
        f"s3://omegga-processed-data/data/{batch}/relative_transmission/**/*.parquet"
    )
    push_dir = S3Path(
        f"s3://omegga-sexed-data/everything/data_check/batch_{batch}/flags"
    )

    required_columns = group_columns + flags_readings + flags_aggregated
    logger.info(f"Loading data from {load_file_path}")
    df = ddf.read_parquet(load_file_path, columns=required_columns).compute()
    logger.info(f"Loaded data with shape: {df.shape}")
    plot_grouping_valcounts(df, group_columns, save_dir, push_dir=push_dir)
    plot_flag_percents_all_data(
        df, save_dir, flags_readings, flags_aggregated, push_dir=push_dir
    )
    plot_flag_percents_per_group(
        df, group_columns, save_dir, flags_readings, flags_aggregated, push_dir=push_dir
    )


def main():
    check_flags_PT5D(40)
    print("Data check completed successfully.")


if __name__ == "__main__":
    main()
