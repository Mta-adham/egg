import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from dask import dataframe as ddf
from matplotlib.ticker import MultipleLocator

from ..utils import S3Path
from ..utils.io import push_file
from ..utils.wrangling import concat_egg_id

logger = logging.getLogger(__name__)


def load_and_process(load_file_path):
    required_columns = [
        "batch",
        "tray_id",
        "row",
        "column",
        "inc_seconds",
        "integration_time_ms",
    ]
    logger.info(f"Loading data from {load_file_path}")
    time_start = time.time()
    df = ddf.read_parquet(load_file_path, columns=required_columns).compute()
    time_end = time.time()
    logger.info(f"Data loaded in {time_end - time_start:.2f} seconds")
    df["t_days"] = df["inc_seconds"] / 3600 / 24
    df["egg_id"] = concat_egg_id(df)
    df["egg_factorized_id"] = pd.factorize(df["egg_id"])[0]

    return df


def plot_raster_all_data(df, save_dir, push_dir, fn, ax_title=None):
    # All data raster plot
    fig, ax = plt.subplots(figsize=(30, 8))
    ax.scatter(df["t_days"], df["egg_factorized_id"], s=1, alpha=0.5, marker=".")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(MultipleLocator(1000))
    ax.yaxis.set_minor_locator(MultipleLocator(500))
    ax.grid(which="major", axis="x", linestyle="-", color="gray", alpha=0.7)
    ax.grid(which="minor", axis="x", linestyle=":", color="gray", alpha=0.4)
    ax.grid(which="major", axis="y", linestyle="-", color="gray", alpha=0.7)
    ax.grid(which="minor", axis="y", linestyle=":", color="gray", alpha=0.4)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Egg ID")
    if ax_title is not None:
        ax.set_title(ax_title)
    fig.tight_layout()
    save_path = save_dir / fn
    logger.debug(f"Saving raster plot to {save_path}")
    fig.savefig(save_path, dpi=200)
    push_file(save_path, push_dir=push_dir)


def check_raster_fromb26_to_b27():
    save_dir = Path("./")
    push_dir = S3Path("s3://omegga-sexed-data/everything/data_check/raster_all_batches")

    for batch in [26, 27]:
        load_file_path = f"s3://omegga-sexed-data/LSL_FIXED/{batch}/*.parquet"
        fn = f"raster_b{batch}_LSL_FIXED.png"
        df = load_and_process(load_file_path)
        plot_raster_all_data(df, save_dir, push_dir=push_dir, fn=fn)


def check_raster_from_b31_to_b33():
    save_dir = Path("./")
    push_dir = S3Path("s3://omegga-sexed-data/everything/data_check/raster_all_batches")
    for batch in [31, 32, 33]:
        load_file_path = f"s3://omegga-processed-data/data/{batch}/processed_batch_info_data_complete/**/*.parquet"
        fn = f"raster_b{batch}.png"
        df = load_and_process(load_file_path)
        plot_raster_all_data(df, save_dir, push_dir=push_dir, fn=fn)


def check_raster_from_b34_to_b40():
    save_dir = Path("./")
    push_dir = S3Path("s3://omegga-sexed-data/everything/data_check/raster_all_batches")
    # for batch in [34, 35, 36, 37, 38, 40]:
    for batch in [40]:
        load_file_path = f"s3://omegga-processed-data/data/{batch}/relative_transmission/**/*.parquet"
        fn = f"raster_b{batch}.png"
        df = load_and_process(load_file_path)
        plot_raster_all_data(df, save_dir, push_dir=push_dir, fn=fn)


def check_raster_PT5D_batches(batch):
    logger.info(f"Checking raster for PT5D batch {batch}")
    save_dir = Path("./")
    load_file_path = (
        f"s3://omegga-processed-data/data/{batch}/relative_transmission/**/*.parquet"
    )
    push_dir = S3Path("s3://omegga-sexed-data/everything/data_check/raster_all_batches")
    df = load_and_process(load_file_path)

    df_sub = df[df["integration_time_ms"] == 8]

    fn = f"raster_b{batch}_8ms.png"
    plot_raster_all_data(
        df_sub,
        save_dir,
        push_dir=push_dir,
        fn=fn,
        ax_title="Integration time: 8 ms",
    )


def main():
    check_raster_PT5D_batches(35)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    logger.info("Starting raster plot generation")
    main()
    logger.info("Raster plot generation completed")
