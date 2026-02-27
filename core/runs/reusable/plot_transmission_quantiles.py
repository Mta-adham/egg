import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from core.utils import S3Path
from core.utils.io import push_fig
from core.utils.wrangling import concat_egg_id_pl

pth = "s3://omegga-processed-data/data/87/relative_transmission/10/"

columns = [
    "batch",
    "tray_id",
    "row",
    "column",
    "inc_seconds",
    "integration_time_ms",
    "egg_breed",
    "lilo_serial_number",
    "sub_measure",
    "x",
    "y",
    "array_shape",
]


for inttime in [30, 59, 148, 223]:
    print(f"Processing integration_time_ms = {inttime:d}")
    lz = pl.scan_parquet(pth)

    lz = lz.filter(
        pl.col("integration_time_ms") == inttime  # 30, 59, 148, 223
    ).select(columns)

    lz = lz.with_columns(egg_id=concat_egg_id_pl())
    lz = lz.with_columns(t=pl.col("inc_seconds") / 3600 / 24)
    df = lz.collect().to_pandas()

    t_max = df["t"].max()
    t_min = df["t"].min()
    wl_ax = np.arange(400, 800 + 1, 1)

    df["y_agg"] = df.apply(
        lambda x: x["y"].reshape(x["array_shape"]).mean(axis=0), axis=1
    )
    df["y_interp"] = df.apply(
        lambda x: np.interp(x=wl_ax, xp=x["x"], fp=x["y_agg"]), axis=1
    )
    y_mean = df.groupby("egg_id")["y_interp"].mean()

    y_arr = np.stack(y_mean.to_list())

    quantiles = np.percentile(y_arr, [1, 5, 25, 50, 75, 95, 99], axis=0)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(wl_ax, quantiles[3], label="50% (Median)", color="blue")
    ax.fill_between(
        wl_ax, quantiles[0], quantiles[6], color="gray", alpha=0.3, label="1-99%"
    )
    ax.fill_between(
        wl_ax, quantiles[1], quantiles[5], color="green", alpha=0.3, label="5-95%"
    )
    ax.fill_between(
        wl_ax, quantiles[2], quantiles[4], color="orange", alpha=0.3, label="25-75%"
    )

    ax.set_ylim(0, 65535)
    ax.set_xlabel("Wavelength")
    ax.set_ylabel("Intensity")
    ax.set_title(
        f"Quantile Ranges of y_arr, inttime={inttime:d}, t=[{t_min:.2f}, {t_max:.2f}] days"
    )

    ax.legend()
    ax.grid()

    fig.tight_layout()
    save_dir = S3Path("s3://omegga-processed-data/figures/")
    fn = f"./{inttime:d}.png"
    push_fig(fig, fn=fn, push_dir=save_dir)


print("Done.")
