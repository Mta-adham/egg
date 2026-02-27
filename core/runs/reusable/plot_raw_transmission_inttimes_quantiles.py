import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from core.utils.io import push_fig
from core.utils.s3_path import S3Path


def plot_raw_transmission_inttimes_quantiles():
    save_dir = S3Path("s3://omegga-testdata/tmp_data/inttime_quantiles")

    for batch in [87, 88, 89, 90]:
        pth = f"s3://omegga-sexed-data/custom_data/{batch}/relative_transmission/"

        for inttime_i, inttime in enumerate([30, 59, 148, 223]):
            lf = pl.scan_parquet(pth)
            wl_ax = (
                lf.head(1)
                .select(pl.col("x_trimmed"))
                .collect()["x_trimmed"][0]
                .to_numpy()
            )

            lf = (
                lf.select("y_agg_trimmed", "inc_seconds", "integration_time_ms")
                .filter(pl.col("integration_time_ms") == inttime)
                .with_columns(
                    t=(pl.col("inc_seconds") / (24 * 3600)).round(0).cast(pl.Int64)
                )
            )

            df = lf.collect()

            y_agg_trimmed = np.vstack(df["y_agg_trimmed"].to_numpy())

            t = df["t"].to_numpy()

            n_cols = 4
            unique_ts = np.sort(df["t"].unique())
            n_timesteps = len(unique_ts)

            n_rows = n_timesteps // n_cols + int(n_timesteps % n_cols > 0)

            fig, ax = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * 4))
            ax = ax.flatten()

            for i in range(len(unique_ts) - 1):
                print(
                    f"Processing batch {batch}, inttime {inttime} ms, t {unique_ts[i]} days..."
                )
                t_this = unique_ts[i]
                t_mask = t == t_this
                y_this = y_agg_trimmed[t_mask, :]
                y_quantiles = [
                    np.percentile(y_this, q, axis=0) for q in [1, 5, 25, 50, 75, 95, 99]
                ]

                ax_this = ax[i]

                ax_this.plot(wl_ax, y_quantiles[3], label="Median", color="k")
                ax_this.fill_between(
                    wl_ax,
                    y_quantiles[2],
                    y_quantiles[4],
                    color="gray",
                    alpha=0.5,
                    label="25-75th percentile",
                )
                ax_this.fill_between(
                    wl_ax,
                    y_quantiles[1],
                    y_quantiles[5],
                    color="gray",
                    alpha=0.3,
                    label="5-95th percentile",
                )
                ax_this.fill_between(
                    wl_ax,
                    y_quantiles[0],
                    y_quantiles[6],
                    color="gray",
                    alpha=0.1,
                    label="1-99th percentile",
                )
                ax_this.set_title(f"t = {t_this} days")
                ax_this.set_xlabel("Wavelength (nm)")
                ax_this.set_ylim(0, 65400)

            ax[0].legend()
            fig.suptitle(
                f"Batch {batch}, Inttime {inttime} ms - Raw Transmission Quantiles"
            )
            fig.tight_layout()
            fn = f"batch_{batch}_inttime_{inttime}.png"
            push_fig(fig, fn, save_dir)
