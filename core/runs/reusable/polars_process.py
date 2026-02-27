import polars as pl
import s3fs


def aggregate_readings(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Aggregate the 'y' readings by computing the mean across columns.
    Requires columns:
    - 'y': List column containing the readings. list[f64]. Example, a (3_835,) list, flattened from a (5, 767) array.
    - 'array_shape': List column containing the shape of the original array. list[i64]. Example, [5, 767].
    New columns:
    - 'y_agg': Aggregated mean readings across columns. list[f64].
    - 'rid': Row index to uniquely identify each row. i64. Should be merged back to original dataframe if needed.

    """

    lf = (
        lf.with_row_index("rid")
        .select("rid", "y", "array_shape")
        .with_columns(
            ncols=pl.col("array_shape").list.get(1).cast(pl.Int64),
            pos=pl.int_ranges(0, pl.col("y").list.len(), dtype=pl.Int64),
        )
        .explode(["y", "pos"])
        .with_columns(
            col=(pl.col("pos") % pl.col("ncols")),
        )
        .group_by(["rid", "col"])
        .agg(y_mean=pl.col("y").mean())
        .group_by("rid")
        .agg(pl.col("y_mean").sort_by("col").alias("y_agg"))
    )

    return lf


def create_y_agg(lf: pl.LazyFrame, drop_ori_y_agg=False) -> pl.LazyFrame:
    """
    Wrapper function to create the aggregated 'y' readings.
    """
    if drop_ori_y_agg:
        lf = lf.drop("y_agg")
    lf_out = (
        lf.with_row_index("rid")
        .join(
            aggregate_readings(lf),
            on="rid",
            how="left",
        )
        .drop("rid")
    )
    return lf_out


def create_x_y_trimmed(lf: pl.LazyFrame, min_nm: int, max_nm: int) -> pl.LazyFrame:
    """
    Inputs: "x", "y_agg" (list columns)
    Outputs: "rid", "x_trimmed", "y_agg_trimmed" (list columns)


    """
    lf = lf.with_row_index("rid")

    # 1) mean per (row, integer bin)
    means = (
        lf.explode(["x", "y_agg"])
        .with_columns(x_bin=((pl.col("x") + 0.5).floor().cast(pl.Int64)))
        .group_by(["rid", "x_bin"])
        .agg(y_agg_trimmed=pl.mean("y_agg"))
    )

    # 2) per-row integer trimmed using int_ranges (plural)
    trimmed = (
        lf.select(
            "rid",
            x_min=min_nm,
            x_max=max_nm,
        )
        .with_columns(
            x_trimmed=pl.int_ranges(
                pl.col("x_min"), pl.col("x_max") + 1
            )  # list per row
        )
        .select("rid", "x_trimmed")
        .explode("x_trimmed")
        .with_columns(x_bin=pl.col("x_trimmed"))
    )

    # 3) left join means onto the full trimmed and pack back to lists
    return (
        trimmed.join(means, on=["rid", "x_bin"], how="left")  # missing bins -> null
        .sort(["rid", "x_trimmed"])
        .group_by("rid")
        .agg(
            x_trimmed=pl.col("x_trimmed").implode(),
            y_agg_trimmed=pl.col("y_agg_trimmed").implode(),
        )
    )


def conform_y_agg_to_trimmed(
    lf: pl.LazyFrame, min_nm: int, max_nm: int
) -> pl.LazyFrame:
    trimmed = create_x_y_trimmed(lf, min_nm, max_nm)
    lf = lf.with_row_index("rid")
    lf_out = lf.join(trimmed, on="rid", how="left").drop("rid")
    return lf_out


def create_y_agg_trimmed(
    lf, inttime: float | None = None, min_nm: int = 400, max_nm: int = 800
):
    if inttime is not None:
        lf = lf.filter(pl.col("integration_time_ms") == inttime)
    lf = create_y_agg(lf, drop_ori_y_agg=False)  # the drop is handled at entry
    lf = conform_y_agg_to_trimmed(lf, min_nm, max_nm)
    return lf


def join_egg_teflon_darknoise(
    lf_egg: pl.LazyFrame, lf_teflon: pl.LazyFrame, lf_darknoise: pl.LazyFrame
):
    lf_teflon2 = lf_teflon.join_asof(
        lf_darknoise.select(["spectro_serial_number", "inc_seconds", "y_agg_trimmed"]),
        on="inc_seconds",
        by="spectro_serial_number",
        strategy="nearest",
        suffix="_teflon_darknoise",
    )

    lf_egg2 = lf_egg.join_asof(
        lf_darknoise.select(["spectro_serial_number", "inc_seconds", "y_agg_trimmed"]),
        on="inc_seconds",
        by="spectro_serial_number",
        strategy="nearest",
        suffix="_egg_darknoise",
    )

    lf_egg3 = lf_egg2.join_asof(
        lf_teflon2.select(
            [
                "spectro_serial_number",
                "inc_seconds",
                "y_agg_trimmed",
                "y_agg_trimmed_teflon_darknoise",
            ]
        ),
        on="inc_seconds",
        by="spectro_serial_number",
        strategy="nearest",
        suffix="_teflon",
    )

    return lf_egg3


def compute_y_trans(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.with_columns(
        y_trans=(
            (pl.col("y_agg_trimmed") - pl.col("y_agg_trimmed_egg_darknoise"))
            / (
                pl.col("y_agg_trimmed_teflon")
                - pl.col("y_agg_trimmed_teflon_darknoise")
            )
        )
    )

    lf = lf.with_columns(
        pl.col("y_trans").list.eval(
            pl.when(
                pl.element().is_null()
                | pl.element().is_nan()
                | pl.element().is_infinite()
            )
            .then(0.0)
            .otherwise(pl.element())
        )
    )
    return lf


def polars_process_one_batch(
    pth_egg_base: str = "s3://omegga-processed-data/data/89/measurements/",
    pth_dn: str = "s3://omegga-processed-data/data/89/noise_measurements/darknoise/",
    pth_teflon: str = "s3://omegga-processed-data/data/89/noise_measurements/teflon/",
    save_dir: str = "s3://omegga-testdata/tmp_data/test_sink",
    noise_inttime: float = 13.0,  # ms
    min_nm: int = 400,
    max_nm: int = 800,
):
    fs = s3fs.S3FileSystem(anon=False)  # anon=True if public bucket
    not_load_cols = ["x_trimmed", "y_agg", "y_agg_trimmed"]
    for p in fs.ls(pth_egg_base):
        dir_num = p.split("/")[-1]
        pth_egg = pth_egg_base.rstrip("/") + f"/{dir_num}/"
        save_pth = save_dir.rstrip("/") + f"/{dir_num}/"
        lf_dn = pl.scan_parquet(pth_dn)
        lf_teflon = pl.scan_parquet(pth_teflon)
        lf_egg = pl.scan_parquet(pth_egg)

        # Drop columns with our computation targets
        lf_egg = lf_egg.drop(not_load_cols)
        lf_teflon = lf_teflon.drop(not_load_cols)
        lf_dn = lf_dn.drop(not_load_cols)

        # lf_egg = lf_egg.head(10000)
        lf_egg = create_y_agg_trimmed(
            lf_egg, inttime=None, min_nm=min_nm, max_nm=max_nm
        )
        lf_dn = create_y_agg_trimmed(
            lf_dn, inttime=noise_inttime, min_nm=min_nm, max_nm=max_nm
        )
        lf_teflon = create_y_agg_trimmed(
            lf_teflon, inttime=noise_inttime, min_nm=min_nm, max_nm=max_nm
        )
        lf_merge = join_egg_teflon_darknoise(lf_egg, lf_teflon, lf_dn)
        lf_merge = compute_y_trans(lf_merge)

        lf_merge = lf_merge.with_columns(
            valid_transmission_range_flag=pl.lit(True),
            low_auc_flag=pl.lit(False),
            is_high_500_flag=pl.lit(False),
        )
        print(f"Sinking parquet for {save_pth} ...")
        lf_merge.sink_parquet(
            pl.PartitionBy(
                save_pth, key=("integration_time_ms"), max_rows_per_file=10000
            ),
            mkdir=True,
            statistics="full",
            row_group_size=2000,
        )
    print("Done")


def polars_process():
    noise_inttime = 13.0  # ms
    min_nm = 400
    max_nm = 800

    for batch in [90]:
        pth_egg_base = f"s3://omegga-processed-data/data/{batch}/measurements/"
        pth_dn = (
            f"s3://omegga-processed-data/data/{batch}/noise_measurements/darknoise/"
        )
        pth_teflon = (
            f"s3://omegga-processed-data/data/{batch}/noise_measurements/teflon/"
        )
        save_dir = f"s3://omegga-sexed-data/custom_data/{batch}/relative_transmission/"

        polars_process_one_batch(
            pth_egg_base=pth_egg_base,
            pth_dn=pth_dn,
            pth_teflon=pth_teflon,
            save_dir=save_dir,
            noise_inttime=noise_inttime,
            min_nm=min_nm,
            max_nm=max_nm,
        )
