import polars as pl


def recalculate_relative_transmission_avgteflon(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Args
        lf: (pl.LazyFrame) Input LazyFrame with necessary columns for recalculation, must include
            - lilo_serial_number: str
            - inc_seconds: f64
            - y_agg_trimmed: list[f64]
            - y_agg_trimmed_teflon: list[f64]
            - y_agg_trimmed_egg_darknoise: list[f64]
            - y_agg_trimmed_teflon_darknoise: list[f64]


    Returns
        pl.LazyFrame with a new "y_trans"

    """

    # Average across all sub-measures
    avg_series = (
        lf.with_columns(
            y_teflon_denoised=pl.col("y_agg_trimmed_teflon")
            - pl.col("y_agg_trimmed_teflon_darknoise")
        )
        .with_row_index("_row_id")
        .with_columns(_list_idx=pl.int_ranges(pl.col("y_teflon_denoised").list.len()))
        .explode(["y_teflon_denoised", "_list_idx"])
        .group_by(pl.col(["lilo_serial_number", "inc_seconds", "_list_idx"]))
        .agg(avg_series=pl.col("y_teflon_denoised").mean())
    )
    avg_series = avg_series.group_by(["lilo_serial_number", "inc_seconds"]).agg(
        pl.col("avg_series").sort_by("_list_idx")
    )

    lf = lf.join(
        avg_series,
        on=["lilo_serial_number", "inc_seconds"],
        how="left",
    )

    # Recalculate relative transmission using the new average series
    lf = lf.with_columns(
        y_trans=(pl.col("y_agg_trimmed") - pl.col("y_agg_trimmed_egg_darknoise"))
        / pl.col("avg_series")
    )

    # Drop intermediate columns
    lf = lf.drop(
        [
            "y_agg_trimmed",
            "y_agg_trimmed_teflon",
            "y_agg_trimmed_egg_darknoise",
            "y_agg_trimmed_teflon_darknoise",
            "avg_series",
        ]
    )

    # Null/NaN/Inf removal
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
