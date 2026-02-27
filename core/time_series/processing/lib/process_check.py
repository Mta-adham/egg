import polars as pl


def record_egg_ids(lf_main: pl.LazyFrame) -> pl.LazyFrame:
    lf_branch = lf_main.group_by("egg_id").agg(
        pl.col("trolley").unique().alias("trolley_list"),
        pl.col("trolley").first().alias("trolley"),
    )
    lf_branch = lf_branch.with_columns(
        pl.col("trolley_list").list.len().eq(1).alias("is_same_trolley_within_egg_id")
    )
    return lf_branch
