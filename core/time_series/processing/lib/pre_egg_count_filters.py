import polars as pl

from ..filters.bio_conven import bio_tray_ids, conven_smaller_tray_ids, conven_tray_ids


def special_select_filter(lf_main: pl.LazyFrame, select: str | None) -> pl.LazyFrame:
    """Apply special select filters to the LazyFrame."""

    if select == "bio":
        lf_main = lf_main.filter(pl.col("tray_id").is_in(bio_tray_ids))
    elif select == "conven":
        lf_main = lf_main.filter(pl.col("tray_id").is_in(conven_tray_ids))
    elif select == "convensmaller":
        lf_main = lf_main.filter(pl.col("tray_id").is_in(conven_smaller_tray_ids))
    elif select == "remove_trolley_18":
        lf_main = lf_main.filter(pl.col("trolley") != 18)
    elif select == "b53_special_trays":
        special_trays = [31, 133, 216, 220, 334, 336, 243, 244, 241]
        lf_main = lf_main.filter(pl.col("tray_id").is_in(special_trays))
    elif select == "remove_trolley_5_and_10":
        lf_main = lf_main.filter(~pl.col("trolley").is_in([5, 10]))

    return lf_main


def select_trolley_filter(
    lf_main: pl.LazyFrame, trolleys: list[int] | int | None
) -> pl.LazyFrame:
    """Apply trolley selection filter to the LazyFrame."""

    if trolleys is not None:
        if isinstance(trolleys, int):
            trolleys = [trolleys]
        lf_main = lf_main.filter(pl.col("trolley").is_in(trolleys))

    return lf_main


def pre_egg_count_filters(lf_main: pl.LazyFrame, config: dict) -> pl.LazyFrame:
    """Apply pre-egg-count filters to the LazyFrame.

    Args:
        lf_main: Main LazyFrame to be filtered
        config: Configuration dictionary containing filter settings. Required keys: "select", "select_trolleys"
    Returns:
        lf_main: Filtered main LazyFrame

    """

    lf_main = special_select_filter(lf_main, select=config.get("select", None))
    lf_main = select_trolley_filter(
        lf_main, trolleys=config.get("select_trolleys", None)
    )

    return lf_main
