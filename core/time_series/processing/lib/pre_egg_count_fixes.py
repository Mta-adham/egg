import polars as pl

from ..fixes.batch_fixes_pl import BatchFixManagerPl


def pre_egg_count_fixes(lf: pl.LazyFrame, batch: int) -> pl.LazyFrame:
    batch_fix_manager_pl = BatchFixManagerPl()
    lf = batch_fix_manager_pl.apply_fixes(lf, batch)
    return lf
