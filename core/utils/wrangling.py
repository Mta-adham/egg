import pandas as pd
import polars as pl


def split_egg_id_to_infos(egg_id: str) -> tuple[int, int, int, int]:
    splited_id = egg_id.split("_")
    batch = int(splited_id[0])
    tray = int(splited_id[1])
    row = int(splited_id[2])
    column = int(splited_id[3])
    return batch, tray, row, column


def split_egg_id_in_dataframe(df: pd.DataFrame) -> None:
    df[["batch", "tray", "row", "column"]] = (
        df["egg_id"].apply(split_egg_id_to_infos).apply(pd.Series)
    )


def concat_egg_id(
    df, batch_key="batch", tray_key="tray_id", row_key="row", column_key="column"
) -> pd.Series:
    """

    Example:
    --------------
    >>> df['egg_id'] = concat_egg_id(df)
    """
    egg_ids = df.apply(
        lambda row: "_".join(
            [
                str(row[batch_key]),
                str(row[tray_key]).zfill(6),
                str(row[row_key]).zfill(3),
                str(row[column_key]).zfill(3),
            ]
        ),
        axis=1,
    )
    return egg_ids


def query_threshold(csv_path: str) -> float:
    df = pd.read_csv(csv_path)
    thresh = df.loc[df["female_outcome"].eq(True), "female_probability"].min()
    return thresh


def concat_egg_id_pl(
    batch_key="batch", tray_key="tray_id", row_key="row", column_key="column"
) -> pl.Expr:
    """
    Polars lazy equivalent of concat_egg_id.

    Example:
    --------------
    >>> lz = lz.with_columns(egg_id=concat_egg_id_lazy(lz))
    """
    return (
        pl.col(batch_key).cast(pl.Utf8)
        + "_"
        + pl.col(tray_key).cast(pl.Utf8).str.zfill(6)
        + "_"
        + pl.col(row_key).cast(pl.Utf8).str.zfill(3)
        + "_"
        + pl.col(column_key).cast(pl.Utf8).str.zfill(3)
    )
