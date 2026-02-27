import dask.dataframe as ddf
import pandas as pd
import streamlit as st

from core.utils.wrangling import concat_egg_id


@st.cache_data(max_entries=10, ttl=600)
def load_data(pth: str, query_columns: list[str]) -> pd.DataFrame:
    df = ddf.read_parquet(pth, columns=query_columns).compute()
    return df


def basic_df_processing(df: pd.DataFrame) -> pd.DataFrame:
    df["t_days"] = (df["inc_seconds"] / 3600 / 24).round(4)
    df["egg_id"] = concat_egg_id(df)
    df["egg_factorized_id"] = pd.factorize(df["egg_id"])[0]
    return df


def filter_df(
    df: pd.DataFrame, inttime: int | None, egg_breed: str | None, cycle_id: int | None
):
    mask = pd.Series([True] * len(df), index=df.index)
    if inttime is not None:
        mask &= df["integration_time_ms"] == inttime
    if egg_breed is not None:
        mask &= df["egg_breed"] == egg_breed
    if cycle_id is not None:
        mask &= df["cycle_id"] == cycle_id

    return df[mask]


class ProcessedDataLoader:
    def __init__(self, pth: str):
        self.pth = pth
        self.basic_cols = [
            "batch",
            "trolley",
            "tray_id",
            "row",
            "column",
            "egg_breed",
            "datetime",
            "inc_seconds",
            "cycle_id",
            "integration_time_ms",
        ]

    def load(self, query_columns: list[str]) -> pd.DataFrame:
        # Column mismatch fix
        available_columns = ddf.read_parquet(self.pth).columns.tolist()
        if ("tray" in available_columns) and ("tray_id" in query_columns):
            query_columns.remove("tray_id")
            query_columns.append("tray")

        # # Load data
        df = load_data(self.pth, query_columns)

        if "tray" in df.columns:
            df = df.rename(columns={"tray": "tray_id"})
        return df

    def basic_process(self, df: pd.DataFrame) -> pd.DataFrame:
        df = basic_df_processing(df)
        return df
