import pandas as pd


def merge_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "" in df.columns:
        if len(df[""].shape) > 1:
            df["others"] = df[""].sum(axis=1)  # type: ignore
            df = df.drop(["", ""], axis=1)
        else:
            df["others"] = df[""].copy()
            del df[""]

    return df


def lower_and_strip_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [col.lower().strip() for col in df.columns]
    return df


def column_rename(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    df = df.rename(columns=mapping)
    return df


def column_value_remap(df: pd.DataFrame, col: str, mapping: dict) -> pd.DataFrame:
    df[col] = df[col].replace(mapping)
    return df


def lower_and_strip_column_values(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[col] = df[col].astype(str).str.lower().str.strip()
    return df


__all__ = [
    "merge_empty_columns",
    "lower_and_strip_column_names",
    "column_rename",
    "column_value_remap",
    "lower_and_strip_column_values",
]
