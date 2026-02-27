import numpy as np
import pandas as pd


def normalize_unhealthy_sexed_label(df: pd.DataFrame) -> pd.DataFrame:
    unhealthy_female = df["sex_label"].eq("!f")
    df.loc[unhealthy_female, "sex_label_for_prediction"] = "f"

    unhealthy_male = df["sex_label"].eq("!m")
    df.loc[unhealthy_male, "sex_label_for_prediction"] = "m"
    return df


def add_unfertilized_column(df: pd.DataFrame, batch: int) -> pd.DataFrame:
    df["unfertilized"] = False
    if batch < 34:
        df.loc[df["sex_label_for_prediction"].isin(["u"]), "unfertilized"] = True
    return df


def add_unhatched_column(df: pd.DataFrame) -> pd.DataFrame:
    df["unhatched"] = False
    df.loc[df["sex_label_for_prediction"].isin(["x"]), "unhatched"] = True
    return df


def mask_unhatched_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["unfertilized"] = df["unfertilized"].astype(
        object
    )  # Cast to object dtype. Required for future pandas versions.
    df.loc[df["unhatched"], "sex_label_for_prediction"] = np.nan
    df.loc[df["unhatched"], "unfertilized"] = np.nan
    return df


def remove_nonsexed_labels(df: pd.DataFrame) -> pd.DataFrame:
    df.loc[
        ~df["sex_label_for_prediction"].isin(["f", "m"]), "sex_label_for_prediction"
    ] = np.nan
    return df


def add_usable_sexing_data_flag(df: pd.DataFrame) -> pd.DataFrame:
    # Historically "usable" includes not just f and m, but also a subset of unhealthy conditions that are specifically selected (e.g. splay legs, stuck, ....)
    # In the new batches, we no longer differentiate between these unhealthy conditions, so usable_sexing_data_flag simply reduces to whether the chick is sexe.
    # Nevertheless, we need to keep this flag for compatibility with the previous pipeline.
    df["usable_sexing_data_flag"] = True
    df.loc[df["sex_label_for_prediction"].isna(), "usable_sexing_data_flag"] = False
    return df


def convert_to_pipeline_format(df: pd.DataFrame, batch: int) -> pd.DataFrame:
    """

    Args:
        df (pd.DataFrame): DataFrame requiring columns 'tray_id', 'row', 'column', 'sex_label'.
        batch (int): Batch number to determine how to handle unfertilized eggs.
                     For batch 34 and above, 'unfertilized' is set to False for all rows.
                     For batch below 34, 'unfertilized' is set to True for rows with sex_label = "u".
    Returns:
        pd.DataFrame: DataFrame with the following columns:
            - 'tray_id': ID of the tray.
            - 'row': Row number of the egg.
            - 'column': Column number of the egg.
            - 'sex': Predicted sex of the chick.
            - 'unfertilized': Whether the egg is unfertilized.
            - 'unhatched': Whether the egg is unhatched.
            - 'usable_sexing_data_flag': Whether the egg has usable sexing data - obsolete but kept for compatibility.
    """

    df = df.dropna(subset=["tray_id", "row", "column"])
    df["sex_label_for_prediction"] = df["sex_label"]
    df = normalize_unhealthy_sexed_label(df)
    df = add_unfertilized_column(df, batch)
    df = add_unhatched_column(df)
    df = mask_unhatched_labels(df)
    df = remove_nonsexed_labels(df)
    df = add_usable_sexing_data_flag(df)
    columns = [
        "egg_id",
        "batch",
        "tray_id",
        "row",
        "column",
        "sex",
        "unfertilized",
        "usable_sexing_data_flag",
    ]
    df = df.rename(columns={"sex_label_for_prediction": "sex"})
    df = df.astype({"tray_id": int, "row": int, "column": int})
    df = df[columns]

    return df
