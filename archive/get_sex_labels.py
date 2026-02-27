import logging
import math
import urllib.parse

import numpy as np
import pandas as pd
import s3fs
from core.label_extraction.constants import sexing_google_sheet_infos
from core.utils.log import set_logger

logger = set_logger("LabelFetcher")


def check_nan(x):
    if isinstance(x, float) and math.isnan(x):
        return True
    else:
        return False


def generate_column_names(n):
    """Generate column names in the format A-Z, AA-AZ, etc."""
    result = []
    for i in range(1, n + 1):
        name = ""
        while i > 0:
            i, remainder = divmod(i - 1, 26)
            name = chr(65 + remainder) + name
        result.append(name)
    return result


def get_basket_labels(sheet_id, sheet_name):
    # ==================================
    # Parameters
    # ==================================
    sexed_tray_col = "V"  # Column in the google sheet indicating the tray number in the "Chick Sex" table
    sexed_basket_col = "W"  # Column in the google sheet indicating the basket number in the "Chick Sex" table
    sex_array_cols = [
        "Y",
        "Z",
        "AA",
        "AB",
        "AC",
        "AD",
    ]  # Columns in the google sheet indicating the sex labels in the "Chick Sex" table
    eggnum_tray_col = "K"  # Column in the google sheet indicating the tray number in the "Egg Number" table
    eggnum_basket_col = "M"  # Column in the google sheet indicating the basket number in the "Egg Number" table
    basket_type_col = "L"  # Column in the google sheet indicating the type of the basket, "f", "m", "u" in the "Egg Number" table
    eggnum_array_cols = list(
        "OPQRST"
    )  # Columns in the google sheet indicating the egg number in the "Egg Number" table

    # ==================================
    # Pre-set values
    # =================================

    # Basket rows and columns flattened
    basket_colnums = np.arange(6) + 1
    basket_rows = np.arange(5) + 1
    basket_cols_2d = np.tile(basket_colnums, (5, 1))
    basket_rows_2d = np.tile(basket_rows, (6, 1)).T
    cols_1d = basket_cols_2d.flatten()
    rows_1d = basket_rows_2d.flatten()

    # ==================================
    # Fetch the basket label data
    # ==================================

    # Download from Google Sheets
    encoded_sheet_name = urllib.parse.quote(sheet_name)  # Encode spaces
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={encoded_sheet_name}"
    df = pd.read_csv(url, header=None)

    # Rename the columns
    new_column_names = generate_column_names(len(df.columns))
    df.columns = new_column_names

    # ==================================
    # Search for indexes with valid basket numbers
    # ==================================
    mask = pd.to_numeric(df[eggnum_basket_col], errors="coerce").notnull()
    df_sexed_basket = df[[sexed_tray_col, sexed_basket_col]][mask]
    df_eggnum_basket = df[[eggnum_tray_col, basket_type_col, eggnum_basket_col]][mask]

    df_sexed_basket = df_sexed_basket.astype(
        {
            sexed_tray_col: int,
            sexed_basket_col: int,
        }
    )

    df_eggnum_basket = df_eggnum_basket.astype(
        {
            eggnum_tray_col: int,
            basket_type_col: str,
            eggnum_basket_col: int,
        }
    )

    # ====================================================
    # Find 2-d array and loop through each pairs of values
    # ====================================================
    res_list = []

    for i, eggnum_row in df_eggnum_basket.iterrows():
        # Obtain sexed basket and tray number
        basket_type = eggnum_row[basket_type_col]
        eggnum_tray_number = eggnum_row[eggnum_tray_col]
        eggnum_basket_number = eggnum_row[eggnum_basket_col]
        eggnum_index = i

        # Locate the correspond index with sexed table with the same basket number
        dftmp = df_sexed_basket[
            df_sexed_basket[sexed_basket_col] == eggnum_basket_number
        ]
        assert len(dftmp) == 1
        sexed_row = dftmp.iloc[0]
        sexed_index = dftmp.index[0]
        sexed_basket_number = sexed_row[sexed_basket_col]
        sexed_tray_number = sexed_row[sexed_tray_col]

        # Locate the correspond index with egg_number table with the same basket number
        logger.debug(
            f"Matching tray {eggnum_tray_number} = {sexed_tray_number} for basket {eggnum_basket_number} = {sexed_basket_number}"
        )
        assert eggnum_tray_number == sexed_tray_number
        assert eggnum_basket_number == sexed_basket_number

        # Extract arrays
        sex_array = df.iloc[sexed_index : sexed_index + 5][sex_array_cols].values
        eggnum_array = df.iloc[eggnum_index : eggnum_index + 5][
            eggnum_array_cols
        ].values.astype(float)
        sex_flatarr = sex_array.flatten()
        eggnum_flatarr = eggnum_array.flatten()
        logger.debug("Egg number array:")
        logger.debug(eggnum_array)
        logger.debug("Sexed table array:")
        logger.debug(sex_array)
        N = len(sex_flatarr)
        assert N == len(cols_1d)
        for i in range(N):
            eggnum = eggnum_flatarr[i]
            sex_label = sex_flatarr[i]
            tray_num = sexed_tray_number
            basket_num = sexed_basket_number

            eggnum_nan_bool = check_nan(eggnum)
            sex_nan_bool = check_nan(sex_label)

            sex_filled = False if sex_nan_bool else True
            eggnum_filled = False if eggnum_nan_bool else True

            res_list.append(
                {
                    "tray": tray_num,
                    "basket": basket_num,
                    "basket_row": rows_1d[i],
                    "basket_column": cols_1d[i],
                    "basket_type": basket_type,
                    "egg_number": eggnum,
                    "sex_label": sex_label,
                    "label_filled": sex_filled,
                    "eggnum_filled": eggnum_filled,
                }
            )
    dfbas = pd.DataFrame(res_list)
    return dfbas


def get_filled_unhatched_label_refinement(sheet_id, sheet_name):
    encoded_sheet_name = urllib.parse.quote(sheet_name)  # Encode spaces
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={encoded_sheet_name}"
    df = pd.read_csv(url, header=0)
    df = df[["tray", "egg_number", "unhatched_label"]]
    return df


def get_main_sheet(sheet_id, sheet_name):
    # ==================================
    # Fetch the main sheet
    # =================================
    encoded_sheet_name = urllib.parse.quote(sheet_name)  # Encode spaces
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={encoded_sheet_name}"
    dfmain = pd.read_csv(url, header=0)

    # ==================================
    # Data cleaning
    # ==================================
    columns_rename = {
        "Tray #": "tray",
        "Row": "row",
        "Column": "column",
        "Egg #": "egg_number",
        "Sex": "predicted_sex",
        "Basket": "basket",
        "Basket Position": "basket_position",
        "Comments": "comments",
    }
    dfmain = dfmain.rename(columns=columns_rename)
    dfmain = dfmain[columns_rename.values()]
    del dfmain["basket"]

    return dfmain


def get_merged_results(sheet_id, sheet_name):
    encoded_sheet_name = urllib.parse.quote(sheet_name)  # Encode spaces
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={encoded_sheet_name}"
    df = pd.read_csv(url, header=0)
    rename_columns = {
        "Tray #": "tray",
        "Row": "row",
        "Column": "column",
        "Egg #": "egg_number",
        "Sex": "sex_label",
    }
    df = df.rename(columns=rename_columns)
    df = df.dropna(subset=["tray", "row", "column"])
    logger.info(
        f"\nSex value counts before processing:\n{df['sex_label'].value_counts(dropna=False)}"
    )
    return df


def create_unfilled_unhatched_label_refinement(df):
    dftmp = df.loc[df["sex_label"].eq("x"), ["tray", "egg_number"]].sort_values(
        by=["tray", "egg_number"]
    )
    dftmp = dftmp.astype({"tray": "int32", "egg_number": "int32"})
    save_pth = "Unhatched Label Refinement (before labeling).csv"
    dftmp.to_csv(save_pth, index=False)
    return dftmp


def update_unhatched_label(df_merge):
    notnan_mask = df_merge["unhatched_label"].notna()
    df_merge.loc[notnan_mask, "sex_label"] = df_merge.loc[
        notnan_mask, "unhatched_label"
    ]
    df_merge.drop(columns="unhatched_label", inplace=True)

    # All "x" should have been resolved. Those that are not resolved are due to the fact that the unhatched_label is missing in the df_ulr. We those remove these rows from the df_merge.
    remove_mask = df_merge["sex_label"] == "x"
    df_merge = df_merge[~remove_mask]
    return df_merge


def filter_and_check_merged_table(df_merge):
    masktmp = df_merge["basket"].isna()
    Ntmp = masktmp.sum()
    if Ntmp > 0:
        print(
            f"Found {Ntmp} eggs that are not in the basket table. These will be filtered"
        )
        print(df_merge[masktmp][["tray", "egg_number", "basket"]])
    dftmp = df_merge[~masktmp]

    masktmp = dftmp["sex_label"].eq("-")
    Ntmp = masktmp.sum()
    if Ntmp > 0:
        print(
            f"Found {Ntmp} eggs that are labeled as empty crib (missing). These will be filtered"
        )
        print(dftmp[masktmp][["tray", "egg_number", "basket", "sex_label"]])
    dftmp = dftmp[~masktmp]

    N_remaining = len(dftmp)
    print(f"Remaining {N_remaining} eggs")

    out = dftmp["sex_label"].value_counts(dropna=False)
    print("Overview of sex label counts")
    print(out)
    return dftmp


def normalize_unhealthy_sexed_label(df):
    unhealthy_female = df["sex_label"].eq("!f")
    df.loc[unhealthy_female, "sex_label_for_prediction"] = "f"

    unhealthy_male = df["sex_label"].eq("!m")
    df.loc[unhealthy_male, "sex_label_for_prediction"] = "m"
    return df


def add_unfertilized_column(df, batch):
    df["unfertilized"] = False

    if batch < 34:
        df.loc[df["sex_label_for_prediction"].isin(["u"]), "unfertilized"] = True
    return df


def add_unhatched_column(df):
    df["unhatched"] = False
    df.loc[df["sex_label_for_prediction"].isin(["x"]), "unhatched"] = True
    return df


def mask_unhatched_labels(df):
    df.loc[df["unhatched"], "sex_label_for_prediction"] = np.nan
    df.loc[df["unhatched"], "unfertilized"] = np.nan
    return df


def remove_nonsexed_labels(df):
    df.loc[
        ~df["sex_label_for_prediction"].isin(["f", "m"]), "sex_label_for_prediction"
    ] = np.nan
    return df


def add_usable_sexing_data_flag(df):
    # Historically "usable" includes not just f and m, but also a subset of unhealthy conditions that are specifically selected (e.g. splay legs, stuck, ....)
    # In the new batches, we no longer differentiate between these unhealthy conditions, so usable_sexing_data_flag simply reduces to whether the chick is sexe.
    # Nevertheless, we need to keep this flag for compatibility with the previous pipeline.
    df["usable_sexing_data_flag"] = True
    df.loc[df["sex_label_for_prediction"].isna(), "usable_sexing_data_flag"] = False
    return df


def convert_to_pipeline_format(df, batch):
    df["sex_label_for_prediction"] = df["sex_label"]
    df = normalize_unhealthy_sexed_label(df)
    df = add_unfertilized_column(df, batch)
    df = add_unhatched_column(df)
    df = mask_unhatched_labels(df)
    df = remove_nonsexed_labels(df)
    df = add_usable_sexing_data_flag(df)

    cols = [
        "tray",
        "row",
        "column",
        "sex_label_for_prediction",
        "unfertilized",
        "unhatched",
        "usable_sexing_data_flag",
    ]
    df = df[cols]
    df = df.rename(columns={"sex_label_for_prediction": "sex"})
    df = df.astype({"tray": int, "row": int, "column": int})
    return df


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    batch = 42
    fs = s3fs.S3FileSystem()
    if batch >= 34:
        merged_results_sheet_name = sexing_google_sheet_infos[batch][
            "merged_results_sheet_name"
        ]
        sheet_id = sexing_google_sheet_infos[batch]["sheet_id"]

        df_merge = get_merged_results(
            sheet_id=sheet_id, sheet_name=merged_results_sheet_name
        )

        dfout = convert_to_pipeline_format(df_merge, batch)
        logger.info(
            f"\nSex value counts after processsing:\n{dfout['sex'].value_counts(dropna=False)}"
        )
        logger.info(
            f"\nUnfertilized ('u') value counts after processsing:\n{dfout['unfertilized'].value_counts(dropna=False)}"
        )
        logger.info(
            f"\nUnhatched ('x') value counts after processsing:\n{dfout['unhatched'].value_counts(dropna=False)}"
        )

        save_pth = f"core/constants/batch{batch}_labels.csv"
        logger.info(f"Saving to {save_pth}")
        dfout.to_csv(save_pth, index=False)

        push_s3_path = f"s3://omegga-sexed-data/sex_labels/batch{batch}_labels.csv"
        logger.info(f"Pushing {save_pth} to {push_s3_path}")

        fs.put(save_pth, push_s3_path)
        logger.info(f"Pushed {save_pth} to {push_s3_path}")

    elif batch == 33:
        sheet_id = sexing_google_sheet_infos[batch]["sheet_id"]
        main_sheet_name = sexing_google_sheet_infos[batch]["main_sheet_name"]
        basket_sheet_name = sexing_google_sheet_infos[batch]["basket_sheet_name"]
        ulr_sheet_name = sexing_google_sheet_infos[batch]["ulr_sheet_name"]

        # Basket tables
        df_basket = get_basket_labels(sheet_id=sheet_id, sheet_name=basket_sheet_name)
        df_main = get_main_sheet(sheet_id=sheet_id, sheet_name=main_sheet_name)
        df_ulr = get_filled_unhatched_label_refinement(
            sheet_id=sheet_id, sheet_name=ulr_sheet_name
        )

        df_merge1 = df_basket.merge(df_ulr, on=["tray", "egg_number"], how="left")
        df_merge1 = update_unhatched_label(df_merge1)
        df_merge2 = df_main.merge(
            df_merge1,
            on=["tray", "egg_number"],
            how="left",
            suffixes=("", "_from_baskettable"),
        )
        dftmp = filter_and_check_merged_table(df_merge2)
        dfout = convert_to_pipeline_format(dftmp)
        print("Output table to be used in the prediction pipeline:")
        print(dfout)
        save_pth = f"core/constants/batch{batch}_labels.csv"
        print(f"Saving to {save_pth}")
        dfout.to_csv(save_pth, index=False)

    else:
        raise ValueError(
            f"Batch {batch} is not supported. Please check the batch number."
        )
