import pandas as pd

from ...utils.wrangling import concat_egg_id
from .. import google
from ..constants import sexing_google_sheet_infos
from . import transform

columns_map = {
    "tray #": "tray_id",
    "egg #": "egg_number",
    "sex": "sex_annotation",
}


class MergedResults:
    def __init__(self, batch: int):
        self.batch = batch
        self.sheet_id = sexing_google_sheet_infos[batch]["sheet_id"]
        self.sheet_name = sexing_google_sheet_infos[batch]["merged_results_sheet_name"]
        self.gss = google.GoogleSpreadSheet()

    def get_table(self) -> pd.DataFrame:
        return self._get_table()

    def _get_table(self):
        df = self.gss.get_worksheet_data(self.sheet_name, self.sheet_id, header=0)
        df = self._general_normalize(df)
        self._general_check(df)
        df = self._convert_dtypes(df)
        return df

    def _general_normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if "" in df.columns:
            df = df.drop(columns=[""])
        df = transform.lower_and_strip_column_names(df)
        df = transform.column_rename(df, columns_map)
        df["batch"] = self.batch
        df["egg_id"] = concat_egg_id(df)
        return df

    def _general_check(self, df: pd.DataFrame):
        N_duplicates = df["egg_id"].duplicated(keep="last").sum()
        assert N_duplicates == 0

    def _convert_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        dtypes_map = {
            "egg_id": str,
            "batch": "Int64",
            "tray_id": "Int64",
            "row": "Int64",
            "column": "Int64",
            "egg_number": "Int64",
            "trolley": "Int64",
            "level": "Int64",
            "sex_annotation": str,
        }
        if "group" in df.columns:
            dtypes_map["group"] = "Int64"

        existing_dtypes = {
            col: dtype for col, dtype in dtypes_map.items() if col in df.columns
        }

        df = df.astype(
            existing_dtypes,
        )
        return df
