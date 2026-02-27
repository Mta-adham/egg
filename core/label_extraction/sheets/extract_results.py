import logging

from ...utils.wrangling import concat_egg_id
from .. import google
from ..constants import sexing_google_sheet_infos
from . import transform

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

comment_map = {"clear egg": "clear"}

columns_map = {
    "tray #": "tray_id",
    "ei #": "egg_number",
    "egg #": "egg_number",
}


class ExtractResultSheet:
    def __init__(self, batch: int):
        self.batch = batch
        self.sheet_id = sexing_google_sheet_infos[batch]["sheet_id"]
        self.sheet_name = sexing_google_sheet_infos[batch]["extract_results_sheet_name"]
        self.gss = google.GoogleSpreadSheet()

    def get_table(self):
        assume_fertile = True if self.batch in [42, 43, 44] else False

        df = self.gss.get_worksheet_data(self.sheet_name, self.sheet_id, header=0)
        df = self._general_normalize(df)
        no_tray_mask = df["tray_id"].isna() | (df["tray_id"] == "")

        logger.debug(
            f"{self.__class__.__name__}: Dropping {no_tray_mask.sum()} rows with NaN tray_id."
        )
        df = df[~no_tray_mask]

        self._general_check(df)

        # Get unfertilized state
        if assume_fertile:
            df["unfertilized_state"] = "fertile"
        else:
            df["unfertilized_state"] = "unknown"
        df.loc[df["comments"].eq("clear"), "unfertilized_state"] = "clear"
        df.loc[df["comments"].eq("expired"), "unfertilized_state"] = "expired"
        if "others" in df.columns:
            df.loc[df["others"].eq("crashed"), "unfertilized_state"] = "unusable"
        logger.debug(
            f"{self.__class__.__name__}: Batch {self.batch} unfertilized states:\n{df['unfertilized_state'].value_counts(dropna=False)}"
        )
        return df

    def _general_normalize(self, df):
        df = transform.merge_empty_columns(df)
        df = transform.lower_and_strip_column_names(df)
        df = transform.column_rename(df, columns_map)
        if "others" in df.columns:
            df = transform.lower_and_strip_column_values(df, "others")

        df = transform.lower_and_strip_column_values(df, "comments")
        df = transform.column_value_remap(df, "comments", comment_map)
        df["batch"] = self.batch
        df["egg_id"] = concat_egg_id(df)
        return df

    def _general_check(self, df):
        dup_mask = df["egg_id"].duplicated(keep="last")
        N_duplicates = dup_mask.sum()
        if N_duplicates > 0:
            dup_egg_ids = df.loc[dup_mask, "egg_id"].unique().tolist()
            logger.error(
                f"{self.__class__.__name__}: Batch {self.batch} has {N_duplicates} duplicate egg IDs in extract results sheet: {dup_egg_ids}"
            )

        assert N_duplicates == 0
