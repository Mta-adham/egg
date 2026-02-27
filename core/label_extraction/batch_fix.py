import pandas as pd

from core.label_extraction.sheets.extract_results import ExtractResultSheet


class BatchFixRouter:
    def __init__(self, batch: int):
        self.batch = batch

    def fix(self, df_sexed: pd.DataFrame) -> pd.DataFrame:
        """

        Args:
            df_sexed: (pd.DataFrame)
                The output of SexLabelConverter

        Returns:
            pd.DataFrame:
                The fixed dataframe after applying batch-specific rules
        """
        if self.batch == 89:
            return self._fix_b89(df_sexed)
        elif self.batch in [42, 43, 44]:
            return self._fix_b42_b43_b44(df_sexed)
        else:
            return df_sexed.copy()

    def _fix_b89(self, df_sexed: pd.DataFrame) -> pd.DataFrame:
        df_work = df_sexed.copy()

        # Annotate bad labels + mask away the sexes
        # we don't use these labels at all!
        bad_mask = df_work["group"].isin([69, 70])
        df_work.loc[bad_mask, "sex_annotation"] = (
            df_work.loc[bad_mask, "sex_annotation"] + ",likely_wrong"
        )  # type: ignore
        df_work.loc[bad_mask, "sex"] = "undefined"

        # Annotate low confidence labels, but we don't mask them
        # These labels can be used after we confirm their confidence level from analysis
        low_confidence_mask1 = df_work["tray_id"].isin([215, 104, 224, 52, 426])
        low_confidence_mask2 = (
            (df_work["tray_id"] == 136)
            & (df_work["egg_number"] >= 1)
            & (df_work["egg_number"] <= 113)
        )
        low_confidence_mask3 = (
            (df_work["tray_id"] == 163)
            & (df_work["egg_number"] >= 132)
            & (df_work["egg_number"] <= 149)
        )
        low_confidence_mask = (
            low_confidence_mask1 | low_confidence_mask2 | low_confidence_mask3
        )
        df_work.loc[low_confidence_mask, "sex_annotation"] = (
            df_work.loc[low_confidence_mask, "sex_annotation"] + ",low_confidence"
        )  # type: ignore

        return df_work

    def _fix_b42_b43_b44(self, df_sexed: pd.DataFrame) -> pd.DataFrame:
        df_work = df_sexed.copy()
        df_er = ExtractResultSheet(batch=self.batch).get_table()
        egg_ids_list = df_er[df_er["unfertilized_state"].isin(["clear", "expired"])][
            "egg_id"
        ].to_list()
        df_work.loc[df_work["egg_id"].isin(egg_ids_list), "sex"] = "unfert"

        for col_val in ["clear", "expired"]:
            egg_ids_list = df_er.loc[
                df_er["unfertilized_state"] == col_val, "egg_id"
            ].to_list()

            df_work.loc[df_work["egg_id"].isin(egg_ids_list), "sex_annotation"] = (
                col_val
            )

        return df_work
