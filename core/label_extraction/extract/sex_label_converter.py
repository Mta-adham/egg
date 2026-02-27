import pandas as pd
import logging
from typing import Any

logger = logging.getLogger(__name__)


class SexLabelConverter:
    """

    Input: "sex_annotation" column. Labels annotated by the hatchery workers.

    Output: "sex" column. Modified labels used in the model training.

    Logics are customized for each batch.

    """

    def __init__(self, batch: int, input_table: pd.DataFrame):
        self.batch = batch
        self.batches_with_real_unfert = [31, 32, 33]
        self.input_table = input_table

    def _basic_check(self, df: pd.DataFrame):
        if (df["tray_id"].isna().any()) or (df["egg_id"].isna().any()):
            raise ValueError("Some tray_id or egg_id is NaN")

    def _convert_column_value(
        self,
        col1: str,
        val1: Any,
        df1: pd.DataFrame,
        col2: str,
        val2: Any,
        df2: pd.DataFrame,
    ):
        mask = df1[col1].eq(val1)
        df2.loc[mask, col2] = val2
        logger.debug(
            f"Converted {mask.sum()} '{val1}' labels in column '{col1}' to '{val2}' in column '{col2}'."
        )

    def _count_sex_labels(self, df: pd.DataFrame, sex_label_col: str = "sex"):
        counts = df[sex_label_col].value_counts(dropna=False).to_string()
        logger.debug("Sex label counts:\n" + counts)

    def _create_sex_columns(self, df: pd.DataFrame) -> None:
        df["sex"] = df["sex_annotation"].copy()

    def _check_outcome(self, df: pd.DataFrame):
        unique_values = set(pd.unique(df["sex"]))
        expected_values = {"m", "f", "undefined", "unfert"}
        if not unique_values.issubset(expected_values):
            raise ValueError(
                f"Unexpected values in 'sex' column: {unique_values - expected_values}"
            )
        else:
            logger.debug(
                f"All values in 'sex' column are as expected {expected_values}."
            )

    def convert(self, real_unfert: bool = False) -> pd.DataFrame:
        output_table = self.input_table.copy()
        self._count_sex_labels(self.input_table, sex_label_col="sex_annotation")
        self._basic_check(self.input_table)
        self._create_sex_columns(output_table)
        if not real_unfert:
            self._convert_sex_label_column(output_table)
        self._convert_sex_column(output_table, real_unfert)
        self._count_sex_labels(output_table, sex_label_col="sex")
        self._check_outcome(output_table)
        return output_table

    def _convert_sex_label_column(self, output_table: pd.DataFrame) -> None:
        if self.batch not in self.batches_with_real_unfert:
            self._convert_column_value(
                "sex_annotation",
                "u",
                self.input_table,
                "sex_annotation",
                "predicted_u",
                output_table,
            )

    def _convert_sex_column(
        self, output_table: pd.DataFrame, real_unfert: bool = False
    ) -> None:
        self._convert_column_value(
            "sex_annotation", "!m", self.input_table, "sex", "m", output_table
        )
        self._convert_column_value(
            "sex_annotation", "!f", self.input_table, "sex", "f", output_table
        )

        for val in ["-", "!?", "?", "x", "", "xe", "xl", "i", "c"]:
            self._convert_column_value(
                "sex_annotation",
                val,
                self.input_table,
                "sex",
                "undefined",
                output_table,
            )
        target_val = "unfert" if real_unfert else "undefined"
        self._convert_column_value(
            "sex_annotation", "u", self.input_table, "sex", target_val, output_table
        )
