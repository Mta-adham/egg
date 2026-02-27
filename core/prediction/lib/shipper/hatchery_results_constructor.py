import pandas as pd
from numpy.typing import NDArray

from ....constants import ROW_COLUMN_MAP
from ....utils.wrangling import split_egg_id_to_infos
from .src import generate_predicted_sex_column


class HatcheryResultsConstructor:
    def __init__(self):
        self._hatchery_results = None

    def construct(
        self, egg_ids_all: NDArray, trolley: NDArray, inference_results: pd.DataFrame
    ):
        inference_results2 = generate_predicted_sex_column(inference_results)

        df = pd.DataFrame({"egg_id": egg_ids_all, "trolley": trolley})
        df = df.merge(inference_results2, on="egg_id", how="left")
        df["no_classification"] = df["unfert_probability"].isna()

        df[["batch", "tray", "row", "column"]] = (
            df["egg_id"].apply(split_egg_id_to_infos).apply(pd.Series)
        )

        df = df.merge(ROW_COLUMN_MAP, on=["row", "column"], how="left")
        df = df.sort_values(by=["tray", "row", "column"], ascending=[True, True, False])

        self._hatchery_results = df

        return self._hatchery_results

    @property
    def hatchery_results(self) -> pd.DataFrame:
        if self._hatchery_results is None:
            raise ValueError("Hatchery results have not been constructed yet.")
        return self._hatchery_results
