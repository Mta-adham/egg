import pandas as pd
from numpy.typing import NDArray


class InferenceResultsConstructor:
    def __init__(self):
        self._inference_results = None

    def construct(
        self,
        egg_ids_unfert: NDArray,
        unfert_pred: NDArray,
        unfert_probability: NDArray | None,
        egg_ids_sex: NDArray,
        female_probability: NDArray,
    ):
        unfert_result_table = self.construct_unfert_table(
            egg_ids=egg_ids_unfert,
            unfert_pred=unfert_pred,
            unfert_probability=unfert_probability,
        )

        sex_result_table = self.construct_sex_table(
            egg_ids=egg_ids_sex,
            female_probability=female_probability,
        )

        self._inference_results = unfert_result_table.merge(
            sex_result_table, on="egg_id", how="left"
        )
        return self._inference_results

    def construct_unfert_table(
        self,
        egg_ids: NDArray,
        unfert_pred: NDArray,
        unfert_probability: NDArray | None = None,
    ):
        if unfert_probability is None:
            unfert_probability = unfert_pred.astype(float)

        unfert_result_table = pd.DataFrame(
            {
                "egg_id": egg_ids,
                "unfert_outcome": unfert_pred,
                "unfert_probability": unfert_probability,
            }
        )
        return unfert_result_table

    def construct_sex_table(self, egg_ids: NDArray, female_probability: NDArray):
        sex_result_table = pd.DataFrame(
            {
                "egg_id": egg_ids,
                "female_probability": female_probability,
                "female_outcome": female_probability > 0.5,
            }
        )
        return sex_result_table

    @property
    def inference_results(self):
        if self._inference_results is None:
            raise ValueError(
                "Inference results have not been constructed yet. Please call .construct() first."
            )
        return self._inference_results
