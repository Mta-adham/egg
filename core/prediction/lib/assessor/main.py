from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from ....utils import S3Path
from ....utils.io import push_fig
from .analyzers import (
    ExpectedOutcomeAnalyzer,
    PredictedProbabilityAnalyzer,
    SimulatedKPIAnalyzer,
)


class Assessor:
    def __init__(
        self,
        inference_results: pd.DataFrame,
        total_N: int,
    ):
        self.y_prob = self._convert_inference_results_to_y_prob(inference_results)
        self.predicted_probability_analyzer = PredictedProbabilityAnalyzer(self.y_prob)
        self.expected_outcome_analyzer = ExpectedOutcomeAnalyzer(self.y_prob)
        self.simulated_kpi_analyzer = SimulatedKPIAnalyzer(self.y_prob, total_N)
        self.results = {}

    def assess(
        self, plot: bool = False
    ) -> dict[str, tuple[dict[str, Any], Figure, Axes]]:
        self.predicted_probability_analyzer.compute()
        self.expected_outcome_analyzer.compute()
        self.simulated_kpi_analyzer.compute()

        analyzer_names = ["predicted_probability", "expected_outcome", "simulated_kpi"]
        analyzers = [
            self.predicted_probability_analyzer,
            self.expected_outcome_analyzer,
            self.simulated_kpi_analyzer,
        ]
        for analyzer_name, analyzer_instance in zip(analyzer_names, analyzers):
            result_each = analyzer_instance.results
            fig, ax = analyzer_instance.plot() if plot else (None, None)
            self.results[analyzer_name] = (result_each, fig, ax)
        return self.results

    def _convert_inference_results_to_y_prob(
        self, inference_results: pd.DataFrame
    ) -> NDArray[np.float64]:
        y_prob = inference_results[inference_results["female_probability"].notnull()][
            "female_probability"
        ].to_numpy()
        if np.isnan(y_prob).any():
            y_prob = np.nan_to_num(y_prob)
        return y_prob

    def push_figures_to_s3(self, s3_push_dir: S3Path, suffix: str):
        for key, val in self.results.items():
            push_fig(val[1], fn=f"{key}_{suffix}.png", push_dir=s3_push_dir)
