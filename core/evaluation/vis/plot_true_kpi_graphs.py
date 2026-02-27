from .. import KPI
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from numpy.typing import NDArray
import logging

logger = logging.getLogger(__name__)


class TrueKPIAnalyzer:
    """Analyzer that separates computation and plotting of KPI using simulated data."""

    def __init__(
        self, y_prob: NDArray[np.float64], total_N: int, dthreshold: float = 0.01
    ):
        self.y_prob = y_prob
        self.total_N = total_N
        self.data_N = len(y_prob)
        self.dthreshold = dthreshold
        self.results = {}

    def compute(self, y_true: NDArray[np.bool_]):
        if np.isnan(self.y_prob).any():
            raise ValueError("y_prob contains NaN values.")
        kpidf = KPI.calculate_KPI_by_prediction_threshold(
            self.y_prob,
            y_true,
            total_N=self.total_N,
            dthresh=self.dthreshold,
        )
        self.results["kpidf"] = kpidf
        self.results["kpi_dict"] = KPI.calculate_KPI_delta(
            kpidf, eggfratio1=4, eggfratio2=3.5, hatched_m_frac=0.12
        )

        logger.debug(
            f"Computed True KPI for {self.data_N} eggs out of {self.total_N} total"
        )

    def plot(self, ax: Axes | None = None) -> tuple[Figure, Axes]:
        """
        Plot KPI using simulated data.
        Implements the same logic as plot_KPI_using_simulated_data.
        """
        kpidf = self.results["kpidf"]
        kpi_dict = self.results["kpi_dict"]

        # Create figure and axes if not provided
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        else:
            fig = ax.figure

        # Plot the KPIs using the existing KPI plotting function
        ax, axtwin = KPI.plot_industry_KPI(
            kpidf=kpidf,
            kpi_dict=kpi_dict,
            ax=ax,
            axtwin=None,
            # color_set=fake_color_set,
        )

        # Extract KPI metrics for title
        mid_acc = kpi_dict["mid_acc"]
        mid_thresh = kpi_dict["mid_thresh"]
        acc_at_05 = kpi_dict["acc_at_0.5"]

        # Create comprehensive title
        kpi_plot_title = "KPI by prediction threshold using True labels.\n"
        kpi_plot_title += f"Total_sexed_eggs/Total_measured_eggs={self.data_N}/{self.total_N}. Denominator={self.total_N}\n"
        kpi_plot_title += f"At Threshold={mid_thresh:0.2f}: EggFemaleRatio={kpi_dict['mid_egg_female_ratio']:0.2f}, HatchedMalePercent={kpi_dict['mid_hatched_male_percent']:0.2%}, Acc = {mid_acc:0.2%}\n"
        kpi_plot_title += f"At Threshold=0.50, ACC={acc_at_05:0.2%}"
        ax.set_title(kpi_plot_title)

        return fig, ax  # type: ignore


def plot_true_kpi_graphs(
    y_prob: NDArray[np.float64], y_true: NDArray[np.bool_], total_N: int, ax=None
) -> tuple[Figure, Axes, TrueKPIAnalyzer]:
    """
    Plot KPI using true labels.
    This function separates computation and plotting of KPI using simulated data.
    """
    analyzer = TrueKPIAnalyzer(y_prob, total_N)
    analyzer.compute(y_true)
    fig, ax = analyzer.plot(ax=ax)
    return fig, ax, analyzer
