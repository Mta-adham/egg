import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .....evaluation import KPI
from .base import BaseAnalyzer

logger = logging.getLogger(__name__)


def plot_simulated_KPIs(
    mean_kpidf: pd.DataFrame,
    std_kpidf: pd.DataFrame,
    kpi_dict: dict,
    N_sexed_eggs: int,
    total_N: int,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot KPI using simulated data.
    Implements the same logic as plot_KPI_using_simulated_data.
    """

    # Define color set
    fake_color_set = {
        "color1": "darkgreen",  # blue
        "shade_alpha1": 0.1,
        "tick_color1": "darkgreen",
        "color2": "m",  # orange
        "shade_alpha2": 0.2,
        "color3": "m",  # green
    }

    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    else:
        fig = ax.figure

    # Plot the KPIs using the existing KPI plotting function
    ax, axtwin = KPI.plot_industry_KPI(
        kpidf=mean_kpidf,
        kpi_dict=kpi_dict,
        ax=ax,
        axtwin=None,
        color_set=fake_color_set,
    )

    # Add confidence bands for sampling noise
    ax.fill_between(
        mean_kpidf["threshold"],
        mean_kpidf["hatched_male_percent"] - std_kpidf["hatched_male_percent"],
        mean_kpidf["hatched_male_percent"] + std_kpidf["hatched_male_percent"],
        alpha=0.5,
        color=fake_color_set["color1"],
    )
    axtwin.fill_between(
        mean_kpidf["threshold"],
        mean_kpidf["egg_female_ratio"] - std_kpidf["egg_female_ratio"],
        mean_kpidf["egg_female_ratio"] + std_kpidf["egg_female_ratio"],
        alpha=0.5,
        color=fake_color_set["color2"],
    )

    # Extract KPI metrics for title
    mid_acc = kpi_dict["mid_acc"]
    mid_thresh = kpi_dict["mid_thresh"]
    acc_at_05 = kpi_dict["acc_at_0.5"]

    # Create comprehensive title
    kpi_plot_title = "KPI by prediction threshold using SIMULATED labels. Sampling noises as shaded areas.\n"
    kpi_plot_title += f"Total_sexed_eggs/Total_measured_eggs={N_sexed_eggs}/{total_N}. Denominator={total_N}\n"
    kpi_plot_title += f"At Threshold={mid_thresh:0.2f}: EggFemaleRatio={kpi_dict['mid_egg_female_ratio']:0.2f}, HatchedMalePercent={kpi_dict['mid_hatched_male_percent']:0.2f}, Acc = {mid_acc:0.2f}\n"
    kpi_plot_title += f"At Threshold=0.50, ACC={acc_at_05:0.2f}"
    ax.set_title(kpi_plot_title)

    return fig, ax  # type: ignore


class SimulatedKPIAnalyzer(BaseAnalyzer):
    """Analyzer that separates computation and plotting of KPI using simulated data."""

    def __init__(
        self, y_prob: NDArray[np.float64], total_N: int, dthreshold: float = 0.01
    ):
        super().__init__("simulated_kpi")
        self.y_prob = y_prob
        self.total_N = total_N
        self.data_N = len(y_prob)
        self.dthreshold = dthreshold

    def compute(self, N_samples: int = 100):
        """
        Compute Key Performance Indicators (KPI) using simulated data.
        Implements the same logic as compute_KPI_using_simulated_data.
        """
        assert not np.isnan(self.y_prob).any()

        # Sample boolean outcomes from Bernoulli probabilities in y_prob
        np.random.seed(0)
        y_true_simulated_all = np.random.binomial(
            1, self.y_prob, size=(N_samples, self.y_prob.shape[0])
        ).astype(bool)
        all_kpidf_list = []
        for y_true_simulated in y_true_simulated_all:
            kpidf = KPI.calculate_KPI_by_prediction_threshold(
                self.y_prob,
                y_true_simulated,
                total_N=self.total_N,
                dthresh=self.dthreshold,
            )
            all_kpidf_list.append(kpidf)

        # Explicit check to help Pylance understand the list is not empty
        if not all_kpidf_list:
            raise ValueError("No KPI data frames were generated")

        all_kpidf: pd.DataFrame = pd.concat(all_kpidf_list, ignore_index=True)  # type: ignore
        mean_kpidf: pd.DataFrame = all_kpidf.groupby("threshold").mean().reset_index()  # type: ignore
        std_kpidf: pd.DataFrame = all_kpidf.groupby("threshold").std().reset_index()  # type: ignore
        self.results["mean_kpidf"] = mean_kpidf
        self.results["std_kpidf"] = std_kpidf
        self.results["kpi_dict"] = KPI.calculate_KPI_delta(
            mean_kpidf, eggfratio1=4, eggfratio2=3.5, hatched_m_frac=0.12
        )

        logger.debug(
            f"Computed KPI using {N_samples} simulated samples for {self.data_N} eggs out of {self.total_N} total"
        )

    def plot(self, ax: Axes | None = None) -> tuple[Figure, Axes]:
        """
        Plot KPI using simulated data.
        Implements the same logic as plot_KPI_using_simulated_data.
        """
        # Ensure results are computed
        if ("mean_kpidf" not in self.results) or ("std_kpidf" not in self.results):
            self.compute()
        mean_kpidf = self.results["mean_kpidf"]
        std_kpidf = self.results["std_kpidf"]
        kpi_dict = self.results["kpi_dict"]

        fig, ax = plot_simulated_KPIs(
            mean_kpidf, std_kpidf, kpi_dict, self.data_N, self.total_N, ax=ax
        )
        return fig, ax  # type: ignore
