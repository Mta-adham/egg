import logging

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def calculate_KPI_by_prediction_threshold(
    y_pred: NDArray, y: NDArray, total_N: int, dthresh: float = 0.002
) -> pd.DataFrame:
    """
    Calculate KPIs by prediction threshold.

    Parameters
    ----------
    y_pred : NDArray
        Shape = (N, ). dtype = float64. Predicted probability for each of the N eggs.
    y : NDArray
        Shape = (N, ). dtype = bool. Actual labels for each egg (1 for female, 0 for male).
    total_N : int
        Total number of ordered eggs.
    dthresh : float, optional
        Step size for threshold, by default 0.002.

    Returns
    -------
    pd.DataFrame
        DataFrame containing KPIs for each threshold.
    """

    threshs = np.arange(0, 1, dthresh)

    dict_list = []
    for thresh in threshs:
        pred_female = y_pred > thresh

        acc = np.mean(pred_female == y)

        # We assume that all predicted males are removed and only predicted females are allowed to hatch
        actual_hatched = y[pred_female]  # (N, ) boolean.

        # Total hatched eggs (non-removed eggs)
        actual_hatched_N = actual_hatched.shape[0]  # int

        # Number of hatched females
        hatched_females_N = np.sum(actual_hatched)  # int

        # Number of hatched males
        hatched_males_N = np.sum(np.logical_not(actual_hatched))  # int

        # (total number of ordered egg)-to-Female ratio
        egg_to_female_ratio = (
            total_N / (hatched_females_N * 0.9) if hatched_females_N != 0 else 0
        )  # float

        # Percentage of males among the hatched eggs (denominator)
        hatched_male_percent = (
            hatched_males_N / actual_hatched_N if actual_hatched_N != 0 else 0
        )  # float

        dict_list.append(
            {
                "threshold": thresh,
                "acc": acc,
                "egg_female_ratio": egg_to_female_ratio,
                "hatched_male_percent": hatched_male_percent,
                "actual_hatched_N": actual_hatched_N,
            }
        )
    kpidf = pd.DataFrame(dict_list)
    return kpidf


def calculate_KPI_delta(
    kpidf: pd.DataFrame,
    eggfratio1: float = 4.0,
    eggfratio2: float = 3.5,
    hatched_m_frac: float = 0.1,
) -> dict[str, float]:
    hatched_m_satisfied_mask = kpidf["hatched_male_percent"] < hatched_m_frac
    if hatched_m_satisfied_mask.any():
        hatched_m_frac_thresh_idx = (
            kpidf["hatched_male_percent"] < hatched_m_frac
        ).idxmax()
    else:
        hatched_m_frac_thresh_idx = len(kpidf) - 1

    eggfratio_thresh_idx1 = (kpidf["egg_female_ratio"] > eggfratio1).idxmax() - 1  # type: ignore
    eggfratio_thresh_idx2 = (kpidf["egg_female_ratio"] > eggfratio2).idxmax() - 1  # type: ignore

    hatched_m_frac_thresh = kpidf["threshold"].iloc[hatched_m_frac_thresh_idx]  # type: ignore
    eggfratio_thresh1 = kpidf["threshold"].iloc[eggfratio_thresh_idx1]
    eggfratio_thresh2 = kpidf["threshold"].iloc[eggfratio_thresh_idx2]

    delta1 = eggfratio_thresh1 - hatched_m_frac_thresh
    delta2 = eggfratio_thresh2 - hatched_m_frac_thresh

    mid_thresh = hatched_m_frac_thresh / 2 + eggfratio_thresh1 / 2
    mid_thresh_idn = np.argmin(np.square(kpidf["threshold"] - mid_thresh))
    mid_egg_female_ratio = kpidf.iloc[mid_thresh_idn]["egg_female_ratio"]
    mid_hatched_male_percent = kpidf.iloc[mid_thresh_idn]["hatched_male_percent"]
    mid_acc = kpidf.iloc[mid_thresh_idn]["acc"]
    half_thresh = 0.5
    half_thresh_idn = np.argmin(np.square(kpidf["threshold"] - half_thresh))
    half_acc = kpidf.iloc[half_thresh_idn]["acc"]

    kpi_dict = {
        "delta1": delta1,
        "delta2": delta2,
        "hatched_m_frac_thresh": hatched_m_frac_thresh,
        "eggfratio_thresh1": eggfratio_thresh1,
        "eggfratio_thresh2": eggfratio_thresh2,
        "eggfratio1": eggfratio1,
        "eggfratio2": eggfratio2,
        "hatched_m_frac": hatched_m_frac,
        "acc_at_0.5": half_acc,
        "mid_thresh": mid_thresh,
        "mid_egg_female_ratio": mid_egg_female_ratio,
        "mid_hatched_male_percent": mid_hatched_male_percent,
        "mid_acc": mid_acc,
    }

    return kpi_dict


def plot_industry_KPI(
    kpidf: pd.DataFrame,
    kpi_dict: dict[str, float],
    ax: Axes,
    axtwin: Axes | None = None,
    color_set: dict[str, str | float] | None = None,
) -> tuple[Axes, Axes]:
    hatched_m_frac_thresh = kpi_dict["hatched_m_frac_thresh"]
    eggfratio_thresh1 = kpi_dict["eggfratio_thresh1"]
    eggfratio1 = kpi_dict["eggfratio1"]
    eggfratio2 = kpi_dict["eggfratio2"]
    hatched_m_frac = kpi_dict["hatched_m_frac"]
    mid_thresh = kpi_dict["mid_thresh"]

    if color_set is None:
        color_set = {
            "color1": "dodgerblue",  # blue
            "shade_alpha1": 0.2,
            "tick_color1": "royalblue",
            "color2": "maroon",  # orange
            "shade_alpha2": 0.1,
            "color3": "firebrick",  # green
        }

    # # Hatched male percentage
    ax.plot(
        kpidf["threshold"],
        kpidf["hatched_male_percent"],
        c=color_set["color1"],
        label="Hatched male fraction",
    )
    ax.axhline(y=hatched_m_frac, color=color_set["color1"], linestyle="--")
    ax.fill_betweenx(
        [0, kpi_dict["hatched_m_frac"]],
        hatched_m_frac_thresh,
        1,
        color=color_set["color1"],
        alpha=color_set["shade_alpha1"],
    )

    ax.set_ylabel("Hatched male fraction", color=color_set["tick_color1"])
    ax.set_xlabel("Prediction threshold")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 0.5)
    ax.set_yticks(np.arange(0, 0.51, 0.05))
    ax.tick_params(axis="y", colors=color_set["tick_color1"])

    # # Egg-to-female ratio
    if axtwin is None:
        axtwin = ax.twinx()
    axtwin.plot(
        kpidf["threshold"],
        kpidf["egg_female_ratio"],
        c=color_set["color2"],
        label="Egg-female ratio",
    )
    axtwin.axhline(y=eggfratio1, color=color_set["color2"], linestyle="--")
    axtwin.fill_betweenx(
        [0, kpi_dict["eggfratio1"]],
        0,
        eggfratio_thresh1,
        color=color_set["color2"],
        alpha=color_set["shade_alpha2"],
    )

    axtwin.axhline(y=eggfratio2, color=color_set["color3"], linestyle="dotted")
    # If you want to plot another threshold. But it clutters the graph.
    # axtwin.axvspan(xmax = kpi_dict['eggfratio_thresh2'],  xmin= 0, color='purple', alpha=0.1)
    axtwin.legend(loc="upper right")
    axtwin.set_ylabel("Egg-female ratio", color=color_set["color2"])
    axtwin.set_yticks(np.arange(0, 10.1, 1))
    axtwin.tick_params(axis="y", colors=color_set["color2"])
    axtwin.set_ylim(0, 10)

    # Set grid lines
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.01))
    ax.set_xlim(-0.01, 1.01)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.01))
    ax.grid(which="major", axis="both", linestyle="-", linewidth=1)
    ax.grid(which="minor", axis="both", linestyle=":", linewidth=0.75)

    ax.axvline(mid_thresh, color="gray", linestyle="--", label="0.5")
    return ax, axtwin
