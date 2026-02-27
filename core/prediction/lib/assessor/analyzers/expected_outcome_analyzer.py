import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from numpy.typing import NDArray

from .base import BaseAnalyzer

logger = logging.getLogger(__name__)


def plot_computed_expected_outcome_per_threshold(
    df_Eoutcome: pd.DataFrame,
    N_sexed_eggs: int | None,
    ax: Axes | None = None,
    expected_hatched: bool = False,
) -> tuple[Figure, Axes]:
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    else:
        fig = ax.figure

    # Plot configuration
    color1 = "k"
    color2 = "m"
    color3_actual_n_female = "cyan"

    if expected_hatched:
        EF_column = "expected_female_90%"
        EF_label = r"Expected number of female chicks (90% hatched)"
    else:
        EF_column = "expected_female"
        EF_label = "Expected number of female chicks"

    # Plot the main lines
    ax.plot(
        df_Eoutcome["thresh"],
        df_Eoutcome["N_kept"],
        label="Number of eggs kept",
        linewidth=1,
        color=color1,
    )

    ax.plot(
        df_Eoutcome["thresh"],
        df_Eoutcome[EF_column],
        label=EF_label,
        linewidth=1,
        color=color2,
    )

    # Add confidence band for sampling noise
    ax.fill_between(
        df_Eoutcome["thresh"],
        df_Eoutcome[EF_column] - df_Eoutcome["std_female"],
        df_Eoutcome[EF_column] + df_Eoutcome["std_female"],
        alpha=0.3,
        label="Sampling Noise",
        color=color2,
    )

    if "actual_N_female" in df_Eoutcome.columns:
        ax.plot(
            df_Eoutcome["thresh"],
            df_Eoutcome["actual_N_female"],
            label="Actual number of female chicks",
            linewidth=1,
            color=color3_actual_n_female,
        )

    # Configure axes
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_minor_locator(MultipleLocator(100))
    ax.grid(which="major", axis="both", linestyle="-", linewidth=0.75)
    ax.grid(which="minor", axis="both", linestyle=":", linewidth=0.5)

    # Set labels and title
    ax.set_xlabel("Prediction probability threshold")
    ax.set_ylabel("Number of eggs or chicks")
    ax.set_title(f"Expected outcome per threshold (Total sexed eggs = {N_sexed_eggs})")

    # Add legend
    ax.legend()
    return fig, ax  # type: ignore


class ExpectedOutcomeAnalyzer(BaseAnalyzer):
    """Analyzer that separates computation and plotting of expected outcomes per threshold."""

    def __init__(
        self, y_prob: NDArray[np.float64], y_true: NDArray[np.bool_] | None = None
    ):
        """

        Args:
            y_prob: Array of prediction probabilities for the positive class. Assuming no missing values.
            y_true: Array of true binary labels (False or True) for the samples. Can be None if label is not available.


        """
        super().__init__("expected_outcome")
        self.y_prob = y_prob
        self.y_true = y_true
        self.results = {}
        self.N_sexed_eggs = None

    def compute(self):
        """
        Compute the expected outcome per prediction probability threshold.
        Implements the same logic as compute_expected_outcome_per_threshold.
        """
        # Validate input data
        if np.isnan(self.y_prob).any():
            raise ValueError("y_prob contains NaN values")
        if self.y_true is not None:
            if np.isnan(self.y_true).any():
                raise ValueError("y_true contains NaN values")

        self.N_sexed_eggs = self.y_prob.shape[0]
        res_list = []

        # Compute expected outcome for each threshold
        for thresh in np.arange(0, 1.0, 0.01):
            y_pred = (self.y_prob >= thresh).astype(bool)
            N_kept = np.sum(y_pred)
            expected_N_female = np.sum(self.y_prob[y_pred])
            var_N_female = np.sum(self.y_prob[y_pred] * (1 - self.y_prob[y_pred]))
            std_N_female = np.sqrt(var_N_female)
            predicted_N_female = np.sum(y_pred)

            res_dict = {
                "thresh": thresh,
                "N_kept": N_kept,
                "predicted_N_female": predicted_N_female,
                "expected_female": expected_N_female,
                "std_female": std_N_female,
            }

            # Add actual female count if true labels are available
            if self.y_true is not None:
                actual_N_female = np.sum(self.y_true[y_pred])
                res_dict["actual_N_female"] = actual_N_female

            res_list.append(res_dict)
        df_Eoutcome = pd.DataFrame(res_list)
        df_Eoutcome["expected_female_90%"] = df_Eoutcome["expected_female"] * 0.9

        self.results = {"df_Eoutcome": df_Eoutcome}

        logger.debug(
            f"Computed expected outcomes for {self.N_sexed_eggs} sexed eggs across {len(res_list)} thresholds"
        )

    def plot(
        self, ax: Axes | None = None, expected_hatched: bool = False
    ) -> tuple[Figure, Axes]:
        """
        Plot the expected outcome per prediction probability threshold.
        Implements the same logic as plot_expected_outcome_per_threshold.
        """
        # Ensure results are computed
        if not self.results:
            self.compute()

        # Create figure and axes if not provided
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        else:
            fig = ax.figure

        # Results guaranteed to be not None after compute()
        if not self.results:
            raise RuntimeError("Results have not been computed yet.")
        df_Eoutcome = self.results["df_Eoutcome"]

        fig, ax = plot_computed_expected_outcome_per_threshold(
            df_Eoutcome, self.N_sexed_eggs, ax=ax, expected_hatched=expected_hatched
        )

        return fig, ax  # type: ignore
