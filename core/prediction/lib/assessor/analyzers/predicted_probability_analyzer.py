import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .base import BaseAnalyzer

logger = logging.getLogger(__name__)


def prediction_entropy(y_prob: NDArray, normalize: bool = True) -> float:
    """
    Compute the mean predictive entropy for binary probabilities.

    Parameters
    ----------
    y_prob : NDArray
        1D array of predicted probabilities for the positive class (values in [0,1]).
    normalize : bool, default=True
        If True, normalize entropy to [0,1] by dividing by log(2).

    Returns
    -------
    float
        Mean predictive entropy (higher = more uncertainty).
    """
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1 - eps)  # avoid log(0)
    entropy = -(y_prob * np.log(y_prob) + (1 - y_prob) * np.log(1 - y_prob))
    mean_entropy = np.mean(entropy)

    if normalize:
        mean_entropy /= np.log(2)  # normalize to [0,1]

    return mean_entropy.item()


class PredictedProbabilityAnalyzer(BaseAnalyzer):
    """Analyzer that separates computation and plotting of predicted probabilities."""

    def __init__(self, y_prob: NDArray[np.float64]):
        super().__init__("predicted_probability")
        self.y_prob = y_prob

    def compute(self):
        """
        Compute summary statistics for predicted probabilities.
        Returns the same statistics as computed in plot_predicted_probabilities_histogram.
        """
        E_f = np.sum(self.y_prob)
        E_m = np.sum(1 - self.y_prob)
        E_total = E_f + E_m  # The same as len(y_prob), but do it for clarity
        E_F_proportion = E_f / E_total if E_total > 0 else np.float64(0.0)
        entropy = prediction_entropy(self.y_prob)

        self.results = {
            "E_female": E_f.item(),
            "E_male": E_m.item(),
            "E_total": E_total.item(),
            "E_female_proportion": E_F_proportion.item(),
            "mean_probability": np.mean(self.y_prob).item(),
            "std_probability": np.std(self.y_prob).item(),
            "entropy": entropy,
        }

        msg = f"E[Female]={E_f:0.2f}, E[Male]={E_m:0.2f}, E[Female]/Total={E_f:0.2f}/{int(E_total)}={E_F_proportion:0.2f}, Entropy={entropy:0.3g}"
        logger.debug("Predicted probability distribution: " + msg)

    def plot(
        self, ax: Axes | None = None, y_true: NDArray[np.bool_] | None = None
    ) -> tuple[Figure, Axes]:
        """
        Plot the predicted probabilities histogram.
        Implements the same logic as plot_predicted_probabilities_histogram.
        """
        # Ensure stats are computed
        self._check_results_not_empty()

        # Create figure and axes if not provided
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        else:
            fig = ax.figure

        # Plot histogram based on whether true labels are available
        if y_true is not None:
            ax.hist(
                self.y_prob[y_true],
                bins=50,
                density=True,
                alpha=0.5,
                color="red",
                label="F",
                histtype="bar",
            )
            ax.hist(
                self.y_prob[~y_true],
                bins=50,
                density=True,
                alpha=0.5,
                color="green",
                label="M",
                histtype="bar",
            )
            ax.legend()
        else:
            ax.hist(
                self.y_prob,
                bins=50,
                density=True,
                alpha=0.5,
                color="blue",
                histtype="bar",
            )

        # Set labels and title
        ax.set_xlabel("Probability")
        ax.set_ylabel("Density")

        # Use computed stats for title (stats guaranteed to be not None after compute())
        E_f = self.results["E_female"]
        E_m = self.results["E_male"]
        E_total = self.results["E_total"]
        E_F_proportion = self.results["E_female_proportion"]
        entropy = self.results["entropy"]

        msg = f"E[Female]={E_f:0.2f}, E[Male]={E_m:0.2f}, E[Female]/Total={E_f:0.2f}/{int(E_total)}={E_F_proportion:0.2f}, Entropy={entropy:0.3g}"
        ax.set_title(msg)
        return fig, ax  # type: ignore
