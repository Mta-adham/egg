from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from numpy.typing import NDArray
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes


def plot_calibration_curve(
    y_true: NDArray[np.bool_], y_prob: NDArray[np.float64], ax=None
) -> tuple[Figure, Axes]:
    # Compute calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=10
    )

    # Create calibration plot
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # Plot calibration curve
    ax.plot(
        mean_predicted_value,
        fraction_of_positives,
        "s-",
        label="Model",
        marker="o",
        markersize=6,
    )

    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    brier_score = brier_score_loss(y_true, y_prob)

    # Formatting
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Curve (Brier Score: {brier_score:.4f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if ax is None:
        fig.tight_layout()
        return ax.figure, ax
    else:
        return ax.figure, ax
