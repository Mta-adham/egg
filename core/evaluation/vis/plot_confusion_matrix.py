from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from numpy.typing import NDArray
import numpy as np
from matplotlib.figure import Figure
from matplotlib.axes import Axes


def plot_confusion_matrix(
    y_true: NDArray[np.bool_], y_pred: NDArray[np.bool_], ax=None
) -> tuple[NDArray[np.int_], tuple[Figure, Axes]]:
    cm = confusion_matrix(y_true, y_pred)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Males", "Predicted Females"],
        yticklabels=["Actual Males", "Actual Females"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

    return cm, (fig, ax)
