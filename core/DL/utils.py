import torch
from numpy.typing import NDArray
import pandas as pd
from tensorboard.backend.event_processing import event_accumulator
from typing import Literal
from pathlib import Path


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_metrics(
    y_hat: torch.Tensor | NDArray, y: torch.Tensor | NDArray, array_type: str = "torch"
) -> tuple[float, float, float, float, float]:
    """
    Computes weighted F1 score, accuracy, precision, and recall for binary classification.
    Args:
        y_hat: (N,) probabilities after sigmoid (not logits)
        y: (N,) ground truth labels [0.0, 1.0]
        array_type: "numpy" or "torch"
    Returns:
        weighted_f1: float
        accuracy: float
        precision: float
        recall: float
    """

    if array_type == "numpy":
        y_pred = y_hat > 0.5
        y_true = y
    elif array_type == "torch":
        y_pred = (y_hat > 0.5).float()  # type: ignore
        y_true = y.float()  # type: ignore
    else:
        raise ValueError(f"Unsupported array_type: {array_type}")

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    precision = (tp / (tp + fp)).item() if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)).item() if (tp + fn) > 0 else 0.0
    accuracy = (
        ((tp + tn) / (tp + tn + fp + fn)).item() if (tp + tn + fp + fn) > 0 else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Calculate pos_weight automatically
    support_pos = (y_true == 1).sum().item()
    support_neg = (y_true == 0).sum().item()
    pos_weight = (support_neg / support_pos) if support_pos > 0 else 1.0
    total = support_pos * pos_weight + support_neg

    weighted_f1 = (
        (f1 * support_pos * pos_weight + f1 * support_neg) / total if total > 0 else 0.0
    )
    E_pos = (y_hat.sum() / len(y_true)).item()
    return (
        weighted_f1,
        accuracy,
        precision,
        recall,
        E_pos,
    )


class TensorboardLogLoader:
    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.event_path = self._find_event_file()
        self.ea = event_accumulator.EventAccumulator(str(self.event_path))
        self.ea.Reload()

    def _find_event_file(self) -> str:
        event_files = list(self.log_dir.glob("events.out.tfevents.*"))
        assert len(event_files) == 1, (
            f"Expected one event file, found {len(event_files)}"
        )
        return event_files[0]

    def list_metrics(self) -> list[str]:
        """Return a list of all available scalar metrics."""
        return self.ea.Tags().get("scalars", [])

    def get_metric_df(self, metric: str) -> pd.DataFrame:
        """Return a DataFrame with step and value for the given metric."""
        events = self.ea.Scalars(metric)
        return pd.DataFrame([{"step": e.step, "value": e.value} for e in events])

    def get_all_metrics(self, return_df: bool = False) -> dict[str, pd.DataFrame]:
        """Return a dict of DataFrames for all scalar metrics."""
        metrics = self.list_metrics()
        if return_df:
            df_list = []
            for m in metrics:
                df = self.get_metric_df(m)
                df["metric"] = m
                df_list.append(df)
            df_metrics_all = pd.concat(df_list, ignore_index=True)
            return df_metrics_all
        else:
            return {m: self.get_metric_df(m) for m in metrics}

    def get_best_step(
        self,
        metric: str,
        mode: Literal["max", "min", "last"] = "max",
        df: pd.DataFrame | None = None,
    ) -> tuple[int, float] | None:
        """Return the step with the best (max or min) value for the given metric."""
        df = df if df is not None else self.get_metric_df(metric)
        if df.empty:
            return None
        if mode == "last":
            idx = len(df) - 1
        elif mode == "max":
            idx = df["value"].idxmax()
        elif mode == "min":
            idx = df["value"].idxmin()
        else:
            raise ValueError(f"Invalid mode: {mode}")

        return int(df.iloc[idx]["step"]), df.iloc[idx]["value"].item()
