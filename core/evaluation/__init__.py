from .classification import report
from numpy.typing import NDArray
from typing import Dict, Tuple
import pandas as pd


def calculate_evaluation_metrics(
    y_pred_train: NDArray,
    y_train: NDArray,
    y_pred_test: NDArray,
    y_test: NDArray,
    return_dataframe: bool = False,
    **kwargs,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Evaluate the performance of the model on training and test data.

    Parameters
    ----------
    y_pred_train : NDArray
        Shape (N_train,), float64. Predicted class probabilities with range [0, 1] for the training data.
    y_train : NDArray
        Shape (N_train,), bool. True class labels with values from {True, False} for the training data.
    y_pred_test : NDArray
        Shape (N_test,), float64. Predicted class probabilities with range [0, 1] for the testing data.
    y_test : NDArray
        Shape (N_test,), bool. True class labels with values from {True, False} for the testing data.

    Returns
    -------
    Tuple[Dict[str, Any], Dict[str, Any]]
        A tuple containing the evaluation results for the training and test data.
    """

    train_result = report(y_pred_train, y_train)
    test_result = report(y_pred_test, y_test)

    train_result["mode"] = "train"
    test_result["mode"] = "test"

    for key, val in kwargs.items():
        train_result[key] = val
        test_result[key] = val
    if return_dataframe:
        return pd.DataFrame([train_result, test_result])
    else:
        return train_result, test_result
