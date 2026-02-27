from sklearn.metrics import classification_report, roc_auc_score
from numpy.typing import NDArray


def report(y_pred_proba: NDArray, y_true_bool: NDArray, threshold: float = 0.5):
    y_pred_proba_bool = y_pred_proba > threshold
    result: dict = classification_report(
        y_true_bool, y_pred_proba_bool, output_dict=True, zero_division=0
    )  # type: ignore

    acc = result["accuracy"]
    f1_score_female = result[
        "True"
    ][
        "f1-score"
    ]  # Since we have only binary labels, using positive labels as metric serves better for interpretability than macro/weighed average
    precision_female = result["True"]["precision"]
    recall_female = result["True"]["recall"]
    N_female = result["True"]["support"]
    N_male = result["False"]["support"]
    poslabel_ratio = N_female / (N_male + N_female)
    AUC = roc_auc_score(y_true_bool, y_pred_proba)

    weighted_f1_score = result["weighted avg"]["f1-score"]
    weighted_recall_score = result["weighted avg"]["recall"]
    weighted_precision_score = result["weighted avg"]["precision"]

    result = {
        "accuracy": acc,
        "f1_score": f1_score_female,
        "precision": precision_female,
        "recall": recall_female,
        "N_True": N_female,
        "N_False": N_male,
        "N_total": len(y_pred_proba),
        "True_proportion": poslabel_ratio,
        "AUC": AUC,
        "weighted_f1_score": weighted_f1_score,
        "weighted_recall_score": weighted_recall_score,
        "weighted_precision_score": weighted_precision_score,
    }
    return result
