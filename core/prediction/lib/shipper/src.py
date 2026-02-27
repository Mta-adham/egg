# Import library
import numpy as np
import pandas as pd


def generate_predicted_sex_column(inference_results: pd.DataFrame) -> pd.DataFrame:
    """
    Generates a new column "predicted_sex" with values "f", "m" or "u" based
    on the columns "unfert_outcome" and "female_outcome" in the DataFrame inference_results.


    Parameters
    ----------
    inference_results : pd.DataFrame
        DataFrame containing the columns "unfert_outcome" and "female_outcome".

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the "predicted_sex" column contains values other than 'f', 'm', or 'u'.
    """
    df_work = inference_results.copy()
    df_work["predicted_sex"] = df_work["unfert_outcome"].apply(
        lambda x: "u" if x is True else np.nan
    )
    mask = ~df_work["unfert_outcome"]
    df_work.loc[mask, "predicted_sex"] = df_work.loc[mask, "female_outcome"].apply(
        lambda x: "f" if x is True else "m"
    )

    if not df_work["predicted_sex"].isin(["f", "m", "u", np.nan]).all():
        raise ValueError(
            "Column 'predicted_sex' contains values other than 'f', 'm', 'u'"
        )
    return df_work
