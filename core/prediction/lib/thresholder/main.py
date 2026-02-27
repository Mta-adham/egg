import logging

import pandas as pd

from ....utils import S3Path
from ..adjuster import ProbabilityAdjuster

logger = logging.getLogger(__name__)


def threshold_prediction(
    df: pd.DataFrame,
    threshold: float = 0.5,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """
    Apply probability threshold to adjust sex predictions.

    Change the "female_outcome" and "predicted_sex" columns in the DataFrame based on
    "female_probability" column and the threshold. It operates only on rows where
    "female_probability" is not NaN.

    Parameters
    ----------
    threshold : float, optional
        The threshold for determining whether the egg is female or male based on
        "female_probability". Default is 0.5.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the "female_outcome" and "predicted_sex" columns
        adjusted based on the threshold.

    Raises
    ------
    ValueError
        If threshold is not between 0 and 1, or if data hasn't been loaded yet.
    """
    # Check if the threshold is within valid range
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("Threshold must be between 0 and 1.")

    # Create a copy of the DataFrame to avoid modifying the original
    df_copy = df.copy()

    # Select only those with valid sexing probabilities
    valid_prob_mask = df_copy["female_probability"].notna()
    female_probs = df_copy.loc[valid_prob_mask, "female_probability"]

    # Adjust the temperature of the probabilities if needed
    pa = ProbabilityAdjuster(female_probs.to_numpy())
    female_probs_tempered = pa.adjust_certainty(temperature)
    df_copy.loc[valid_prob_mask, "female_probability"] = female_probs_tempered

    # Adjust the boolean outcome
    df_copy.loc[valid_prob_mask, "female_outcome"] = female_probs_tempered >= threshold
    female_mask = valid_prob_mask & df_copy["female_outcome"].eq(True)
    male_mask = valid_prob_mask & df_copy["female_outcome"].eq(False)

    # Adjust the predicted sex
    df_copy.loc[female_mask, "predicted_sex"] = "f"
    df_copy.loc[male_mask, "predicted_sex"] = "m"

    return df_copy


class Thresholder:
    """
    Class for loading and thresholding sex prediction results.
    """

    def __init__(self, csv_path: S3Path):
        self.csv_path = csv_path
        self.csv_fn = csv_path.name
        self.push_dir = csv_path.parent
        self.target_config = self.push_dir.parent.name
        self.df = None

    def load(self) -> pd.DataFrame:
        """
        Load the result table from the CSV file.

        Returns
        -------
        pd.DataFrame
            The loaded result table.
        """
        self.df = pd.read_csv(str(self.csv_path))
        return self.df

    def threshold(
        self, threshold: float = 0.5, temperature: float = 1.0
    ) -> pd.DataFrame:
        """
        Apply probability threshold to adjust sex predictions.

        Change the "female_outcome" and "predicted_sex" columns in the DataFrame based on
        "female_probability" column and the threshold. It operates only on rows where
        "female_probability" is not NaN.

        Parameters
        ----------
        threshold : float, optional
            The threshold for determining whether the egg is female or male based on
            "female_probability". Default is 0.5.

        Returns
        -------
        pd.DataFrame
            A new DataFrame with the "female_outcome" and "predicted_sex" columns
            adjusted based on the threshold.

        Raises
        ------
        ValueError
            If threshold is not between 0 and 1, or if data hasn't been loaded yet.
        """
        if self.df is None:
            raise ValueError("Data not loaded. Please run load() first.")

        df_copy = self.df.copy()
        df_copy = threshold_prediction(
            df_copy, threshold=threshold, temperature=temperature
        )

        return df_copy

    def save_thresholded_results(
        self,
        thresholded_df: pd.DataFrame,
        filename: str = "result_table_thresholded.csv",
    ):
        """
        Save the thresholded results to a CSV file.

        Parameters
        ----------
        thresholded_df : pd.DataFrame
            The DataFrame with thresholded results.
        filename : str, optional
            The filename for the saved results. Default is "result_table_thresholded.csv".
        """
        push_path = str(self.push_dir / filename)
        logger.debug(f"Saving thresholded results to {push_path}")
        thresholded_df.to_csv(push_path, index=False)
        return push_path
