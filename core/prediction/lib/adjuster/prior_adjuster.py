"""
Prior-based probability adjustment implementation.
"""

import logging
from typing import cast  # Add this import

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class PriorAdjuster:
    """
    Prior-based probability adjuster.

    This implements the adjust_probability_based_on_prior function from the original adjuster module.
    """

    def __init__(
        self,
        prior_correction_steps: int = 20,
        true_prior: float = 0.5,
        verbose: bool = False,
    ):
        self.prior_correction_steps = prior_correction_steps
        self.true_prior = true_prior
        self.verbose = verbose

    def adjust(self, inference_results: pd.DataFrame) -> pd.DataFrame:
        # Convert inputs
        valid_mask = inference_results["female_probability"].notna()
        y_prob = inference_results.loc[valid_mask, "female_probability"].to_numpy()

        # Multi-step adjust
        y_prob_adj = y_prob.copy()
        y_prob_adj = self.adjust_probability_multi_steps(y_prob_adj.copy())

        # Construct adjusted results
        inference_results_adj = inference_results.copy()
        inference_results_adj.loc[valid_mask, "female_probability"] = y_prob_adj

        return inference_results_adj

    def adjust_probability_multi_steps(self, y_prob: NDArray) -> NDArray:
        """
        Adjust predicted probabilities based on true prior.

        Args:
            y_pred_source: Source domain predicted probabilities, shape (n_source,)
            y_pred_target: Target domain predicted probabilities, shape (n_target,)

        Returns:
            Tuple of (y_pred_source_adjusted, y_pred_target_adjusted)
        """
        if self.verbose:
            logger.debug("Adjusting probabilities based on prior")

        # Apply iterative prior correction
        y_prob_adj = y_prob.copy()

        for i in range(self.prior_correction_steps):
            y_prob_adj = self._adjust_probability_one_step(y_prob_adj, self.true_prior)

        if self.verbose:
            logger.debug(
                f"Prior Adjustor: After {self.prior_correction_steps + 1} steps, Model prior: {y_prob_adj.mean():.3f}, True prior: {self.true_prior:.3f}"
            )
            logger.debug("Prior Adjustor: adjustment completed")
        return y_prob_adj

    def _adjust_probability_one_step(
        self, y_prob: NDArray, true_prior: float = 0.5
    ) -> NDArray:
        """
        Adjust the predicted probabilities based on the true prior probability of the positive class.

        Args:
            y_prob: 1D array of predicted probabilities for the positive class, shape (N,)
            true_prior: The true prior probability of the positive class

        Returns:
            Adjusted probabilities for the positive class, same shape as y_prob
        """
        if isinstance(y_prob, torch.Tensor):
            raise TypeError("y_prob should be a numpy array, not a torch Tensor.")

        # Validate inputs
        if y_prob.ndim != 1:
            raise ValueError("y_prob should be a 1D array.")
        if np.isnan(y_prob).any():
            raise ValueError("y_prob should not contain NaNs.")
        if not (0 <= true_prior <= 1):
            raise ValueError("true_prior should be between 0 and 1.")

        # Estimate model's prior from the average predicted probability
        model_prior = np.mean(y_prob)
        y_prob_adjusted, model_prior = self.compute_yprob_adj(y_prob, true_prior)
        # Avoid division by zero
        if model_prior in (0.0, 1.0):
            raise ValueError("Model prior is 0 or 1, cannot adjust probabilities.")
        return y_prob_adjusted  # type: ignore

    @staticmethod
    def compute_yprob_adj(
        y_prob: NDArray | torch.Tensor, true_prior: float
    ) -> tuple[NDArray | torch.Tensor, float]:
        """

        Args:
            y_prob: float32, shape = (N, ). Value range in [0.0, 1.0].
            true_prior: float, value range in [0.0, 1.0].
        Returns:
            y_prob_adj: float32, shape = (N, ). Value range in [0.0, 1.0].
        """

        model_prior = y_prob.mean()

        numerator = y_prob / model_prior * true_prior
        denominator = numerator + (1 - y_prob) / (1 - model_prior) * (1 - true_prior)
        y_prob_adjusted = numerator / denominator
        return y_prob_adjusted, model_prior.item()

    def adjust_probability_tensor(self, y_prob: torch.Tensor) -> torch.Tensor:
        y_prob_adj = y_prob.clone()

        for _ in range(self.prior_correction_steps):
            y_prob_adj, _ = self.compute_yprob_adj(y_prob_adj, self.true_prior)
        y_prob_adj = cast(torch.Tensor, y_prob_adj)
        return y_prob_adj
