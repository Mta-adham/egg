import numpy as np
from numpy.typing import NDArray


class ProbabilityAdjuster:
    def __init__(self, probs: NDArray[np.float64], eps: float = 1e-9):
        self._check_probs(probs)
        self.eps = eps
        self.probs = probs
        self.logits = np.log((probs + self.eps) / (1 - probs + self.eps))

    def adjust_certainty(self, alpha: float) -> NDArray[np.float64]:
        """
        Adjust the certainty of the probabilities using a scaling factor alpha.
        alpha = 1 returns the original probabilities
        alpha > 1 increases certainty (pushes probabilities closer to 0 or 1)
        alpha < 1 decreases certainty (pushes probabilities closer to 0.5)
        """
        adjusted_logits = self.logits * alpha
        adjusted_probs = 1 / (1 + np.exp(-adjusted_logits))
        return adjusted_probs

    def _check_probs(self, probs: NDArray[np.float64]):
        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError("Probabilities must be in the range [0, 1]")
        if np.any(np.isnan(probs)):
            raise ValueError("Probabilities must not contain NaN values")
        if np.any(np.isinf(probs)):
            raise ValueError("Probabilities must not contain infinite values")
