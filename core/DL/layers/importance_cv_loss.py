import torch.nn as nn
import torch


class ImportanceCVLoss(nn.Module):
    """
    Implements L_importance = w_importance * ( std(importance) / mean(importance) )^2
    where importance = sum over batch of gate values per expert.

    Call with either:
      - forward(gates, mask=None): 'gates' are per-example per-expert probabilities.
      - If 'mask' is provided (top-k), we use gates*mask so only routed mass counts.
    """

    def __init__(self, eps: float = 1e-9):
        super().__init__()
        self.eps = eps

    def forward(
        self, gates: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        gates: (N, E) probabilities (after softmax). Do not pass raw logits.
        mask:  (N, E) {0,1} top-k selection mask (optional).
        """
        used = gates if mask is None else gates * mask
        importance = used.sum(dim=0)  # (E,)
        mean = importance.mean()
        # population std (unbiased=False), matches common MoE implementations
        std = importance.std(unbiased=False)
        cv2 = (std / (mean + self.eps)) ** 2
        return cv2
