import torch
import torch.nn as nn


class MaskedMSELoss(nn.Module):
    """
    MSE Loss that properly handles padding masks for sequential data.

    Returns per-sample losses (N,) with equal weighting per sequence
    regardless of sequence length.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self, input: torch.Tensor, target: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute masked MSE loss per sample.

        Args:
            input: (N, L, ...) - predicted values
            target: (N, L, ...) - target values (same shape as input)
            padding_mask: (N, L) - True=invalid/padded, False=valid

        Returns:
            loss: (N,) per-sample MSE losses
        """
        # Expand padding mask to match input dimensions
        mask_expanded = padding_mask
        for _ in range(len(input.shape) - 2):
            mask_expanded = mask_expanded.unsqueeze(-1)
        mask_expanded = mask_expanded.expand_as(input)

        # Compute squared differences and zero out padded positions
        squared_diff = (input - target) ** 2
        masked_squared_diff = squared_diff * (~mask_expanded).float()

        # Sum over all dimensions except batch
        sum_dims = tuple(range(1, len(input.shape)))
        sum_per_sample = masked_squared_diff.sum(dim=sum_dims)  # (N,)

        # Count valid elements per sample and compute mean
        valid_count_per_sample = (~mask_expanded).float().sum(dim=sum_dims)  # (N,)
        valid_count_per_sample = torch.clamp(valid_count_per_sample, min=1.0)

        return sum_per_sample / valid_count_per_sample  # (N,)
