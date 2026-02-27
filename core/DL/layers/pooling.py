import torch
import torch.nn.functional as F
import torch.nn as nn


class AvgPoolPadded(nn.Module):
    def __init__(self, down_factor: int):
        """
        Pools across the last dimension (W) using replication padding.
        Input:  (N, T, W)
        Output: (N, T, W_out) where W_out ≈ W // down_factor
        """
        super().__init__()
        self.k = down_factor
        self.pool = nn.AvgPool1d(kernel_size=self.k, stride=self.k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor of shape (N, T, W)
        Returns: Tensor of shape (N, T, W_out)
        """
        N, T, W = x.shape
        pad_right = (self.k - W % self.k) % self.k
        x_padded = F.pad(x, (0, 0, 0, pad_right), mode="replicate")  # (N, T, W_pad)
        y = self.pool(x_padded)  # (N, T, W_out)
        return y
