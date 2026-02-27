import torch
import torch.nn as nn

from .base_network import BaseNetwork


class BasicLogisticRegression(BaseNetwork):
    """
    Baseline model: Logistic Regression model after Spectral Feature Extraction (SFE) layer.
    The model does NOT include the preprocessing SFE layer.
    """

    def __init__(self, T: int, W: int):
        super().__init__()

        self.input_dim = 2 * (W // 4) * T
        self.output_dim = 1
        self.fc = nn.Linear(self.input_dim, 1)  # Output a single value for
        self.init_weights_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: torch.tensor, float32, (N, F) where F = 2 * T * W // 4
        Returns:
            x: torch.tensor, float32, (N,)
        """
        x = self.fc(x).squeeze()
        return x


class DanielLR(BasicLogisticRegression):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: torch.tensor, float32, (N, 2, T, W') where W' = W // 4
        Returns:
            x: torch.tensor, float32, (N,)
        """
        x = x.view(x.shape[0], -1)  # (N, 2, T, W') -> (N, F)
        x = self.fc(x).squeeze(-1)
        return x
