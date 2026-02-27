import torch
import torch.nn as nn


class SNVLayer(nn.Module):
    def __init__(
        self, normalized_shape: int | list, eps: float = 1e-7, affine: bool = False
    ):
        """
        SNV using LayerNorm: normalizes input to zero mean and unit std
        Parameters:
        ----------
        normalized_shape: (int or list or torch.Size)
            input shape from an expected input of size
        eps: float
            small value to avoid division by zero
        affine: bool
            if True, learn scale and bias; default False to serve as SNV.

        """
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)

    def forward(self, x):
        return self.norm(x)


class MeanCenterLayer(nn.Module):
    def __init__(self, shape, momentum=0.01):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(shape))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0)  # shape: (T, W)
            if not self.initialized:
                self.running_mean.copy_(batch_mean)
                self.initialized.fill_(1)
            else:
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * batch_mean
            return x - batch_mean.unsqueeze(0)
        else:
            return x - self.running_mean.unsqueeze(0)
