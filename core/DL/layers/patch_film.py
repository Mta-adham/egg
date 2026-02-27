import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchFiLM3D(nn.Module):
    def __init__(
        self,
        context_dim: int,
        C: int,
        H_patches: int,
        W_patches: int,
        mode: str = "bilinear",
    ):
        super().__init__()
        self.gamma = nn.Linear(context_dim, C * H_patches * W_patches)
        self.beta = nn.Linear(context_dim, C * H_patches * W_patches)
        self.Hp, self.Wp, self.C = H_patches, W_patches, C
        self.mode = mode

        # gamma weight near zero → output around bias (1.0)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        # beta weight near zero → output around bias (0.0)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        gamma = self.gamma(context).view(B, C, self.Hp, self.Wp)
        beta = self.beta(context).view(B, C, self.Hp, self.Wp)
        # Upsample to full size
        gamma = F.interpolate(gamma, size=(H, W), mode=self.mode)
        beta = F.interpolate(beta, size=(H, W), mode=self.mode)
        return gamma * x + beta
