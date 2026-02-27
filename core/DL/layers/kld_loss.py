import torch.nn as nn
import torch


class KLDLoss(nn.Module):
    """
    Kullback-Leibler Divergence Loss for Variational Autoencoders.

    Computes the KL divergence between the learned latent distribution
    N(mu, sigma) and the prior N(0, I).
    """

    def __init__(self):
        super().__init__()

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Compute the KL divergence loss.

        Args:
            mu: Tensor of shape (N, latent_dim) - mean of the latent distribution
            logvar: Tensor of shape (N, latent_dim) - log variance of the latent distribution

        Returns:
            kl_loss: Tensor of shape (N,) - KL divergence loss per sample
        """
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return kl_loss
