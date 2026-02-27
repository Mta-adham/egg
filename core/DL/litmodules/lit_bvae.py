import torch
from .base_vae import BaseVAE
from ..networks import BVAE
import matplotlib.pyplot as plt


class LitBVAE(BaseVAE):
    """
    Beta VAE tailored for inputs shaped (N, 21, 216).
    Encoder produces mu and logvar for a 128 dimensional latent space.
    Adjustable beta for KL term. CNN encoder and decoder.
    """

    def __init__(
        self,
        latent_dim: int,
        beta: float,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        seed: int | None,
        **kwargs,
    ):
        self.latent_dim = latent_dim
        self.beta = beta
        self.ch1, self.ch2, self.ch3, self.ch4 = 16, 32, 32, 64
        self.input_channels = 2
        self.chs = (self.ch1, self.ch2, self.ch3, self.ch4)
        super().__init__(
            latent_dim=latent_dim,
            beta=beta,
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            seed=seed,
            **kwargs,
        )

    def _build_model(self):
        network = BVAE(
            latent_dim=self.latent_dim,
            in_channels=self.input_channels,
            ch1=self.ch1,
            ch2=self.ch2,
            ch3=self.ch3,
            ch4=self.ch4,
        )
        return network

    def _preprocess_x(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _compute_recon_loss(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_hat: (N, 2, 21, 54)
            x: (N, 2, 21, 54)
        Returns:
            recon_loss: (N, )
        """
        recon_loss = self.criterion_mse(x_hat, x).mean(dim=(1, 2, 3))
        return recon_loss

    def _plot_recon(self, x: torch.Tensor, x_hat: torch.Tensor, title: str):
        """
        Args:
            x (torch.Tensor): with shape (N, 2, 21, 54), float32
            x_hat (torch.Tensor): with shape (N, 2, 21, 54), float32
            title: str
        Returns:
            fig, ax

        """

        fig, ax = plt.subplots(2, 2, figsize=(16, 10))
        wl_idx = 35
        t_idx = 2
        for ch_idx in [0, 1]:
            # Across time
            ax[0, ch_idx].plot(
                x[0, ch_idx, :, wl_idx], label="Ori", alpha=0.7, linewidth=1, marker="."
            )
            ax[0, ch_idx].plot(
                x_hat[0, ch_idx, :, wl_idx],
                label="Recon",
                alpha=0.7,
                linewidth=1,
                marker="x",
            )
            ax[0, ch_idx].set_title(
                f"Channel {ch_idx} - Time Series at Wavelength Index {wl_idx}"
            )
            ax[0, ch_idx].legend()

            # Across wavelength
            ax[1, ch_idx].plot(
                x[0, ch_idx, t_idx, :], label="Ori", alpha=0.7, linewidth=1, marker="."
            )
            ax[1, ch_idx].plot(
                x_hat[0, ch_idx, t_idx, :],
                label="Recon",
                alpha=0.7,
                linewidth=1,
                marker="x",
            )
            ax[1, ch_idx].set_title(
                f"Channel {ch_idx} - Spectrum at Time Index {t_idx}"
            )
            ax[1, ch_idx].legend()

        fig.tight_layout()
        return fig, ax

    def forward(self, x_norm: torch.Tensor):
        x_hat_norm, mu, logvar, z = self.network(x_norm)
        return x_hat_norm, mu, logvar, z

    def predict_embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the latent embedding z for input x.

        Args:
            x: Input tensor of shape (N, 2, 21, 54)
        Returns:
            z: Latent tensor of shape (N, latent_dim)
        """
        with torch.no_grad():
            x = self.normalize(x)
            mu, _ = self.network.encode(x)  # type: ignore
        return mu

    def predict_recon(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the reconstructed output x_hat for input x. Skipping the stochastic reparameterization.

        Args:
            x: Input tensor of shape (N, 2, 21, 54)
        Returns:
            x_hat: Reconstructed tensor of shape (N, 2, 21, 54)
        """
        with torch.no_grad():
            x = self.normalize(x)
            mu, _ = self.network.encode(x)  # type: ignore
            x_hat = self.network.decode(mu)  # type: ignore
            x_hat = self.denormalize(x_hat)
        return x_hat
