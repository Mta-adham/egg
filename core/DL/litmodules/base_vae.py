import torch
import torch.nn as nn
import logging
from abc import ABC, abstractmethod
import wandb
from .base_module import BaseLitModule
from ..layers import KLDLoss
import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class BaseVAE(BaseLitModule, ABC):
    def __init__(
        self,
        latent_dim: int,
        beta: float,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float = 1e-5,
        lr_epoch_step: int = 2,
        weight_decay: float = 0.0,
        seed: int | None = None,
        **kwargs,
    ):
        self.latent_dim = latent_dim
        self.beta = beta
        super().__init__(
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            seed=seed,
            **kwargs,
        )

        self.criterion_mse = nn.MSELoss(reduction="none")
        self.criterion_kld = KLDLoss()
        self.val_mu_list = []
        self.val_x_list = []
        self.val_xhat_list = []
        self.train_mu_list = []
        self.train_x_list = []
        self.train_xhat_list = []

    @abstractmethod
    def _preprocess_x(self, x: torch.Tensor) -> torch.Tensor:
        """
        Implemented in child class depending on the operation needed.
        Here is an example doing cumsum for the price path reconstruction.

        Args:
            x (torch.Tensor): Shape (N, ...)
        Returns:
            x (torch.Tensor): Shape (N, ...)
        """

        N, T, C = x.shape
        x = x.view(N, C, T)
        x = x.cumsum(dim=2)
        return x

    @abstractmethod
    def _compute_recon_loss(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Implemented in child class depending on the shape of x_hat and x.
        Here is an example assuming x_hat and x have shape (N, C, T).
        The output is the reconstruction loss per sample (N, ).

        Args:
            x_hat (torch.Tensor): Reconstructed input, shape (N, ...)
            x (torch.Tensor): Original input, shape (N, ...)
        Returns:
            torch.Tensor: Reconstruction loss per sample, shape (N, )
        """

        recon_loss = self.criterion_mse(x_hat, x).mean(dim=(1, 2))
        return recon_loss

    @abstractmethod
    def forward(self, x_norm):
        """
        Args:
            x: Input tensor of shape (N, ...).

        Returns:
            x_hat_norm: Reconstructed tensor of shape (N, ...)
            mu: Tensor of shape (N, latent_dim)
            logvar: Tensor of shape (N, latent_dim)
            z: Tensor of shape (N, latent_dim)
        """
        x_hat_norm, mu, logvar, z = self.network(x_norm)
        return x_hat_norm, mu, logvar, z

    @abstractmethod
    def _plot_recon(self, x, x_hat, title: str):
        """
        Depending on the shapes of x and x_hat, implement the plotting function.
        Here is an example assuming x and x_hat have shape (N, C, T).
        """

        fig, ax = plt.subplots(2, 1, figsize=(10, 8))
        ax[0].plot(x[0, 0].reshape(-1), label="Original", alpha=0.7, linewidth=1)
        ax[0].plot(
            x_hat[0, 0].reshape(-1), label="Reconstructed", alpha=0.7, linewidth=1
        )
        ax[0].set_title(title)
        ax[0].legend()
        ax[1].plot(x[0, 0, 1920 : 1920 + 192], alpha=0.7, linewidth=1)
        ax[1].plot(x_hat[0, 0, 1920 : 1920 + 192], alpha=0.7, linewidth=1)
        fig.tight_layout()
        return fig, ax

    def step_loss(self, batch):
        x, y = batch
        x = self._preprocess_x(x)
        x_norm = self.normalize(x)
        x_hat_norm, mu, logvar, z = self.network(x_norm)
        recon_loss = self._compute_recon_loss(x_hat_norm, x_norm)
        kld = self.criterion_kld(mu, logvar)
        loss = recon_loss + self.beta * kld
        x_hat = self.denormalize(x_hat_norm)

        infos = {
            "loss": loss.mean(),
            "recon_loss": recon_loss.mean(),
            "kld": kld.mean(),
            "x": x.detach().cpu().numpy(),
            "x_hat": x_hat.detach().cpu().numpy(),
            "mu": mu.detach().cpu().numpy(),
        }
        return infos

    def step_log(self, infos, prefix: str):
        self.log(
            f"{prefix}/loss",
            infos["loss"].item(),
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{prefix}/recon_loss",
            infos["recon_loss"].item(),
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{prefix}/kld",
            infos["kld"].item(),
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )

    def training_step(self, batch, batch_idx):
        infos = self.step_loss(batch)
        self.step_log(infos, prefix="Train")
        self.train_mu_list.append(infos["mu"])

        if batch_idx == 0:
            self.train_x_list.append(infos["x"])
            self.train_xhat_list.append(infos["x_hat"])

        return infos["loss"]

    def on_train_epoch_end(self):
        if len(self.train_mu_list) > 0:
            self.log_plot_latents("Train")
        if len(self.train_x_list) > 0:
            self.log_plot_recon("Train")
        self._clear_stored_outputs(mode="Train")
        self._log_lr()

    def validation_step(self, batch, batch_idx):
        infos = self.step_loss(batch)
        self.step_log(infos, prefix="Val")
        self.val_mu_list.append(infos["mu"])
        if batch_idx == 0:
            self.val_x_list.append(infos["x"])
            self.val_xhat_list.append(infos["x_hat"])
        return infos["loss"]

    def on_validation_epoch_end(self):
        if len(self.val_mu_list) > 0:
            self.log_plot_latents("Val")
        if len(self.val_x_list) > 0:
            self.log_plot_recon("Val")
        self._clear_stored_outputs(mode="Val")

    def log_plot_latents(self, tag):
        if tag == "Train":
            all_mu = np.concatenate(self.train_mu_list, axis=0)
            self.train_mu_list = []
        elif tag == "Val":
            all_mu = np.concatenate(self.val_mu_list, axis=0)
            self.val_mu_list = []
        else:
            raise ValueError("tag must be 'Train' or 'Val'")

        alpha = 0.1 if tag == "Train" else 0.3
        fig, ax = plt.subplots(5, 6, figsize=(25, 18))
        ax = ax.flatten()
        max_dim = min(self.latent_dim, 60)
        for axi, i in enumerate(range(0, max_dim, 2)):
            ax[axi].scatter(
                all_mu[:, i], all_mu[:, i + 1], color="gray", alpha=alpha, marker="."
            )

            ax[axi].set_title(f"Dim {i + 1} and {i + 2}")
        fig.tight_layout()
        save_pth = f"latents_{tag}.png"
        fig.savefig(save_pth, dpi=200)
        self.logger.experiment.log({f"Latent Mu {tag}": wandb.Image(save_pth)})
        plt.close(fig)

    def log_plot_recon(self, tag: str):
        if tag == "Train":
            i = np.random.randint(len(self.train_x_list))
            x = self.train_x_list[i]
            x_hat = self.train_xhat_list[i]
        elif tag == "Val":
            i = np.random.randint(len(self.val_x_list))
            x = self.val_x_list[i]
            x_hat = self.val_xhat_list[i]
        else:
            raise ValueError("tag must be 'Train' or 'Val'")

        key = f"epoch={self.current_epoch}_step={self.global_step}"
        title = f"({tag}) {key}, Sample {i}"
        fig, ax = self._plot_recon(x, x_hat, title)
        fig.savefig(f"{tag}_reconstructed_example.png", dpi=200)
        self.trainer.logger.experiment.log(  # type: ignore
            {f"Reconstructed {tag}": wandb.Image(f"{tag}_reconstructed_example.png")}
        )
        plt.close(fig)

    def _clear_stored_outputs(self, mode: str = "Train"):
        if mode == "Train":
            self.train_mu_list.clear()
            self.train_x_list.clear()
            self.train_xhat_list.clear()
        elif mode == "Val":
            self.val_mu_list.clear()
            self.val_x_list.clear()
            self.val_xhat_list.clear()
        else:
            raise ValueError(f"Unknown mode {mode} for clearing stored outputs")
