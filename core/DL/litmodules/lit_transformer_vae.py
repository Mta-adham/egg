import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import wandb
from core.DL.litmodules.base_binary_module import BaseBinaryModule
from core.DL.litmodules.lit_spectra_transformer import (
    create_causal_mask,
)

from ..layers import MaskedMSELoss


class SpectraTransformerVAE(nn.Module):
    def __init__(
        self,
        C: int = 2,
        W: int = 54,
        d_model: int = 32,
        latent_dim: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 1,
        num_decoder_layers: int = 1,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_time=12.0,
        pos_base=16,
    ):
        super().__init__()
        self.C = C
        self.W = W
        self.input_dim = C * W
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.max_time = max_time
        self.pos_base = pos_base

        # Embed each spectrum at a time step: (N, T, C, W) -> (N, T, C*W) -> (N, T, d_model)
        self.input_proj = nn.Sequential(
            nn.Flatten(2, 3), nn.Linear(self.input_dim, d_model)
        )
        # Transformer encoder for the input sequence
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        # Map pooled encoder output to VAE latent parameters
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

        # Map latent vector back into Transformer hidden space
        self.latent_to_d_model = nn.Linear(latent_dim, d_model)

        # Transformer based decoder that operates on a length T sequence
        # which is conditioned on z through a repeated latent embedding
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=num_decoder_layers,
        )

        # Project back to spectra space: (N, T, d_model) -> (N, T, C*W) -> (N, T, C, W)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, self.input_dim), nn.Unflatten(2, (self.C, self.W))
        )
        # self.output_proj = Conv1dReconstruct(C=C, W=W, d_model=d_model)

    def encode(self, x, t_padded, lengths, causal_mask=None, src_key_padding_mask=None):
        """
        x: (N, T, C, W)
        src_key_padding_mask: optional bool tensor (N, T)
            True for padded positions that should be masked.
        """

        # Flatten spectra at each time step
        h = self.input_proj(x)  # (N, T, C, W) -> (N, T, d_model)

        # Add positional encoding

        # Clamp time values and handle padding
        pos_enc = create_positional_encoding(
            t_padded, self.max_time, self.d_model, base=self.pos_base
        )
        h = h + pos_enc

        # Encode
        h = self.encoder(
            h,
            mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )  # (N, T, d_model)

        batch_idx = torch.arange(h.size(0))  # (N,)
        h_last = h[batch_idx, lengths - 1, :]  # (N, T, d_model) -> (N, d_model)
        mu = self.to_mu(h_last)  # (N, latent_dim)
        logvar = self.to_logvar(h_last)  # (N, latent_dim)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = mu + sigma * epsilon
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, t_padded, causal_mask=None, tgt_key_padding_mask=None):
        """
        z: (N, latent_dim)
        T: sequence length to reconstruct
        tgt_key_padding_mask: optional bool tensor (N, T)
        """
        N = z.size(0)
        T = t_padded.size(1)

        # Map latent to d_model then repeat across time
        base = self.latent_to_d_model(z)  # (N, d_model)
        h = base.unsqueeze(1).expand(N, T, self.d_model)  # (N, T, d_model)

        # Add positional encoding
        pos_enc = create_positional_encoding(
            t_padded, self.max_time, self.d_model, base=self.pos_base
        )
        h = h + pos_enc

        # Transformer based decoder (self attention over time)
        h = self.decoder(
            h,
            mask=causal_mask,
            src_key_padding_mask=tgt_key_padding_mask,
        )  # (N, T, d_model)

        out = self.output_proj(h)  # (N, T, C, W)
        return out

    def forward(
        self,
        x,
        t,
        lengths,
        src_causal_mask=None,
        tgt_causal_mask=None,
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
    ):
        """
        x: (N, T, C, W)
        masks: optional bool tensors (N, T)
        """

        mu, logvar = self.encode(
            x,
            t,
            lengths,
            causal_mask=src_causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(
            z, t, causal_mask=tgt_causal_mask, tgt_key_padding_mask=tgt_key_padding_mask
        )
        return x_recon, mu, logvar, z


class LitTransformerVAE(BaseBinaryModule):
    """
    Beta VAE tailored for inputs shaped (N, 21, 216).
    Encoder produces mu and logvar for a 128 dimensional latent space.
    Adjustable beta for KL term. CNN encoder and decoder.
    """

    def __init__(
        self,
        C: int,
        W: int,
        d_model: int,
        latent_dim: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_time: float,
        pos_base: int,
        beta: float,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        domain_map: dict | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__(
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            domain_map=domain_map,
            seed=seed,
            **kwargs,
        )

        self.network = SpectraTransformerVAE(
            C=C,
            W=W,
            d_model=d_model,
            latent_dim=latent_dim,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_time=max_time,
            pos_base=pos_base,
        )

        self.mse_criterion = MaskedMSELoss()
        self.beta = beta
        self.train_mu_list = []
        self.val_mu_list = []

    def forward(
        self,
        x,
        t,
        lengths,
        encoder_padding_mask=None,
        decoder_padding_mask=None,
    ):
        """
        Args:
            x: Input tensor of shape (N, T, C, W)
        Returns:
            x_hat: Reconstructed tensor of shape (N, T, C, W)
            mu: Tensor of shape (N, latent_dim)
            logvar: Tensor of shape (N, latent_dim)
            z: Tensor of shape (N, latent_dim)
        """
        causal_mask = create_causal_mask(x)
        x_hat, mu, logvar, z = self.network(
            x,
            t,
            lengths,
            src_causal_mask=causal_mask,
            tgt_causal_mask=None,
            src_key_padding_mask=encoder_padding_mask,
            tgt_key_padding_mask=decoder_padding_mask,
        )
        return x_hat, mu, logvar, z

    @staticmethod
    def kl_divergence(mu, logvar):
        # KL between N(mu, sigma) and N(0, I)
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    def step_loss(self, batch):
        # x's shape = (N, T, C, W)
        # y's shape = (N, ), float32
        x, t, _, padding_mask, lengths, _, _ = batch

        # Autoencoding stream
        x_norm = self.normalize(x)
        x_hat_norm, mu, logvar, _ = self(
            x_norm,
            t,
            lengths,
            encoder_padding_mask=padding_mask,
            decoder_padding_mask=padding_mask,
        )
        recon = self.mse_criterion(x_hat_norm, x_norm, padding_mask)  # -> (N,)
        kl = self.kl_divergence(mu, logvar)  # -> (N,)

        # For logging: denormalize x_hat
        x_hat = self.denormalize(x_hat_norm)

        # Combine loss and outputs
        loss = recon + self.beta * kl  # -> (N,)

        metrics = {
            "loss": loss.mean(),  # -> scalar
            "recon": recon.mean(),  # -> scalar
            "kl": kl.mean(),  # -> scalar
            "x": x[0, : lengths[0], :, :].detach().cpu().numpy(),
            "x_hat": x_hat[0, : lengths[0], :, :].detach().cpu().numpy(),
            "mu": mu.detach().cpu().numpy(),
        }
        return metrics

    def step_log(self, prefix, metrics):
        for metric_key in ["loss", "recon", "kl"]:
            self.log(
                f"{prefix}/{metric_key}",
                metrics[metric_key],
                on_step=False,
                on_epoch=True,
            )

    def training_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.step_log("Train", metrics)
        if batch_idx == 0:
            self.log_plot_step(metrics, "Train")
        elif batch_idx % 4 == 0:
            self.train_mu_list.append(metrics["mu"])

        else:
            del metrics["x"]
            del metrics["x_hat"]
            del metrics["mu"]
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.step_log("Val", metrics)

        if batch_idx == 0:
            self.log_plot_step(metrics, "Val")

        else:
            del metrics["x"]
            del metrics["x_hat"]
            self.val_mu_list.append(metrics["mu"])
        return metrics["loss"]

    def predict_step(self, batch, batch_idx):
        x, t, y, padding_mask, lengths, domains, egg_ids = batch
        x_norm = self.normalize(x)
        causal_mask = create_causal_mask(x)
        mu, _ = self.network.encode(
            x_norm,
            t,
            lengths,
            causal_mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )
        return mu.detach(), domains.detach(), egg_ids.detach()

    def embed(self, x, t, lengths, causal_mask, padding_mask):
        with torch.no_grad():
            x_norm = self.normalize(x)
            mu, _ = self.network.encode(
                x_norm,
                t,
                lengths,
                causal_mask=causal_mask,
                src_key_padding_mask=padding_mask,
            )
        return mu.detach()

    def on_validation_epoch_end(self):
        if len(self.val_mu_list) > 0:
            self.log_plot_epoch("Val")
        self._manual_scheduler_step()

    def on_train_epoch_end(self):
        if len(self.train_mu_list) > 0:
            self.log_plot_epoch("Train")
        pass

    def log_plot_epoch(self, tag):
        # Aggregate mu embeddings
        if tag == "Train":
            all_mu = np.concatenate(self.train_mu_list, axis=0)
            self.train_mu_list = []
        elif tag == "Val":
            all_mu = np.concatenate(self.val_mu_list, axis=0)
            self.val_mu_list = []
        else:
            raise ValueError("tag must be 'Train' or 'Val'")

        alpha = 0.3 if tag == "Train" else 0.7
        fig, ax = plt.subplots(5, 6, figsize=(25, 18))
        ax = ax.flatten()

        for axi, i in enumerate(range(0, 60, 2)):
            ax[axi].scatter(
                all_mu[:, i], all_mu[:, i + 1], color="gray", alpha=alpha, marker="."
            )

            ax[axi].set_title(f"Dim {i + 1} and {i + 2}")

        fig.tight_layout()
        save_pth = f"logged_img_{tag}.png"
        fig.savefig(save_pth, dpi=200)
        self.logger.experiment.log({f"Latent Mu {tag}": wandb.Image(save_pth)})
        plt.close(fig)

    def log_plot_step(self, metrics, tag):
        wl_idx = 30  # 630nm
        x = metrics["x"]
        x_hat = metrics["x_hat"]
        L = x.shape[0]
        t_idx = min(0, L // 2)
        fig, ax = plt.subplots(2, 2, figsize=(16, 8))

        ax[0, 0].plot(
            x[:, 0, wl_idx],
            label="Channel 1",
            color="b",
            linewidth=1,
            alpha=0.7,
            marker="o",
        )
        ax[0, 0].plot(
            x_hat[:, 0, wl_idx],
            label="Recon Ch 1",
            color="r",
            linewidth=1,
            alpha=0.7,
            marker="x",
        )
        ax[0, 0].set_title("Original vs Recon - Channel 1")
        ax[0, 0].legend()

        ax[0, 1].plot(
            x[:, 1, wl_idx],
            label="Channel 2",
            color="b",
            linewidth=1,
            alpha=0.7,
            marker="o",
        )
        ax[0, 1].plot(
            x_hat[:, 1, wl_idx],
            label="Recon Ch 2",
            color="r",
            linewidth=1,
            alpha=0.7,
            marker="x",
        )
        ax[0, 1].set_title("Original vs Recon - Channel 2")
        ax[0, 1].legend()

        ax[1, 0].plot(
            x[t_idx, 0, :],
            color="b",
            linewidth=1,
            alpha=0.7,
            marker="o",
        )
        ax[1, 0].plot(
            x_hat[t_idx, 0, :],
            color="r",
            linewidth=1,
            alpha=0.7,
            marker="x",
        )

        ax[1, 1].plot(
            x[t_idx, 1, :],
            color="b",
            linewidth=1,
            alpha=0.7,
            marker="o",
        )
        ax[1, 1].plot(
            x_hat[t_idx, 1, :],
            color="r",
            linewidth=1,
            alpha=0.7,
            marker="x",
        )

        fig.suptitle(f"({tag}) Epoch = {self.trainer.current_epoch}")
        fig.tight_layout()
        save_pth = f"logged_img_{tag}.png"
        fig.savefig(save_pth, dpi=200)
        self.logger.experiment.log({f"Reconstruction {tag}": wandb.Image(save_pth)})
        plt.close(fig)
