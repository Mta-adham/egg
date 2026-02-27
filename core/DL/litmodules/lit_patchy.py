import torch
import torch.nn as nn

from ..layers import PatchFiLM3D
from ..networks import DanielLR
from .base_binary_module import BaseBinaryModule
from .load_checkpoint import load_bvae_from_checkpoint


class PretrainedContextHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        bvae_chkpt_path: str,
        chkpt_path_type: str = "wandb",
        nonlinear: bool = True,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bvae_chkpt_path = bvae_chkpt_path
        self.chkpt_path_type = chkpt_path_type
        self.nonlinear = nonlinear
        self.dropout_p = dropout_p
        if self.nonlinear:
            self.mlp = nn.Sequential(
                nn.Linear(self.input_dim, self.output_dim),
                nn.LeakyReLU(),
                nn.Dropout(p=self.dropout_p),
            )

        else:
            self.mlp = nn.Sequential(nn.Identity(), nn.Dropout(p=self.dropout_p))
        self.bvae = load_bvae_from_checkpoint(
            bvae_chkpt_path, chkpt_path_type, freeze=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input should be raw and un-normalized. Normalization is done by BVAE.
        Args:
            x: torch.tensor, float32, (N, 2, T, W') where W' = W // 4
        Returns:
            out: torch.tensor, float32, (N, output_dim)
        """
        with torch.no_grad():
            x = self.bvae.predict_embed(x)  # (N, 2, T, W') -> (N, 128)
        out = self.mlp(
            x
        )  # (N, input_dim) -> (N, output_dim) or (N, input_dim) if Identity
        return out


class PatchFiLMLR(nn.Module):
    def __init__(
        self,
        T: int,
        W: int,
        latent_dim: int,
        context_dim: int,
        C: int,
        H_patches: int,
        W_patches: int,
        bvae_chkpt_path: str,
        chkpt_path_type: str = "wandb",
        nonlinear_context: bool = False,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.T = T
        self.W = W
        self.nonlinear_context = nonlinear_context

        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.bvae_chkpt_path = bvae_chkpt_path
        self.chkpt_path_type = chkpt_path_type
        self.daniel_lr = DanielLR(T, W)
        self.context_head = PretrainedContextHead(
            input_dim=self.latent_dim,
            output_dim=self.context_dim,
            bvae_chkpt_path=bvae_chkpt_path,
            chkpt_path_type=chkpt_path_type,
            nonlinear=self.nonlinear_context,
            dropout_p=dropout_p,
        )
        self.patch_film = PatchFiLM3D(
            context_dim=self.context_dim,
            C=C,
            H_patches=H_patches,
            W_patches=W_patches,
            mode="bilinear",
        )

    def forward(self, x: torch.Tensor, x_norm: torch.Tensor):
        context = self.context_head(x)  # (N, 2, T, W) -> (N, 32)
        out = self.patch_film(x_norm, context)  # (N, 2, T, W), (N, 32) -> (N, 2, T, W)
        out = self.daniel_lr(out)  # (N, 2, T, W) -> (N,)
        return out


class LitPatchy(BaseBinaryModule):
    def __init__(
        self,
        means,
        stds,
        T: int,
        W: int,
        bvae_chkpt_path: str,
        chkpt_path_type: str = "wandb",
        latent_dim: int = 128,
        context_dim: int = 8,
        C: int = 2,
        H_patches: int = 3,
        W_patches: int = 7,
        nonlinear_context: bool = False,
        dropout_p: float = 0.0,
        lr: float = 1e-3,
        lr_epoch_step: int = 50,
        weight_decay: float = 0.0,
        pos_weight: float = 1.0,
        domain_map: dict | None = None,
        seed: int | None = None,
    ):
        self.T = T
        self.W = W
        self.C = C
        self.H_patches = H_patches
        self.W_patches = W_patches
        self.dropout_p = dropout_p
        self.chkpt_path_type = chkpt_path_type
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.nonlinear_context = nonlinear_context
        self.bvae_chkpt_path = bvae_chkpt_path
        super().__init__(
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            pos_weight=pos_weight,
            domain_map=domain_map,
            seed=seed,
        )

    def _build_model(self):
        network = PatchFiLMLR(
            self.T,
            self.W,
            latent_dim=self.latent_dim,
            context_dim=self.context_dim,
            nonlinear_context=self.nonlinear_context,
            C=self.C,
            H_patches=self.H_patches,
            W_patches=self.W_patches,
            bvae_chkpt_path=self.bvae_chkpt_path,
            chkpt_path_type=self.chkpt_path_type,
            dropout_p=self.dropout_p,
        )
        return network

    def forward(self, x_embed, x):
        x_norm = self.normalize(x)
        logits = self.network(x_embed, x_norm)
        return logits

    def step_loss(self, batch):
        x, y, x_embed, domain = batch
        logits = self(x_embed, x)  # x's shape = (N, 2, T, W')
        bce_loss = self.criterion_bce(logits, y)

        metrics = {
            "loss": bce_loss,
            "logits": logits,
            "y": y,
            "domain": domain,
        }
        return metrics

    def training_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Train/loss", metrics["loss"], on_step=False, on_epoch=True, prog_bar=True
        )
        self.train_logits.append(metrics["logits"].detach())
        self.train_ytrues.append(metrics["y"].detach())
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Val/loss", metrics["loss"], on_step=False, on_epoch=True, prog_bar=True
        )
        self.val_logits.append(metrics["logits"].detach())
        self.val_ytrues.append(metrics["y"].detach())
        self.val_domains.append(metrics["domain"].detach().long())
