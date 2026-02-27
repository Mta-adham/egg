import torch
import torch.nn as nn

from .base_binary_module import BaseBinaryModule
from .lit_spectra_transformer import (
    AttentionPooling,
    MLPTimeProjection,
)


# ----------------------------
# Core blocks
# ----------------------------
class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(self.norm(x), *args, **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim: int, dim_ff: int, dropout: float, activation: str):
        super().__init__()
        if activation == "linear":
            act = nn.Identity()
        elif activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        self.net = nn.Sequential(
            nn.Linear(dim, dim_ff),
            act,
            nn.Dropout(dropout),
            nn.Linear(dim_ff, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    """Q = latents, K/V = inputs"""

    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, latents, inputs, key_padding_mask=None):
        out, _ = self.attn(
            query=latents,
            key=inputs,
            value=inputs,
            key_padding_mask=key_padding_mask,  # (N, L), True = ignore
            need_weights=False,
        )
        return self.dropout(out)


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, latents):
        out, _ = self.attn(
            query=latents, key=latents, value=latents, need_weights=False
        )
        return self.dropout(out)


# ----------------------------
# Modular PerceiverLayer + Perceiver
# ----------------------------
class PerceiverLayer(nn.Module):
    """
    One Perceiver "layer" = cross-attention (latents attend to inputs) + FF
                             then a stack of latent self-attn blocks (each + FF)

    Mask convention:
      key_padding_mask: (N, L) bool, True = invalid/pad, False = valid
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        num_self_attn_layers: int = 1,
    ):
        super().__init__()

        self.cross_attn = PreNorm(d_model, CrossAttention(d_model, nhead, dropout))
        self.cross_ff = PreNorm(
            d_model, FeedForward(d_model, dim_feedforward, dropout, activation)
        )

        self.self_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PreNorm(d_model, SelfAttention(d_model, nhead, dropout)),
                        PreNorm(
                            d_model,
                            FeedForward(d_model, dim_feedforward, dropout, activation),
                        ),
                    ]
                )
                for _ in range(num_self_attn_layers)
            ]
        )

    def forward(self, latents, inputs, key_padding_mask=None):
        # Cross-attn + residual
        latents = latents + self.cross_attn(
            latents, inputs, key_padding_mask=key_padding_mask
        )
        latents = latents + self.cross_ff(latents)

        # Latent self-attn blocks
        for attn, ff in self.self_blocks:
            latents = latents + attn(latents)
            latents = latents + ff(latents)

        return latents


class Perceiver(nn.Module):
    """
    Perceiver core: learned latents + one or more PerceiverLayer(s).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        num_latents: int = 4,
        num_layers: int = 1,
        num_self_attn_layers: int = 2,
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                PerceiverLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    num_self_attn_layers=num_self_attn_layers,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, inputs, key_padding_mask=None):
        # inputs: (N, L, d_model)
        N = inputs.shape[0]
        latents = self.latents.unsqueeze(0).expand(N, -1, -1)  # (N, M, d_model)

        for layer in self.layers:
            latents = layer(latents, inputs, key_padding_mask=key_padding_mask)

        return latents  # (N, M, d_model)


# ----------------------------
# Task wrapper matching your Transformer classifier API
# ----------------------------
class SpectraPerceiver(nn.Module):
    """
    Same task as your SpectraTransformer:
      x: (N, L, C, W)
      t_padded: (N, L) real timestamps, padded with 0
      padding_mask: (N, L) bool, True = invalid/pad, False = valid
    Output:
      logits: (N,)
    """

    def __init__(
        self,
        C=2,
        W=54,
        d_model=32,
        dim_feedforward=128,
        nhead=4,
        dropout=0.2,
        activation="relu",
        max_time=12.0,
        num_latents=64,
        perceiver_layers=1,
        zero_inputs_at_padding: bool = False,
    ):
        super().__init__()
        self.zero_inputs_at_padding = zero_inputs_at_padding

        self.input_projection = nn.Sequential(
            nn.Flatten(start_dim=2, end_dim=3),
            nn.Linear(C * W, d_model),
        )
        self.time_projection = MLPTimeProjection(
            d_model=d_model, max_time=max_time, dropout=dropout
        )

        self.perceiver = Perceiver(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            num_latents=num_latents,
            num_layers=perceiver_layers,
            num_self_attn_layers=1,
        )
        self.attn_pooling = AttentionPooling(d_model=d_model)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, t_padded, lengths=None, src_key_padding_mask=None):
        # Project input
        x = self.input_projection(x)  # (N, L, d_model)
        x = x + self.time_projection(t_padded)

        # Optional: fully zero out padded positions in the inputs (often helps)
        if self.zero_inputs_at_padding and src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)

        # Perceiver latents
        latents = self.perceiver(
            x, key_padding_mask=src_key_padding_mask
        )  # (N, M, d_model)

        # Attention pooling over latents
        h = self.attn_pooling(latents, mask=None)  # (N, d_model)

        logits = self.classifier(h).squeeze(1)  # (N,)
        return logits


class LitSpectraPerceiver(BaseBinaryModule):
    def __init__(
        self,
        C: int,
        W: int,
        d_model: int,
        dim_feedforward: int,
        nhead: int,
        dropout: float,
        activation: str,
        max_time: float,
        num_latents: int,
        perceiver_layers: int,
        zero_inputs_at_padding: bool,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        pos_weight: float,
        domain_map: dict | None,
        seed: int | None,
    ):
        self.C = C
        self.W = W
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.nhead = nhead
        self.dropout = dropout
        self.activation = activation
        self.max_time = max_time
        self.num_latents = num_latents
        self.perceiver_layers = perceiver_layers
        self.zero_inputs_at_padding = zero_inputs_at_padding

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

        self.val_egg_ids = []

    def _build_model(self):
        network = SpectraPerceiver(
            C=self.C,
            W=self.W,
            d_model=self.d_model,
            dim_feedforward=self.dim_feedforward,
            nhead=self.nhead,
            dropout=self.dropout,
            activation=self.activation,
            max_time=self.max_time,
            num_latents=self.num_latents,
            perceiver_layers=self.perceiver_layers,
            zero_inputs_at_padding=self.zero_inputs_at_padding,
        )
        return network

    def forward(self, x, t, lengths, src_key_padding_mask=None):
        x_norm = self.normalize(x)
        out = self.network(
            x_norm, t, lengths, src_key_padding_mask=src_key_padding_mask
        )  # type: ignore
        return out

    def step_loss(self, batch):
        x_padded, t_padded, y_padded, padding_mask, lengths, domains, egg_ids = batch
        out = self(
            x_padded, t_padded, lengths, src_key_padding_mask=padding_mask
        )  # (N, )
        batch_idx = torch.arange(y_padded.size(0))  # (N,)
        y = y_padded[batch_idx, lengths - 1]  # (N,)
        bce_loss = self.criterion_bce(out, y)

        metrics = {
            "bce_loss": bce_loss,
            "y_hat": out.detach(),
            "y": y,
            "domain": domains,
            "egg_id": egg_ids,
        }
        return metrics

    def validation_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Val/loss", metrics["bce_loss"], on_step=False, on_epoch=True, prog_bar=True
        )
        self.val_logits.append(metrics["y_hat"].detach())
        self.val_ytrues.append(metrics["y"].detach())
        self.val_domains.append(metrics["domain"].detach())
        self.val_egg_ids.append(metrics["egg_id"].detach())
        return metrics["bce_loss"]

    def predict_step(self, batch, batch_idx):
        with torch.no_grad():
            x_padded, t_padded, y_padded, padding_mask, lengths, domains, egg_ids = (
                batch
            )
            logits = self(
                x_padded, t_padded, lengths, src_key_padding_mask=padding_mask
            )  # (N, )

        return logits.detach().cpu(), domains.detach().cpu(), egg_ids.detach().cpu()

    def on_validation_epoch_end(self):
        all_logits = torch.cat(self.val_logits, dim=0)
        all_yprob = self.logit_to_prob(all_logits)
        all_ytrue = torch.cat(self.val_ytrues, dim=0)
        all_domains = torch.cat(self.val_domains, dim=0)
        all_eggids = torch.cat(self.val_egg_ids, dim=0)
        unique_domains = torch.unique(all_domains)
        for domain in unique_domains:
            config = self.domain_map.get(domain.item(), f"{domain}")
            mask = all_domains == domain
            domain_yprob = all_yprob[mask]
            domain_ytrue = all_ytrue[mask]
            domain_eggids = all_eggids[mask]

            avg_ytrue, avg_yprob, _ = self.average_logits_ytrue(
                domain_ytrue, domain_yprob, domain_eggids
            )

            self._log_metrics(
                avg_yprob, avg_ytrue, prefix="Val_", suffix=f"_raw/{config}"
            )
            avg_yprob_adj = self._adjust_predictions_to_prior(avg_yprob)
            self._log_metrics(
                avg_yprob_adj, avg_ytrue, prefix="Val_", suffix=f"_adj/{config}"
            )
        self.val_logits.clear()
        self.val_ytrues.clear()
        self.val_domains.clear()
        self.val_egg_ids.clear()

    def average_logits_ytrue(
        self, y_true: torch.Tensor, y_pred: torch.Tensor, group_ids: torch.Tensor
    ):
        """
        Averages y_true and y_pred logits based on group_ids.
        Args:
            y_true (torch.Tensor): Ground truth labels, shape (N,), float32.
            y_pred (torch.Tensor): Predicted logits, shape (N,), float32.
            group_ids (torch.Tensor): Group identifiers for averaging, shape (N,), torch.int64 (long).
        Returns:
            avg_y_true (torch.Tensor): Averaged ground truth labels per group.
            avg_y_pred (torch.Tensor): Averaged predicted logits per group.
        """

        unique_ids, inverse, counts = torch.unique(
            group_ids, return_inverse=True, return_counts=True
        )

        # 2. Sum logits per group
        sum_y_pred = torch.zeros_like(unique_ids, dtype=y_pred.dtype)
        sum_y_pred.index_add_(0, inverse, y_pred)

        # 3. Sum y_true per group
        sum_y_true = torch.zeros_like(unique_ids, dtype=y_true.dtype)
        sum_y_true.index_add_(0, inverse, y_true)

        # 4. Average
        avg_y_pred = sum_y_pred / counts
        avg_y_true = sum_y_true / counts
        return avg_y_true, avg_y_pred, unique_ids
