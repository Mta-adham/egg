import torch
import torch.nn as nn

from .base_transformer_classifier import BaseTransformerClassifier
from .lit_spectra_transformer import (
    AttentionPooling,
    MLPTimeProjection,
)


class ShiftEstimatorTransformer(nn.Module):
    """
    Small transformer that predicts per sample time shift c from (X, t).

    Inputs:
        h: (N, L, d_model)
        src_key_padding_mask: (N, L) True for pad

    Outputs:
        c: (N, 1) constrained to [-max_shift, +max_shift]
    """

    def __init__(
        self,
        d_model: int,
        max_shift: float,
    ):
        super().__init__()
        self.max_shift = max_shift

        self.input_proj = nn.Linear(d_model, d_model)

        self.pool = AttentionPooling(d_model)

        self.output_proj = nn.Linear(d_model, 1)

        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        h: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.input_proj(h)  # (N, L, d_model) -> (N, L, d_model)
        pooled = self.pool(h, src_key_padding_mask)  # (N, L, d_model) -> (N, d_model)
        raw = self.output_proj(pooled)  # (N, d_model) -> (N, 1)
        c = self.max_shift * torch.tanh(raw)  # -> (N, 1)
        return c


class TimeshiftTransformer(nn.Module):
    def __init__(
        self,
        C=2,
        W=54,
        d_model=32,
        dim_feedforward=128,
        nhead=4,
        dropout=0.2,
        num_layers=1,
        activation="relu",  # relu, gelu, linear
        max_time=12.0,
        pos_base=16,
    ):
        super().__init__()

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Flatten(start_dim=2, end_dim=3), nn.Linear(C * W, d_model)
        )
        self.time_projection = MLPTimeProjection(
            d_model=d_model, max_time=max_time, dropout=dropout
        )

        self.shift_estimator = ShiftEstimatorTransformer(
            d_model=d_model,
            max_shift=1.5,
        )

        # Transformer
        if activation == "linear":
            activation_fn = nn.Identity()
        elif (activation == "relu") or (activation == "gelu"):
            activation_fn = activation
        else:
            raise ValueError(f"Unsupported activation function {activation}.")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation=activation_fn,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.attn_pooling = AttentionPooling(d_model=d_model)

        # Output layers - predict at each time step
        self.classifier = nn.Linear(d_model, 1)

        # Positional encoding parameters
        self.d_model = d_model
        self.max_time = max_time
        self.pos_base = pos_base

    def forward(self, x, t_padded, lengths, src_key_padding_mask):
        """
        Args:
            x: (N, L, C, W). Will be projected to (N, L, d_model)
            t_padded: (N, L) real timestamps, padded to L
            lengths: (N,) sequence lengths (optional)
            src_key_padding_mask: (N, L) True = pad, False = valid

        Returns:
            output: (N, L) logits at each time step
        """
        h = self.forward_h(x, t_padded, src_key_padding_mask)

        c = self.shift_estimator(h, src_key_padding_mask)  # -> (N, 1)

        t_padded_corrected = t_padded + c  # (N, L) + (N, 1) -> (N, L)

        h2 = self.forward_h(x, t_padded_corrected, src_key_padding_mask)

        logits = self.from_h_to_logits(h2, src_key_padding_mask)

        return logits, c

    def forward_h(self, x, t_padded, src_key_padding_mask):
        """
        Args:
            x: (N, L, C, W). Will be projected to (N, L, d_model)
            t_padded: (N, L) real timestamps, padded to L
            src_key_padding_mask: (N, L) True = pad, False = valid

        Returns:
            output: (N, L) logits at each time step
        """
        # Project input to d_model dimensions
        x = self.input_projection(x)  # (N, L, C, W) -> (N, L, d_model)

        # Timestamp encoding
        pos_enc = self.time_projection(t_padded)

        # Add positional encoding to input embeddings
        x = x + pos_enc
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)

        # Apply transformer

        h = self.transformer(
            x, mask=None, src_key_padding_mask=src_key_padding_mask
        )  # -> (N, L, d_model)
        return h

    def from_h_to_logits(self, h, src_key_padding_mask):
        pooled_token = self.attention_pool_last_tokens(
            h, src_key_padding_mask=src_key_padding_mask
        )  # (N, d_model)

        # Predict
        logits = self.classifier(pooled_token).squeeze(1)  # (N, )
        return logits

    def attention_pool_last_tokens(self, h, src_key_padding_mask):
        pooled = self.attn_pooling(h, src_key_padding_mask)  # (N, d_model)
        return pooled

    def average_last_tokens(self, h, lengths, src_key_padding_mask=None):
        # Average over time dimension
        if src_key_padding_mask is None:
            h = torch.mean(h, dim=1)  # -> (N, d_model)
        else:
            valid_mask = (~src_key_padding_mask).float()  # (N, L)
            summed_tokens = torch.sum(
                h * valid_mask.unsqueeze(-1), dim=1
            )  # (N, L, d_model) -> (N, d_model)
            h = summed_tokens / lengths.unsqueeze(1)  # (N, d_model)
        return h


class LitTimeshiftTransformer(BaseTransformerClassifier):
    def __init__(
        self,
        c_reg: float,
        C: int,
        W: int,
        d_model: int,
        dim_feedforward: int,
        nhead: int,
        dropout: float,
        num_layers: int,
        activation: str,  # relu, gelu, linear
        max_time: float,
        pos_base: int,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        pos_weight: float,
        domain_map: dict | None,
        seed: int | None,
    ):
        self.c_reg = c_reg
        self.C = C
        self.W = W
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.nhead = nhead
        self.dropout = dropout
        self.num_layers = num_layers
        self.activation = activation
        self.max_time = max_time
        self.pos_base = pos_base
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
        # self.automatic_optimization = False

    def _build_model(self):
        network = TimeshiftTransformer(
            C=self.C,
            W=self.W,
            d_model=self.d_model,
            dim_feedforward=self.dim_feedforward,
            nhead=self.nhead,
            dropout=self.dropout,
            num_layers=self.num_layers,
            activation=self.activation,
            max_time=self.max_time,
            pos_base=self.pos_base,
        )
        return network

    def step_loss(self, batch):
        x_padded, t_padded, y_padded, padding_mask, lengths, domains, egg_ids = batch
        out = self(
            x_padded, t_padded, lengths, src_key_padding_mask=padding_mask
        )  # (N, )
        y_hat, c = out
        batch_idx = torch.arange(y_padded.size(0))  # (N,)
        y = y_padded[batch_idx, lengths - 1]  # (N,)
        bce_loss = self.criterion_bce(y_hat, y)

        shift_loss = self.c_reg * torch.mean(c**2)
        loss = bce_loss + shift_loss

        c_std = c.squeeze().std().detach()
        metrics = {
            "loss": loss,
            "y_hat": y_hat.detach(),
            "y": y,
            "c_std": c_std,
            "domain": domains,
            "egg_id": egg_ids,
        }
        return metrics

    def training_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Train/loss",
            metrics["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "Train/c_std",
            metrics["c_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.train_logits.append(metrics["y_hat"].detach())
        self.train_ytrues.append(metrics["y"].detach())
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Val/loss", metrics["loss"], on_step=False, on_epoch=True, prog_bar=True
        )
        self.log(
            "Val/c_std",
            metrics["c_std"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.val_logits.append(metrics["y_hat"].detach())
        self.val_ytrues.append(metrics["y"].detach())
        self.val_domains.append(metrics["domain"].detach().long())
        self.val_egg_ids.append(metrics["egg_id"].detach())
        return metrics["loss"]
