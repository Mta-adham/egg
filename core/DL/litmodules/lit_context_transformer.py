import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_transformer_classifier import BaseTransformerClassifier
from .lit_patchy import PretrainedContextHead
from .lit_spectra_transformer import (
    AttentionPooling,
    MLPTimeProjection,
    create_causal_mask,
)


class BasicFiLM(nn.Module):
    def __init__(self, context_dim: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.gamma = nn.Linear(context_dim, d_model)
        self.beta = nn.Linear(context_dim, d_model)

        # gamma weight near zero → output around bias (1.0)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        # beta weight near zero → output around bias (0.0)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.tensor, float32):
                Shape = (B, L, d_model)
            context (torch.tensor, float32):
                Shape = (B, context_dim)
        Returns:
            out (torch.tensor, float32):
                Shape = (B, L, d_model)
        """

        gamma = self.gamma(context)  # (B, context_dim) -> (B, d_model)
        beta = self.beta(context)  # (B, context_dim) -> (B, d_model)

        gamma = gamma.unsqueeze(1).expand(-1, x.size(1), -1)  # (N, L, d_model)

        beta = beta.unsqueeze(1).expand(-1, x.size(1), -1)  # (N, L, d_model)

        return gamma * x + beta


class ContextTransformer(nn.Module):
    def __init__(
        self,
        bvae_chkpt_path: str,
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

        self.pch = PretrainedContextHead(
            input_dim=128,
            output_dim=d_model,
            bvae_chkpt_path=bvae_chkpt_path,
            chkpt_path_type="wandb",
            nonlinear=True,
            dropout_p=0.2,
        )

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Flatten(start_dim=2, end_dim=3), nn.Linear(C * W, d_model)
        )
        self.time_projection = MLPTimeProjection(
            d_model=d_model, max_time=max_time, dropout=dropout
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

        self.last_layer_norm = nn.LayerNorm(d_model)

        # Output layers - predict at each time step
        self.classifier = nn.Linear(d_model, 1)

        # Positional encoding parameters
        self.d_model = d_model
        self.max_time = max_time
        self.pos_base = pos_base

    def forward(self, x, x_grid, t_padded, lengths, src_key_padding_mask):
        """
        Args:
            x (torch.tensor, float32):
                Shape = (N, L, C, W). Will be projected to (N, L, d_model)
            x_grid (torch.tensor, float32):
                Shape = (N, 2, T, W') where W' = W // 4. x being interpolated to time grid for contextualization
            t_padded (torch.tensor, float32):
                Shape = (N, L) real timestamps, padded to L.
            lengths (torch.tensor, int64):
                Shape = (N, ) lengths of each sequence before padding.
            src_key_padding_mask (torch.tensor, bool):
                Shape = (N, L) True = pad, False = valid

        Returns:
            output (torch.tensor, float32):
                Shape = (N, ) logit for each sample.
        """
        # Project input to d_model dimensions
        x = self.input_projection(x)  # (N, L, C, W) -> (N, L, d_model)

        # Timestamp encoding
        pos_enc = self.time_projection(t_padded)  # (N, L)  -> (N, L, d_model)

        # Contextualization with pretrained BVAE
        embed = self.pch(x_grid)  # (N, 2, T, W') -> (N, d_model)
        embed = embed.unsqueeze(1).expand(-1, x.size(1), -1)  # (N, L, d_model)

        # Add positional encoding to input embeddings
        x = x + pos_enc + embed
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)

        # Apply transformer
        # Create causal mask for autoregressive processing
        # causal_mask = create_causal_mask(x)

        h = self.transformer(
            x, mask=None, src_key_padding_mask=src_key_padding_mask
        )  # -> (N, L, d_model)

        pooled_token = self.attention_pool_last_tokens(
            h, src_key_padding_mask=src_key_padding_mask
        )  # (N, d_model)
        pooled_token = self.last_layer_norm(pooled_token)  # (N, d_model)

        # Predict
        output = self.classifier(pooled_token).squeeze(1)  # (N, )
        return output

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


class LitContextTransformer(BaseTransformerClassifier):
    def __init__(
        self,
        bvae_chkpt_path: str,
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
        self.bvae_chkpt_path = bvae_chkpt_path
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

    def _build_model(self):
        network = ContextTransformer(
            bvae_chkpt_path=self.bvae_chkpt_path,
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

    def forward(self, x, x_grid, t, lengths, src_key_padding_mask=None):
        x_norm = self.normalize(x)
        out = self.network(
            x_norm, x_grid, t, lengths, src_key_padding_mask=src_key_padding_mask
        )  # type: ignore
        return out

    def step_loss(self, batch):
        (
            x_padded,
            x_grid,
            t_padded,
            y_padded,
            padding_mask,
            lengths,
            domains,
            egg_ids,
        ) = batch
        out = self(
            x_padded, x_grid, t_padded, lengths, src_key_padding_mask=padding_mask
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

    def predict_step(self, batch, batch_idx):
        with torch.no_grad():
            (
                x_padded,
                x_grid,
                t_padded,
                y_padded,
                padding_mask,
                lengths,
                domains,
                egg_ids,
            ) = batch
            logits = self(
                x_padded, x_grid, t_padded, lengths, src_key_padding_mask=padding_mask
            )  # (N, )

        return logits.detach().cpu(), domains.detach().cpu(), egg_ids.detach().cpu()
