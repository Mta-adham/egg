import torch
import torch.nn as nn
import torch.nn.functional as F
from altair import X

from .base_transformer_classifier import BaseTransformerClassifier


def create_causal_mask(x):
    seq_len = x.size(1)
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1
    ).to(x.device)
    return causal_mask


class MLPTimeProjection(nn.Module):
    def __init__(self, d_model: int, max_time: float, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time
        self.fc = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t_padded: torch.Tensor) -> torch.Tensor:
        t_padded = t_padded / self.max_time  # Normalize to [0, 1]
        t_expanded = t_padded.unsqueeze(-1)  # (N, L, 1)
        t_proj = self.fc(t_expanded)  # (N, L, d_model)

        return t_proj


class MLPTimeDeltaProjection(nn.Module):
    def __init__(self, d_model: int, max_time: float, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time
        self.fc = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t_padded: torch.Tensor) -> torch.Tensor:
        t_padded = t_padded / self.max_time  # Normalize to [0, 1]
        t_delta = self.create_delta(t_padded)  # -> (N, L)
        t_delta = t_delta.unsqueeze(-1)  # -> (N, L, 1)
        t_proj = self.fc(t_delta)  # (N, L, d_model)
        return t_proj

    def create_delta(self, t: torch.Tensor) -> torch.Tensor:
        t_delta_tmp = t.diff(dim=1)
        zero_prefix = torch.zeros(
            t_delta_tmp.size(0), 1, dtype=t.dtype, device=t.device
        )
        t_delta = torch.concat([zero_prefix, t_delta_tmp], dim=1)
        return t_delta


class AttentionPooling(nn.Module):
    """
    Attention pooling over last-layer transformer outputs.

    Inputs:
        x:    (B, L, D) transformer hidden states
        mask: (B, L)    boolean mask; True = invalid token, False = valid token
    Output:
        pooled: (B, D)
    """

    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        # x: (B, L, D)
        # mask: (B, L) with True = invalid token

        scores = self.attn(x).squeeze(-1)  # (B, L)

        # Mask invalid tokens by setting them to very negative before softmax
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        weights = F.softmax(scores, dim=1)  # (B, L)

        # Weighted pooling
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (B, D)

        return pooled


class SpectraTransformer(nn.Module):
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
        self.time_delta_projection = MLPTimeDeltaProjection(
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
        output = self._original_forward(x, t_padded, lengths, src_key_padding_mask)
        return output

    def attention_pool_last_tokens(self, h, src_key_padding_mask):
        pooled = self.attn_pooling(h, src_key_padding_mask)  # (N, d_model)
        return pooled

    def _original_forward(self, x, t_padded, lengths, src_key_padding_mask):
        # Project input to d_model dimensions
        x = self.input_projection(x)  # (N, L, C, W) -> (N, L, d_model)

        # Timestamp encoding
        time_enc = self.time_projection(t_padded)
        delta_enc = self.time_delta_projection(t_padded)

        # Add positional encoding to input embeddings
        x = x + time_enc + delta_enc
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

        # Predict
        output = self.classifier(pooled_token).squeeze(1)  # (N, )

        return output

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


class LitSpectraTransformer(BaseTransformerClassifier):
    def __init__(
        self,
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
        network = SpectraTransformer(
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
