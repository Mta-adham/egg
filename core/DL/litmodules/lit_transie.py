from .base_binary_module import BaseBinaryModule
from .lit_spectra_transformer import (
    create_causal_mask,
    create_positional_encoding,
)
from .load_checkpoint import CheckpointLoader
from .lit_transformer_vae import LitTransformerVAE

import torch.nn as nn
import torch


def normalize_binned_padded(X_padded, t_padded, padding_mask, means, stds, bin_edges):
    """
    X_padded:     (N, T, C, W)
    t_padded:     (N, T)
    padding_mask: (N, T) True = padded
    means/stds:   (B, C, W)
    bin_edges:    (B+1,)
    """
    B = means.shape[0]

    # ---------------------------------------------------------
    # assign bins for padded batch
    # ---------------------------------------------------------
    t_bin = torch.bucketize(t_padded, bin_edges) - 1
    t_bin = t_bin.clamp(0, B - 1)  # ensure valid range

    # ---------------------------------------------------------
    # select stats: (N,T,C,W)
    # ---------------------------------------------------------
    mu = means[t_bin]  # fancy indexing
    sigma = stds[t_bin]

    # ---------------------------------------------------------
    # normalize
    # ---------------------------------------------------------
    X_norm = (X_padded - mu) / sigma

    # zero out padded positions
    X_norm = X_norm.masked_fill(padding_mask[..., None, None], 0.0)

    return X_norm


class ContextHead(nn.Module):
    def __init__(
        self,
        cond_input_dim: int,
        cond_hidden_dim: int,
        cond_output_dim: int,
        dropout_p: float,
    ):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(cond_input_dim, cond_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        )

        self.gamma = nn.Linear(cond_hidden_dim, cond_output_dim)
        self.beta = nn.Linear(cond_hidden_dim, cond_output_dim)

        # gamma weight near zero → output around bias (1.0)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        # beta weight near zero → output around bias (0.0)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # x : (N, d_model)
        context_feat = self.input_projection(
            context
        )  # (N, cond_input_dim) -> (N, cond_hidden_dim)
        gamma = self.gamma(context_feat)  # (N, cond_hidden_dim) -> (N, cond_output_dim)
        beta = self.beta(context_feat)  # (N, cond_hidden_dim) -> (N, cond_output_dim)
        out = gamma * x + beta  # (N, cond_output_dim)
        return out


class Transie(nn.Module):
    def __init__(
        self,
        C=2,
        W=54,
        d_model=32,
        dim_feedforward=32,
        nhead=4,
        dropout=0.5,
        num_layers=1,
        activation="relu",  # relu, gelu, linear
        max_time=12.0,
        pos_base=16,
    ):
        super().__init__()
        self.C = C
        self.W = W
        self.input_dim = C * W
        self.d_model = d_model
        self.max_time = max_time
        self.pos_base = pos_base

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Flatten(start_dim=2),  # (N, L, C, W) -> (N, L, C*W)
            nn.Linear(self.input_dim, d_model),  # (N, L, C*W) -> (N, L, d_model)
        )

        # # ------------------------------
        # # ---- create CLS token -------
        # # ------------------------------
        # self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        # # ------------------------------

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

        self.last_dropout = nn.Dropout(dropout)

        # Output layers - predict at each time step
        self.classifier = nn.Linear(d_model, 1)

    def extract(
        self, x, t_padded, lengths, causal_mask=None, src_key_padding_mask=None
    ):
        # Project input to d_model dimensions
        x = self.input_projection(x)  # (N, L, C, W) -> (N, L, d_model)

        pos_enc = create_positional_encoding(
            t_padded, self.max_time, self.d_model, base=self.pos_base
        )

        # # ------------------------------
        # # ---- prepend CLS token -------
        # # ------------------------------
        # N = x.size(0)
        # cls_tok = self.cls_token.expand(N, 1, -1)  # (N, 1, d_model)
        # x = torch.cat([cls_tok, x], dim=1)  # (N, L+1, d_model)

        # # Shift positional encoding to match (CLS has no pos enc)
        # pos_enc = torch.cat(
        #     [torch.zeros(N, 1, self.d_model, device=x.device), pos_enc], dim=1
        # )
        # # ---------------------------

        # Add positional encoding to input embeddings
        x = x + pos_enc

        # # ------------------------------
        # # ---- Update masks for CLS ----
        # # ------------------------------
        # if src_key_padding_mask is not None:
        #     # padding mask: False = valid, True = pad
        #     cls_pad = torch.zeros(
        #         (N, 1), dtype=src_key_padding_mask.dtype, device=x.device
        #     )
        #     src_key_padding_mask = torch.cat([cls_pad, src_key_padding_mask], dim=1)

        # if causal_mask is not None:
        #     # Expand causal mask to size (L+1, L+1)
        #     causal_mask = nn.functional.pad(causal_mask, (1, 0, 1, 0), value=False)
        # # ---------------------------

        # Transformer
        h = self.transformer(
            x, mask=causal_mask, src_key_padding_mask=src_key_padding_mask
        )  # (N, L, d_model)

        # # CLS token output
        # h_cls = h[:, 0, :]  # (N, d_model)

        # Average over time dimension
        h = self.average_last_tokens(
            h, lengths, src_key_padding_mask=src_key_padding_mask
        )  # -> # (N, d_model)

        h = self.last_dropout(h)

        return h

    def classify(self, h):
        output = self.classifier(h).squeeze(1)  # (N, d_model) -> (N, )
        return output

    def forward(
        self, x, t_padded, lengths, causal_mask=None, src_key_padding_mask=None
    ):
        h = self.extract(
            x,
            t_padded,
            lengths,
            causal_mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )
        output = self.classify(h)  # (N,)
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


class LitTransie(BaseBinaryModule):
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
        embedding_model_chkpt_path: str,
        cond_hidden_dim: int,
        cond_output_dim: int,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        pos_weight: float,
        domain_map: dict | None,
        seed: int | None,
    ):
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

        self.network = Transie(
            C=C,
            W=W,
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            nhead=nhead,
            dropout=dropout,
            num_layers=num_layers,
            activation=activation,
            max_time=max_time,
            pos_base=pos_base,
        )
        self.embedding_model_chkpt_path = embedding_model_chkpt_path
        self.embedding_model = self._load_embedding_model()
        self.context_head = ContextHead(
            cond_input_dim=self.embedding_model.network.latent_dim,
            cond_hidden_dim=cond_hidden_dim,
            cond_output_dim=cond_output_dim,
            dropout_p=dropout,
        )
        self.val_egg_ids = []

    def forward(self, x, t, lengths, src_key_padding_mask=None):
        # x ~ (N, L, C, W)
        x_norm = self.normalize(x)
        causal_mask = create_causal_mask(x)

        mu_embed = self.embedding_model.embed(
            x,
            t,
            lengths,
            causal_mask=causal_mask,
            padding_mask=src_key_padding_mask,
        )  # (N, latent_dim)

        h = self.network.extract(
            x_norm,
            t,
            lengths,
            causal_mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )  # type: ignore

        h = self.context_head(h, mu_embed)  # (N, d_model)

        out = self.network.classify(h)  # (N, )

        return out

    def step_loss(self, batch):
        x_padded, t_padded, y_padded, padding_mask, lengths, domains, egg_ids = batch

        logits = self(
            x_padded, t_padded, lengths, src_key_padding_mask=padding_mask
        )  # (N, )

        batch_idx = torch.arange(y_padded.size(0))  # (N,)
        y = y_padded[batch_idx, lengths - 1]  # (N,)
        bce_loss = self.criterion_bce(logits, y)

        metrics = {
            "bce_loss": bce_loss,
            "y_hat": logits,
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

            avg_ytrue, avg_yprob = self._average_logits_ytrue(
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
        self._manual_scheduler_step()

    def _average_logits_ytrue(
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
        return avg_y_true, avg_y_pred

    def _load_embedding_model(self):
        checkpoint_loader = CheckpointLoader(self.embedding_model_chkpt_path, path_type="wandb")
        embedding_model = checkpoint_loader.load_checkpoint(LitTransformerVAE, True)
        return embedding_model
