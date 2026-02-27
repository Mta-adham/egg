from abc import ABC

import torch
import torch.nn as nn

from ...prediction.lib.adjuster.prior_adjuster import PriorAdjuster
from ..utils import compute_metrics
from .base_module import BaseLitModule


class BaseTransformerClassifier(BaseLitModule, ABC):
    def __init__(
        self,
        means,
        stds,
        lr=2e-4,
        lr_epoch_step=100,
        weight_decay=0.0,
        pos_weight=1.0,
        domain_map: dict | None = None,
        seed=None,
        **kwargs,
    ):
        super().__init__(
            means=means,
            stds=stds,
            lr=lr,
            lr_epoch_step=lr_epoch_step,
            weight_decay=weight_decay,
            seed=seed,
            **kwargs,
        )

        self.pos_weight = pos_weight
        pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32)
        self.domain_map = domain_map if domain_map is not None else {}
        self.criterion_bce = nn.BCEWithLogitsLoss(
            reduction="mean", pos_weight=pos_weight_tensor
        )
        self.val_logits = []
        self.val_ytrues = []
        self.val_domains = []
        self.train_logits = []
        self.train_ytrues = []
        self.val_egg_ids = []
        self.pa = PriorAdjuster(verbose=False)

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

    def training_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Train/loss",
            metrics["bce_loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.train_logits.append(metrics["y_hat"].detach())
        self.train_ytrues.append(metrics["y"].detach())
        return metrics["bce_loss"]

    def validation_step(self, batch, batch_idx):
        metrics = self.step_loss(batch)
        self.log(
            "Val/loss", metrics["bce_loss"], on_step=False, on_epoch=True, prog_bar=True
        )
        self.val_logits.append(metrics["y_hat"].detach())
        self.val_ytrues.append(metrics["y"].detach())
        self.val_domains.append(metrics["domain"].detach().long())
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

    def on_train_epoch_end(self):
        # For training metrics, we do not separate by domain, for simplicity
        all_logits = torch.cat(self.train_logits, dim=0)
        all_yprob = self.logit_to_prob(all_logits)
        all_ytrue = torch.cat(self.train_ytrues, dim=0)

        _, accuracy, _, _, E_pos = compute_metrics(
            all_yprob, all_ytrue, array_type="torch"
        )
        self.log(
            "Train/accuracy", accuracy, on_step=False, on_epoch=True, prog_bar=False
        )
        self.log("Train/E[Female]", E_pos, on_step=False, on_epoch=True)
        self.train_logits.clear()
        self.train_ytrues.clear()
        self._log_lr()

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

    def logit_to_prob(self, logits):
        return torch.sigmoid(logits)

    def _adjust_predictions_to_prior(self, y_probs: torch.Tensor) -> torch.Tensor:
        y_probs_adj = self.pa.adjust_probability_tensor(y_probs)
        return y_probs_adj

    def _log_metrics(
        self,
        y_probs: torch.Tensor,
        y_true: torch.Tensor,
        prefix: str = "Val/",
        suffix: str = "",
    ):
        _, accuracy, _, _, E_pos = compute_metrics(y_probs, y_true, array_type="torch")

        self.log(
            f"{prefix}Accuracy{suffix}",
            accuracy,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            f"{prefix}E[Female]{suffix}",
            E_pos,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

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
