from abc import ABC

import torch
import torch.nn as nn

from ...prediction.lib.adjuster.prior_adjuster import PriorAdjuster
from ..utils import compute_metrics
from .base_module import BaseLitModule


class BaseBinaryModule(BaseLitModule, ABC):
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
        self.pa = PriorAdjuster(verbose=False)

    def forward(self, x):
        out = self.normalize(x)
        out = self.network(out)  # type: ignore
        return out

    def step_loss(self, batch):
        x, y, domain = batch
        y_hat = self(x)
        bce_loss = self.criterion_bce(y_hat, y)
        metrics = {
            "bce_loss": bce_loss,  # tensor scalar
            "y_hat": y_hat,  # logits, (N, ), torch.float32
            "y": y,  # (N, ), torch.float32
            "domain": domain,  # (N, ) long
        }
        return metrics

    def compute_accuracy(self, y_prob, y):
        # y_prob: (N, ) float32, probabilities after sigmoid (not logits)
        # y: (N, ) float32, with [0.0, 1.0] for nn.BCEWithLogitsLoss
        preds = y_prob > 0.5
        correct = (preds == y.bool()).float()
        accuracy = correct.sum() / len(correct)
        return accuracy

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
        return metrics["bce_loss"]

    def on_train_epoch_end(self):
        all_logits = torch.cat(self.train_logits, dim=0)
        all_yprob = self.logit_to_prob(all_logits)
        all_ytrue = torch.cat(self.train_ytrues, dim=0)
        accuracy = self.compute_accuracy(all_yprob, all_ytrue)
        E_pos = torch.sum(all_yprob) / len(all_ytrue)
        self.log(
            "Train/accuracy", accuracy, on_step=False, on_epoch=True, prog_bar=False
        )
        self.log("Train/E[Female]", E_pos.item(), on_step=False, on_epoch=True)
        self.train_logits.clear()
        self.train_ytrues.clear()
        self._log_lr()

    def on_validation_epoch_end(self):
        all_logits = torch.cat(self.val_logits, dim=0)
        all_yprob = self.logit_to_prob(all_logits)
        all_ytrue = torch.cat(self.val_ytrues, dim=0)
        all_domains = torch.cat(self.val_domains, dim=0)
        unique_domains = torch.unique(all_domains)
        for domain in unique_domains:
            config = self.domain_map.get(domain.item(), f"{domain}")
            mask = all_domains == domain
            domain_yprob = all_yprob[mask]
            domain_ytrue = all_ytrue[mask]
            self._log_metrics(
                domain_yprob, domain_ytrue, prefix="Val_", suffix=f"_raw/{config}"
            )
            domain_yprob_adj = self._adjust_predictions_to_prior(domain_yprob)
            self._log_metrics(
                domain_yprob_adj, domain_ytrue, prefix="Val_", suffix=f"_adj/{config}"
            )
        self.val_logits.clear()
        self.val_ytrues.clear()
        self.val_domains.clear()

    def logit_to_prob(self, logits):
        return torch.sigmoid(logits)

    def on_after_backward(self):
        total_norm = torch.norm(
            torch.stack(
                [
                    p.grad.detach().norm(2)
                    for p in self.parameters()
                    if p.grad is not None
                ]
            )
        )
        self.log("grad_norm", total_norm, on_step=False, on_epoch=True)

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
        # self.log(
        #     f"{prefix}weighted_f1{suffix}",
        #     weighted_f1,
        #     on_step=False,
        #     on_epoch=True,
        #     prog_bar=False,
        # )
        # self.log(
        #     f"{prefix}Precision{suffix}",
        #     precision,
        #     on_step=False,
        #     on_epoch=True,
        #     prog_bar=False,
        # )
        # self.log(
        #     f"{prefix}Recall{suffix}",
        #     recall,
        #     on_step=False,
        #     on_epoch=True,
        #     prog_bar=False,
        # )
