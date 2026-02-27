import torch
import torch.nn as nn
from torch import optim
import lightning as L
import numpy as np
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseLitModule(L.LightningModule, ABC):
    def __init__(
        self,
        means: torch.Tensor,
        stds: torch.Tensor,
        lr: float,
        lr_epoch_step: int,
        weight_decay: float,
        seed: int | None,
        **kwargs,
    ):
        super().__init__()
        self.lr = lr
        self.lr_epoch_step = lr_epoch_step
        self.weight_decay = weight_decay
        self.save_hyperparameters(ignore=["means", "stds"])
        self.register_buffer("means", means)
        self.register_buffer("stds", stds)
        self._seed_model(seed)
        self.network = self._build_model()

    @abstractmethod
    def _build_model(self) -> nn.Module:
        """Abstract property that must be implemented by child classes"""
        pass

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.lr_epoch_step, gamma=0.5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,  # apply every step
            },
        }

    def _log_lr(self):
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr, prog_bar=False, on_step=False, on_epoch=True)

    def _seed_model(self, seed: int | None):
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            np.random.seed(seed)

    def normalize(self, x):
        return (x - self.means) / self.stds

    def denormalize(self, x):
        return (x * self.stds) + self.means
