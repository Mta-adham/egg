import logging

import lightning as L
from torch.utils.data import DataLoader

from ..dataset import EggXarrayDataset

logger = logging.getLogger(__name__)


class EggXarrayDataModule(L.LightningDataModule):
    def __init__(
        self,
        source_configs,
        target_configs,
        norm_axis: tuple | list = (0,),
        batch_size: int = 64,
        num_workers: int = 0,
        ts_config_kwargs: dict | None = None,
    ):
        super().__init__()
        self._setup_done = False
        self.source_configs = source_configs
        self.target_configs = target_configs
        self.norm_axis = norm_axis
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.ts_config_kwargs = ts_config_kwargs or {}
        self.dataset_cls = EggXarrayDataset

    def setup(self, stage=None):
        if self._setup_done:
            logger.debug("DataModule Setup: Already done, skipping setup.")
            return
        logger.debug(
            f"DataModule Setup: Creating train dataset from {self.source_configs}"
        )

        self.train_dataset = self.dataset_cls(
            config_names=self.source_configs,
            norm_axis=tuple(self.norm_axis),
            **self.ts_config_kwargs,
        )
        logger.debug(
            f"DataModule Setup: Setting val dataset from {self.target_configs}"
        )
        self.val_dataset = self.dataset_cls(
            config_names=self.target_configs,
            norm_axis=tuple(self.norm_axis),
            **self.ts_config_kwargs,
        )
        self._setup_done = True

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
