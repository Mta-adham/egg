import logging

import lightning as L
from torch.utils.data import DataLoader

from ..dataset.egg_rnn_dataset import EggRNNDataset, collate_fn
from ..dataset.egg_rnngrid_dataset import EggRNNGridDataset, collate_fn_RNNGrid

logger = logging.getLogger(__name__)


class EggRNNDataModule(L.LightningDataModule):
    def __init__(
        self,
        source_configs,
        target_configs,
        norm_axis: tuple | list = (0,),
        feature_shape: str = "NCW",
        filter_sex: bool = True,
        uniform_token_drop: bool = False,
        max_t: float | None = None,
        t_noise_std: float | None = None,
        batch_size: int = 64,
        num_workers: int = 0,
    ):
        super().__init__()
        self._setup_done = False
        self.source_configs = source_configs
        self.target_configs = target_configs
        self.norm_axis = norm_axis
        self.feature_shape = feature_shape
        self.filter_sex = filter_sex
        self.uniform_token_drop = uniform_token_drop
        self.max_t = max_t
        self.t_noise_std = t_noise_std
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataset_cls = EggRNNDataset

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
            feature_shape=self.feature_shape,
            filter_sex=self.filter_sex,
            uniform_token_drop=self.uniform_token_drop,
            max_t=self.max_t,
            t_noise_std=self.t_noise_std,
        )
        logger.debug(
            f"DataModule Setup: Setting val dataset from {self.target_configs}"
        )
        self.val_dataset = self.dataset_cls(
            config_names=self.target_configs,
            norm_axis=tuple(self.norm_axis),
            feature_shape=self.feature_shape,
            filter_sex=self.filter_sex,
            uniform_token_drop=False,
            max_t=self.max_t,
            t_noise_std=None,
        )
        self._setup_done = True

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )


class EggRNNGridDataModule(EggRNNDataModule):
    def __init__(
        self,
        source_configs,
        target_configs,
        norm_axis: tuple | list = (0,),
        feature_shape: str = "NCW",
        filter_sex: bool = True,
        uniform_token_drop: bool = False,
        max_t: float | None = None,
        batch_size: int = 64,
        num_workers: int = 0,
    ):
        super().__init__(
            source_configs=source_configs,
            target_configs=target_configs,
            norm_axis=norm_axis,
            feature_shape=feature_shape,
            filter_sex=filter_sex,
            uniform_token_drop=uniform_token_drop,
            max_t=max_t,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self.dataset_cls = EggRNNGridDataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn_RNNGrid,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn_RNNGrid,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn_RNNGrid,
        )
