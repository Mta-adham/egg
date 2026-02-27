import logging

from ..dataset import PredEmbedDataset
from .egg_xarray_datamodule import EggXarrayDataModule

logger = logging.getLogger(__name__)


class PredEmbedDataModule(EggXarrayDataModule):
    def __init__(
        self,
        source_configs,
        target_configs,
        norm_axis: tuple = (0,),
        batch_size: int = 64,
        num_workers: int = 0,
        pred_ts_config_kwargs: dict | None = None,
        embed_ts_config_kwargs: dict | None = None,
    ):
        super().__init__(
            source_configs=source_configs,
            target_configs=target_configs,
            norm_axis=norm_axis,
            batch_size=batch_size,
            num_workers=num_workers,
            ts_config_kwargs=None,
        )

        self.dataset_cls = PredEmbedDataset
        self.pred_ts_config_kwargs = pred_ts_config_kwargs or {}
        self.embed_ts_config_kwargs = embed_ts_config_kwargs or {}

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
            pred_ts_config_kwargs=self.pred_ts_config_kwargs,
            embed_ts_config_kwargs=self.embed_ts_config_kwargs,
        )
        logger.debug(
            f"DataModule Setup: Setting val dataset from {self.target_configs}"
        )
        self.val_dataset = self.dataset_cls(
            config_names=self.target_configs,
            norm_axis=tuple(self.norm_axis),
            pred_ts_config_kwargs=self.pred_ts_config_kwargs,
            embed_ts_config_kwargs=self.embed_ts_config_kwargs,
        )
        self._setup_done = True
