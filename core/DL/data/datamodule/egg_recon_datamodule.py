import logging

from ..dataset import EggReconDataset
from .egg_xarray_datamodule import EggXarrayDataModule

logger = logging.getLogger(__name__)


class EggReconDataModule(EggXarrayDataModule):
    def __init__(
        self,
        source_configs,
        target_configs,
        norm_axis: tuple = (0, 2, 3),
        batch_size: int = 64,
        num_workers: int = 0,
        **config_kwargs,
    ):
        """
        DataModule for egg reconstruction.

        Args:
            source_configs: Source configuration names
            target_configs: Target configuration names
            norm_axis: Axes for normalization
            batch_size: Batch size for data loading
            num_workers: Number of workers for data loading
            **config_kwargs: Additional configuration keyword arguments
        """
        super().__init__(
            source_configs=source_configs,
            target_configs=target_configs,
            norm_axis=norm_axis,
            batch_size=batch_size,
            num_workers=num_workers,
            **config_kwargs,
        )

        self.dataset_cls = EggReconDataset
