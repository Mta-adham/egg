import logging

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from torch.utils.data import Dataset

from ....prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from ....time_series.io import TimeSeriesDataManager

logger = logging.getLogger(__name__)


class EggXarrayDataset(Dataset):
    def __init__(
        self,
        config_names: list[str],
        norm_axis: tuple = (0,),
        **config_kwargs,
    ):
        self.norm_axis = norm_axis
        tsdm = TimeSeriesDataManager()
        ds = tsdm.get_multiple_datasets(config_names, **config_kwargs)
        self.domain_map = tsdm.domain_map
        self.X, self.y, self.domain = self._process_dataset(ds)
        self.pos_weight = self._compute_pos_weight()

        self.T = ds.time.data.shape[0]
        self.W = ds.wavelength.data.shape[0]
        logger.info(
            f"{self.__class__.__name__}: Loaded X with shape={self.X.shape}, T={self.T}, W={self.W}, pos_weight={self.pos_weight:0.4f}, Num Females={self.y.sum().item()}"
        )

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.domain[idx]

    def _process_dataset(
        self, ds: xr.Dataset
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]:
        ds_sexed = self._filter_only_sexed(ds)
        X = ds_sexed.eggs.data
        y = (ds_sexed["sex"] == "f").data
        domain = ds_sexed["domain"].data.astype(
            int
        )  # Shape = (egg_id, ), int64, e.g. [0, 0, ..., 1, 1]

        X = self._extract_features(X)
        self.means, self.stds = self._compute_means_stds(X)
        X, y = self._change_dtypes(X, y)
        return X, y, domain

    def _extract_features(self, X: NDArray) -> NDArray:
        mode = "NCTW"
        snv_axis = (2,)
        logger.debug(
            f"{self.__class__.__name__}: Doing Hoi feature extraction, mode={mode}, snv_axis={snv_axis}"
        )
        feature_extractor = HoiFeatureExtractor(
            separate_means=False,
            mode=mode,
            snv_axis=snv_axis,
            norm_deriv=False,
        )
        X_feat, _ = feature_extractor.transform_standalone(X)
        return X_feat

    def _compute_means_stds(self, X: NDArray) -> tuple[NDArray, NDArray]:
        means = X.mean(axis=self.norm_axis, keepdims=True)
        stds = X.std(axis=self.norm_axis, keepdims=True) + 1e-10
        logger.debug(
            f"{self.__class__.__name__}: Computed means {means.shape} and stds {stds.shape}, axis={self.norm_axis}"
        )
        return means, stds

    def _change_dtypes(
        self, X: NDArray, y: NDArray
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return X.astype(np.float32), y.astype(np.float32)

    def _filter_only_sexed(self, ds: xr.Dataset):
        ds_sexed = ds.isel(egg_id=ds["sex"].isin(["f", "m"]))
        return ds_sexed

    def _compute_pos_weight(self):
        return (np.sum(self.y == 0) / np.sum(self.y == 1)).item()
