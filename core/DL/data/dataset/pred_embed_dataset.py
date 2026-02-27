import logging

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from torch.utils.data import Dataset

from ....prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from ....time_series.io import TimeSeriesDataManager

logger = logging.getLogger(__name__)


class PredEmbedDataset(Dataset):
    def __init__(
        self,
        config_names: list[str],
        norm_axis: tuple = (0,),
        embed_ts_config_kwargs: dict | None = None,
        pred_ts_config_kwargs: dict | None = None,
    ):
        self.config_names = config_names
        self.norm_axis = norm_axis
        self.embed_ts_config_kwargs = embed_ts_config_kwargs or {}
        self.pred_ts_config_kwargs = pred_ts_config_kwargs or {}

        self.ds_pred_aligned, self.ds_embed_aligned, self.domain_map = (
            self._get_aligned_datasets()
        )

        self.X, self.y, self.domain = self._process_pred_datset(self.ds_pred_aligned)
        self.X_embed = self._process_embed_dataset(self.ds_embed_aligned)
        self.means, self.stds = self._compute_means_stds(self.X)

        if self.X.shape[0] != self.X_embed.shape[0]:
            raise ValueError(
                f"Mismatched number of samples between prediction data ({self.X.shape[0]}) and embed data ({self.X_embed.shape[0]})"
            )

        self.pos_weight = self._compute_pos_weight()
        self.T = self.ds_pred_aligned.time.data.shape[0]
        self.W = self.ds_pred_aligned.wavelength.data.shape[0]
        logger.info(
            f"Loaded X with shape={self.X.shape}, T={self.T}, W={self.W}, pos_weight={self.pos_weight:0.4f}, Num Females={self.y.sum().item()}"
        )

    def _get_pred_dataset(self) -> tuple[xr.Dataset, dict]:
        tsdm = TimeSeriesDataManager()
        ds_pred = tsdm.get_multiple_datasets(
            self.config_names,
            **self.pred_ts_config_kwargs,
        )
        domain_map = tsdm.domain_map
        logger.debug(f"Loaded prediction XR dataset: {dict(ds_pred.sizes)}")
        return ds_pred, domain_map

    def _get_embed_dataset(self) -> xr.Dataset:
        tsdm = TimeSeriesDataManager()
        ds_embed = tsdm.get_multiple_datasets(
            self.config_names,
            **self.embed_ts_config_kwargs,
        )
        logger.debug(f"Loaded embedding XR dataset: {dict(ds_embed.sizes)}")
        return ds_embed

    def _align_pred_embed_datasets(
        self, ds_pred: xr.Dataset, ds_embed: xr.Dataset
    ) -> tuple[xr.Dataset, xr.Dataset]:
        ds_pred_fert = self._filter_only_sexed(ds_pred)
        logger.debug(
            f"Filtering prediction dataset to only sexed eggs. Shape after filtering: {dict(ds_pred_fert.sizes)}"
        )
        pred_fert_egg_ids = ds_pred_fert["egg_id"].data
        embed_egg_ids = ds_embed["egg_id"].data
        common_egg_ids = np.intersect1d(pred_fert_egg_ids, embed_egg_ids)
        if len(common_egg_ids) == 0:
            raise ValueError(
                "No common egg_ids found between prediction and embedding datasets."
            )
        logger.debug(
            f"Before alignment: N_eggs_pred = {pred_fert_egg_ids.shape[0]}, N_eggs_embed = {embed_egg_ids.shape[0]}"
        )
        logger.debug(f"After alignment: N_common = {common_egg_ids.shape[0]}")
        ds_pred_aligned = ds_pred_fert.sel(egg_id=common_egg_ids)
        ds_embed_aligned = ds_embed.sel(egg_id=common_egg_ids)
        logger.debug(
            f"After alignment: ds_pred_aligned sizes = {dict(ds_pred_aligned.sizes)}, ds_embed_aligned sizes = {dict(ds_embed_aligned.sizes)}"
        )
        return ds_pred_aligned, ds_embed_aligned

    def _get_aligned_datasets(self) -> tuple[xr.Dataset, xr.Dataset, dict]:
        ds_pred, domain_map = self._get_pred_dataset()
        ds_embed = self._get_embed_dataset()
        ds_pred_aligned, ds_embed_aligned = self._align_pred_embed_datasets(
            ds_pred, ds_embed
        )
        return ds_pred_aligned, ds_embed_aligned, domain_map

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.X_embed[idx], self.domain[idx]

    def _process_pred_datset(
        self, ds: xr.Dataset
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]:
        logger.debug("Processing prediction dataset")
        X = ds.eggs.data
        y = (ds["sex"] == "f").data
        domain = ds["domain"].data.astype(
            int
        )  # Shape = (egg_id, ), int64, e.g. [0, 0, ..., 1, 1]

        X = self._extract_features(X)
        X, y = X.astype(np.float32), y.astype(np.float32)
        logger.debug(
            f"Processed prediction dataset: X shape={X.shape}, y shape={y.shape}, domain shape={domain.shape}"
        )
        return X, y, domain

    def _process_embed_dataset(self, ds: xr.Dataset) -> NDArray[np.float32]:
        logger.debug("Processing embedding dataset")
        X = ds.eggs.data
        X = self._extract_features(X)
        X = X.astype(np.float32)
        logger.debug(f"Processed embedding dataset: X shape={X.shape}")
        return X

    def _extract_features(self, X: NDArray) -> NDArray:
        logger.debug("Doing Hoi feature extraction")
        feature_extractor = HoiFeatureExtractor(
            separate_means=False, mode="NCTW", snv_axis=(2,)
        )
        X_feat, _ = feature_extractor.transform_standalone(X)
        logger.debug(f"After feature extraction, data shape {X_feat.shape}")
        return X_feat

    def _compute_means_stds(self, X: NDArray) -> tuple[NDArray, NDArray]:
        means = X.mean(axis=self.norm_axis, keepdims=True)
        stds = X.std(axis=self.norm_axis, keepdims=True) + 1e-10
        logger.debug(
            f"Computed means {means.shape} and stds {stds.shape}, axis={self.norm_axis}"
        )
        return means, stds

    def _filter_only_sexed(self, ds: xr.Dataset) -> xr.Dataset:
        ds_sexed = ds.isel(egg_id=ds["sex"].isin(["f", "m"]))
        return ds_sexed

    def _compute_pos_weight(self):
        return (np.sum(self.y == 0) / np.sum(self.y == 1)).item()
