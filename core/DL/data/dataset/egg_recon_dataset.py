import logging

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray
from torch.utils.data import Dataset

from ....prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from ....prediction.lib.umap_unfert_predictor import UMAPUnfertPredictor
from ....time_series.io import TimeSeriesDataManager

logger = logging.getLogger(__name__)


def post_processing(
    ds: xr.Dataset, unfert_filter_mode: str = "fallback_umap"
) -> xr.Dataset:
    """
    Post-process dataset to filter unfertilized eggs.

    Args:
        ds: xarray Dataset containing egg data
        unfert_filter_mode: Strategy for handling unfertilized egg filtering.
            - "require_predictions": Require prediction file to exist, fail if not found
            - "fallback_umap": Use prediction file if available, otherwise fallback to UMAP predictor (default)
            - "skip": Skip unfertilized egg filtering entirely

    Returns:
        Filtered dataset
    """
    logger.debug(f"Before Post-processing: Dataset size {ds.eggs.shape}")
    config_name = ds.attrs["config"]["config_name"]
    fert_pred_pth = f"s3://omegga-sexed-data/predicted_fertilized_eggs/config={config_name}/data.parquet"

    if unfert_filter_mode == "skip":
        logger.info("Skipping unfertilized egg filtering (unfert_filter_mode='skip')")
        return ds

    try:
        df_fert = pd.read_parquet(fert_pred_pth, engine="fastparquet")
        logger.debug(
            f"Filtering unfertilized eggs using previous predictions from {fert_pred_pth}"
        )
        fert_egg_ids = df_fert.loc[df_fert["predicted_fertilized"], "egg_id"].to_list()
        ds_fert = ds.sel(egg_id=fert_egg_ids)
    except FileNotFoundError as e:
        if unfert_filter_mode == "require_predictions":
            logger.error(
                f"Required unfertilized prediction file not found: {fert_pred_pth}. "
                f"Set unfert_filter_mode='fallback_umap' to use UMAP predictor as fallback, "
                f"or unfert_filter_mode='skip' to skip filtering."
            )
            raise FileNotFoundError(
                f"Required prediction file not found: {fert_pred_pth}"
            ) from e
        elif unfert_filter_mode == "fallback_umap":
            logger.warning(
                f"No available unfertilized prediction in {fert_pred_pth}. "
                f"Falling back to UMAP predictor (unfert_filter_mode='fallback_umap')."
            )
            logger.debug("Doing unfertilized egg prediction using UMAP predictor.")
            unfert_predictor = UMAPUnfertPredictor()
            X, _ = HoiFeatureExtractor(mode="NF").transform_standalone(ds.eggs.data)
            unfert_target_pred, X_target_umap = unfert_predictor.predict(X)
            ds_fert = ds.isel(egg_id=~unfert_target_pred)
        else:
            raise ValueError(
                f"Invalid unfert_filter_mode: {unfert_filter_mode}. "
                f"Must be one of: 'require_predictions', 'fallback_umap', 'skip'"
            )
    logger.debug(f"After Post-processing: Dataset size {ds_fert.eggs.shape}")
    return ds_fert


class EggReconDataset(Dataset):
    def __init__(
        self,
        config_names: list[str],
        norm_axis: tuple = (0, 2, 3),
        **config_kwargs,
    ):
        """
        Dataset for egg reconstruction.

        Args:
            config_names: List of configuration names to load
            norm_axis: Axes for normalization
            reprocess: Whether to reprocess the data
            forced_reload: Whether to force reload the data
            **config_kwargs: Additional configuration keyword arguments
        """
        self.norm_axis = norm_axis

        # Create postprocessing function with the specified mode

        tsdm = TimeSeriesDataManager(
            post_processing=lambda x: post_processing(
                x, unfert_filter_mode="fallback_umap"
            )
        )
        ds = tsdm.get_multiple_datasets(config_names, **config_kwargs)
        self.domain_map = tsdm.domain_map
        self.X, self.y = self._process_dataset(ds)
        self.pos_weight = self._compute_pos_weight()

        logger.info(
            f"{self.__class__.__name__}: Loaded X with shape={self.X.shape}, y with shape={self.y.shape}"
        )

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def _process_dataset(
        self, ds: xr.Dataset
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        # Process labels
        X = ds.eggs.data
        X = self._extract_features(X)
        self.means, self.stds = self._compute_means_stds(X)
        X = self._change_dtypes(X)

        # Process targets
        y = self.extract_labels(ds)
        return X, y

    def _extract_features(self, X: NDArray) -> NDArray:
        mode = "NCTW"
        snv_axis = (2,)
        logger.debug(
            f"{self.__class__.__name__}: Doing Hoi feature extraction, mode={mode}, snv_axis={snv_axis}"
        )
        feature_extractor = HoiFeatureExtractor(
            separate_means=False, mode=mode, snv_axis=snv_axis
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

    def _change_dtypes(self, X: NDArray) -> NDArray[np.float32]:
        return X.astype(np.float32)

    def extract_labels(self, ds: xr.Dataset) -> NDArray[np.float32]:
        N = ds.sex.data.shape[0]
        y = np.ones(N) * np.nan
        female_mask = ds.sex.data == "f"
        male_mask = ds.sex.data == "m"
        y[female_mask] = 1.0
        y[male_mask] = 0.0
        y = y.astype(np.float32)
        return y

    def _compute_pos_weight(self):
        mask = ~np.isnan(self.y)
        return (np.sum(self.y[mask] == 0) / np.sum(self.y[mask] == 1)).item()
