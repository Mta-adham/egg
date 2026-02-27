import logging

import numpy as np
import xarray as xr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.prediction.lib.hoi_feature_extractor import HoiFeatureExtractor
from core.time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def create_lr_pipeline(C=0.01, solver="liblinear", max_iter=1000):
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(C=C, solver=solver, max_iter=max_iter)),  # type: ignore
        ]
    )
    return pipeline


def get_ds(batch: int):
    pth = f"s3://omegga-time-series-data/rnn_data/b{batch}_8ms_avgteflon.zarr"
    logger.debug(f"Loading RNN dataset from: {pth}")
    ds = xr.open_zarr(pth).compute()
    time_grid = np.arange(3, 7, 0.125)
    logger.debug("Interpolating and aggregating time series data for each egg.")
    da_interp = interpolate_aggregate_from_RNN_dataset(ds.eggs, time_grid)
    logger.debug("Filtering to only fertile eggs.")
    fert_mask = da_interp.sex.isin(["f", "m"])
    da_fert = da_interp.where(fert_mask, drop=True)
    return da_fert


def evaluate_accuracy():
    da_train = get_ds(31)
    da_test = get_ds(33)

    logger.debug("Extracting features for training data using HoiFeatureExtractor.")
    feature_extractor = HoiFeatureExtractor()
    X_train = feature_extractor.transform_standalone(da_train.data)[0]
    X_train = X_train.reshape(X_train.shape[0], -1)
    y_train = da_train.sex.data == "f"

    logger.debug("Extracting features for test data using HoiFeatureExtractor.")
    X_test = feature_extractor.transform_standalone(da_test.data)[0]
    X_test = X_test.reshape(X_test.shape[0], -1)
    y_test = da_test.sex.data == "f"

    logger.debug("Training logistic regression model and evaluating accuracy.")
    pipeline = create_lr_pipeline(0.1, "liblinear", 800)
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    logger.info(f"Test accuracy = {score:.4f}")


def main():
    evaluate_accuracy()


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    main()
