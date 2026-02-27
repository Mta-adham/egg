from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import umap
import xarray as xr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from core.prediction.lib.adjuster.prior_adjuster import PriorAdjuster
from core.prediction.lib.hoi_feature_extractor import HoiFeatureExtractor, downsample
from core.time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from core.utils import loop_target_source_configs
from core.utils.io import push_fig

from .snr_analysis import DataCacher, get_data_and_interpolate


# Example usage with X1, y1 from previous cells
def create_lr_pipeline():
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(C=0.01, solver="liblinear", max_iter=1000)),
        ]
    )
    return pipeline


def extract_features_from_da(da):
    feature_extractor = HoiFeatureExtractor()
    X_feat = feature_extractor.transform_standalone(da.data)[0]
    X = X_feat.reshape(X_feat.shape[0], -1)
    y = da.sex.data == "f"
    return X, y


def train_and_evaluate(X_train, y_train, X_test, y_test):
    clf = create_lr_pipeline()
    clf.fit(X_train, y_train)
    y_test_proba = clf.predict_proba(X_test)[:, 1]
    adjuster = PriorAdjuster()
    y_test_proba_adjusted = adjuster.adjust_probability_multi_steps(y_test_proba)
    train_acc = clf.score(X_train, y_train)
    test_acc = ((y_test_proba_adjusted >= 0.5) == y_test).mean()
    return train_acc, test_acc


def combine_da(da_low, da_high, split_wavelength=550):
    da_high_first_half = da_high.sel(wavelength=slice(None, split_wavelength))
    da_low_second_half = da_low.sel(wavelength=slice(split_wavelength, None))
    da_combined = xr.concat([da_high_first_half, da_low_second_half], dim="wavelength")
    return da_combined


def get_dataset_dict():
    data_cacher = DataCacher()
    time_grid = np.array([7])
    ds1, name1 = data_cacher.pull_or_load_cached_ds(87, 30)
    ds2, name2 = data_cacher.pull_or_load_cached_ds(88, 30)
    ds3, name3 = data_cacher.pull_or_load_cached_ds(89, 30)
    ds4, name4 = data_cacher.pull_or_load_cached_ds(90, 30)
    da1 = get_data_and_interpolate(ds1, time_grid)
    da2 = get_data_and_interpolate(ds2, time_grid)
    da3 = get_data_and_interpolate(ds3, time_grid)
    da4 = get_data_and_interpolate(ds4, time_grid)
    X1, y1 = extract_features_from_da(da1)
    X2, y2 = extract_features_from_da(da2)
    X3, y3 = extract_features_from_da(da3)
    X4, y4 = extract_features_from_da(da4)

    dataset_dict = {
        "b87": (X1, y1, 87),
        "b88": (X2, y2, 88),
        "b89": (X3, y3, 89),
        "b90": (X4, y4, 90),
    }
    return dataset_dict


def plot_umap():
    dataset_dict = get_dataset_dict()

    all_X = np.concatenate([dataset_dict[key][0] for key in dataset_dict], axis=0)

    batch_nums = [
        np.ones(dataset_dict[key][0].shape[0]) * dataset_dict[key][2]
        for key in dataset_dict
    ]

    umap_x, umap_y = (
        umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.8).fit_transform(all_X).T
    )
    res_df = pd.DataFrame(
        {
            "umap_x": umap_x,
            "umap_y": umap_y,
            "batch": np.concatenate(batch_nums, axis=0),
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)
    ax = ax.flatten()
    for i, (batch_num, group) in enumerate(res_df.groupby("batch")):
        nongroup = res_df[res_df["batch"] != batch_num]
        ax[i].scatter(
            nongroup["umap_x"],
            nongroup["umap_y"],
            label=f"Other Batches",
            alpha=0.1,
            color="gray",
            marker=".",
        )
        ax[i].scatter(
            group["umap_x"],
            group["umap_y"],
            label=f"Batch {batch_num}",
            alpha=0.5,
            color="red",
            marker=".",
        )
        ax[i].set_title(f"Batch {batch_num}")

    fig.suptitle("UMAP Projection of Combined Dataset")
    fig.tight_layout()

    save_dir = "s3://omegga-testdata/tmp_data/b87-b90_cross_batch_umap/"
    push_fig(fig, "umap_projection.png", save_dir)
    return res_df


def main():
    plot_umap()
    print("Done")


if __name__ == "__main__":
    main()
