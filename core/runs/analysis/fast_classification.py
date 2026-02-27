import logging
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from core.evaluation.vis.plot_true_kpi_graphs import plot_true_kpi_graphs
from core.prediction.lib.adjuster.prior_adjuster import PriorAdjuster
from core.prediction.lib.hoi_feature_extractor import HoiFeatureExtractor, downsample
from core.time_series.processing.transforms.interpolate import (
    interpolate_aggregate_from_RNN_dataset,
)
from core.utils import loop_target_source_configs
from core.utils.io import push_fig

from .snr_analysis import DataCacher, get_data_and_interpolate

core_logger = logging.getLogger("core")
core_logger.setLevel(logging.DEBUG)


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
    return train_acc, test_acc, y_test_proba_adjusted


def combine_da(da_low, da_high, split_wavelength=550):
    da_high_first_half = da_high.sel(wavelength=slice(None, split_wavelength))
    da_low_second_half = da_low.sel(wavelength=slice(split_wavelength, None))
    da_combined = xr.concat([da_high_first_half, da_low_second_half], dim="wavelength")
    return da_combined


def get_dataset_dict(double_inttime=False):
    data_cacher = DataCacher()
    time_grid = np.array([7, 10, 11, 11.8])
    ds1, name1 = data_cacher.pull_or_load_cached_ds(87, 30)
    ds2, name2 = data_cacher.pull_or_load_cached_ds(88, 30)
    ds3, name3 = data_cacher.pull_or_load_cached_ds(89, 30)
    ds4, name4 = data_cacher.pull_or_load_cached_ds(90, 30)

    da1 = get_data_and_interpolate(ds1, time_grid)
    da2 = get_data_and_interpolate(ds2, time_grid)
    da3 = get_data_and_interpolate(ds3, time_grid)
    da4 = get_data_and_interpolate(ds4, time_grid)

    if double_inttime:
        ds1_high, name1 = data_cacher.pull_or_load_cached_ds(87, 148)
        ds2_high, name2 = data_cacher.pull_or_load_cached_ds(88, 148)
        ds3_high, name3 = data_cacher.pull_or_load_cached_ds(89, 148)
        ds4_high, name4 = data_cacher.pull_or_load_cached_ds(90, 148)
        da1_high = get_data_and_interpolate(ds1_high, time_grid)
        da2_high = get_data_and_interpolate(ds2_high, time_grid)
        da3_high = get_data_and_interpolate(ds3_high, time_grid)
        da4_high = get_data_and_interpolate(ds4_high, time_grid)

        da1 = combine_da(da1, da1_high)
        da2 = combine_da(da2, da2_high)
        da3 = combine_da(da3, da3_high)
        da4 = combine_da(da4, da4_high)
        da1 = da1.sel(wavelength=slice(450, None))
        da2 = da2.sel(wavelength=slice(450, None))
        da3 = da3.sel(wavelength=slice(450, None))
        da4 = da4.sel(wavelength=slice(450, None))

    X1, y1 = extract_features_from_da(da1)
    X2, y2 = extract_features_from_da(da2)
    X3, y3 = extract_features_from_da(da3)
    X4, y4 = extract_features_from_da(da4)

    dataset_dict = {
        "b87": (X1, y1, int(X1.shape[0] / 0.9 + 301)),
        "b88": (X2, y2, int(ds2.attrs["N_eggs"]) - 159),
        "b89": (X3, y3, int(X3.shape[0] / 0.8)),
        "b90": (X4, y4, int(ds4.attrs["N_eggs"])),
    }
    return dataset_dict


def get_comb_accs(double_inttime=False):
    dataset_dict = get_dataset_dict(double_inttime=double_inttime)
    res_list = []
    # Full wavelengths
    for batch_str, vals in dataset_dict.items():
        X, y, n_eggs = vals
        clf = create_lr_pipeline()
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
        mean_acc, std_acc = np.mean(cv_scores), np.std(cv_scores)
        print(f"Mean accuracy: {mean_acc:0.2%} (std = {std_acc:0.2%})")
        res_list.append(
            {
                "Train Batch": batch_str,
                "Test Batch": batch_str,
                "Test Accuracy": mean_acc,
            }
        )
    # All pairwise permutations (single train, single test)
    all_batch_strs = list(dataset_dict.keys())
    combos = loop_target_source_configs(all_batch_strs)
    for target, source_combos in combos:
        for source_combo in source_combos:
            X_train = np.concatenate(
                [dataset_dict[src][0] for src in source_combo], axis=0
            )
            y_train = np.concatenate(
                [dataset_dict[src][1] for src in source_combo], axis=0
            )
            X_test, y_test, n_eggs_test = dataset_dict[target]
            train_acc, test_acc, y_test_proba_adjusted = train_and_evaluate(
                X_train, y_train, X_test, y_test
            )
            print(
                f"{'+'.join(source_combo)} -> {target}: Train Accuracy: {train_acc:.2%}, Test Accuracy: {test_acc:.2%}"
            )
            res_list.append(
                {
                    "Train Batch": "+".join(source_combo),
                    "Test Batch": target,
                    "Test Accuracy": test_acc,
                }
            )

            if len(source_combo) == 3:
                fig, ax, analyzer = plot_true_kpi_graphs(
                    y_test_proba_adjusted, y_test, n_eggs_test
                )

                push_fig(
                    fig,
                    f"{target}_kpi.png",
                    "s3://omegga-testdata/tmp_data/fast_classification_kpi_plots/",
                )

    res_df = pd.DataFrame(res_list)
    res_df["double_inttime"] = double_inttime
    return res_df


def main():
    res_df1 = get_comb_accs(double_inttime=False)
    # res_df2 = get_comb_accs(double_inttime=True)

    # res_df = pd.concat([res_df1, res_df2], ignore_index=True)
    # res_df.to_parquet(
    #     "s3://omegga-testdata/tmp_data/b87-b90_cross_batch_acc_148.parquet"
    # )
    # print("Done")


if __name__ == "__main__":
    main()
