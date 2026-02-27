import logging
from pathlib import Path

import pandas as pd

from core.time_series_processing.checking import (
    check_processed_data_exists,
)
from core.time_series_processing.io import (
    load_eggdf,
    load_or_process_time_series_dataframe,
)

from .. import paths
from ..configs import ConfigRouter
from ..evaluation import calculate_evaluation_metrics
from ..prediction import filter_by_label, predict_unfert_or_sex
from ..utils import loop_target_source_configs

paths.pathset = paths.pathdict["fargate_dev"]
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


save_dir = Path("./")


all_config_names = [
    "b34_8ms",
    "b35_8ms",
]


time_grids = [
    {
        "t_start_day": 4.8,
        "t_end_day": 10.8,
        "t_step_hour": 3,
    },
    {
        "t_start_day": 4.8,
        "t_end_day": 7,
        "t_step_hour": 3,
    },
    {
        "t_start_day": 7,
        "t_end_day": 10.8,
        "t_step_hour": 3,
    },
]

cr = ConfigRouter()
all_configs = []
for time_grid in time_grids:
    for subsample in [1, 2]:
        for config_name in all_config_names:
            config = cr.get_config(
                config_name, check=True, enforce_valid_timeframe=False, **time_grid
            )
            if subsample > 1:
                config["cycle_time_factor"] = subsample
            print(config)
            matched, matched_dir = check_processed_data_exists(config)
            if not matched:
                load_or_process_time_series_dataframe(
                    config_dict=config, eval_flag=True
                )
            all_configs.append(config)


classification_results = []
domain_config_map = dict(enumerate(all_config_names))

for time_grid in time_grids:
    for subsample in [1, 2]:
        all_dfs = []
        for i, config_name in enumerate(all_config_names):
            config = cr.get_config(
                config_name, check=True, enforce_valid_timeframe=False, **time_grid
            )
            if subsample > 1:
                config["cycle_time_factor"] = subsample
            temp, _ = load_eggdf(config, eval_flag=True, use_dict=True)
            temp["domain"] = i
            all_dfs.append(temp)
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all["config"] = df_all["domain"].map(domain_config_map)

        for target_config, source_config_combinations in loop_target_source_configs(
            all_config_names
        ):
            for source_config_list in source_config_combinations:
                source_batches_str = "_".join([c[:3] for c in source_config_list])
                target_batch_str = target_config[:3]
                logger.info("Target: %s, Source: %s", target_config, source_batches_str)

                df_source = df_all[
                    df_all["config"].isin(source_config_list)
                ].reset_index(drop=True)
                df_target = df_all[df_all["config"] == target_config].reset_index(
                    drop=True
                )

                unique_sources = df_source["config"].unique()
                unique_target = df_target["config"].unique()
                logger.debug(
                    "Unique sources: %s, Unique target: %s",
                    unique_sources,
                    unique_target,
                )

                # predict
                df_source_filtered_sex, y_source_sex = filter_by_label(df_source, "sex")

                df_target_filtered_sex, y_target_sex = filter_by_label(df_target, "sex")

                df_result_source_sex, df_result_target_sex = predict_unfert_or_sex(
                    df_source_filtered_sex,
                    y_source_sex,
                    df_target_filtered_sex,
                    mode="sex",
                    adapt=False,
                    C=0.1,
                    monitor_mmd_flag=False,
                    class_weight="balanced",
                )

                y_prob_train = df_result_source_sex["female_probability"].to_numpy()
                y_prob_test = df_result_target_sex["female_probability"].to_numpy()
                train_report, test_report = calculate_evaluation_metrics(
                    y_prob_train, y_source_sex, y_prob_test, y_target_sex
                )
                logger.info(
                    "Subsample: %d, Target: %s, Source: %s, Train Report: %s, Test Report: %s",
                    subsample,
                    target_batch_str,
                    source_batches_str,
                    train_report,
                    test_report,
                )
                test_report["source"] = source_batches_str
                test_report["target"] = target_batch_str
                test_report["subsample"] = subsample
                test_report.update(time_grid)
                classification_results.append(test_report)
column_ordering = [
    "mode",
    "subsample",
    "source",
    "target",
    "t_start_day",
    "t_end_day",
    "accuracy",
    "f1_score",
    "precision",
    "recall",
    "N_True",
    "N_False",
    "N_total",
    "True_proportion",
    "AUC",
    "weighted_f1_score",
    "weighted_recall_score",
    "weighted_precision_score",
]

pd.DataFrame(classification_results)[column_ordering].to_csv(
    "s3://omegga-testdata/cycle_time_simulated_slowdown/results.csv", index=False
)
print(pd.DataFrame(classification_results)[column_ordering])
