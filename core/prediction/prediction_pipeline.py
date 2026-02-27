import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import dask.dataframe as ddf
import numpy as np
import pandas as pd
import xarray as xr
from zarr.errors import GroupNotFoundError

from ..configs import ConfigRouter
from ..paths import set_env
from ..utils.exceptions import NotEnoughDataError
from ..utils.slack import SlackClient
from .lib.timeframe_checker import TimeframeChecker
from .predict_components import (
    predict_main,
    reprocess_data,
)

set_env("fargate")

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def get_datetimes(wall_datetime_input: str):
    zone = ZoneInfo("Europe/Berlin")
    wall_datetime = datetime.strptime(wall_datetime_input, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=zone
    )
    current_local_time = datetime.now().astimezone(zone)
    day_left = (wall_datetime - current_local_time).total_seconds() / (24 * 3600)

    return wall_datetime, current_local_time, day_left


class ProgressUpdater:
    def __init__(self):
        self.icon_status = {
            "in_progress": "⚪",
            "completed": "✅",
            "failed": "❌",
            "wait": "⏳",
        }
        self.indent = "    - "
        self.progress_template = {
            "check_s3_data": "{icon} S3 Processed Data: {msg}",
            "check_ts_config": "{icon} Time-series Config: {msg}",
            "check_ts_data": "{icon} Time-series Data: {msg}",
            "inference": "{icon} Model Inference: {msg}",
            "threshold_decider": "{icon} Threshold Decider: {msg}",
        }

        self.action = "No action."
        self.progress = {k: v for k, v in self.progress_template.items()}
        self._init_icons_msg()

    def set_status(self, step_name: str, status: str, msg: str, action: str):
        if step_name not in self.progress:
            raise ValueError(f"Invalid step name: {step_name}")
        if status not in self.icon_status:
            raise ValueError(f"Invalid status: {status}")

        self.progress[step_name] = self.progress_template[step_name].format(
            icon=self.icon_status[status], msg=msg
        )
        self.action = action

    def display_batch_status(self, batch: int) -> str:
        msg = f"🐣 Batch {batch}\n"
        for step in [
            "check_s3_data",
            "check_ts_config",
            "check_ts_data",
            "inference",
            "threshold_decider",
        ]:
            msg += f"{self.indent}{self.progress[step]}\n"

        msg += f"{self.indent}Action: {self.action}\n"
        logger.info(msg)
        return msg

    def _init_icons_msg(self):
        for step in self.progress_template:
            self.progress[step] = self.progress_template[step].format(
                icon=self.icon_status["in_progress"], msg=""
            )


def check_wall_datetime_exceeded(
    wall_datetime_input: str,
):
    """
    Check if the current local time has exceeded the specified wall datetime.
    Args:
        wall_datetime_input (str): The wall datetime in "YYYY-MM-DD HH:MM:SS" format. For example, "2025-12-23 05:00:00".
    Returns:
        bool: True if the current local time has exceeded the wall datetime, False otherwise.

    """

    try:
        wall_datetime, current_local_time, _ = get_datetimes(wall_datetime_input)
        expired = current_local_time >= wall_datetime
        if expired:
            msg = f"Wall datetime {wall_datetime} has been exceeded. No prediction will be triggered."
            status = "completed"
            action = "No further action required."
        else:
            msg = f"Wall datetime {wall_datetime} has not been exceeded. Prediction pipeline can proceed."
            status = "completed"
            action = "No further action required."
    except Exception as e:
        expired = False
        status = "failed"
        msg = f"An error occurred while checking wall datetime: {str(e)}"
        action = "Please investigate."
    return expired, status, msg, action


def check_s3_data_exists(s3_dir: str) -> tuple[bool, str, str, str]:
    try:
        df = ddf.read_parquet(s3_dir)
        n_partitions = df.npartitions

        if n_partitions > 0:
            timeframe_checker = TimeframeChecker(s3_dir)
            (start_min, start_mdn, start_max), (end_min, end_mdn, end_max) = (
                timeframe_checker.get_timeframe()
            )
            n_eggs = timeframe_checker.df["egg_id"].nunique()
            timeframe = end_mdn - start_mdn
            timeframe_info = f"Current timeframe: {start_mdn:0.2f} - {end_mdn:0.2f} = {timeframe:0.2f} days. There are {n_eggs} unique positions."
            logger.info(timeframe_info)
            threshold = 1.0
            if timeframe < threshold:
                exists = False
                status = "wait"
                msg = f"Timeframe too short. {timeframe_info}"
                action = "Wait for more data to arrive."
            else:
                exists = True
                status = "completed"
                msg = f"Timeframe > {threshold} days. Proceeding. {timeframe_info}"
                action = "No further action required."

            return exists, status, msg, action
        else:
            exists = False
            status = "wait"
            msg = "No processed data found in S3."
            action = "Wait for data to arrive."
            return exists, status, msg, action

    except FileNotFoundError:
        exists = False
        status = "wait"
        msg = "No processed data found in S3."
        action = "Wait for data to arrive."
        return exists, status, msg, action
    except Exception as e:
        exists = False
        msg = f"An error occurred while checking S3 data in directory '{s3_dir}': {str(e)}"
        status = "failed"
        action = "Please investigate."
        return exists, status, msg, action


def check_ts_config_exists(config_name: str) -> tuple[bool, str, str, str]:
    try:
        cr = ConfigRouter()
        _ = cr.get_config(config_name, t_start_day=4.5, t_end_day=10.5, t_step_hour=3)
        exists = True
        status = "completed"
        msg = f"'{config_name}' found."
        action = "No further action required."
        return exists, status, msg, action
    except FileNotFoundError:
        msg = f"'{config_name}' not found."
        exists = False
        status = "wait"
        action = "Please define the time series config in s3://omegga-time-series-data/configs/"
        return exists, status, msg, action
    except Exception as e:
        exists = False
        status = "failed"
        action = "Please investigate."
        msg = f"An error occurred while retrieving time series config '{config_name}': {str(e)}"
        return exists, status, msg, action


def check_new_data_arrived(dataset_pth, s3_dir):
    def get_rnn_dataset_max_time(dataset_pth: str) -> float:
        ds_lazy = xr.open_zarr(dataset_pth)
        current_max_time = np.around(ds_lazy.t.data.max().compute(), 2).item()
        return current_max_time

    def get_s3_data_maxt_time(s3_dir: str) -> float:
        max_time_s3 = ddf.read_parquet(s3_dir, columns=["inc_seconds"]).max().compute()
        max_time_s3 = np.around(max_time_s3 / 24 / 3600, 2).item()  # convert to days
        return max_time_s3

    buffer = 0.05
    rnn_dataset_max_time = get_rnn_dataset_max_time(dataset_pth)
    max_time_s3 = get_s3_data_maxt_time(s3_dir)

    if (max_time_s3 - rnn_dataset_max_time) > buffer:
        new_data_available = True
        msg = f"New processed data arrived in S3. Proceed to reprocess time-series data. Latest processed data time = {max_time_s3:0.2f}, Current dataset time = {rnn_dataset_max_time:0.2f}."
    else:
        new_data_available = False
        msg = f"No new processed data in S3: Reusing existing time-series data. Latest processed data time = {max_time_s3:0.2f}, Current dataset time = {rnn_dataset_max_time:0.2f}."
    logger.debug(msg)

    return new_data_available, msg, (max_time_s3, rnn_dataset_max_time)


def trigger_ts_dataset_processing(
    config_name: str,
) -> tuple[bool, str, str, str, dict]:
    infos = {}
    try:
        ds = reprocess_data(config_name)

        infos["rnn_dataset_max_time"] = np.around(ds.t.data.max().compute(), 2).item()
        ready = True
        status = "completed"
        msg = f"Successfully processed for '{config_name}'."
        action = "No further action required."
        return ready, status, msg, action, infos
    except Exception as e:
        logger.exception(f"Error when processing for '{config_name}': {e}")
        ready = False
        status = "failed"
        msg = f"Error when processing for '{config_name}': {e}"
        action = "Please investigate."
        return ready, status, msg, action, infos


def check_time_series_data_ready(
    config_name: str, dataset_pth: str, s3_dir: str
) -> tuple[bool, str, str, str, dict]:
    infos = {}
    try:
        _ = xr.open_zarr(dataset_pth)
        logger.debug(
            f"Processed dataset found at {dataset_pth}. Proceed to check for new data arrival."
        )
        try:
            new_data_available_bool, _, (max_time_s3, rnn_dataset_max_time) = (
                check_new_data_arrived(dataset_pth, s3_dir)
            )
            infos["rnn_dataset_max_time"] = rnn_dataset_max_time
            if new_data_available_bool:
                ready, status, msg, action, new_infos = trigger_ts_dataset_processing(
                    config_name
                )
                infos.update(new_infos)
                msg += f" New data arrival detected. New time={max_time_s3:0.2f}, Current time={rnn_dataset_max_time:0.2f}."
                return ready, status, msg, action, infos
            else:
                ready = True
                status = "completed"
                msg = f"No new data arrival. New time={max_time_s3:0.2f}, Current time={rnn_dataset_max_time:0.2f}. Reusing existing dataset."
                action = "No further action required."
                return ready, status, msg, action, infos

        except Exception as e:
            ready = False
            status = "failed"
            msg = f"Error when checking for new data arrival for '{config_name}': {e}"
            action = "Please investigate."
            return ready, status, msg, action, infos

    except GroupNotFoundError:
        logger.debug(
            f"Processed dataset NOT found at {dataset_pth}. Proceed to time-series data processing."
        )
        ready, status, msg, action, new_infos = trigger_ts_dataset_processing(
            config_name
        )
        infos.update(new_infos)
        return ready, status, msg, action, infos

    except Exception as e:
        ready = False
        status = "failed"
        msg = f"Error when checking for dataset at {dataset_pth}: {e}"
        action = "Please investigate."
        return ready, status, msg, action, infos


def trigger_inference(
    config_name: str, s3_save_dir: str, model_path: str, model_name: str
) -> tuple[bool, str, str, str, pd.DataFrame | None]:
    try:
        _, _, _, hatchery_results_adj, unfert_infos = predict_main(
            config_name, s3_save_dir, model_path, model_name
        )
        inferred = True
        status = "completed"
        msg = f"Using '{model_name}' model. Inference successful. Unvital rate = {unfert_infos['unfert_rate']:.2%} Results saved to {s3_save_dir}."
        action = "No further action required."
        return inferred, status, msg, action, hatchery_results_adj

    except NotEnoughDataError as nde:
        inferred = False
        status = "wait"
        msg = f"{nde}"
        action = "Please wait for more data to arrive."
        return inferred, status, msg, action, None
    except Exception as e:
        logger.exception(f"Failed In Model Inference: {e}")
        inferred = False
        status = "failed"
        msg = f"Using '{model_name}' model. Inference failed: {e}"
        action = "Please investigate."
        return inferred, status, msg, action, None


def get_existing_predictions(s3_save_dir: str):
    try:
        pth = f"{s3_save_dir}/result_table_adjusted.csv"
        df = pd.read_csv(pth)
        return df, False, f"Loaded existing prediction results from {pth}."

    except FileNotFoundError:
        msg = f"No previous prediction results found at {pth}."
        failed = False
        return None, failed, msg

    except Exception as e:
        msg = f"Error loading existing prediction results from {pth}: {e}"
        failed = True
        return None, failed, msg


def series_allclose_with_nan(s1, s2, rtol=1e-5, atol=1e-8):
    """
    Compare two series with NaN handling
    """
    # Check if series have same length
    if len(s1) != len(s2):
        return False

    # Check if NaN positions match
    nan_mask1 = s1.isna()
    nan_mask2 = s2.isna()

    if not nan_mask1.equals(nan_mask2):
        return False

    # Compare non-NaN values
    non_nan_mask = ~nan_mask1
    if non_nan_mask.any():
        return np.allclose(s1[non_nan_mask], s2[non_nan_mask], rtol=rtol, atol=atol)

    return True


def check_result_tables_equal(
    config_name: str, s3_save_dir: str, hatchery_results_adj: pd.DataFrame
):
    try:
        pth = f"{s3_save_dir}/result_table_adjusted.csv"
        df_existing = pd.read_csv(pth)

        series1 = df_existing["female_probability"]
        series2 = hatchery_results_adj["female_probability"]
        are_close = series_allclose_with_nan(series1, series2)
        if are_close:
            equal = True
            msg = "No new prediction results. Same as previous run."
            status = "completed"
            action = "No further action required."
        else:
            equal = False
            msg = "New prediction results available."
            status = "completed"
            action = f"Please review the new prediction results in the threshold decider under '{config_name}'."
        return equal, status, msg, action

    except FileNotFoundError:
        equal = False
        msg = "New prediction results available."
        status = "completed"
        action = f"Please review the new prediction results in the threshold decider under '{config_name}'."

        return equal, status, msg, action

    except Exception as e:
        equal = False
        msg = f"Error comparing prediction results from {pth}: {e}"
        status = "failed"
        action = "Please investigate."
        return equal, status, msg, action


def predict_workflow_one_batch(
    batch: int,
    config_name: str,
    model_path_transie: str,
    model_path_patchy: str,
    s3_save_dir: str,
):
    dataset_pth = f"s3://omegga-time-series-data/rnn_data/{config_name}.zarr"
    s3_dir = f"s3://omegga-processed-data/data/{batch}/relative_transmission"

    progress_updater = ProgressUpdater()

    # Check S3 data exists
    exists, status, msg, action = check_s3_data_exists(s3_dir)
    progress_updater.set_status("check_s3_data", status, msg, action)
    if not exists:
        return progress_updater

    # Check time-series config exists
    exists, status, msg, action = check_ts_config_exists(config_name)
    progress_updater.set_status("check_ts_config", status, msg, action)
    if not exists:
        return progress_updater

    # Check time-series data ready
    ready, status, msg, action, infos = check_time_series_data_ready(
        config_name, dataset_pth, s3_dir
    )
    progress_updater.set_status("check_ts_data", status, msg, action)
    if not ready:
        return progress_updater

    # # Inference
    # rnn_dataset_max_time = infos.get("rnn_dataset_max_time", None)
    # logger.debug(f"RNN dataset max time: {rnn_dataset_max_time:0.2f} days")
    # if (rnn_dataset_max_time is None) or (rnn_dataset_max_time < 10.5):
    #     model_name = "transie"
    #     model_path = model_path_transie
    # else:
    #     model_name = "patchy"
    #     model_path = model_path_patchy

    model_name = "transie"
    model_path = model_path_transie
    # model_name = "patchy"
    # model_path = model_path_patchy
    inferred, status, msg, action, hatchery_results_adj = trigger_inference(
        config_name=config_name,
        s3_save_dir=s3_save_dir,
        model_path=model_path,
        model_name=model_name,
    )
    progress_updater.set_status("inference", status, msg, action)
    if not inferred or hatchery_results_adj is None:
        return progress_updater

    # Threshold decider
    equal, status, msg, action = check_result_tables_equal(
        config_name, s3_save_dir, hatchery_results_adj
    )
    progress_updater.set_status("threshold_decider", status, msg, action)

    return progress_updater


def run_prediction_workflow(
    batches: list[int], wall_datetime_input: str, msg: str, send_msg: bool
):
    # model_path_transie = "omegga_gmbh/SexingModel/model-6cnr5nik:v0"
    model_path_transie = "omegga_gmbh/TransformerLOBO/model-bj2nl7ha:v0"
    # model_path_patchy = "omegga_gmbh/SexingModel/model-wjnyitl3:v0"
    model_path_patchy = "omegga_gmbh/SexingModel/model-6ifm5lce:v0"

    expired, _, _, _ = check_wall_datetime_exceeded(
        wall_datetime_input=wall_datetime_input
    )

    if expired:
        final_msg = f"Automated prediction workflow aborted at wall datetime {wall_datetime_input}. Please remove the scheduled task from ECS."
        if send_msg:
            sc = SlackClient(test_mode=True)
            sc.send_message(final_msg)
        return None

    for batch in batches:
        config_name = f"b{batch}_8ms"
        s3_save_dir = (
            f"s3://omegga-sexed-data/official_prediction_results/{config_name}"
        )
        progress_updater = predict_workflow_one_batch(
            batch=batch,
            config_name=config_name,
            model_path_transie=model_path_transie,
            model_path_patchy=model_path_patchy,
            s3_save_dir=s3_save_dir,
        )
        msg += progress_updater.display_batch_status(batch) + "\n"
    logger.info(f"\n{msg}")
    if send_msg:
        sc = SlackClient(test_mode=False)
        sc.send_message(msg)
    return progress_updater


if __name__ == "__main__":
    core_logger = logging.getLogger("core")
    core_logger.setLevel(logging.DEBUG)

    batches = [92]
    wall_datetime_input = "2026-02-26 05:30:00"
    _, _, day_left = get_datetimes(wall_datetime_input)
    text = f"Automated prediction workflow for batches {batches}.\n"
    text += f"Prediction log will be updated here every day at 5am, 11am, and 11pm in Europe/Berlin time until {wall_datetime_input}\n\n"
    # text += "One-time prediction. Only unvital predictions.\n"
    # text += f"Final prediction will be made on {wall_datetime_input} for threshold decision.\n"
    text += f"Count-down: {day_left:0.2f} days left until sorting.\n"

    run_prediction_workflow(batches, wall_datetime_input, text, send_msg=True)
