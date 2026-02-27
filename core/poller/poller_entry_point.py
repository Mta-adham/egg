from omegaconf import DictConfig
from ..utils.slack import SlackClient
from ..paths import set_env
import hydra
import logging
from .checkers.timeseries_checker import TimeSeriesChecker
from .checkers.model_checker import ModelChecker
from .launch.launch_reprocess import launch_reprocess
from .launch.launch_train_embed_model import launch_train_embed_model

logger = logging.getLogger(__name__)
set_env("fargate")


# Environment variables: {'PYTHONPATH': '/app/'}
# Run task response:
# {'ResponseMetadata': {'HTTPHeaders': {'content-length': '146',
#                                       'content-type': 'application/x-amz-json-1.1',
#                                       'date': 'Sat, 13 Dec 2025 09:39:09 GMT',
#                                       'x-amzn-requestid': '872da5c4-95e2-49fe-8bce-0c30bc3070da'},
#                       'HTTPStatusCode': 200,
#                       'RequestId': '872da5c4-95e2-49fe-8bce-0c30bc3070da',
#                       'RetryAttempts': 0},
#  'failures': [{'arn': 'arn:aws:ecs:eu-west-1:739526891852:container-instance/ef402a0d8a4847c89050f7c6bfe44d5b',
#                'reason': 'RESOURCE:GPU'}],
#  'tasks': []}
# Error executing job with overrides: ['submitter=gpu', 'submitter/task=train']


@hydra.main(
    version_base=None,
    config_path="../conf/poller/",
    config_name="poller_entry_config",
)
def main(cfg: DictConfig):
    batches = list(cfg.batches)
    s3_dir_unformatted = str(cfg.s3_dir)
    msg_acc = ""
    _ = SlackClient()

    msg_poller = (
        f"Prediction workflow polling for batches {batches} in {s3_dir_unformatted}"
    )
    logger.debug(msg_poller)

    msg_acc += msg_poller + "\n"

    for batch in batches:
        logger.debug(f"Prediction workflow on batch {batch}")
        config_name = f"b{batch}_8ms_avgteflon"

        msg_acc += f"🐣 Batch {batch}:\n"
        _ = s3_dir_unformatted.format(batch=batch)

        # # Check Early Timeframe
        # logger.debug(f"Checking timeframes in {s3_dir}")
        # done_earlyTF, msg_earlyTF = check_early_timeframe_passed(s3_dir)
        # msg_acc += f"    - {msg_earlyTF}\n"
        # if not done_earlyTF:
        #     continue

        # Check time-series config
        ts_checker = TimeSeriesChecker(batch, "early")
        found_ts_config, msg = ts_checker.check_time_series_config_exists()
        msg_acc += f"    - {msg}\n"
        if not found_ts_config:
            continue

        # Check time-series data
        found_ts_data, msg, launch_processing = (
            ts_checker.check_time_series_data_exists()
        )
        msg_acc += f"    - {msg}\n"
        if launch_processing:
            msg = launch_reprocess([ts_checker.config_name], "early")
            msg_acc += f"    - {msg}\n"
            continue

        # Check Embedding model available
        model_checker = ModelChecker(deploy_target_batch=batch)
        (
            latest_run_id,
            launch_embed_training,
            to_exit,
            msg,
        ) = model_checker.check_existing_model_for_deploy_target_batch(
            project="EmbeddingModel"
        )
        msg_acc += f"    - {msg}\n"
        if to_exit:
            continue

        if launch_embed_training:
            try:
                chkpt_path, source_configs = (
                    model_checker.check_latest_pretrained_embed_model(
                        project="BaseEmbeddingModel"
                    )
                )
                msg = f"✅ Found pretrained embedding model at {chkpt_path}"
                msg_acc += f"    - {msg}\n"

            except Exception as e:
                msg = f"❌ Failed to find pretrained embedding model. Error: {e}. Please investigate."
                msg_acc += f"    - {msg}\n"
                continue

            msg = launch_train_embed_model(
                deploy_target_batch=batch,
                chkpt_path=chkpt_path,
                existing_source_configs=source_configs,
                target_config_name=config_name,
            )
            msg_acc += f"    - {msg}\n"
            continue

    print(msg_acc)
    # slack.send_message(message=msg_acc)


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    main()
    print("Poller completed.")
