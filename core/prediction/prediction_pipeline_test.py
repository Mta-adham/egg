import logging

from .prediction_pipeline import (
    check_wall_datetime_exceeded,
    get_datetimes,
    predict_workflow_one_batch,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
corelogger = logging.getLogger("core")
corelogger.setLevel(logging.DEBUG)


def run_prediction_workflow(batches: list[int], wall_datetime_input: str, msg: str):
    model_path_transie = "omegga_gmbh/SexingModel/model-6cnr5nik:v0"
    model_path_patchy = "omegga_gmbh/SexingModel/model-wjnyitl3:v0"
    s3_save_dir_parent = "s3://omegga-sexed-data/test_prediction_results"

    expired, _, _, _ = check_wall_datetime_exceeded(
        wall_datetime_input=wall_datetime_input
    )
    if expired:
        final_msg = f"Automated prediction workflow aborted at wall datetime {wall_datetime_input}. Please remove the scheduled task from ECS."
        logger.info(f"\n{final_msg}")
        return None

    for batch in batches:
        config_name = f"b{batch}_8ms_avgteflon"
        s3_save_dir = f"{s3_save_dir_parent}/{config_name}"
        progress_updater = predict_workflow_one_batch(
            batch=batch,
            config_name=config_name,
            model_path_transie=model_path_transie,
            model_path_patchy=model_path_patchy,
            s3_save_dir=s3_save_dir,
        )
        msg += progress_updater.display_batch_status(batch) + "\n"
    logger.info(f"\n{msg}")

    return progress_updater


if __name__ == "__main__":
    core_logger = logging.getLogger("core")
    core_logger.setLevel(logging.DEBUG)

    batches = [31]
    wall_datetime_input = "2026-01-12 05:30:00"
    _, _, day_left = get_datetimes(wall_datetime_input)
    text = f"Automated prediction workflow for batches {batches}.\n"
    text += f"Prediction log will be updated here every day at 5am, 9am, 4pm and 11pm in Europe/Berlin time until {wall_datetime_input}\n"
    text += f"Count-down: {day_left:0.2f} days left until sorting.\n\n"
    run_prediction_workflow(batches, wall_datetime_input, text)
