from hydra import compose, initialize
from ...aws.submit.submitter import SubmitterConfig, Submitter

from hydra.core.global_hydra import GlobalHydra


def launch_reprocess(configs: list[str], mode: str):
    GlobalHydra.instance().clear()

    # Initialize Hydra with the config path and version base
    try:
        with initialize(config_path="../../conf", version_base=None):
            # Compose the config using the config name
            cfg = compose(config_name="config", overrides=["submitter/task=reprocess"])
            cfg.submitter.ecs.task_definition = "eggseer_prediction:31"
            cfg.submitter.push = False
            cfg.submitter.follow_log = False
            cfg.submitter.task.command = [
                "-u",
                "-m",
                "core.runs.reusable.reprocess_time_series",
                "--configs",
            ]

            cfg.submitter.task.command += configs
            if mode == "early":
                cfg.submitter.task.command += [
                    "--t-start-day",
                    "4.3",
                    "--t-end-day",
                    "6.8",
                    "--t-step-hour",
                    "3",
                ]
            elif mode == "full":
                cfg.submitter.task.command += [
                    "--t-start-day",
                    "4.5",
                    "--t-end-day",
                    "10.5",
                    "--t-step-hour",
                    "3",
                ]
            else:
                raise ValueError(
                    f"Unknown mode: {mode} in launch_reprocess(configs, mode)"
                )

            cfg.submitter.task.command += [
                "--debug_level",
                "10",
            ]

            config = SubmitterConfig.instantiate_config(cfg.submitter)
            submitter = Submitter(config)
            response = submitter.run()

            taskArn = response["tasks"][0]["taskArn"]
            msg = f'✅ Successfully launched task "Time-series processing" for {configs[0]}. Task ARN: {taskArn}. Please wait for the next update.\n'
    except Exception as e:
        msg = f'❌ Failed to launch task "Time-series processing" for {configs[0]}. Error: {e}. Please investigate.\n'
    return msg
