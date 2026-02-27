from pathlib import Path
from .utils import S3Path
import os
import sys

MODULE_ROOT = os.path.dirname(
    os.path.abspath(str(sys.modules[__name__].__file__))
)  # ..../core
MODULE_CONFIGS_DIR = Path(MODULE_ROOT) / "configs"
# ======================================================================================================================
# Path definition rules
# 1. Use pathlib.Path objects for local paths. Path operation should be done by pathlib methods
# 2. Use the class utils.S3Path for s3 url paths. Path operation should be done by its methods.
# 3. Take care if there is a mix of string, Path and S3Path objects. Convert them to the same type before operation.
# ======================================================================================================================


# ======================================================================================================================

DOCKER_LOAD_DATA_ROOT_DIR = Path("/data")
PERSONAL_LOAD_DATA_ROOT_DIR = Path("/data")
S3_PREFIX = S3Path("s3://")

pathdict = {
    "local_module": {
        "ENV_NAME": "local_module",
        "DATA_ROOT_DIR": PERSONAL_LOAD_DATA_ROOT_DIR,
        "LOCAL_CONFIGS_DIR": MODULE_CONFIGS_DIR,
        "TS_DIR": PERSONAL_LOAD_DATA_ROOT_DIR / "omegga-time-series-data" / "data",
        "LOAD_TS_DIR": PERSONAL_LOAD_DATA_ROOT_DIR / "omegga-time-series-data" / "data",
        "SAVE_TS_DIR": PERSONAL_LOAD_DATA_ROOT_DIR
        / "omegga-time-series-data"
        / "configs",
        "PUSH_TS_DIR": None,  # Not pushing to S3
        "SAVE_PREDICTION_RESULT_DIR": PERSONAL_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "prediction_results",
        "SAVE_EVALUATION_RESULT_DIR": PERSONAL_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "evaluation_results",
        "REMOTE_PREDICTION_RESULT_DIR": None,
        "REMOTE_EVALUATION_RESULT_DIR": None,
        "ACCURACY_TEST_RESULT_DIR": None,  # Accuracy test should not be done without fargate
    },
    "local_docker": {
        "ENV_NAME": "local_docker",
        "DATA_ROOT_DIR": DOCKER_LOAD_DATA_ROOT_DIR,
        "LOCAL_CONFIGS_DIR": Path("./core/configs"),
        "TS_DIR": DOCKER_LOAD_DATA_ROOT_DIR / "omegga-time-series-data" / "data",
        "LOAD_TS_DIR": DOCKER_LOAD_DATA_ROOT_DIR / "omegga-time-series-data",
        "SAVE_TS_DIR": DOCKER_LOAD_DATA_ROOT_DIR / "omegga-time-series-data",
        "PUSH_TS_DIR": None,  # Not pushing to S3
        "SAVE_PREDICTION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "prediction_results",
        "SAVE_EVALUATION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "evaluation_results",
        "REMOTE_PREDICTION_RESULT_DIR": None,
        "REMOTE_EVALUATION_RESULT_DIR": None,
        "ACCURACY_TEST_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "accuracy_test_results",
    },
    "fargate": {
        "ENV_NAME": "fargate",
        "DATA_ROOT_DIR": S3_PREFIX,
        "LOCAL_CONFIGS_DIR": S3_PREFIX / "omegga-time-series-data" / "configs",
        "TS_DIR": S3_PREFIX / "omegga-time-series-data" / "data",
        "LOAD_TS_DIR": S3_PREFIX / "omegga-time-series-data" / "data",
        "SAVE_TS_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "data",  # Doesn't matter, since the fargate container is ephemeral
        "PUSH_TS_DIR": S3_PREFIX / "omegga-time-series-data" / "data",
        "SAVE_PREDICTION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "prediction_results",
        "SAVE_EVALUATION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "evaluation_results",
        "REMOTE_PREDICTION_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "prediction_results",
        "REMOTE_EVALUATION_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "evaluation_results",
        "ACCURACY_TEST_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "accuracy_test_results",
    },
    "fargate_dev": {
        "ENV_NAME": "fargate_dev",
        "DATA_ROOT_DIR": S3_PREFIX,
        "LOCAL_CONFIGS_DIR": S3_PREFIX / "omegga-time-series-data" / "dev-configs",
        "TS_DIR": S3_PREFIX / "omegga-time-series-data" / "dev-data",
        "LOAD_TS_DIR": S3_PREFIX / "omegga-time-series-data" / "dev-data",
        "SAVE_TS_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "dev-data",  # Doesn't matter, since the fargate container is ephemeral
        "PUSH_TS_DIR": S3_PREFIX / "omegga-time-series-data" / "dev-data",
        "SAVE_PREDICTION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "prediction_results",
        "SAVE_EVALUATION_RESULT_DIR": DOCKER_LOAD_DATA_ROOT_DIR
        / "omegga-sexed-data"
        / "evaluation_results",
        "REMOTE_PREDICTION_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "prediction_results",
        "REMOTE_EVALUATION_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "evaluation_results",
        "ACCURACY_TEST_RESULT_DIR": S3_PREFIX
        / "omegga-sexed-data"
        / "accuracy_test_results",
    },
}


# Will be dynamically changed in __main__.py.
# Default to be used as module without docker.
# In other occassion, please add/change the pathdict and set it to "pathset" manually.
pathset = pathdict["local_module"]


def set_env(env_name: str):
    global pathset
    if env_name not in pathdict:
        raise ValueError(f"Unknown env_name {env_name}!")
    pathset = pathdict[env_name]
