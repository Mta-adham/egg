import logging
from pathlib import Path

import s3fs
import yaml
from matplotlib.figure import Figure

from .s3_path import S3Path

logger = logging.getLogger(__name__)


def write_to_s3_txt(txt: str, file_path: str) -> None:
    """
    Write a string to a file in S3.
    Args:
        txt (str): The string content to write.
        file_path (str): The S3 path where the file will be written (e.g., "s3://bucket/file.txt").

    """
    fs = s3fs.S3FileSystem()
    with fs.open(file_path, "w") as f:
        f.write(txt)


def write_dict_to_yaml_on_s3(x: dict, s3_path: str) -> None:
    """
    Write a dictionary as YAML to an S3 path.

    Args:
        x: Dictionary to write as YAML
        s3_path: S3 path where to save the YAML file (e.g., "s3://bucket/file.yml")
    """
    yaml_content = yaml.dump(x, default_flow_style=False, sort_keys=False)
    write_to_s3_txt(yaml_content, s3_path)


def push_fig(fig: Figure, fn: str, push_dir: S3Path | str):
    if isinstance(push_dir, str):
        push_dir = S3Path(push_dir)
    tmp_local_path = Path(f"./{fn}")
    fig.savefig(str(tmp_local_path))
    push_file(tmp_local_path, push_dir)
    if tmp_local_path.exists():
        tmp_local_path.unlink()


def push_file(save_path: Path, push_dir: S3Path, fn: str | None = None) -> str:
    fn = save_path.name if fn is None else fn
    push_path = push_dir / fn
    logger.debug(f"Pushing {save_path} to {push_path}")
    fs = s3fs.S3FileSystem()
    fs.put(str(save_path), str(push_path))
    return str(push_path)


def save_yaml_config(config_path, config_dict):
    with open(config_path, "w") as file:
        yaml.dump(config_dict, file)


def is_s3_path(path: str):
    """
    Check if a given path is an S3 path.

    Args:
        path (str): The path to check.

    Returns:
        bool: True if the path is an S3 path, False otherwise.
    """
    it_is = path.startswith("s3://")

    if it_is:
        path = path.replace("s3://", "")
        bucket, filekey = path.split("/", 1)
    else:
        bucket = None
        filekey = path
    return it_is, bucket, filekey


def load_yaml(path: str, sort_keys: bool = False) -> dict:
    """
    Load a YAML file from a local path or an S3 bucket using s3fs.

    Parameters
    ----------
    path : str
        The path to the YAML file. Can be a local file path or an S3 path.

    Returns
    -------
    dict
        A dictionary containing the parsed YAML content.

    Notes
    -----
    If the path is an S3 path, the function uses the s3fs library to fetch the file
    directly from the specified S3 bucket. If the path is a local file path, the function
    reads the file directly from the local filesystem.
    """

    is_s3, _, _ = is_s3_path(path)

    if is_s3:
        fs = s3fs.S3FileSystem()
        with fs.open(path, "r") as f:
            data_dict = yaml.safe_load(f)
    else:
        with open(path, "r") as f:
            data_dict = yaml.safe_load(f)
    if sort_keys:
        # Check if all keys are strings or integers (sortable types)
        all_keys_sortable = all(isinstance(k, (str, int)) for k in data_dict.keys())
        assert all_keys_sortable, (
            "All keys in the YAML file must be strings or integers for sorting to work."
        )
        data_dict = dict(sorted(data_dict.items()))
    return data_dict
