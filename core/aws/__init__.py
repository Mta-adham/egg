import os
import logging
from pathlib import Path, PurePosixPath
import s3fs


def push_folder_to_s3_parent_dir(
    fs: s3fs.core.S3FileSystem, local_folder: Path, s3_parent_dir: str
):
    """
    Upload all files in a local folder to an S3 parent directory.
    fs: fs.S3FileSystem object
    local_folder: pathlib.Path
        Path to the local folder to be uploaded. Use Path object as it is a local path.
    s3_parent: str
        Path to to remote parent directory in S3 where the local_folder will be located. Use string as it is a remote path. Do not include the trailing slash.
        For example: "s3://bucket-name/folder-name"
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Uploading files from {local_folder} to {s3_parent_dir}")
    for root, dirs, files in os.walk(local_folder):
        for file in files:
            file_path = PurePosixPath(
                root, file
            )  # root and file will be string. PurePosixPath will join them and convert to PosixPath
            s3_upload_path = f"{s3_parent_dir}/{file_path.relative_to(local_folder.parent).as_posix()}"
            file_path_str = str(
                file_path.as_posix()
            )  # Convert back to string as s3fs accepts only string path.
            fs.put(file_path_str, s3_upload_path)
            logger.debug(f"Uploaded {file_path} to {s3_upload_path}")
    logger.info("Upload complete")


def download_s3_folder(s3_folder: str, local_dir: Path, fs=None):
    """
    Download all files from an S3 folder to a local directory.

    Args:
        s3_folder (str): S3 folder path (e.g., "s3://bucket/path/to/folder")
        local_dir (Path): Local directory to download files into
        fs: s3fs.S3FileSystem instance (optional)
    """
    if fs is None:
        fs = s3fs.S3FileSystem()
    s3_folder = s3_folder.rstrip("/")
    files = fs.ls(s3_folder, detail=False)
    for s3_file in files:
        s3_file_path = "s3://" + s3_file if not s3_file.startswith("s3://") else s3_file
        rel_path = os.path.relpath(s3_file, s3_folder.replace("s3://", ""))
        local_file = local_dir / rel_path
        local_file.parent.mkdir(parents=True, exist_ok=True)
        if fs.isdir(s3_file):
            continue
        with fs.open(s3_file_path, "rb") as fsrc, open(local_file, "wb") as fdst:
            fdst.write(fsrc.read())
