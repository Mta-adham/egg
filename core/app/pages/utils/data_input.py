import streamlit as st
from typing import Optional
import pandas as pd
import s3fs
import os


def get_data_directory(
    default_s3_path_template: str = "s3://omegga-processed-data/data/{batch_id}/relative_transmission/",
    min_batch_id: int = 31,
) -> Optional[str]:
    """
    Streamlit widget for selecting data directory via Batch ID or direct path input.

    Args:
        default_s3_path_template: Template string for S3 path with {batch_id} placeholder
        min_batch_id: Minimum allowed batch ID

    Returns:
        str: Selected data directory path, or None if no selection made
    """
    input_method = st.radio(
        "Select input method:", options=["Batch ID", "Data Directory"], index=None
    )

    data_dir = None

    if input_method == "Batch ID":
        batch_id = st.number_input("Batch ID", min_value=min_batch_id, value=None)
        if batch_id is not None:
            data_dir = default_s3_path_template.format(batch_id=batch_id)
            st.info(f"Data directory: {data_dir}")

    elif input_method == "Data Directory":
        data_dir = st.text_input("Data Directory", value=None)
        if data_dir == "":
            data_dir = None

    return data_dir


def get_filter_infos(df: pd.DataFrame):
    col1, col2, col3 = st.columns(3)
    with col1:
        # Integration time selection
        inttimes = pd.unique(df["integration_time_ms"])
        inttime = st.selectbox("Integration Time (ms)", options=[None] + list(inttimes))

    with col2:
        # Egg breed selection
        egg_breeds = pd.unique(df["egg_breed"])
        egg_breed = st.selectbox("Egg Breed", options=[None] + list(egg_breeds))

    with col3:
        cycle_ids = pd.unique(df["cycle_id"])
        cycle_id = st.selectbox("Cycle ID", options=[None] + list(cycle_ids))
    return inttime, egg_breed, cycle_id


def get_s3_folders(parent_dir: str, return_reversed: bool = False) -> list[str]:
    fs = s3fs.S3FileSystem()

    directories = fs.ls(parent_dir, detail=False)
    folders = [
        os.path.basename(d)
        for d in directories
        if fs.isdir(d) and d != parent_dir.replace("s3://", "")
    ]
    if return_reversed:
        folders = list(reversed(folders))
    return folders


def glob_s3_dir(parent_dir: str, glob_str: str, return_reversed: bool) -> list[str]:
    glob_pth = parent_dir.rstrip("/") + f"/{glob_str}"
    fs = s3fs.S3FileSystem()
    files = [os.path.basename(pth) for pth in fs.glob(glob_pth)]  # Get only filenames
    if return_reversed:
        files = list(reversed(files))
    return files
