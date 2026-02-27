from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core.app.pages.utils.data_input import get_s3_folders
from core.app.pages.utils.widgets import clear_cache_button
from core.aws import download_s3_folder
from core.utils import S3Path

clear_cache_button()
st.set_page_config(
    page_title="Prediction Result Inspector",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.title("📊Prediction Result Inspector")

tmp_dir = Path("./tmp/result_folder")
tmp_dir.mkdir(exist_ok=True, parents=True)


# # ========================================
# # Library
# # ========================================
def clear_tmp_dir(tmp_dir: Path):
    for item in tmp_dir.iterdir():
        if item.is_dir():
            for sub_item in item.rglob("*"):
                if sub_item.is_file():
                    sub_item.unlink()
            item.rmdir()
        else:
            item.unlink()


def per_tray_pivot(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.loc[df["predicted_sex"].isna(), "predicted_sex"] = "NoClass"
    df_pivot = df.pivot_table(
        index="tray", columns="predicted_sex", aggfunc="size", fill_value=0
    )
    df_pivot["frac u"] = df_pivot["u"] / (df_pivot["f"] + df_pivot["m"] + df_pivot["u"])
    df_pivot["frac f"] = df_pivot["f"] / (df_pivot["f"] + df_pivot["m"])

    cols = ["u", "frac u", "f", "m", "frac f"]
    if "NoClass" in df_pivot.columns:
        cols.append("NoClass")
    df_pivot = df_pivot[cols]
    return df_pivot


def per_tray_expected_female(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return (
        df.groupby("tray")[["trolley", "female_probability"]]
        .agg({"trolley": "first", "female_probability": np.nanmean})
        .reset_index()
        .rename(columns={"female_probability": "E[f]"})
    )


def on_selectbox_change(tmp_dir: Path):
    result_folder = st.session_state.result_folder  # get current selectbox value
    result_parent_dir = st.session_state.result_parent_dir
    result_dir = str(S3Path(result_parent_dir) / result_folder)
    if result_folder:  # avoid None
        clear_tmp_dir(tmp_dir)
        download_s3_folder(result_dir, tmp_dir)


# # ========================================
# # Get data
# # ========================================
col1, col2 = st.columns([1, 4])
with col1:
    st.header("Result Folder")
    result_parent_dir = st.text_input(
        "S3 folder storing the prediction results",
        value="s3://omegga-sexed-data/official_prediction_results/",
        key="result_parent_dir",
    )


result_folders = get_s3_folders(result_parent_dir, return_reversed=True)
with col1:
    result_folder = st.selectbox(
        "Domain",
        options=[None] + list(result_folders),
        key="result_folder",  # bind to session_state
        on_change=on_selectbox_change,
        args=(tmp_dir,),  # additional args to callback
    )


if result_folder is not None:
    result_dir = str(S3Path(result_parent_dir) / result_folder)

    csv_adj_path = tmp_dir / "result_table_adjusted.csv"
    csv_thresholded_path = tmp_dir / "result_table_thresholded.csv"
    prob_dist_unadj_path = tmp_dir / "predicted_probability_unadjusted.png"
    prob_dist_adj_path = tmp_dir / "predicted_probability_adjusted.png"
    unfert_path = tmp_dir / "umap_unfertilized_prediction.png"
    config_path = tmp_dir / "pipeline_config.yaml"

    with col1:
        st.subheader("Configuration")
        if config_path.exists():
            st.code(open(config_path).read(), language="yaml")
        else:
            st.write("Configuration file not found.")

    with col2:
        row1_col1, row1_col2 = st.columns([1, 1])
        with row1_col1:
            st.image(
                unfert_path,
                caption="UMAP Unfertilized Prediction",
                width="stretch",
            )
        with row1_col2:
            st.image(
                prob_dist_unadj_path,
                caption="Predicted Probability Distribution (Unadjusted)",
                width="stretch",
            )

        row2_col1, row2_col2 = st.columns([1, 1])
        with row2_col2:
            st.image(
                prob_dist_adj_path,
                caption="Predicted Probability Distribution (Adjusted)",
                width="stretch",
            )

        row3_col1, row3_col2 = st.columns([1, 1])
        with row3_col1:
            st.subheader("Adjusted predictions")
            table_adj = per_tray_expected_female(str(csv_adj_path)).round(2)
            st.dataframe(table_adj, width="stretch")

            fig = px.histogram(
                table_adj,
                x="E[f]",
                nbins=50,
                labels={"E[f]": "histogram of E[f] per tray"},
            )
            st.plotly_chart(fig, theme=None)

        with row3_col2:
            st.subheader("Thresholded predictions")
            table_thresh = per_tray_pivot(str(csv_thresholded_path)).round(2)
            st.dataframe(table_thresh, width="stretch")
