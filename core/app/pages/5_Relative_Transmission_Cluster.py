import logging

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xarray as xr

from core.app.pages.utils.data_input import glob_s3_dir
from core.app.pages.utils.widgets import clear_cache_button
from core.paths import set_env
from core.utils.wrangling import split_egg_id_in_dataframe

clear_cache_button()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.info("Rerunning...")
st.set_page_config(page_title="Egg selector", layout="wide")
set_env("fargate")


def load_xarray_dataset(ds_pth: str):
    ds = xr.open_zarr(ds_pth).compute()
    return ds


# # =================
# # Choose dataset
# # =================
def choose_dataset():
    st.subheader("Choose dataset")

    parent_dir = "s3://omegga-time-series-data/clustered_data/"
    glob_str = "*8ms*.zarr"
    dataset_names = glob_s3_dir(parent_dir, glob_str, return_reversed=True)
    selected_dataset_name = st.selectbox(
        "Result folder", options=[None] + dataset_names, index=0
    )
    ds_pth = f"{parent_dir}{selected_dataset_name}"
    return ds_pth, selected_dataset_name


ds_pth, selected_dataset_name = choose_dataset()

if selected_dataset_name is not None:
    # # =====================
    # # Load xarray dataset
    # # =====================

    ds = load_xarray_dataset(ds_pth)

    df = pd.DataFrame(
        {
            "egg_id": ds.spectra.egg_id.data,
            "x": ds.spectra.umap_x1.data,
            "y": ds.spectra.umap_x2.data,
            "trolley_id": ds.spectra.trolley_id.data,
        }
    )

    split_egg_id_in_dataframe(df)
    # Plot by Trolley
    fig, ax = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)

    ax = ax.flatten()

    for i, (trolley, df_trolley) in enumerate(df.groupby("trolley_id")):
        df_not_trolley = df[df["trolley_id"] != trolley]

        ax[i].scatter(df_not_trolley["x"], df_not_trolley["y"], c="lightgrey", s=1)
        ax[i].scatter(df_trolley["x"], df_trolley["y"], c="r", s=1)

        ax[i].set_title(f"Trolley {trolley} (n={len(df_trolley)})")
    N_trolleys = df["trolley_id"].nunique()
    st.write(f"Total trolleys: {N_trolleys}")
    st.pyplot(fig, width="stretch")

    fig2, ax2 = plt.subplots(10, 7, figsize=(20, 30), constrained_layout=True)
    ax2 = ax2.flatten()
    for i, (tray, df_tray) in enumerate(df.groupby("tray")):
        df_not_tray = df[df["tray"] != tray]
        trolley = df_tray["trolley_id"].iloc[0]
        ax2[i].scatter(df_not_tray["x"], df_not_tray["y"], c="lightgrey", s=1)
        ax2[i].scatter(df_tray["x"], df_tray["y"], c="r", s=1)

        ax2[i].set_title(f"trolley {trolley} tray {tray}")
    N_trays = df["tray"].nunique()
    st.write(f"Total trays: {N_trays}")
    st.pyplot(fig2, width="stretch")
