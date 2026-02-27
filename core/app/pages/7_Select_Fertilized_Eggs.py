import logging

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xarray as xr

from core.app.pages.utils.data_input import glob_s3_dir
from core.app.pages.utils.widgets import clear_cache_button
from core.paths import set_env
from core.utils.inspect_data.rt_plotter import SingleEggRTPlotter

clear_cache_button()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.info("Rerunning...")
st.set_page_config(page_title="Egg selector", layout="wide")
set_env("fargate")


@st.cache_data(max_entries=2, ttl=1200)
def load_xarray_dataset(ds_pth: str):
    logger.debug(f"Fetching {ds_pth}")
    ds = xr.open_zarr(ds_pth).compute()
    logger.debug(f"Fetched {ds_pth}")
    return ds


# # =================
# # Choose dataset
# # =================


def choose_dataset():
    st.subheader("Choose dataset")

    parent_dir = "s3://omegga-time-series-data/clustered_data/"
    glob_str = "*ms*.zarr"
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
            "predicted_fertilized": ~ds.spectra.predicted_unfert.data,
        }
    )

    # # ================================================
    # # Interactive exploration of relative transmission
    # # ================================================

    def plot_exploration_scatters(df):
        fig = px.scatter(
            df,
            x="x",
            y="y",
            color="predicted_fertilized",
            hover_name="egg_id",
            height=650,
            color_discrete_map={True: "red", False: "blue"},
        )
        fig.update_traces(
            marker=dict(size=3),
            selected=dict(marker=dict(size=5, color="black")),
            unselected=dict(marker=dict(opacity=0.25, size=3)),
        )
        return fig

    st.subheader("Explore relative transmission")

    norm_mode = st.selectbox("Select normalization mode", ["Raw", "SNV"], index=0)
    selected_wl = np.arange(510, 725, 10)

    if ds is not None:
        col1, col2 = st.columns(2)
        fig = plot_exploration_scatters(df)
        with col1:
            event_data = st.plotly_chart(fig, on_select="rerun", width="content")
        selected_points = event_data["selection"]["points"]
        raw_ylim = ds.spectra.min().item(), ds.spectra.max().item()
        if len(selected_points) == 1:
            selected_egg_id = selected_points[0]["hovertext"]
            st.write(f"Selected egg ID: {selected_egg_id}")
            da = ds.spectra.sel(egg_id=selected_egg_id)

            plotter = SingleEggRTPlotter(
                da,
                selected_wls=selected_wl.tolist(),
                norm_mode=norm_mode,
                raw_ylim=raw_ylim,
            )
            fig2, axes = plotter.plot()

            with col2:
                st.pyplot(fig2)

    # # =========================
    # # Fertilized eggs selection
    # # =========================
    st.subheader("Fertilized egg selection")
    col1, col2 = st.columns(2)
    fig = px.scatter(df, x="x", y="y", hover_name="egg_id", height=650)
    fig.update_traces(
        marker=dict(size=1),
        selected=dict(marker=dict(size=1)),
        unselected=dict(marker=dict(opacity=0.25, size=1)),
    )
    with col1:
        event_data = st.plotly_chart(fig, on_select="rerun", width="content")

    selected_points = event_data["selection"]["points"]

    egg_id_list = [pt["hovertext"] for pt in selected_points]

    df_out = df.copy()
    df_out["predicted_fertilized"] = False
    df_out = df_out.set_index("egg_id")
    df_out.loc[egg_id_list, "predicted_fertilized"] = True
    df_out = df_out.reset_index()
    N_fert = df_out["predicted_fertilized"].sum()
    frac_fert = N_fert / len(df_out)
    N_unfert = len(df_out) - N_fert
    frac_unfert = N_unfert / len(df_out)
    fig2 = px.scatter(
        df_out,
        x="x",
        y="y",
        color="predicted_fertilized",
        hover_name="egg_id",
        height=650,
        color_discrete_map={True: "red", False: "blue"},
    )
    fig2.update_layout(
        title=f"Fert = {N_fert} ({frac_fert:.1%}), Unfert = {N_unfert} ({frac_unfert:.1%})",
        title_x=0.5,
    )
    fig2.update_traces(
        marker=dict(size=3),
        selected=dict(marker=dict(size=3)),
        unselected=dict(marker=dict(opacity=0.25, size=3)),
    )

    with col2:
        st.plotly_chart(fig2, width="content")

    # # =========================
    # # Submit fertilized eggs prediction
    # # =========================
    st.subheader("Push your selection")

    save_pth_default = f"s3://omegga-sexed-data/predicted_fertilized_eggs/config={selected_dataset_name}/data.parquet"

    path_to_save = st.text_input(
        "Path to save predicted fertilized eggs (parquet)", value=save_pth_default
    )

    if st.button("Push selection"):
        try:
            df_out.to_parquet(path_to_save)
            st.success(f"Predicted fertilized eggs saved to {path_to_save}")
            st.dataframe(df_out, width="content")
        except Exception as e:
            st.error(f"Failed to save predicted fertilized eggs:\n {e}")
