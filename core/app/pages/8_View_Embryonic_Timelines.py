import logging

import pandas as pd
import plotly.graph_objects as go
import s3fs
import streamlit as st
import xarray as xr
import zarr

from core.app.pages.utils.widgets import clear_cache_button

clear_cache_button()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
st.set_page_config(page_title="View Embryonic Timelines", layout="wide")

# zarr_path = "s3://omegga-time-series-data/assets/peak_data.zarr"


# ds_peak = xr.open_zarr(zarr_path, consolidated=True).compute()
col1, col2 = st.columns([2, 2])


# Organize dataframe
@st.cache_data(ttl=600)
def get_peak_data() -> pd.DataFrame:
    zarr_dir = "s3://omegga-time-series-data/assets/peak_data"
    fs = s3fs.S3FileSystem()
    zarr_files = [f for f in fs.ls(zarr_dir) if f.endswith(".zarr")]
    df_list = []
    for file in zarr_files:
        print(f"  {file}")

        s3_path = f"s3://{file}"
        config_name = file.split("/")[-1].split(".")[0]

        zs = zarr.open_group(s3_path, mode="r")
        peak_idxs = zs.attrs["peak_idxs"]
        egg_breed = zs.attrs["egg_breed"]
        last_updated = zs.attrs["last_updated"]
        t_ax = zs["t_ax"][:]
        RT = zs["RT"][:]
        if len(peak_idxs) == 1:
            peak_time = t_ax[peak_idxs[0]]
            peak_x = RT[peak_idxs[0]]
        else:
            peak_time = None

        df_list.append(
            {
                "config_name": config_name,
                "egg_breed": egg_breed,
                "Peak time (days)": peak_time,
                "peak_x": peak_x,
                "last_updated": last_updated,
                "RT": RT,
                "t_ax": t_ax,
            }
        )
    df = pd.DataFrame(df_list)
    df["batch_name"] = df["config_name"].apply(lambda x: x.split("_")[0])
    return df


df = get_peak_data()


mask = df["Peak time (days)"].isnull()
df.loc[mask, "batch_name"] = df.loc[mask, "batch_name"] + " (No Peak)"
df.loc[~mask, "batch_name"] = df.loc[~mask, "batch_name"] + df.loc[
    ~mask, "Peak time (days)"
].apply(lambda x: f" ({x:0.2f} days)")
df["last_updated"] = pd.to_datetime(df["last_updated"], format="%Y-%m-%d_%H-%M-%S_%z")
df = df.sort_values("last_updated", ascending=False)
df_show = df[["batch_name", "egg_breed", "Peak time (days)", "last_updated"]]

# Choose DA names
batch_names = df["batch_name"].tolist()
b2da_map = {row["batch_name"]: row["config_name"] for _, row in df.iterrows()}
da2b_map = {v: k for k, v in b2da_map.items()}

with col1:
    options_ = st.multiselect(
        label="Select Batches",
        options=batch_names,
        default=batch_names[0],
    )

options = [b2da_map[batch_name] for batch_name in options_]

# Create a Plotly figure
fig = go.Figure()
df_configindex = df.set_index("config_name")
for config_name in options:
    row = df_configindex.loc[config_name]

    t_ax = row["t_ax"]
    x_norm = row["RT"]
    peak_time = row["Peak time (days)"]
    peak_x = row["peak_x"]

    # Add line trace for t_ax vs x_norm
    fig.add_trace(
        go.Scatter(
            x=t_ax,
            y=x_norm,
            mode="lines",
            name=f"{da2b_map[config_name]}",
            hovertemplate=f"batch: {da2b_map[config_name]}<br>x: %{{x}}<br>y: %{{y}}<extra></extra>",
            showlegend=True,
        )
    )

    # Add scatter trace for the peak point
    if peak_time is not None:
        fig.add_trace(
            go.Scatter(
                x=[peak_time],
                y=[peak_x],
                mode="markers",
                name=f"{da2b_map[config_name]} (peak)",
                marker=dict(size=10, color="red"),
                hovertemplate=f"batch: {da2b_map[config_name]}<br>x: %{{x}}<br>y: %{{y}}<extra></extra>",
                showlegend=False,
            )
        )

# Update layout for better visualization
fig.update_layout(
    title="Embryonic Timelines",
    xaxis_title="Time (days)",
    yaxis_title="Normalized Value (x_norm)",
    legend_title="Legend",
    template="plotly_white",
)

# Display the figure in Streamlit
with col1:
    st.dataframe(df_show)

with col2:
    st.plotly_chart(fig, width="stretch")
