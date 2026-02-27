import zoneinfo
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import streamlit as st

from core.app.pages.utils.data_input import get_data_directory
from core.app.pages.utils.sampling import sample_egg_breeds, sample_integration_times
from core.app.pages.utils.widgets import clear_cache_button
from core.time_series.processing.fixes.batch_fixes import batch_68_fix
from core.utils.io import push_file
from core.utils.s3_path import S3Path
from core.utils.wrangling import concat_egg_id

clear_cache_button()

st.set_page_config(
    page_title="Egg Meta Inspector",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("🥚Egg Meta Inspector")


@st.cache_data(max_entries=3, ttl=600)
def load_and_process_dataframe(
    pth: str, inttime: float, egg_breed: str
) -> pd.DataFrame:
    loaded_schema = pl.scan_parquet(pth).collect_schema()
    available_columns = list(loaded_schema.keys())
    query_columns = [
        "batch",
        "trolley",
        "tray_id",
        "row",
        "column",
        "egg_breed",
        "datetime",
        "inc_seconds",
        "integration_time_ms",
        "robot_serial_number",
    ]
    if "tray" in available_columns:
        query_columns.remove("tray_id")
        query_columns.append("tray")
    if "cycle_id" in available_columns:
        query_columns.append("cycle_id")

    # load_columns = [col for col in query_columns if col in available_columns]
    lz = pl.scan_parquet(pth)
    lz = lz.select(pl.col(query_columns)).filter(
        (pl.col("integration_time_ms") == inttime) & (pl.col("egg_breed") == egg_breed)
    )

    lz = lz.with_columns(t_days=(pl.col("inc_seconds") / 3600 / 24).round(4))
    df = lz.collect().to_pandas()

    # df = ddf.read_parquet(pth, columns=query_columns).compute()

    if "tray" in df.columns:
        df = df.rename(columns={"tray": "tray_id"})
    batch = int(df["batch"].iloc[0])
    print(f"Batch = {batch}, {type(batch)}")
    if batch == 68:
        df = batch_68_fix(df)
    df["t_days"] = (df["inc_seconds"] / 3600 / 24).round(4)
    df["egg_id"] = concat_egg_id(df)
    df["egg_factorized_id"] = pd.factorize(df["egg_id"])[0]
    df["datetime"] = df["datetime"].dt.tz_convert(zoneinfo.ZoneInfo("Europe/Berlin"))  # type: ignore

    return df


@st.cache_data(max_entries=3, ttl=600)
def filter(df: pd.DataFrame, inttime: int | None, egg_breed: str | None):
    mask = pd.Series([True] * len(df), index=df.index)
    if inttime is not None:
        mask &= df["integration_time_ms"] == inttime
    if egg_breed is not None:
        mask &= df["egg_breed"] == egg_breed

    return df[mask]


@st.cache_data(max_entries=10, ttl=600)
def ask_day_range(df: pd.DataFrame):
    t_day_mins = df.groupby("egg_id")["t_days"].min()
    t_day_maxs = df.groupby("egg_id")["t_days"].max()
    min_t_start = np.around(t_day_mins.min(), 2).item()
    mid_t_start = np.around(t_day_mins.quantile(0.5), 2).item()
    max_t_start = np.around(t_day_mins.max(), 2).item()

    min_t_end = np.around(t_day_maxs.min(), 2).item()
    mid_t_end = np.around(t_day_maxs.quantile(0.5), 2).item()
    max_t_end = np.around(t_day_maxs.max(), 2).item()

    min_time_str = df["datetime"].min().strftime("%Y-%m-%d %H:%M:%S %Z")
    max_time_str = df["datetime"].max().strftime("%Y-%m-%d %H:%M:%S %Z")
    return (
        (min_t_start, mid_t_start, max_t_start),
        (min_t_end, mid_t_end, max_t_end),
        (min_time_str, max_time_str),
    )


def plot_egg_raster(df: pd.DataFrame, title: str):
    fig = px.scatter(df, x="t_days", y="egg_factorized_id")
    fig.update_xaxes(dtick=0.1)
    fig.update_traces(marker=dict(size=1))
    fig.update_layout(title=title)

    return fig


data_dir = get_data_directory()


if data_dir is not None:
    # # ================================
    # # Raster plot
    # # ================================
    unique_inttimes = sample_integration_times(data_dir)
    unique_egg_breeds = sample_egg_breeds(data_dir)
    inttime = st.selectbox(
        "Integration Time (ms)", options=[None] + list(unique_inttimes), index=0
    )
    egg_breed = st.selectbox(
        "Egg Breed", options=[None] + list(unique_egg_breeds), index=0
    )

    if (inttime is not None) and (egg_breed is not None):
        # Load data
        df_filt = load_and_process_dataframe(
            data_dir, inttime=inttime, egg_breed=egg_breed
        )

        # Plot
        N_eggs = df_filt["egg_id"].nunique()
        N_measurements = len(df_filt)
        title = f"{N_eggs} eggs and {N_measurements} measurements"
        df_filt_dedupe = df_filt.drop_duplicates(subset=["egg_factorized_id", "t_days"])
        fig = plot_egg_raster(df_filt_dedupe, title)
        (
            (min_t_start, mid_t_start, max_t_start),
            (min_t_end, mid_t_end, max_t_end),
            (min_time_str, max_time_str),
        ) = ask_day_range(df_filt)
        st.write(
            f"Time range (start): {min_t_start} - {max_t_start}  (mdn = {mid_t_start})"
        )
        st.write(f"Time range (end): {min_t_end} - {max_t_end}  (mdn = {mid_t_end})")
        st.write(f"Datetime range: {min_time_str} - {max_time_str}")

        st.plotly_chart(fig, theme=None)
        filename = st.text_input(
            "Enter filename to save plot (without extension):", value=None
        )
        if filename:
            save_local_path = Path(f"outputs/{filename}.html")
            save_local_path.parent.mkdir(exist_ok=True)
            fig.write_html(str(save_local_path))
            push_s3_dir = S3Path(
                "s3://omegga-sexed-data/everything/data_check/raster_all_batches/"
            )
            pushed_path = push_file(save_local_path, push_s3_dir)
            st.success(f"Plot pushed to {pushed_path}")
        # # ================================
        # # Information
        # # ================================
        # Create a 2x2 grid layout
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Integration Time")
            inttime_egg_counts = df_filt.groupby("integration_time_ms")[
                "egg_id"
            ].nunique()
            st.dataframe(inttime_egg_counts, width="stretch")

            st.subheader("Robot series number")
            robot_serial_counts = df_filt.groupby("robot_serial_number")[
                "egg_id"
            ].nunique()
            st.dataframe(robot_serial_counts, width="stretch")

            st.subheader("Trolley")
            trolley_counts = df_filt.groupby("trolley")["egg_id"].nunique()
            st.dataframe(trolley_counts, width="stretch")

        with col2:
            st.subheader("Batch ID (measurement counts)")
            batch_id_counts = df_filt.groupby("batch").nunique()
            st.dataframe(batch_id_counts, width="stretch")

            st.subheader("Egg Breed")
            egg_breed_counts = df_filt.groupby("egg_breed")["egg_id"].nunique()
            st.dataframe(egg_breed_counts, width="stretch")

            st.subheader("Tray")
            tray_counts = df_filt.groupby("tray_id")["egg_id"].nunique()
            st.dataframe(tray_counts, width="stretch")

            st.subheader("Trolley-Tray map")
            tray_trolley_map = (
                df_filt.groupby("trolley")[["tray_id"]]
                .agg(lambda x: sorted(list(np.unique(x))))
                .sort_index()
                .reset_index()
            )
            st.dataframe(tray_trolley_map, width="stretch")
