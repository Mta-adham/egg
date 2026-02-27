import streamlit as st

# import dask.dataframe as ddf
import pandas as pd

# import plotly.express as px
import numpy as np
import matplotlib.pyplot as plt
from core.app.pages.utils.load_data import ProcessedDataLoader, filter_df
from core.app.pages.utils.data_input import get_data_directory, get_filter_infos

st.set_page_config(
    page_title="Measurement Counts",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("🥚Measurement Counts")


basic_cols = [
    "batch",
    "trolley",
    "tray_id",
    "row",
    "column",
    "egg_breed",
    "datetime",
    "inc_seconds",
    "cycle_id",
    "integration_time_ms",
]
reading_flag_cols = [
    "is_low_intensity_integration",
    "is_high_intensity_integration",
    "is_mad_outlier",
    "is_ibsen_error_integration",
    "is_valid_integration",
]
measurement_flag_cols = [
    "valid_transmission_range_flag",
    "low_auc_flag",
    "is_high_500_flag",
    "is_maxed_flag",
    "no_valid_integrations_flag",
]


def load_and_process_dataframe(pth: str):
    query_columns = basic_cols + reading_flag_cols + measurement_flag_cols
    data_loader = ProcessedDataLoader(pth)
    df = data_loader.load(query_columns)
    df = data_loader.basic_process(df)
    return df


def count_reading_flags(df: pd.DataFrame) -> pd.DataFrame:
    res_list = []
    for reading_flag in reading_flag_cols:
        all_true = df[reading_flag].apply(lambda x: x.all())
        any_true = df[reading_flag].apply(lambda x: x.any())

        all_true_frac = np.mean(all_true)
        any_true_frac = np.mean(any_true)

        res_list.append(
            {
                "flag": reading_flag,
                "ALL True": all_true_frac,
                "ANY True": any_true_frac,
            }
        )

    res_df = pd.DataFrame(res_list)
    return res_df


def count_measurement_flags(df: pd.DataFrame) -> pd.DataFrame:
    res_list = []
    for flag in measurement_flag_cols:
        res_list.append(
            {
                "flag": flag,
                "True": df[flag].mean(),
            }
        )
    res_df = pd.DataFrame(res_list)
    return res_df


def get_cycle_df(df):
    reading_res_list = []
    measurement_res_list = []
    for cycle_id, df_cycle in df.groupby("cycle_id"):
        reading_flags_df = count_reading_flags(df_cycle)
        measurement_flags_df = count_measurement_flags(df_cycle)
        reading_flags_df["cycle_id"] = cycle_id
        measurement_flags_df["cycle_id"] = cycle_id

        reading_res_list.append(reading_flags_df)
        measurement_res_list.append(measurement_flags_df)

    reading_res_df = pd.concat(reading_res_list, ignore_index=True)
    measurement_res_df = pd.concat(measurement_res_list, ignore_index=True)
    cyc_tdays_df = df.groupby("cycle_id")["t_days"].min().reset_index()
    return reading_res_df, measurement_res_df, cyc_tdays_df


# Use shared data directory selection function
data_dir = get_data_directory()

if data_dir is not None:
    # Load data
    df = load_and_process_dataframe(data_dir)
    inttime, egg_breed, cycle_id = get_filter_infos(df)

    if inttime is not None or egg_breed is not None:
        df_filt = filter_df(df, inttime, egg_breed, cycle_id)
    else:
        df_filt = df
    # # ================================
    # # Counts df
    # # ================================

    reading_counts = count_reading_flags(df_filt)
    measurement_counts = count_measurement_flags(df_filt)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Reading Flags")
        st.dataframe(reading_counts, width="stretch")
    with col2:
        st.subheader("Measurement Flags")
        st.dataframe(measurement_counts, width="stretch")

    # # ================================
    # # Plots
    # # ================================
    reading_cycle_df, measurement_cycle_df, cyc_tdays_df = get_cycle_df(df_filt)

    fig, ax = plt.subplots(2, 3, figsize=(20, 12))
    ax = ax.flatten()
    for i, (flag, df_flag) in enumerate(reading_cycle_df.groupby("flag")):
        ax[i].plot(
            df_flag["cycle_id"], df_flag["ALL True"], label="ALL True", marker="o"
        )
        ax[i].plot(
            df_flag["cycle_id"], df_flag["ANY True"], label="ANY True", marker="o"
        )
        ax[i].set_title(f"Reading Flag: {flag}")
        ax[i].set_xlabel("Cycle ID")
        ax[i].set_ylabel("Fraction of Measurements")
        ax[i].legend()
        ax[i].grid()
        ax[i].set_xticks(
            range(int(df_flag["cycle_id"].min()), int(df_flag["cycle_id"].max()) + 1)
        )
        ax[i].grid(True, which="major", axis="x", alpha=0.7)
    ax[-1].axis("off")
    plt.tight_layout()
    st.subheader("Reading Flags Over Cycles")
    st.pyplot(fig)

    fig, ax = plt.subplots(2, 3, figsize=(20, 12))
    ax = ax.flatten()
    for i, (flag, df_flag) in enumerate(measurement_cycle_df.groupby("flag")):
        ax[i].plot(df_flag["cycle_id"], df_flag["True"], marker="o")
        ax[i].set_title(f"{flag}")
        ax[i].set_xlabel("Cycle ID")
        ax[i].set_ylabel("Fraction of Measurements")
        ax[i].grid()
        ax[i].set_xticks(
            range(int(df_flag["cycle_id"].min()), int(df_flag["cycle_id"].max()) + 1)
        )
        ax[i].grid(True, which="major", axis="x", alpha=0.7)
    ax[-1].plot(cyc_tdays_df["cycle_id"], cyc_tdays_df["t_days"].round(2), marker="o")
    ax[-1].set_xticks(
        range(
            int(cyc_tdays_df["cycle_id"].min()), int(cyc_tdays_df["cycle_id"].max()) + 1
        )
    )
    ax[-1].set_yticks(cyc_tdays_df["t_days"].round(2))
    ax[-1].grid(True, which="major", axis="x", alpha=0.7)
    ax[-1].grid(True, which="major", axis="y", alpha=0.7)
    ax[-1].set_title("Cycle ID vs Time (days)")
    ax[-1].set_xlabel("Cycle ID")
    ax[-1].set_ylabel("Time (days)")
    plt.tight_layout()
    st.subheader("Measurement Flags Over Cycles")
    st.pyplot(fig)
