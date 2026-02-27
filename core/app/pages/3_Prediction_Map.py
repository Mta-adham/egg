import numpy as np
import pandas as pd
import plotly.graph_objects as go
import s3fs
import streamlit as st
from plotly.subplots import make_subplots

from core.app.pages.utils.data_input import get_s3_folders
from core.app.pages.utils.widgets import clear_cache_button
from core.utils import S3Path
from core.utils.wrangling import query_threshold

clear_cache_button()
st.set_page_config(
    page_title="Prediction Map",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.title("🗺️Prediction Map")


# # ========================================
# # Library
# # ========================================

plotmap = {
    "m": ("blue", "triangle-up", "Male"),
    "f": ("red", "square", "Female"),
    "u": ("gray", "circle", "Unfert"),
    np.nan: ("black", "x", "NoClass"),
}


def read_thresholded_dataframe(csv_path: str):
    df = pd.read_csv(csv_path)
    return df


def plot_trolley_trays(df_trolley, plotmap, trolley_num):
    """
    Plot all trays in a trolley using a 2x4 subplot layout
    """
    # Get unique trays
    tray_numbers = sorted(df_trolley["tray"].unique())

    # Create 2x4 subplots
    fig = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=[f"Tray {tray}" for tray in tray_numbers]
        + [""] * (8 - len(tray_numbers)),
        vertical_spacing=0.12,
        horizontal_spacing=0.05,
    )

    # Plot each tray
    for idx, tray_num in enumerate(tray_numbers):
        row = idx // 4 + 1
        col = idx % 4 + 1

        df_tray = df_trolley[df_trolley["tray"] == tray_num]

        # Add traces for each sex category in this tray
        for sex_value, (color, marker_symbol, label) in plotmap.items():
            # Handle NaN values specially
            if pd.isna(sex_value):
                mask = df_tray["predicted_sex"].isna()
            else:
                mask = df_tray["predicted_sex"] == sex_value

            df_subset = df_tray[mask]

            if len(df_subset) > 0:
                # Only show legend for the first subplot
                show_legend = idx == 0

                fig.add_trace(
                    go.Scatter(
                        x=df_subset["column"],
                        y=df_subset["row"],
                        mode="markers",
                        marker=dict(
                            color=color,
                            symbol=marker_symbol,
                            size=12,
                            line=dict(width=1, color="black"),
                        ),
                        name=label,
                        showlegend=show_legend,
                        legendgroup=label,  # Group legends together
                    ),
                    row=row,
                    col=col,
                )

        # Update axes for this subplot with proper aspect ratio
        fig.update_xaxes(
            dtick=1,
            range=[-0.5, 9.5],
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
            constrain="domain",
            row=row,
            col=col,
        )

        fig.update_yaxes(
            dtick=1,
            range=[-0.5, 14.5],
            showgrid=True,
            gridwidth=1,
            gridcolor="lightgray",
            autorange="reversed",  # Reverse y-axis so row 0 is at top
            scaleanchor=f"x{'' if row == 1 and col == 1 else str((row - 1) * 4 + col)}",
            scaleratio=1,
            row=row,
            col=col,
        )

    # Hide unused subplots (if less than 8 trays)
    for idx in range(len(tray_numbers), 8):
        row = idx // 4 + 1
        col = idx % 4 + 1
        fig.update_xaxes(visible=False, row=row, col=col)
        fig.update_yaxes(visible=False, row=row, col=col)

    # Update overall layout with adjusted dimensions for 2x4 layout
    fig.update_layout(
        title=f"Trolley {trolley_num} - All Trays Layout",
        width=1300,  # Wider to accommodate 4 columns
        height=1000,  # Shorter since only 2 rows
        plot_bgcolor="white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=1.08, xanchor="center", x=0.5),
    )

    return fig


# # ========================================
# # Get data
# # ========================================
col1, col2 = st.columns([1, 4])
with col1:
    st.header("Input CSV")
    result_parent_dir = st.text_input(
        "S3 folder storing the prediction results",
        value="s3://omegga-sexed-data/official_prediction_results/",
    )
fs = s3fs.S3FileSystem()
result_folders = get_s3_folders(result_parent_dir)
with col1:
    result_folder = st.selectbox(
        "Result folder", options=[None] + list(reversed(result_folders))
    )
if result_folder is not None:
    csv_path = str(
        S3Path(result_parent_dir) / result_folder / "result_table_thresholded.csv"
    )
    threshold = query_threshold(csv_path)
    with col1:
        st.write(f"Current threshold: {threshold:0.4f}")

    df = read_thresholded_dataframe(csv_path)

    unique_trolleys = np.sort(df["trolley"].unique())

    with col1:
        trolley = st.radio("Trolley", unique_trolleys)

    df_trolley = df[df["trolley"] == trolley]
    fig_trolley = plot_trolley_trays(df_trolley, plotmap, trolley)

    with col2:
        st.write("Egg Number 1 = row 14, column 0.")
        st.write("Egg Number 150 = row 0, column 9.")
        st.plotly_chart(fig_trolley, width="stretch")
