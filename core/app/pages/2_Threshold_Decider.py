import bisect
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import s3fs
import streamlit as st
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from core.app.pages.utils.widgets import clear_cache_button
from core.prediction.lib.adjuster.probability_adjuster import ProbabilityAdjuster
from core.prediction.lib.assessor.analyzers import (
    PredictedProbabilityAnalyzer,
)
from core.prediction.lib.assessor.analyzers.expected_outcome_analyzer import (
    ExpectedOutcomeAnalyzer,
)
from core.prediction.lib.assessor.analyzers.simulated_kpi_analyzer import (
    SimulatedKPIAnalyzer,
)
from core.prediction.lib.thresholder import Thresholder
from core.utils.io import load_yaml, write_dict_to_yaml_on_s3
from core.utils.s3_path import S3Path
from core.utils.wrangling import query_threshold

st.set_page_config(
    page_title="Threshold Decider",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

clear_cache_button()
st.title("⚖️Threshold Decider")


# # ========================================
# # Library (Data and Dashboarding)
# # ========================================


@st.cache_data(max_entries=10, ttl=600)
def get_result_table(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def calculate_category_counts(df: pd.DataFrame) -> tuple[int, int, int, int]:
    no_class_mask = df["no_classification"]

    N_NoClass = no_class_mask.sum()
    unfert_mask = (~no_class_mask) & df["female_probability"].isna()
    N_unfert = unfert_mask.sum()
    fert_mask = df["female_probability"].notna()
    N_fert = fert_mask.sum()
    N_total = N_NoClass + N_unfert + N_fert
    if N_total != len(df):
        raise ValueError("Counts do not sum up to total number of eggs")
    return N_fert, N_unfert, N_NoClass, N_total


@st.cache_data(max_entries=10, ttl=600)
def get_df_and_Ntotal(
    csv_path: str, exclud_trolley: int | None = None
) -> tuple[pd.DataFrame, NDArray, int, tuple[int, int, int]]:
    df = get_result_table(csv_path)
    if exclud_trolley is not None:
        df = df[df["trolley"] != exclud_trolley]
    N_fert, N_unfert, N_NoClass, N_total = calculate_category_counts(df)
    mask = df["female_probability"].notna()
    df_masked = df[mask]
    y_prob = df_masked["female_probability"].to_numpy()
    return df_masked, y_prob, N_total, (N_fert, N_unfert, N_NoClass)


def submit_threshold(
    selected_x_val: float,
    temperature: float,
    csv_path: str,
    threshold_params: dict,
    report_df: pd.DataFrame | None,
):
    thresholder = Thresholder(S3Path(csv_path))
    s3_parent_dir = thresholder.push_dir
    thresholder.load()
    thresholded_results = thresholder.threshold(selected_x_val, temperature)
    threshold_csv_path = str(s3_parent_dir / "result_table_thresholded.csv")

    st.write(f"Threshold = {selected_x_val}, temperature = {temperature} submitted.")
    thresholded_results.to_csv(threshold_csv_path, index=False)
    st.write(f"Result uploaded to {threshold_csv_path}")

    # Verify threshold
    threshold_df = pd.read_csv(threshold_csv_path)
    min_female_prob = threshold_df.loc[
        threshold_df["female_outcome"].eq(True), "female_probability"
    ].min()
    st.info(
        f"Please verify: Minimum female probability in the submitted results = {min_female_prob:0.4f}. Is it the same as your threshold {selected_x_val}?"
    )

    # Write submission data to yaml on S3
    threshold_params["Submission_time (Berlin)"] = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime("%Y-%m-%d %H:%M:%S %Z")
    threshold_params_path = str(s3_parent_dir / "threshold_params.yaml")
    write_dict_to_yaml_on_s3(threshold_params, threshold_params_path)
    if report_df is not None:
        save_report_path = str(s3_parent_dir / "threshold_report.csv")
        report_df.to_csv(save_report_path, index=False)


@st.cache_data(max_entries=10, ttl=600)
def get_expected_outcomes(y_prob: NDArray) -> pd.DataFrame:
    analyzer = ExpectedOutcomeAnalyzer(y_prob)
    analyzer.compute()
    df_Eoutcome = analyzer.results["df_Eoutcome"]
    return df_Eoutcome


@st.cache_data(max_entries=10, ttl=600)
def get_simulated_KPI(
    y_prob: NDArray, N_total: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict, int]:
    analyzer = SimulatedKPIAnalyzer(y_prob, N_total)
    analyzer.compute()
    mean_kpidf = analyzer.results["mean_kpidf"]
    std_kpidf = analyzer.results["std_kpidf"]
    kpi_dict = analyzer.results["kpi_dict"]
    N_sexed_eggs = analyzer.data_N
    return mean_kpidf, std_kpidf, kpi_dict, N_sexed_eggs


# # ========================================
# # Library (Plotting)
# # ========================================


def plot_categories_pie(counts, categories, total):
    fig_dist = go.Figure()

    for cat, val in zip(categories, counts):
        pct = val / total * 100
        fig_dist.add_trace(
            go.Bar(
                x=[val],
                y=[""],  # single stacked bar
                name=cat,
                orientation="h",
                text=f"{cat}: {val}\n({pct:.1f}%)",
                texttemplate="%{text}",
                textposition="auto",  # inside if enough space, otherwise outside
                insidetextanchor="middle",
                insidetextfont=dict(color="white"),
                outsidetextfont=dict(color="#222"),
                cliponaxis=False,  # <-- avoid clipping when outside
            )
        )

    fig_dist.update_layout(
        barmode="stack",
        xaxis=dict(visible=False, range=[0, total]),  # hide ticks & label
        yaxis=dict(visible=False),
        title=f"Distribution of egg counts (Total number of measured positions = {total})",
        showlegend=True,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.25, yanchor="top"),
        margin=dict(l=40, r=180, t=60, b=80),  # <-- extra right margin for outside text
        bargap=0.0,
        height=400,  # thicker bar
    )
    return fig_dist


def plot_expected_females(
    x: NDArray[np.float64],
    y_N_kept: NDArray[np.float64],
    y_expected_f: NDArray[np.float64],
    current_x: float,
    current_y_expected_f: float,
    current_y_N_kept: float,
):
    fig_EF = go.Figure()
    fig_EF.add_trace(
        go.Scatter(
            x=x,
            y=y_expected_f,
            name="Expected Females HATCHED (90%)",
            mode="lines",
            line=dict(color="red", width=3),
            hovertemplate="<b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
        )
    )

    fig_EF.add_trace(
        go.Scatter(
            x=x,
            y=y_N_kept,
            name="Kept Eggs",
            mode="lines",
            line=dict(color="green", width=3),
            hovertemplate="<b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
        )
    )

    # Add the moving dot
    fig_EF.add_trace(
        go.Scatter(
            x=[current_x],
            y=[current_y_expected_f],
            mode="markers",
            marker=dict(
                color="red",
                size=12,
                symbol="circle",
                line=dict(color="darkred", width=2),
            ),
            hovertemplate="<b>Selected Point</b><br><b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )

    fig_EF.add_trace(
        go.Scatter(
            x=[current_x],
            y=[current_y_N_kept],
            mode="markers",
            marker=dict(
                color="red",
                size=12,
                symbol="circle",
                line=dict(color="darkred", width=2),
            ),
            hovertemplate="<b>Selected Point</b><br><b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )

    fig_EF.update_layout(
        title=dict(
            text=f"Expected numbers of females and kept eggs (out of the {N_fert} eggs)",
            font=dict(size=20),
        ),
        xaxis_title="Threshold",
        yaxis_title="Counts",
        xaxis=dict(range=[0, 1], showgrid=True, gridwidth=1),
        yaxis=dict(showgrid=True, gridwidth=1),
        height=400,
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig_EF


def plot_simulated_KPI(
    x: NDArray[np.float64],
    y_male_percent: NDArray[np.float64],
    y_egg_ratio: NDArray[np.float64],
    acc_at_05: float,
    hatched_m_thresh: float,
    eggfratio_thresh: float,
    current_y_male_percent: float,
    current_y_egg_ratio: float,
):
    fig_simKPI = make_subplots(specs=[[{"secondary_y": True}]])

    # Plot lines
    fig_simKPI.add_trace(
        go.Scatter(
            x=x,
            y=y_male_percent,
            name="Hatched Male Percent",
            mode="lines",
            line=dict(color="cyan", width=3),
        ),
        secondary_y=False,
    )

    fig_simKPI.add_trace(
        go.Scatter(
            x=x,
            y=y_egg_ratio,
            name="Egg Female Ratio",
            mode="lines",
            line=dict(color="maroon", width=3),
        ),
        secondary_y=True,
    )

    # Remaining males Shade
    x0, x1 = hatched_m_thresh, 1
    target_hatched_m = 0.12
    fig_simKPI.add_trace(
        go.Scatter(
            x=[x0, x1, x1, x0, x0],
            y=[0, 0, target_hatched_m, target_hatched_m, 0],
            fill="toself",
            fillcolor="cyan",
            line=dict(color="rgba(0,0,0,0)"),  # No border
            opacity=0.2,
            showlegend=False,
            hoverinfo="skip",
        ),
        secondary_y=False,
    )

    # Egg-Female ratio Shade
    x0, x1 = 0, eggfratio_thresh
    target_eggfratio = 4.0
    fig_simKPI.add_trace(
        go.Scatter(
            x=[x0, x1, x1, x0, x0],
            y=[0, 0, target_eggfratio, target_eggfratio, 0],
            fill="toself",
            fillcolor="maroon",
            line=dict(color="rgba(0,0,0,0)"),  # No border
            opacity=0.2,
            showlegend=False,
            hoverinfo="skip",
        ),
        secondary_y=True,
    )

    # Plot moving dot
    closest_idx = bisect.bisect_left(x, selected_x_val) - 1
    current_x = x[closest_idx]
    current_y_male_percent = y_male_percent[closest_idx]
    current_y_egg_ratio = y_egg_ratio[closest_idx]

    fig_simKPI.add_trace(
        go.Scatter(
            x=[current_x],
            y=[current_y_male_percent],
            mode="markers",
            marker=dict(
                color="red",
                size=12,
                symbol="circle",
                line=dict(color="darkred", width=2),
            ),
            hovertemplate="<b>Selected Point</b><br><b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        secondary_y=False,
    )
    fig_simKPI.add_trace(
        go.Scatter(
            x=[current_x],
            y=[current_y_egg_ratio],
            mode="markers",
            marker=dict(
                color="red",
                size=12,
                symbol="circle",
                line=dict(color="darkred", width=2),
            ),
            hovertemplate="<b>Selected Point</b><br><b>X:</b> %{x:.3f}<br><b>Y:</b> %{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        secondary_y=True,
    )

    # Figure layouts
    fig_simKPI.update_layout(
        title=dict(
            text=f"Simulated KPIs (denominator = {N_total}) at Accuracy {acc_at_05:0.1%}",
            font=dict(size=20),
        ),
        xaxis=dict(range=[0, 1], showgrid=True, gridwidth=1),
        yaxis=dict(showgrid=True, gridwidth=1),
        height=400,
        showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    fig_simKPI.update_xaxes(title_text="Threshold", range=[-0.01, 1.01])
    fig_simKPI.update_yaxes(
        title_text="Hatched Male fraction", secondary_y=False, range=[0, 0.5]
    )
    fig_simKPI.update_yaxes(
        title_text="Egg Female Ratio", secondary_y=True, range=[0, 10]
    )
    return fig_simKPI


# # ========================================
# # Get data
# # ========================================


st.header("Input CSV")


csv_col1, csv_col2 = st.columns(2)

# Customization of result parent dir
with csv_col1:
    result_parent_dir = st.text_input(
        "S3 parent folder",
        value="s3://omegga-sexed-data/official_prediction_results/",
    )


# Select result folder
fs = s3fs.S3FileSystem()
directories = fs.ls(result_parent_dir, detail=False)
result_folders = [
    os.path.basename(d)
    for d in directories
    if fs.isdir(d) and d != result_parent_dir.replace("s3://", "")
]
default_result_folder_index = len(result_folders)
with csv_col2:
    result_folder = st.selectbox(
        "Result folder",
        options=[None] + list(reversed(result_folders)),
        index=1,
    )


if result_folder is not None:
    # Define result paths
    result_subdir = S3Path(result_parent_dir) / result_folder
    csv_path = str(result_subdir / "result_table_adjusted.csv")
    thresholded_csv_path = str(result_subdir / "result_table_thresholded.csv")
    st.info(f"Loaded {csv_path}")

    threshold_col1, threshold_col2, threshold_col3 = st.columns([2, 2, 1])
    # Show last submission params
    with threshold_col1:
        st.subheader("Last Submission")
        threshold_params_path = str(result_subdir / "threshold_params.yaml")
        try:
            threshold_params = load_yaml(threshold_params_path)
            # An example of threshold_params:
            # {'selected_threshold': 0.58,
            # 'temperature': 0.83,
            # 'excluded_trolley': 11,
            # 'Total_measured_eggs': 6750,
            # 'Submission_time (Berlin)': '2026-01-15 13:17:28 CET'}
            col_name1 = "Submission_time (Berlin)"
            col_name2 = threshold_params[col_name1]
            threshold_params_df = pd.DataFrame(
                {
                    col_name1: [k for k in threshold_params.keys() if k != col_name1],
                    col_name2: [
                        str(v) for k, v in threshold_params.items() if k != col_name1
                    ],
                }
            )
            st.dataframe(threshold_params_df, hide_index=True)
        except FileNotFoundError:
            st.warning("Threshold parameters do not exist or were not recorded.")
            threshold_params = {}
        except Exception as e:
            st.error(f"Error loading threshold parameters: {e}")
            threshold_params = {}

    # Show last summary
    with threshold_col2:
        st.subheader("Last Summary")
        try:
            report_df = pd.read_csv(str(result_subdir / "threshold_report.csv"))
            st.dataframe(report_df, hide_index=True, height=40 + 35 * 4)
        except FileNotFoundError:
            st.warning("Threshold report does not exist or was not recorded.")
        except Exception as e:
            st.error(f"Error loading threshold report: {e}")

    # Show current threshold
    with threshold_col3:
        st.subheader("Current Threshold")
        try:
            current_threshold = query_threshold(thresholded_csv_path)

            st.metric(
                "⚖️ Current Threshold",
                f"{current_threshold:0.2f}",
                label_visibility="collapsed",
            )
        except Exception:
            current_threshold = float("nan")
            st.metric("⚖️ Current Threshold", "N/A", label_visibility="collapsed")

    df_original = get_result_table(csv_path)

    # Select trolley to exclude
    all_trolley_ids = [None] + sorted(pd.unique(df_original["trolley"]).tolist())
    default_exclude_trolley = threshold_params.get("excluded_trolley", None)
    default_index = (
        all_trolley_ids.index(default_exclude_trolley)
        if default_exclude_trolley in all_trolley_ids
        else 0
    )
    exclud_trolley = st.selectbox(
        "Exclude trolley (if any)",
        options=all_trolley_ids,
        index=default_index,
    )

    df_masked, y_prob, N_total_default_from_data, (N_fert, N_unfert, N_NoClass) = (
        get_df_and_Ntotal(csv_path, exclud_trolley)
    )

    # ===================
    # Plot category pie
    # ===================
    st.header("Egg Categories in Prediction")

    # Data
    categories = ["Sexed", "Unfertilized", "No Classification"]
    counts = [N_fert, N_unfert, N_NoClass]
    total = sum(counts)
    fig_dist = plot_categories_pie(counts, categories, total)
    st.plotly_chart(fig_dist, width="stretch")

    st.header("Refine the Total Egg Count")
    N_total_default = threshold_params.get(
        "Total_measured_eggs", N_total_default_from_data
    )
    N_total = st.number_input(
        label="Total number of measured eggs (Please supply the correct number if wrong, especially if we have empty positions on the tray).",
        value=N_total_default,
    )

    # # ========================================
    # # Threshold slider and submit button
    # # ========================================

    st.subheader("Select your threshold")
    if st.session_state.get("threshold_submitted", False):
        st.write("✅ Threshold has already been submitted.")
    default_threshold = threshold_params.get("selected_threshold", 0.5)

    # Reset slider if the default threshold has changed
    selected_x_val = st.slider(
        "Threshold",
        min_value=0.0,
        max_value=1.0,
        value=default_threshold,
        step=0.01,
        format="%.2f",
        key="threshold_slider",
        label_visibility="collapsed",  # Hides the label visually
    )

    default_temperature = threshold_params.get("temperature", 1.0)
    temperature = st.slider(
        "Model Confidence Adjustment (1 = original. >1 = more confident, <1 = less confident)",
        min_value=0.01,
        max_value=2.0,
        value=default_temperature,
        step=0.01,
        format="%.2f",
        key="confidence_slider",
    )
    if st.button(
        "Submit!",
    ):
        threshold_params = {
            "selected_threshold": float(selected_x_val),
            "temperature": float(temperature),
            "excluded_trolley": exclud_trolley,
            "Total_measured_eggs": N_total,
        }
        submit_threshold(
            selected_x_val,
            temperature=temperature,
            csv_path=csv_path,
            threshold_params=threshold_params,
            report_df=st.session_state.get("report_df", None),
        )
        st.session_state["threshold_submitted"] = True
    # # ========================================
    # # Plot expected females
    # # ========================================
    row1 = st.columns([3, 2])

    pa = ProbabilityAdjuster(y_prob)
    y_prob_tempered = pa.adjust_certainty(alpha=temperature)

    df_Eoutcome = get_expected_outcomes(y_prob_tempered)
    closest_idx = bisect.bisect_left(list(df_Eoutcome["thresh"]), selected_x_val)
    closest_row = df_Eoutcome.iloc[closest_idx]
    current_x = closest_row["thresh"]
    current_y_expected_f = closest_row["expected_female_90%"]
    current_y_N_kept = closest_row["N_kept"]

    fig_EF = plot_expected_females(
        x=df_Eoutcome["thresh"].to_numpy(),
        y_N_kept=df_Eoutcome["N_kept"].to_numpy(),
        y_expected_f=df_Eoutcome["expected_female_90%"].to_numpy(),
        current_x=current_x,
        current_y_expected_f=current_y_expected_f,
        current_y_N_kept=current_y_N_kept,
    )
    with row1[0]:
        st.plotly_chart(fig_EF, width="stretch")

    # # ========================================
    # # Plot simulated KPIs
    # # ========================================
    mean_kpidf, std_kpidf, kpi_dict, N_sexed_eggs = get_simulated_KPI(
        y_prob_tempered, N_total
    )
    closest_idx = bisect.bisect_left(list(mean_kpidf["threshold"]), selected_x_val)
    closest_row = mean_kpidf.iloc[closest_idx]
    current_y_male_percent = closest_row["hatched_male_percent"]
    current_y_egg_ratio = closest_row["egg_female_ratio"]

    fig_KPI = plot_simulated_KPI(
        x=mean_kpidf["threshold"].to_numpy(),
        y_male_percent=mean_kpidf["hatched_male_percent"].to_numpy(),
        y_egg_ratio=mean_kpidf["egg_female_ratio"].to_numpy(),
        acc_at_05=kpi_dict["acc_at_0.5"],
        hatched_m_thresh=kpi_dict["hatched_m_frac_thresh"],
        eggfratio_thresh=kpi_dict["eggfratio_thresh1"],
        current_y_male_percent=closest_row["hatched_male_percent"],
        current_y_egg_ratio=closest_row["egg_female_ratio"],
    )

    with row1[0]:
        st.plotly_chart(fig_KPI, width="stretch")

    # # ========================================
    # # Display Statistics
    # # ========================================
    E_males_after = current_y_N_kept - current_y_expected_f / 0.9

    report_dict = {
        "Total Measured Eggs": f"{N_total}",
        "Number of Sexed Eggs": f"{N_fert}",
        "Number of Predicted Unviable Eggs": f"{N_unfert}",
        "Number of No Classifications": f"{N_NoClass}",
        "Selected Threshold": f"{selected_x_val:0.2f}",
        "Model Confidence Score (Temperature)": f"{temperature:0.2f}",
        "Simulated Accuracy": f"{kpi_dict['acc_at_0.5']:0.2%}",
        "Kept Eggs": f"{current_y_N_kept}",
        "Kept Eggs HATCHED (90%)": f"{current_y_N_kept * 0.9:0.2f}",
        "Expected Females": f"{current_y_expected_f / 0.9:0.2f}",
        "Expected Females HATCHED (90%)": f"{current_y_expected_f:0.2f}",
        "Expected Males": f"{E_males_after:0.2f}",
        "Expected Males HATCHED (90%)": f"{E_males_after * 0.9:0.2f}",
        "Expected Remaining Males": f"{E_males_after:0.2f}/{current_y_N_kept:0.2f}={E_males_after / current_y_N_kept:0.2%} ",
        "Expected Egg-Female Ratio": f"{N_total:0.2f}/{current_y_expected_f:0.2f}={N_total / current_y_expected_f:0.2f} ",
        "Simulated Remaining Males": f"{current_y_male_percent:0.2%}",
        "Simulated Egg-Female Ratio": f"{current_y_egg_ratio:0.2f}",
    }
    report_df = pd.DataFrame(
        {"Metric": list(report_dict.keys()), "Value": list(report_dict.values())}
    )
    st.session_state["report_df"] = report_df
    with row1[1]:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("🥚 Egg Numbers")
            st.metric(
                label="Expected Females HATCHED (90%)",
                value=f"{current_y_expected_f:.2f}",
            )
            st.metric(label="Kept Eggs", value=f"{current_y_N_kept:.2f}")
        with col2:
            st.subheader("📊 KPIs")
            st.metric(label="Remaining Males", value=f"{current_y_male_percent:.2%}")
            st.metric(label="Egg ratio", value=f"{current_y_egg_ratio:.2f}")
        st.subheader("📄 Summary")
        st.dataframe(
            report_df,
            height=40 + 35 * len(report_df),
            hide_index=True,
        )

    # # ========================================
    # # Plot Probability Distribution
    # # ========================================
    row3 = st.columns([3, 2])

    ppa = PredictedProbabilityAnalyzer(y_prob_tempered)
    ppa.compute()
    fig_probdist, _ = ppa.plot()
    with row3[0]:
        st.subheader("Predicted Probability Distribution")
        st.info(
            "Tips: Do not make it too uncertain (histogram too concentrated in the middle)."
        )
        st.pyplot(fig_probdist, width="stretch")
