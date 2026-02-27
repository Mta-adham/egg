import streamlit as st

from core.app.pages.utils.widgets import clear_cache_button

st.set_page_config(
    page_title="EggSeer Dashboard",
    page_icon="👁️",
)

st.write("# Welcome to 👁️ EggSeer Dashboard!")

st.sidebar.success("Select a page above.")

clear_cache_button()

st.markdown(
    """
    EggSeer Dashboard is an internal tool designed for visualizing, communicating,
    and aiding the prediction processes in egg analysis and quality assessment.

    **👈 Select a page from the sidebar** to explore different analytical tools
    and visualizations available in the platform.

    ### Key Features:
    - **Egg Meta Inspector**: Analyze and visualize egg metadata
    - **Threshold Decider**: Fine-tune prediction thresholds for optimal accuracy
    - Interactive data exploration and filtering capabilities
    - Real-time visualization of prediction results

    ### Cautions:
    - Do NOT go into "Measurement Counts" page as it may crash the app due to large data processing.

    ### Latest Updates (15.01.2026):
    - Cache is **automatically** cleared every 5 minutes.
    - **Threshold Decider**: Egg-female ratio in **Threshold Decider** is corrected to 90% hatch rate.
    - **Threshold Decider**: Added summary count table for calculation transparency and documentation.
"""
)
