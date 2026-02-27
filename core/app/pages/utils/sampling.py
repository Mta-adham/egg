import streamlit as st

from ....utils.sampling_data import sample_column_unique_values


@st.cache_data(max_entries=10, ttl=600)
def sample_integration_times(s3_dir: str) -> list[float]:
    unique_inttimes_list = sample_column_unique_values(s3_dir, "integration_time_ms")
    return unique_inttimes_list


@st.cache_data(max_entries=10, ttl=600)
def sample_egg_breeds(s3_dir: str) -> list[str]:
    unique_egg_breeds_list = sample_column_unique_values(s3_dir, "egg_breed")
    return unique_egg_breeds_list
