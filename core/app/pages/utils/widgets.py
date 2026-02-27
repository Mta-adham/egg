# Cache management section
import streamlit as st


def clear_cache_button():
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 🧹 Cache Management")
        if st.button(
            "Clear All Cache",
            type="secondary",
            help="Clear all cached data to free memory and ensure fresh data loading",
        ):
            st.cache_data.clear()
            st.success("✅ All cache cleared!")
            st.rerun()
