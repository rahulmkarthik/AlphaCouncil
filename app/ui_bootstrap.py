"""Shared Streamlit bootstrap: secrets bridge, terminal CSS, and CouncilService accessor."""

from __future__ import annotations

import os
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from alphacouncil.config import reset_settings_cache
from alphacouncil.services import CouncilService

_BASE_TERMINAL_CSS = """
<style>
    .metric-card {
        background-color: #1a1c24;
        border: 1px solid #333;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    .stDataFrame { border: 1px solid #333; border-radius: 5px; }
</style>
"""


def bridge_secrets() -> None:
    """Propagate Streamlit secrets to environment variables without failing locally."""
    for key in ("GOOGLE_API_KEY", "TAVILY_API_KEY", "OPENAI_API_KEY"):
        try:
            if key in st.secrets:
                os.environ[key] = st.secrets[key]
        except Exception:
            # No secrets.toml present (common in local dev and headless AppTest).
            pass
    load_dotenv()
    reset_settings_cache()


def bootstrap_page(
    page_title: str,
    page_icon: str,
    *,
    layout: str = "wide",
    initial_sidebar_state: str = "auto",
    extra_css: Optional[str] = None,
    include_base_css: bool = True,
) -> None:
    """Configure a Streamlit page with shared secrets bridge and terminal styling."""
    bridge_secrets()
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout=layout,
        initial_sidebar_state=initial_sidebar_state,
    )
    if include_base_css:
        st.markdown(_BASE_TERMINAL_CSS, unsafe_allow_html=True)
    if extra_css:
        st.markdown(f"<style>{extra_css}</style>", unsafe_allow_html=True)


def get_council_service() -> CouncilService:
    """Return the active CouncilService (supports session_state injection in AppTest)."""
    override = st.session_state.get("_council_service_override")
    if isinstance(override, CouncilService):
        return override
    return CouncilService()
