"""AlphaCouncil Morning Briefing home page."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from alphacouncil.tools.vol_tools import VolSenseService
from app.ui_bootstrap import bootstrap_page, get_council_service

bootstrap_page(
    page_title="AlphaCouncil Overview",
    page_icon="🏛️",
    include_base_css=False,
)

council = get_council_service()
snapshot = council.get_portfolio_snapshot()
vol_service = VolSenseService.get_instance()

# --- HEADER ---
st.title("☕ Morning Briefing")
st.markdown(f"**Date:** {datetime.now().strftime('%A, %B %d, %Y')}")

# --- ROW 1: PORTFOLIO SNAPSHOT ---
st.subheader("🏦 Portfolio Snapshot")
c1, c2, c3 = st.columns(3)
c1.metric(
    "Net Liquidation Value",
    f"${snapshot.total_equity:,.2f}",
    delta=f"{snapshot.total_pnl_vs_initial:,.2f} P&L",
)
c2.metric("Cash Available", f"${snapshot.cash_balance:,.2f}")
c3.metric("Active Positions", snapshot.active_positions)

st.divider()

# --- ROW 2: MARKET OVERVIEW (VolSense) ---
st.subheader("🌍 VolSense Market Scan")
if getattr(vol_service, "_forecast_engine", None):
    st.success(
        "✅ VolSense Engine is ready. View the full analysis in the **Technician's Console**."
    )
else:
    st.warning("VolSense Engine is in Standby. Visit the **Technician's Console** to initialize.")

# --- NAVIGATION HINTS ---
st.divider()
st.markdown("### 🧭 Terminal Navigation")
n1, n2, n3, n4, n5 = st.columns(5)
n1.page_link("pages/1_📐_Technician.py", label="Technician", icon="📐")
n2.page_link("pages/2_📰_Fundamentalist.py", label="Fundamentalist", icon="📰")
n3.page_link("pages/3_🏦_Risk_Vault.py", label="Risk Vault", icon="🏦")
n4.page_link("pages/4_⚔️_War_Room.py", label="War Room", icon="⚔️")
n5.page_link("pages/5_🔬_Ticker_Scope.py", label="Ticker Scope", icon="🔬")
