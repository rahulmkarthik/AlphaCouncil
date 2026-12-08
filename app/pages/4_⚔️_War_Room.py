"""The War Room: live multi-agent debate chamber backed by CouncilService."""

from __future__ import annotations

import streamlit as st

from alphacouncil.schema import CouncilRunResult
from alphacouncil.universe import get_active_universe
from app.ui_bootstrap import bootstrap_page, get_council_service

bootstrap_page(page_title="The War Room", page_icon="⚔️")

st.title("⚔️ The War Room")
st.caption("Multi-Agent Investment Committee Debate Chamber")

council = get_council_service()

with st.sidebar:
    st.header("⚔️ Debate Controls")
    ticker = st.text_input("Ticker Symbol", value="NVDA").strip().upper()
    expanded = st.checkbox("Expanded News Enrichment", value=False)
    convene = st.button("🏛️ Convene Council", type="primary")

if convene:
    if ticker not in set(get_active_universe()):
        st.error(f"⛔ {ticker} is not in the active VolSense universe.")
    else:
        with st.spinner(f"Convening Investment Committee for {ticker}..."):
            try:
                result = council.analyze_ticker(ticker, expanded=expanded)
                st.session_state["war_room_result"] = result
            except Exception as exc:
                st.error(f"Council run failed: {exc}")

chat_col, context_col = st.columns([2, 1])

active_result: CouncilRunResult | None = st.session_state.get("war_room_result")

with chat_col:
    if active_result is None:
        st.info(
            "Select a ticker in the sidebar and click **Convene Council** to run a live debate."
        )
    else:
        st.chat_message("user").write(f"Committee review requested for **{active_result.ticker}**.")

        tech = active_result.technical_signal
        if tech is not None:
            st.chat_message("assistant", avatar="📐").write(
                f"**Technician ({tech.signal}, {tech.confidence:.0%} conf | {tech.regime}):** "
                f"{tech.reasoning}"
            )

        fund = active_result.fundamental_signal
        if fund is not None:
            st.chat_message("assistant", avatar="📰").write(
                f"**Fundamentalist ({fund.sector} | Risk: {fund.risk_level} | "
                f"Sentiment: {fund.sentiment_score:+.2f}):** {fund.relevance_to_ticker}"
            )

        risk = active_result.risk_assessment
        if risk is not None:
            st.chat_message("assistant", avatar="🏦").write(
                f"**Risk Manager ({risk.verdict} | Qty: {risk.approved_quantity} | "
                f"Risk Score: {risk.risk_score}/10):** {risk.reason}"
            )

with context_col:
    st.subheader("Live Context")
    if active_result is None:
        st.markdown("**Subject:** `NONE`")
        st.markdown("**Consensus:** `STANDBY`")
    else:
        risk = active_result.risk_assessment
        verdict = risk.verdict if risk is not None else "PENDING"
        st.markdown(f"**Subject:** `{active_result.ticker}`")
        st.markdown(f"**Verdict:** `{verdict}`")
        st.markdown(f"**LLM Calls Used:** `{active_result.llm_calls_used}`")
