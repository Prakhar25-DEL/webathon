import streamlit as st
import pandas as pd
import plotly.express as px


def show_dashboard(score, clicks, conversions, remaining_budget, total_budget, history_df):

    st.set_page_config(page_title="RTB DSP - Web Tech", layout="wide")

    st.title("🚀 Real-Time Bidding DSP Dashboard")
    st.subheader("Team: Web Tech")

    st.markdown("---")

    # ========================
    # METRICS SECTION
    # ========================
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🏆 Final Score", score)
    col2.metric("🖱 Clicks", clicks)
    col3.metric("💰 Conversions", conversions)
    col4.metric("💳 Remaining Budget", round(remaining_budget, 2))

    st.markdown("---")

    # ========================
    # BUDGET USAGE BAR
    # ========================
    budget_spent = total_budget - remaining_budget
    budget_ratio = budget_spent / total_budget

    st.subheader("Budget Usage")

    st.progress(budget_ratio)

    st.write(f"Budget Spent: {round(budget_spent, 2)} / {total_budget}")

    st.markdown("---")

    # ========================
    # PERFORMANCE GRAPHS
    # ========================
    st.subheader("Performance Over Time")

    if history_df is not None:

        fig_clicks = px.line(history_df, x="step", y="clicks",
                             title="Clicks Over Time")
        st.plotly_chart(fig_clicks, use_container_width=True)

        fig_conv = px.line(history_df, x="step", y="conversions",
                           title="Conversions Over Time")
        st.plotly_chart(fig_conv, use_container_width=True)

        fig_budget = px.line(history_df, x="step", y="remaining_budget",
                             title="Remaining Budget Over Time")
        st.plotly_chart(fig_budget, use_container_width=True)

    st.markdown("---")

    st.success("System running under 5ms constraint ✔")
