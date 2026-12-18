import streamlit as st
import yfinance as yf
import pandas as pd


@st.cache_data(ttl=3600)
def _load_usd_inr(start_date, end_date):
    """Load historical USD/INR rates, including a few days for weekend gaps."""
    start = pd.Timestamp(start_date) - pd.Timedelta(days=7)
    rates = yf.download("USDINR=X", start=start.date(), end=end_date, progress=False)

    if isinstance(rates.columns, pd.MultiIndex):
        rates.columns = rates.columns.get_level_values(0)
    if rates.empty or "Close" not in rates.columns:
        raise ValueError("Yahoo Finance did not return USD/INR exchange-rate data.")

    index = pd.to_datetime(rates.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    rates.index = index
    return pd.to_numeric(rates["Close"], errors="coerce").dropna().sort_index()
