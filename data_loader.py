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


@st.cache_data(ttl=3600)
def load_data(ticker, start_date, end_date):
    """
    Download cryptocurrency prices and convert USD-denominated values to INR.
    """
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        if data.empty:
            st.error(f"No data found for ticker {ticker} in the selected date range.")
            return pd.DataFrame()

        if 'Close' not in data.columns:
            st.error(f"Data for {ticker} does not contain a 'Close' column. Ticker may be invalid or delisted.")
            return pd.DataFrame()

        data = data.sort_index()
        data.index = pd.to_datetime(data.index)
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)

        rates = _load_usd_inr(start_date, end_date)
        exchange_rate = rates.reindex(data.index, method="ffill")
        if exchange_rate.isna().any():
            st.error("Could not find USD/INR rates for every selected price date. Try a later start date.")
            return pd.DataFrame()

        price_columns = [
            column for column in ("Open", "High", "Low", "Close", "Adj Close")
            if column in data.columns
        ]
        data[price_columns] = data[price_columns].mul(exchange_rate, axis=0)
        data["USD/INR"] = exchange_rate

        data['Daily Return'] = data['Close'].pct_change()
        data['MA50'] = data['Close'].rolling(window=50).mean()
        data['MA200'] = data['Close'].rolling(window=200).mean()
        data['Volatility'] = data['Daily Return'].rolling(window=30).std()

        if data.empty:
            st.warning("Downloaded data is empty. Please check ticker and date range.")
            return pd.DataFrame()

        return data

    except Exception as error:
        st.error(f"Unable to load or convert market data: {type(error).__name__}: {error}")
        return pd.DataFrame()
