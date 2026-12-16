import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from prophet import Prophet
from prophet.plot import plot_components_plotly
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import numpy as np


def train_prophet(df):
    """
    Trains a Prophet model and returns the forecast.
    """
    prophet_df = df.reset_index()[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})

    prophet_df = prophet_df.dropna()
    model = Prophet(daily_seasonality=True)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=365)
    forecast = model.predict(future)

    return model, forecast

@st.cache_data(show_spinner=False)
def train_arima(df, order, forecast_days=365):
    """Fit ARIMA, evaluate on a chronological holdout, and forecast future prices."""
    data = df[['Close']].copy()
    data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
    data = data['Close'].dropna().sort_index()
    data = data[~data.index.duplicated(keep='last')]

    if len(data) < 30:
        raise ValueError("ARIMA requires at least 30 valid closing prices.")

    split_index = int(len(data) * 0.9)
    train_data = data.iloc[:split_index]
    test_data = data.iloc[split_index:]

    evaluation_model = ARIMA(
        train_data,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    test_predictions = evaluation_model.forecast(steps=len(test_data))
    test_predictions.index = test_data.index
    rmse = np.sqrt(mean_squared_error(test_data, test_predictions))

    final_model = ARIMA(
        data,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    future_values = final_model.forecast(steps=forecast_days)
    future_dates = pd.date_range(
        start=data.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days,
        freq='D',
    )
    future_forecast = pd.Series(future_values.to_numpy(), index=future_dates)

    return data, test_data, test_predictions, rmse, future_forecast

