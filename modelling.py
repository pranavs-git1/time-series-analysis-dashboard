import os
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

    # create the prophet model with daily seasonality and fit it to the training data.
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

def show_modeling_page(df):
    """
    Main function to display the modeling page content.
    """
    st.header("Time Series Forecasting Models")

    model_choice = st.selectbox(
        "Select Forecasting Model",
        ["Prophet (Facebook)", "ARIMA"],
    )

    if model_choice == "Prophet (Facebook)":
        st.subheader("Prophet Forecast")

        model, forecast = train_prophet(df)

        st.write("### Forecast Plot (1 Year into the Future)")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat_lower'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip',
        ))
        fig1.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat_upper'],
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(31, 119, 180, 0.2)',
            name='Uncertainty interval',
            hoverinfo='skip',
        ))
        fig1.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat'],
            mode='lines',
            name='Forecast',
        ))
        fig1.add_trace(go.Scatter(
            x=model.history['ds'],
            y=model.history['y'],
            mode='lines',
            name='Historical data',
        ))
        fig1.update_layout(
            xaxis_title='Date',
            yaxis_title='Price (USD)',
        )
        st.plotly_chart(fig1, use_container_width=True)

        st.write("### Forecast Components")
        st.write(
            "This shows the individual components of the forecast: the overall trend, weekly seasonality, and yearly seasonality.")
        fig2 = plot_components_plotly(model, forecast)
        st.plotly_chart(fig2, use_container_width=True)

    elif model_choice == "ARIMA":
        st.subheader("ARIMA Forecast")
        st.write(
            "ARIMA fits historical closing prices, evaluates predictions on the "
            "last 10% of the selected date range, and forecasts one year ahead."
        )
        order_columns = st.columns(3)
        p = order_columns[0].number_input("AR order (p)", min_value=0, max_value=10, value=5)
        d = order_columns[1].number_input("Differencing (d)", min_value=0, max_value=2, value=1)
        q = order_columns[2].number_input("MA order (q)", min_value=0, max_value=10, value=0)

        with st.spinner("Fitting ARIMA and evaluating the forecast..."):
            history, test_data, test_predictions, rmse, future_forecast = train_arima(
                df,
                (int(p), int(d), int(q)),
            )

        st.metric(label="Test Set Root Mean Squared Error (RMSE)", value=f"${rmse:,.2f}")
        st.write("### Test Set: Predicted vs. Actual Prices")
        evaluation_fig = go.Figure()
        evaluation_fig.add_trace(go.Scatter(
            x=test_data.index,
            y=test_data,
            mode='lines',
            name='Actual price',
        ))
        evaluation_fig.add_trace(go.Scatter(
            x=test_predictions.index,
            y=test_predictions,
            mode='lines',
            name='ARIMA prediction',
        ))
        evaluation_fig.update_layout(xaxis_title='Date', yaxis_title='Price (USD)')
        st.plotly_chart(evaluation_fig, use_container_width=True)

        st.write("### Forecast Plot (1 Year into the Future)")
        forecast_fig = go.Figure()
        forecast_fig.add_trace(go.Scatter(
            x=history.index,
            y=history,
            mode='lines',
            name='Historical data',
        ))
        forecast_fig.add_trace(go.Scatter(
            x=future_forecast.index,
            y=future_forecast,
            mode='lines',
            name='ARIMA forecast',
        ))
        forecast_fig.update_layout(xaxis_title='Date', yaxis_title='Price (USD)')
        st.plotly_chart(forecast_fig, use_container_width=True)
    
