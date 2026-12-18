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
    """Fit ARIMA to log prices and evaluate using one-step-ahead predictions."""
    data = df[['Close']].copy()
    data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
    data = data['Close'].dropna().sort_index()
    data = data[~data.index.duplicated(keep='last')]
    data = data[data > 0]

    if len(data) < 30:
        raise ValueError("ARIMA requires at least 30 valid closing prices.")

    split_index = int(len(data) * 0.9)
    train_data = data.iloc[:split_index]
    test_data = data.iloc[split_index:]
    log_data = np.log(data)

    evaluation_model = ARIMA(
        log_data.iloc[:split_index],
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    evaluation_model = evaluation_model.append(
        log_data.iloc[split_index:],
        refit=False,
    )
    log_predictions = evaluation_model.get_prediction(
        start=split_index,
        end=len(data) - 1,
        dynamic=False,
    ).predicted_mean
    test_predictions = pd.Series(
        np.exp(log_predictions.to_numpy()),
        index=test_data.index,
        name="ARIMA prediction",
    )
    rmse = np.sqrt(mean_squared_error(test_data, test_predictions))

    final_model = ARIMA(
        log_data,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    forecast_result = final_model.get_forecast(steps=forecast_days)
    future_dates = pd.date_range(
        start=data.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days,
        freq='D',
    )
    future_forecast = pd.Series(
        np.exp(forecast_result.predicted_mean.to_numpy()),
        index=future_dates,
        name="ARIMA forecast",
    )
    forecast_interval = forecast_result.conf_int()
    lower_bound = pd.Series(
        np.exp(forecast_interval.iloc[:, 0].to_numpy()),
        index=future_dates,
        name="Lower bound",
    )
    upper_bound = pd.Series(
        np.exp(forecast_interval.iloc[:, 1].to_numpy()),
        index=future_dates,
        name="Upper bound",
    )

    return data, test_data, test_predictions, rmse, future_forecast, lower_bound, upper_bound

def show_modeling_page(df):
    """
    Main function to display the modeling page content.
    """
    st.header("Time Series Forecasting Models")

    model_choice = st.selectbox(
        "Select Forecasting Model",
        ["ARIMA", "Prophet (Facebook)"],
    )

    if model_choice == "Prophet (Facebook)":
        st.subheader("Prophet Forecast")

        try:
            model, forecast = train_prophet(df)
        except RuntimeError as error:
            st.error("Prophet's CmdStan optimizer could not start successfully.")
            if os.name == "nt":
                st.info(
                    "Windows Code Integrity logs for this failure show Smart App Control "
                    "blocking Prophet's bundled tbb.dll. Review Windows Security > "
                    "App & browser control; alternatively, run this model in Streamlit Cloud."
                )
            with st.expander("Technical details"):
                st.code(str(error))
            return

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
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        st.plotly_chart(fig1, width="stretch")

        st.write("### Forecast Components")
        st.write(
            "This shows the individual components of the forecast: the overall trend, weekly seasonality, and yearly seasonality.")
        fig2 = plot_components_plotly(model, forecast)
        st.plotly_chart(fig2, width="stretch")

    elif model_choice == "ARIMA":
        st.subheader("ARIMA Forecast")
        st.write(
            "The holdout chart uses one-step-ahead predictions: each new observed "
            "price is included before predicting the next day. Prices and errors are in INR."
        )
        order_columns = st.columns(3)
        p = order_columns[0].number_input("AR order (p)", min_value=0, max_value=10, value=1)
        d = order_columns[1].number_input("Differencing (d)", min_value=0, max_value=2, value=1)
        q = order_columns[2].number_input("MA order (q)", min_value=0, max_value=10, value=1)
        forecast_days = st.select_slider(
            "Forecast horizon",
            options=[7, 14, 30, 60, 90, 180, 365],
            value=30,
            format_func=lambda days: f"{days} days",
        )

        try:
            with st.spinner("Fitting ARIMA and evaluating the forecast..."):
                (
                    history,
                    test_data,
                    test_predictions,
                    rmse,
                    future_forecast,
                    lower_bound,
                    upper_bound,
                ) = train_arima(
                    df,
                    (int(p), int(d), int(q)),
                    int(forecast_days),
                )
        except (ValueError, np.linalg.LinAlgError) as error:
            st.error(f"ARIMA could not fit this data with the selected settings: {error}")
            return

        st.metric(label="Walk-forward test RMSE", value=f"₹{rmse:,.2f}")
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
        evaluation_fig.update_layout(
            xaxis_title='Date',
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        st.plotly_chart(evaluation_fig, width="stretch")

        st.write(f"### ARIMA forecast · next {forecast_days} days")
        st.caption(
            "ARIMA forecasts the expected path, not future market swings. Longer "
            "horizons naturally look smoother; the shaded interval shows uncertainty."
        )
        forecast_fig = go.Figure()
        forecast_fig.add_trace(go.Scatter(
            x=history.index[-180:],
            y=history.iloc[-180:],
            mode='lines',
            name='Historical data',
            line=dict(color='#4184c5', width=2),
        ))
        forecast_fig.add_trace(go.Scatter(
            x=upper_bound.index,
            y=upper_bound,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip',
        ))
        forecast_fig.add_trace(go.Scatter(
            x=lower_bound.index,
            y=lower_bound,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(239, 107, 91, .18)',
            name='95% prediction interval',
            hoverinfo='skip',
        ))
        forecast_fig.add_trace(go.Scatter(
            x=future_forecast.index,
            y=future_forecast,
            mode='lines',
            name='ARIMA forecast',
            line=dict(color='#ef6b5b', width=2.5),
        ))
        forecast_fig.update_layout(
            xaxis_title='Date',
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        st.plotly_chart(forecast_fig, width="stretch")
