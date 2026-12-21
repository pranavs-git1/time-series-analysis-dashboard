import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from prophet import Prophet
from prophet.plot import plot_components_plotly
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import numpy as np

from chart_theme import (
    AMBER,
    AMBER_FILL,
    BLUE,
    BLUE_FILL,
    CORAL,
    TEAL,
    TEAL_FILL,
    TEXT,
    VIOLET,
    VIOLET_FILL,
    style_plotly_figure,
)


def train_prophet(df):
    """
    Trains a Prophet model and returns the forecast.
    """
    if "Close" not in df.columns:
        raise ValueError("Prophet requires a 'Close' price column.")

    history = df[["Close"]].copy()
    history.index = pd.to_datetime(history.index, errors="coerce")
    if history.index.tz is not None:
        history.index = history.index.tz_localize(None)
    prophet_df = history.rename_axis("ds").reset_index().rename(columns={"Close": "y"})
    prophet_df["y"] = pd.to_numeric(prophet_df["y"], errors="coerce")
    prophet_df = prophet_df.dropna(subset=["ds", "y"])
    prophet_df = prophet_df[np.isfinite(prophet_df["y"])]
    prophet_df = prophet_df.sort_values("ds").drop_duplicates("ds", keep="last")
    if len(prophet_df) < 2:
        raise ValueError("Prophet requires at least two valid dated closing prices.")

    model = Prophet(daily_seasonality=False)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=365)
    forecast = model.predict(future)

    return model, forecast


@st.cache_data(show_spinner=False)
def train_arima(df, order=None, forecast_days=14, interval_alpha=0.2):
    """Fit ARIMA and calibrate its forecast band from rolling historical errors."""
    data = df[['Close']].copy()
    data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
    data = data['Close'].dropna().sort_index()
    data = data[~data.index.duplicated(keep='last')]
    data = data[data > 0]

    if len(data) < 30:
        raise ValueError("ARIMA requires at least 30 valid closing prices.")
    if forecast_days < 1:
        raise ValueError("ARIMA forecast horizon must be at least one day.")
    if not 0 < interval_alpha < 1:
        raise ValueError("ARIMA interval alpha must be between zero and one.")

    log_data = np.log(data)
    selection_start = int(len(data) * 0.7)
    calibration_start = int(len(data) * 0.8)
    split_index = int(len(data) * 0.9)
    test_data = data.iloc[split_index:]

    if order is None:
        candidate_orders = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]
        selection_size = calibration_start - selection_start
        selection_horizon = min(forecast_days, selection_size)
        origin_count = min(
            5,
            max(1, (selection_size - selection_horizon) // selection_horizon + 1),
        )
        origins = np.linspace(
            selection_start,
            calibration_start - selection_horizon,
            num=origin_count,
            dtype=int,
        )
        order_scores = []
        failures = []

        for candidate_order in candidate_orders:
            try:
                squared_errors = []
                for origin in origins:
                    selection_model = ARIMA(
                        log_data.iloc[:origin],
                        order=candidate_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit()
                    validation_log_predictions = selection_model.get_forecast(
                        steps=selection_horizon
                    ).predicted_mean
                    validation_predictions = np.exp(
                        validation_log_predictions.to_numpy()
                    )
                    validation_actual = data.iloc[
                        origin:origin + selection_horizon
                    ].to_numpy()
                    squared_errors.extend(
                        np.square(validation_actual - validation_predictions)
                    )
                score = np.sqrt(np.mean(squared_errors))
                order_scores.append((score, candidate_order))
            except (ValueError, np.linalg.LinAlgError) as error:
                failures.append(f"{candidate_order}: {error}")

        if not order_scores:
            details = "; ".join(failures)
            raise ValueError(f"No ARIMA candidate could be validated. {details}")

        order = min(order_scores, key=lambda result: result[0])[1]

    calibration_horizon = min(
        forecast_days,
        split_index - calibration_start,
    )
    calibration_origin_count = max(
        0,
        split_index - calibration_start - calibration_horizon + 1,
    )
    minimum_calibration_origins = max(
        100,
        int(np.ceil(10 / interval_alpha)),
    )
    standardized_errors = []
    if calibration_origin_count >= minimum_calibration_origins:
        calibration_model = ARIMA(
            log_data.iloc[:calibration_start],
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()
        for origin in range(
            calibration_start,
            split_index - calibration_horizon + 1,
        ):
            calibration_forecast = calibration_model.get_forecast(
                steps=calibration_horizon
            )
            forecast_mean = float(
                calibration_forecast.predicted_mean.iloc[-1]
            )
            forecast_se = float(calibration_forecast.se_mean.iloc[-1])
            actual_log_price = float(
                log_data.iloc[origin + calibration_horizon - 1]
            )
            if forecast_se > 0 and np.isfinite(forecast_se):
                standardized_errors.append(
                    (actual_log_price - forecast_mean) / forecast_se
                )
            calibration_model = calibration_model.append(
                log_data.iloc[origin:origin + 1],
                refit=False,
            )

    interval_calibrated = (
        len(standardized_errors) >= minimum_calibration_origins
    )
    if interval_calibrated:
        lower_multiplier, upper_multiplier = np.quantile(
            standardized_errors,
            [interval_alpha / 2, 1 - interval_alpha / 2],
        )
    else:
        lower_multiplier = upper_multiplier = None

    evaluation_model = ARIMA(
        log_data.iloc[:split_index],
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    evaluation_model = evaluation_model.append(log_data.iloc[split_index:], refit=False)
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
    baseline_predictions = data.shift(1).reindex(test_data.index)
    baseline_rmse = np.sqrt(mean_squared_error(test_data, baseline_predictions))

    holdout_horizon = min(forecast_days, len(test_data))
    rolling_squared_errors = []
    rolling_baseline_squared_errors = []
    interval_hits = []
    rolling_model = ARIMA(
        log_data.iloc[:split_index],
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    for origin in range(split_index, len(data) - holdout_horizon + 1):
        rolling_forecast = rolling_model.get_forecast(
            steps=holdout_horizon
        )
        rolling_log_predictions = rolling_forecast.predicted_mean
        rolling_predictions = np.exp(rolling_log_predictions.to_numpy())
        rolling_actual = data.iloc[
            origin:origin + holdout_horizon
        ].to_numpy()
        rolling_baseline = np.full(
            holdout_horizon,
            data.iloc[origin - 1],
        )
        rolling_squared_errors.extend(
            np.square(rolling_actual - rolling_predictions)
        )
        rolling_baseline_squared_errors.extend(
            np.square(rolling_actual - rolling_baseline)
        )
        terminal_actual = log_data.iloc[origin + holdout_horizon - 1]
        if interval_calibrated:
            terminal_mean = rolling_log_predictions.iloc[-1]
            terminal_se = rolling_forecast.se_mean.iloc[-1]
            interval_lower = terminal_mean + lower_multiplier * terminal_se
            interval_upper = terminal_mean + upper_multiplier * terminal_se
        else:
            terminal_interval = rolling_forecast.conf_int(
                alpha=interval_alpha
            ).iloc[-1]
            interval_lower, interval_upper = terminal_interval.iloc[0], terminal_interval.iloc[1]
        interval_hits.append(interval_lower <= terminal_actual <= interval_upper)
        rolling_model = rolling_model.append(
            log_data.iloc[origin:origin + 1],
            refit=False,
        )

    rolling_rmse = np.sqrt(np.mean(rolling_squared_errors))
    rolling_baseline_rmse = np.sqrt(np.mean(rolling_baseline_squared_errors))
    rolling_interval_coverage = (
        float(np.mean(interval_hits)) if interval_hits else None
    )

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
    if interval_calibrated:
        forecast_mean = forecast_result.predicted_mean.to_numpy()
        forecast_se = forecast_result.se_mean.to_numpy()
        lower_log_bound = forecast_mean + lower_multiplier * forecast_se
        upper_log_bound = forecast_mean + upper_multiplier * forecast_se
    else:
        forecast_interval = forecast_result.conf_int(alpha=interval_alpha)
        lower_log_bound = forecast_interval.iloc[:, 0].to_numpy()
        upper_log_bound = forecast_interval.iloc[:, 1].to_numpy()
    lower_bound = pd.Series(
        np.exp(lower_log_bound),
        index=future_dates,
        name="Lower bound",
    )
    upper_bound = pd.Series(
        np.exp(upper_log_bound),
        index=future_dates,
        name="Upper bound",
    )

    return (
        data,
        test_data,
        test_predictions,
        rmse,
        baseline_rmse,
        rolling_rmse,
        rolling_baseline_rmse,
        holdout_horizon,
        rolling_interval_coverage,
        len(standardized_errors),
        interval_calibrated,
        order,
        future_forecast,
        lower_bound,
        upper_bound,
    )

def show_modeling_page(df):
    """
    Main function to display the modeling page content.
    """
    st.header("Time Series Forecasting Models")

    model_choice = st.selectbox(
        "Select Forecasting Model",
        ["Prophet (Facebook)", "ARIMA"],
        index=0,
        key="forecasting_model",
    )
    st.caption(
        "Prophet is the default forecast model; ARIMA remains available as an "
        "alternative. Forecast accuracy varies by asset and evaluation period."
    )

    if model_choice == "Prophet (Facebook)":
        st.subheader("Prophet Forecast")

        try:
            model, forecast = train_prophet(df)
        except ValueError as error:
            st.error(f"Prophet could not prepare the selected data: {error}")
            return
        except RuntimeError as error:
            st.error("Prophet could not complete its CmdStan fit.")
            if os.name == "nt":
                st.info(
                    "If Windows Code Integrity reports Event ID 3077 for Prophet's bundled "
                    "tbb.dll, the OS is blocking CmdStan. Check the Code Integrity "
                    "Operational log or ask your administrator to approve the trusted "
                    "dependency. Do not disable security policy; ARIMA or Streamlit Cloud "
                    "are available alternatives."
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
            line=dict(color="rgba(255, 200, 87, 0.9)", width=1.2, dash="dot"),
            fill='tonexty',
            fillcolor="rgba(255, 200, 87, 0.2)",
            name='Uncertainty interval',
            hoverinfo='skip',
        ))
        fig1.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color=AMBER, width=3.8),
        ))
        fig1.add_trace(go.Scatter(
            x=model.history['ds'],
            y=model.history['y'],
            mode='lines',
            name='Historical data',
            line=dict(color=BLUE, width=2.5),
        ))
        fig1.add_vline(
            x=model.history['ds'].max(),
            line_color="#E8EEF2",
            line_dash="dash",
            line_width=1.2,
            opacity=0.72,
        )
        fig1.update_layout(
            height=480,
            margin=dict(l=18, r=18, t=48, b=24),
            legend=dict(
                orientation="h",
                x=0,
                y=1.12,
                xanchor="left",
                yanchor="bottom",
                font=dict(color=TEXT),
            ),
            xaxis_title='Date',
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        style_plotly_figure(fig1)
        st.plotly_chart(fig1, width="stretch")

        st.write("### Forecast Components")
        st.write(
            "This shows the individual components of the forecast: the overall trend, weekly seasonality, and yearly seasonality.")
        fig2 = plot_components_plotly(model, forecast)
        component_colors = {
            "trend": TEAL,
            "weekly": AMBER,
            "yearly": VIOLET,
        }
        component_fills = {
            "trend": TEAL_FILL,
            "weekly": AMBER_FILL,
            "yearly": VIOLET_FILL,
        }
        for trace in fig2.data:
            component = (
                trace.name.rsplit("_", 1)[0]
                if trace.name.endswith(("_upper", "_lower"))
                else trace.name
            )
            color = component_colors.get(component, BLUE)
            if trace.fill == "tonexty":
                trace.fillcolor = component_fills.get(component, BLUE_FILL)
            elif trace.line.width:
                trace.line.color = color
                trace.line.width = 2.8
        fig2.update_layout(
            font=dict(color=TEXT),
        )
        style_plotly_figure(fig2)
        st.plotly_chart(fig2, width="stretch")

    elif model_choice == "ARIMA":
        st.subheader("ARIMA Forecast")
        st.write(
            "The holdout chart and first score use one-step-ahead predictions. "
            "The second score compares rolling forecasts at your selected horizon "
            "against a last-close baseline."
        )
        order_mode = st.radio(
            "ARIMA order",
            ["Automatic", "Manual"],
            horizontal=True,
        )
        order = None
        if order_mode == "Manual":
            order_columns = st.columns(3)
            p = order_columns[0].number_input(
                "AR order (p)", min_value=0, max_value=10, value=1
            )
            d = order_columns[1].number_input(
                "Differencing (d)", min_value=0, max_value=2, value=1
            )
            q = order_columns[2].number_input(
                "MA order (q)", min_value=0, max_value=10, value=1
            )
            order = (int(p), int(d), int(q))

        forecast_columns = st.columns(2)
        forecast_days = forecast_columns[0].select_slider(
            "Forecast horizon",
            options=[7, 14, 30, 60, 90, 180, 365],
            value=14,
            format_func=lambda days: f"{days} days",
        )
        interval_coverage = forecast_columns[1].select_slider(
            "Prediction interval coverage",
            options=[80, 90, 95],
            value=80,
            format_func=lambda coverage: f"{coverage}%",
        )

        try:
            with st.spinner("Fitting ARIMA and evaluating the forecast..."):
                (
                    history,
                    test_data,
                    test_predictions,
                    rmse,
                    baseline_rmse,
                    rolling_rmse,
                    rolling_baseline_rmse,
                    rolling_horizon,
                    rolling_interval_coverage,
                    calibration_origin_count,
                    interval_calibrated,
                    selected_order,
                    future_forecast,
                    lower_bound,
                    upper_bound,
                ) = train_arima(
                    df,
                    order,
                    int(forecast_days),
                    1 - interval_coverage / 100,
                )
        except (ValueError, np.linalg.LinAlgError) as error:
            st.error(f"ARIMA could not fit this data with the selected settings: {error}")
            return

        improvement = (
            (baseline_rmse - rmse) / baseline_rmse * 100
            if baseline_rmse
            else 0
        )
        if abs(improvement) < 0.05:
            improvement = 0
        rolling_improvement = (
            (rolling_baseline_rmse - rolling_rmse) / rolling_baseline_rmse * 100
            if rolling_baseline_rmse
            else 0
        )
        if abs(rolling_improvement) < 0.05:
            rolling_improvement = 0
        metric_columns = st.columns(2)
        metric_columns[0].metric(
            label="One-step holdout RMSE",
            value=f"₹{rmse:,.2f}",
            delta=f"{improvement:+.1f}% vs. last-close",
        )
        metric_columns[1].metric(
            label=f"{rolling_horizon}-day rolling RMSE",
            value=f"₹{rolling_rmse:,.2f}",
            delta=f"{rolling_improvement:+.1f}% vs. last-close",
        )
        if order_mode == "Automatic":
            st.caption(
                f"Auto-selected ARIMA{selected_order} on rolling multi-step "
                "validation. The final 10% is reserved for the holdout scores."
            )
        else:
            st.caption(f"Manual order: ARIMA{selected_order}.")

        st.write("### Test Set: Predicted vs. Actual Prices")
        evaluation_fig = go.Figure()
        evaluation_fig.add_trace(go.Scatter(
            x=test_data.index,
            y=test_data,
            mode='lines',
            name='Actual price',
            line=dict(color=TEAL, width=3),
        ))
        evaluation_fig.add_trace(go.Scatter(
            x=test_predictions.index,
            y=test_predictions,
            mode='lines',
            name=f'ARIMA{selected_order} prediction',
            line=dict(color=CORAL, width=3, dash="dash"),
        ))
        evaluation_fig.update_layout(
            margin=dict(l=18, r=18, t=48, b=24),
            legend=dict(
                orientation="h",
                x=0,
                y=1.12,
                xanchor="left",
                yanchor="bottom",
                font=dict(color=TEXT),
            ),
            xaxis_title='Date',
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        style_plotly_figure(evaluation_fig)
        st.plotly_chart(evaluation_fig, width="stretch")

        st.write(f"### ARIMA forecast · next {forecast_days} days")
        if interval_calibrated:
            st.caption(
                f"The shaded band targets {interval_coverage}% coverage and uses "
                f"errors from {calibration_origin_count:,} rolling forecasts. It "
                f"covered {rolling_interval_coverage:.1%} of same-horizon endpoints "
                "in the untouched holdout; historical coverage is not a guarantee."
            )
            interval_label = f"{interval_coverage}% empirical target interval"
        else:
            st.caption(
                f"The shaded band is the ARIMA model's nominal {interval_coverage}% "
                "interval. There were not enough matched historical forecasts to "
                "calibrate this horizon; longer horizons widen uncertainty."
            )
            interval_label = f"{interval_coverage}% model interval"
        latest_close = float(history.iloc[-1])
        horizon_estimate = float(future_forecast.iloc[-1])
        horizon_lower = float(lower_bound.iloc[-1])
        horizon_upper = float(upper_bound.iloc[-1])
        forecast_summary = st.columns(3)
        forecast_summary[0].metric(
            label=f"Central estimate · day {forecast_days}",
            value=f"₹{horizon_estimate:,.0f}",
            delta=f"{(horizon_estimate / latest_close - 1) * 100:+.1f}% vs. latest close",
            delta_color="off",
        )
        forecast_summary[1].metric(
            label=f"{interval_coverage}% lower bound",
            value=f"₹{horizon_lower:,.0f}",
            delta=f"{(horizon_lower / latest_close - 1) * 100:+.1f}% vs. latest close",
            delta_color="off",
        )
        forecast_summary[2].metric(
            label=f"{interval_coverage}% upper bound",
            value=f"₹{horizon_upper:,.0f}",
            delta=f"{(horizon_upper / latest_close - 1) * 100:+.1f}% vs. latest close",
            delta_color="off",
        )

        forecast_fig = go.Figure()
        forecast_fig.add_trace(go.Scatter(
            x=history.index[-180:],
            y=history.iloc[-180:],
            mode='lines',
            name='Historical data',
            line=dict(color=BLUE, width=2.5),
        ))
        forecast_fig.add_trace(go.Scatter(
            x=upper_bound.index,
            y=upper_bound,
            mode='lines',
            line=dict(color="rgba(255, 200, 87, 0.9)", width=1.2, dash="dot"),
            showlegend=False,
            hoverinfo='skip',
        ))
        forecast_fig.add_trace(go.Scatter(
            x=lower_bound.index,
            y=lower_bound,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor="rgba(255, 200, 87, 0.2)",
            name=interval_label,
            hoverinfo='skip',
        ))
        forecast_fig.add_trace(go.Scatter(
            x=future_forecast.index,
            y=future_forecast,
            mode='lines',
            name='ARIMA forecast',
            line=dict(color=AMBER, width=3.8),
        ))
        forecast_fig.add_trace(go.Scatter(
            x=[future_forecast.index[-1]],
            y=[horizon_estimate],
            mode="markers+text",
            text=[f"₹{horizon_estimate:,.0f}"],
            textposition="top left",
            textfont=dict(color=TEXT, size=12),
            marker=dict(
                color=AMBER,
                size=10,
                symbol="diamond",
                line=dict(color="#11161a", width=1.5),
            ),
            showlegend=False,
            hovertemplate=(
                "Horizon estimate<br>%{x|%b %d, %Y}<br>"
                "₹%{y:,.0f}<extra></extra>"
            ),
        ))
        forecast_fig.add_vline(
            x=history.index[-1],
            line_color="#E8EEF2",
            line_dash="dash",
            line_width=1.2,
            opacity=0.72,
        )
        forecast_fig.update_layout(
            margin=dict(l=18, r=18, t=48, b=24),
            legend=dict(
                orientation="h",
                x=0,
                y=1.12,
                xanchor="left",
                yanchor="bottom",
                font=dict(color=TEXT),
            ),
            xaxis_title='Date',
            yaxis_title='Price (INR)',
            yaxis_tickprefix='₹',
            yaxis_tickformat=',.0f',
        )
        style_plotly_figure(forecast_fig)
        st.plotly_chart(forecast_fig, width="stretch")
