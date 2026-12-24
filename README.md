# AurumPulse | Crypto Market Dashboard

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b)
![Status](https://img.shields.io/badge/Status-Active-success)

##  Project Description

This project is a comprehensive **Data Science Dashboard** designed to analyze, visualize, and forecast cryptocurrency price trends. 

It leverages historical data from Yahoo Finance to perform **Exploratory Data Analysis (EDA)**, calculates financial metrics like volatility and moving averages, and forecasts prices with **ARIMA** and **Facebook Prophet**. USD-denominated market prices are converted to INR using historical USD/INR exchange rates. Additionally, it demonstrates how simulated sentiment scores can be visualized alongside market trends.

##  Key Features

* **Real-Time Data Collection:** Fetches live historical data for major cryptocurrencies (BTC, ETH, DOGE, SOL, XRP) using the `yfinance` API.
* **INR Pricing:** Converts historical USD crypto prices using corresponding historical USD/INR rates.
* **Market Overview:** Shows price and risk metrics, an interactive price chart with area/candlestick modes, recent daily returns, and expandable market data.
* **Interactive EDA Dashboard:**
    * Candlestick charts with volume data.
    * Moving Averages (50-day vs 200-day).
    * Daily Return distributions and Correlation Heatmaps.
* **Time Series Forecasting:**
    * Uses Facebook Prophet as the default Forecast Lab model for a 1-year forecast; ARIMA remains available as an alternative. Which model performs better can vary by asset and evaluation period.
    * Automatically selects ARIMA orders using rolling multi-step validation, with an option to set the order manually.
    * Compares one-step and horizon-matched rolling holdout RMSE against a last-close baseline; prediction intervals are configurable at 80%, 90%, or 95%.
    * Calibrates forecast intervals from rolling historical errors when enough matched-horizon examples are available, and reports their coverage on a separate holdout period. Otherwise, it uses the ARIMA model's interval.
    * Treats forecast intervals and historical coverage as estimates, not guarantees of future crypto prices.
    * Visualizes trend components (weekly/yearly seasonality).
* **Volatility & Sentiment Analysis:**
    * Analyzes rolling volatility risk.
    * Visualizes VADER negative, neutral, and positive score components alongside compound scores for example headlines.
    * Downloads the VADER lexicon on first use if it is missing, and reports a clear error if it cannot be loaded.
    * Simulates sentiment scores to visualize correlation with price action.
* **Robust Error Handling:** Handles missing data, delisted tickers, and API connection issues gracefully.
* **Consistent Appearance:** Locks the app to its dark theme and hides the Streamlit theme-mode menu.

## Troubleshooting

### Prophet optimization fails on Windows

Prophet runs its model through a bundled CmdStan executable. Windows Code Integrity or Smart App Control can block the bundled `tbb.dll`, which prevents Prophet from fitting. Review the Windows Security protection details and Code Integrity Operational log. Only permit software you trust; if the device policy blocks this dependency, run the app in a Linux environment such as Streamlit Community Cloud or consult the device administrator.

##  Tech Stack

* **Language:** Python
* **GUI Framework:** Streamlit
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Plotly Express, Plotly Graph Objects, Matplotlib, Seaborn
* **Machine Learning:** Facebook Prophet
* **NLP:** NLTK (Natural Language Toolkit)
* **Data Source:** yfinance

##  Project Structure

```text
crypto_dashboard/
├── app.py              # Main entry point for the Streamlit application
├── data_loader.py      # Module for fetching and cleaning data from Yahoo Finance
├── eda.py              # Module containing visualization logic for EDA
├── modeling.py         # Module containing the Prophet forecasting logic
├── sentiment.py        # Module for Sentiment Analysis and NLP demos
├── requirements.txt    # List of project dependencies
└── README.md           # Project documentation
