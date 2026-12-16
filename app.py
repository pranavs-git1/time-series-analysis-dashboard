import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_data
from eda import show_eda_page
from modelling import show_modeling_page
from sentiment import get_simulated_sentiment, show_sentiment_page


st.set_page_config(
    page_title="AurumPulse | Time Series Crypto Market Analysis Dashboard",
    page_icon="₿",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #18212f;
        --muted: #788396;
        --accent: #ef6b5b;
        --canvas: #f4f6fa;
        --line: #e8ebf1;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    .block-container { max-width: 1500px; padding-top: 1.7rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #1d2532; }
    [data-testid="stSidebar"] * { color: #eef2f7; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .25rem 0; }
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: 1rem 1.15rem; box-shadow: 0 4px 16px rgba(27, 39, 57, .04);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.55rem; }
    [data-testid="stPlotlyChart"] {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: .4rem; box-shadow: 0 4px 16px rgba(27, 39, 57, .04);
    }
    .eyebrow { color: var(--accent); font-weight: 700; font-size: .75rem;
        text-transform: uppercase; letter-spacing: .12em; margin-bottom: .35rem; }
    .hero-title { font-size: 2rem; font-weight: 750; letter-spacing: -.04em;
        color: var(--ink); margin: 0; }
    .hero-copy { color: var(--muted); margin: .35rem 0 1.4rem; }
    .section-title { font-size: 1.08rem; font-weight: 700; color: var(--ink);
        margin: .5rem 0 .7rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    "<div style='font-size:1.15rem;font-weight:800;letter-spacing:.04em'>"
    "AURUM<span style='color:#ef6b5b'>PULSE</span></div>"
    "<div style='color:#aab4c3;font-size:.8rem;margin:.25rem 0 1.2rem'>"
    "Crypto analytics studio</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("### Market filters")
ticker = st.sidebar.selectbox(
    "Cryptocurrency",
    ["BTC-USD", "ETH-USD", "DOGE-USD", "SOL-USD", "XRP-USD"],
)
start_date = st.sidebar.date_input("From", pd.Timestamp("2019-01-01"))
end_date = st.sidebar.date_input("To", pd.Timestamp.today().normalize())
st.sidebar.caption("Prices converted from USD to INR using historical USD/INR rates.")

pages = [
    "Market Overview",
    "Exploratory Analysis (EDA)",
    "Volatility & Sentiment",
    "Forecast Lab",
]
page = st.sidebar.radio("Workspace", pages)

data = load_data(ticker, start_date, end_date)


def _format_inr(value):
    """Format a number with Indian digit grouping."""
    sign = "-" if value < 0 else ""
    integer, _, decimals = f"{abs(value):.2f}".partition(".")
    groups = []
    if len(integer) > 3:
        groups.append(integer[-3:])
        integer = integer[:-3]
        while integer:
            groups.append(integer[-2:])
            integer = integer[:-2]
        integer = ",".join(reversed(groups))
    return f"₹{sign}{integer}.{decimals}"


def _show_overview(frame):
    latest = float(frame["Close"].iloc[-1])
    daily_change = (
        (latest / float(frame["Close"].iloc[-2]) - 1) * 100
        if len(frame) > 1 else 0.0
    )
    month_change = (
        (latest / float(frame["Close"].iloc[max(0, len(frame) - 31)]) - 1) * 100
        if len(frame) > 1 else 0.0
    )
    annualized_volatility = (
        float(frame["Daily Return"].dropna().tail(30).std()) * (365 ** 0.5) * 100
    )
    short_ticker = ticker.split("-")[0]

    st.markdown("<div class='eyebrow'>Crypto market intelligence</div>", unsafe_allow_html=True)
    st.markdown(f"<h1 class='hero-title'>{short_ticker} market overview</h1>", unsafe_allow_html=True)
    st.markdown(
        "Price action, risk and forecasts in one place — all prices shown in Indian rupees (INR).",
        help="Historical USD-denominated prices are converted using the matching daily USD/INR rate.",
    )

    metrics = st.columns(4)
    metrics[0].metric("Latest price", _format_inr(latest))
    metrics[1].metric("24-hour change", f"{daily_change:+.2f}%")
    metrics[2].metric("30-day change", f"{month_change:+.2f}%")
    metrics[3].metric("30-day annualized volatility", f"{annualized_volatility:.1f}%")

    left, right = st.columns([1.8, 1])
    with left:
        st.markdown("<div class='section-title'>Price performance</div>", unsafe_allow_html=True)
        chart_options = st.columns([1, 2])
        chart_style = chart_options[0].selectbox("Chart style", ["Area", "Candlestick"], label_visibility="collapsed")
        window = chart_options[1].selectbox(
            "Chart window",
            ["90 days", "180 days", "1 year", "All history"],
            index=1,
            label_visibility="collapsed",
        )
        days = {"90 days": 90, "180 days": 180, "1 year": 365}.get(window)
        history = frame.tail(days) if days else frame
        price_fig = go.Figure()
        if chart_style == "Candlestick":
            price_fig.add_trace(go.Candlestick(
                x=history.index,
                open=history["Open"],
                high=history["High"],
                low=history["Low"],
                close=history["Close"],
                name=short_ticker,
                increasing_line_color="#18a77b",
                decreasing_line_color="#ef6b5b",
            ))
        else:
            price_fig.add_trace(go.Scatter(
                x=history.index,
                y=history["Close"],
                mode="lines",
                name=f"{short_ticker} close",
                line=dict(color="#ef6b5b", width=2.5),
                hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.2f}<extra></extra>",
            ))
            for column, label, color in (
                ("MA50", "50-day average", "#4184c5"),
                ("MA200", "200-day average", "#7c67b0"),
            ):
                if history[column].notna().any():
                    price_fig.add_trace(go.Scatter(
                        x=history.index,
                        y=history[column],
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=1.5),
                    ))
        price_floor = float(history["Low"].min()) if chart_style == "Candlestick" else float(
            history[["Close", "MA50", "MA200"]].min().min()
        )
        price_ceiling = float(history["High"].max()) if chart_style == "Candlestick" else float(
            history[["Close", "MA50", "MA200"]].max().max()
        )
        price_fig.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=16, b=12),
            hovermode="x unified",
            yaxis=dict(
                title="Price (INR)",
                tickprefix="₹",
                tickformat=",.0f",
                range=[price_floor * 0.98, price_ceiling * 1.02],
                gridcolor="#edf0f5",
            ),
            xaxis=dict(title=None, rangeslider_visible=False, gridcolor="#edf0f5"),
            legend=dict(orientation="h", y=1.08, x=0),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        st.plotly_chart(price_fig, width="stretch")

    with right:
        st.markdown("<div class='section-title'>Daily returns · recent month</div>", unsafe_allow_html=True)
        returns = frame["Daily Return"].dropna().tail(30) * 100
        returns_fig = go.Figure(go.Bar(
            x=returns.index,
            y=returns,
            marker_color=["#18a77b" if value >= 0 else "#ef6b5b" for value in returns],
            hovertemplate="%{x|%d %b}<br>%{y:+.2f}%<extra></extra>",
        ))
        returns_fig.add_hline(y=0, line_color="#aab4c3", line_width=1)
        returns_fig.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=16, b=12),
            yaxis=dict(title="Daily return (%)", ticksuffix="%", gridcolor="#edf0f5"),
            xaxis=dict(title=None, gridcolor="#edf0f5"),
            showlegend=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        st.plotly_chart(returns_fig, width="stretch")

    with st.expander("View recent market data"):
        st.dataframe(
            frame[["Open", "High", "Low", "Close", "Volume"]].tail(20).style.format({
                "Open": "₹{:,.2f}",
                "High": "₹{:,.2f}",
                "Low": "₹{:,.2f}",
                "Close": "₹{:,.2f}",
                "Volume": "{:,.0f}",
            }),
            width="stretch",
        )


if not data.empty:
    data_with_sentiment = get_simulated_sentiment(data.copy())
    if page == "Market Overview":
        _show_overview(data_with_sentiment)
    elif page == "Exploratory Analysis":
        show_eda_page(data_with_sentiment)
    elif page == "Volatility & Sentiment":
        show_sentiment_page(data_with_sentiment)
    elif page == "Forecast Lab":
        show_modeling_page(data)
else:
    st.warning("No market data is available. Review the selected ticker and date range.")
