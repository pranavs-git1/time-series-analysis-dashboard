import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chart_theme import (
    AMBER,
    BLUE,
    CORAL,
    GREEN,
    TEAL,
    TEAL_FILL,
    style_plotly_figure,
)
from data_loader import load_data
from eda import show_eda_page
from modelling import show_modeling_page
from sentiment import get_simulated_sentiment, show_sentiment_page


st.set_page_config(
    page_title="AurumPulse | Crypto Market Dashboard",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #edf3f5;
        --muted: #9aa7ad;
        --accent: #56c8c2;
        --teal: #56c8c2;
        --blue: #6f9cff;
        --green: #39c98a;
        --red: #ef6976;
        --canvas: #11161a;
        --panel: #1a2025;
        --line: #303940;
    }
    .stApp {
        font-family: Inter, "Segoe UI", sans-serif;
        background:
            radial-gradient(ellipse at 62% -18%, rgba(58, 143, 143, .12), transparent 44%),
            var(--canvas);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(16, 19, 22, .8); }
    .block-container { max-width: 1600px; padding-top: 1rem; padding-bottom: 2rem; }
    h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.025em; }
    p, [data-testid="stMarkdownContainer"] { color: #c4cdd1; }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stSidebar"] {
        width: 236px !important;
        min-width: 236px !important;
        max-width: 236px !important;
        flex-basis: 236px !important;
        background: #12191d;
        border-right: 1px solid #29343a;
    }
    [data-testid="stSidebarHeader"] {
        height: 28px !important;
        min-height: 28px !important;
        margin: 0 0 .25rem !important;
        padding: 0 !important;
        align-items: center;
    }
    [data-testid="stSidebarHeader"] button {
        width: 28px !important;
        height: 28px !important;
        min-height: 28px !important;
    }
    [data-testid="stSidebarContent"] {
        padding: .7rem .75rem 1rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .32rem;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: #c5cfd3 !important;
        font-size: .72rem !important;
        line-height: 1.25;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%;
        min-height: 38px;
        padding: .4rem .7rem;
        justify-content: flex-start;
        border: 0;
        border-left: 2px solid transparent;
        border-radius: 0 7px 7px 0;
        background: transparent;
        color: #aebbc0;
        font-size: .75rem;
        font-weight: 520;
        transition: background .15s ease, color .15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        background: rgba(215, 231, 234, .055);
        color: #eef4f5;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        border-left-color: #71d5c9 !important;
        background: linear-gradient(90deg, rgba(86, 200, 194, .12), rgba(86, 200, 194, .035)) !important;
        color: #a0e8df !important;
        font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(90deg, rgba(86, 200, 194, .17), rgba(86, 200, 194, .05)) !important;
    }
    .sidebar-brand {
        padding: .25rem .25rem .85rem;
        margin-bottom: .45rem;
        border-bottom: 1px solid #2a363b;
    }
    .sidebar-brand-kicker {
        margin-bottom: .35rem;
        color: #8d9da2;
        font-size: .57rem;
        font-weight: 700;
        letter-spacing: .16em;
    }
    .sidebar-brand-name {
        color: #f0f5f5;
        font-size: 1.03rem;
        font-weight: 760;
        letter-spacing: .045em;
        line-height: 1.2;
    }
    .sidebar-brand-name span { color: var(--accent); }
    .sidebar-brand-meta {
        margin-top: .25rem;
        color: #74848a;
        font-size: .59rem;
        font-weight: 600;
        letter-spacing: .1em;
    }
    .sidebar-section-label {
        margin: .45rem 0 .25rem;
        padding: 0 .1rem;
        color: #788a90;
        font-size: .63rem;
        font-weight: 750;
        letter-spacing: .15em;
        text-transform: uppercase;
    }
    .sidebar-workspace-label {
        margin-top: .75rem;
        margin-bottom: .55rem;
        padding: 0 .1rem .5rem;
        border-bottom: 1px solid #29363b;
    }
    [data-testid="stSidebar"] .st-key-sidebar-market-filters {
        margin-top: .9rem;
        padding: .65rem .6rem .45rem;
        border: 1px solid #2c3a40;
        border-radius: 10px;
        background: linear-gradient(145deg, #182227, #151d21);
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
    [data-testid="stSidebar"] [data-testid="stDateInputField"] {
        min-height: 2.2rem;
        background: #202a2f !important;
        border: 1px solid #3a494f !important;
        border-radius: 8px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, .025);
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"]:hover,
    [data-testid="stSidebar"] [data-testid="stDateInputField"]:hover {
        border-color: #53656b !important;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"]:focus-within,
    [data-testid="stSidebar"] [data-testid="stDateInputField"]:focus-within {
        border-color: #71d5c9 !important;
        box-shadow: 0 0 0 1px rgba(113, 213, 201, .32);
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSidebar"] [data-testid="stDateInputField"] [role="spinbutton"] {
        font-size: .75rem !important;
    }
    [data-testid="stSelectbox"] [role="group"],
    [data-testid="stDateInputField"] {
        min-height: 2.25rem;
        background: #1b2024 !important;
        border: 1px solid #353d42 !important;
        border-radius: 7px !important;
        color: var(--ink) !important;
    }
    [data-testid="stSelectbox"] [role="group"]:focus-within,
    [data-testid="stDateInputField"]:focus-within {
        border-color: var(--teal) !important;
        box-shadow: 0 0 0 1px var(--teal);
    }
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stDateInputField"] input,
    [data-testid="stDateInputField"] [role="spinbutton"] {
        color: var(--ink) !important;
    }
    [data-testid="stDateInputField"] input { background: transparent !important; }
    [data-testid="stDateInputField"] span:not([role="spinbutton"]) {
        color: #929da5 !important;
    }
    [data-testid="stDateInput"] button { color: #b7b0ca !important; }
    [data-testid="stDateInput"] button svg { fill: #b7b0ca; }
    [role="listbox"] {
        background: #1b2024;
        border: 1px solid var(--line);
        border-radius: 10px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .35);
    }
    [role="option"] {
        color: #e3e9eb !important;
    }
    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background: #283238;
        color: var(--accent) !important;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1b2024, #171b1f);
        border: 1px solid var(--line);
        border-radius: 11px;
        padding: .85rem 1rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .12);
    }
    [data-testid="stMetricLabel"] { color: #a6b0b5; font-size: .76rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.3rem; }
    [data-testid="stMetricDelta"] { font-size: .78rem; }
    [data-testid="stPlotlyChart"] {
        background: linear-gradient(145deg, rgba(27, 32, 36, .92), rgba(22, 26, 29, .96));
        border: 1px solid var(--line);
        border-radius: 11px;
        padding: .35rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .14);
    }
    [data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        color: #b8c3c7;
        font-size: .8rem;
        font-weight: 600;
        margin: 0 0 .9rem;
        text-transform: uppercase;
        letter-spacing: .08em;
    }
    .topbar strong { color: var(--ink); font-weight: 600; }
    .market-status { display: flex; align-items: center; gap: .45rem; text-transform: none;
        letter-spacing: 0; color: #aab8bc; }
    .status-dot { width: .45rem; height: .45rem; border-radius: 50%;
        background: var(--accent); box-shadow: 0 0 10px rgba(83, 214, 198, .45); }
    .hero-panel {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        overflow: hidden;
        padding: 1.3rem 1.5rem;
        margin-bottom: .85rem;
        border: 1px solid #344448;
        border-radius: 14px;
        background:
            repeating-linear-gradient(165deg, transparent 0 42px, rgba(112, 205, 194, .045) 43px 44px, transparent 45px 82px),
            radial-gradient(ellipse at 84% 10%, rgba(48, 117, 118, .24), transparent 48%),
            linear-gradient(115deg, #1b2225 0%, #202a2d 58%, #1c292d 100%);
    }
    .hero-copy-block, .hero-value { position: relative; z-index: 1; }
    .eyebrow { color: var(--accent); font-weight: 700; font-size: .68rem;
        text-transform: uppercase; letter-spacing: .15em; margin-bottom: .5rem; }
    .hero-title { font-size: clamp(1.55rem, 2.7vw, 2.3rem); font-weight: 760;
        letter-spacing: -.045em; color: #f5f2ff; margin: 0; }
    .hero-description { color: #b2bec1; margin: .35rem 0 0; font-size: .86rem; }
    .hero-value { text-align: right; min-width: max-content; }
    .hero-value-label { color: #aab8bb; font-size: .67rem; text-transform: uppercase;
        letter-spacing: .13em; }
    .hero-value strong { display: block; color: #f2f7f7; font-size: clamp(1.35rem, 2.5vw, 2rem);
        letter-spacing: -.04em; line-height: 1.3; }
    .hero-change { display: inline-block; margin-top: .35rem; padding: .22rem .5rem;
        border-radius: 6px; font-size: .73rem; font-weight: 700; }
    .hero-change.positive { color: #81e3b2; background: rgba(57, 201, 138, .13); }
    .hero-change.negative { color: #ff9ba5; background: rgba(239, 105, 118, .14); }
    .section-title { font-size: 1.02rem; font-weight: 700; color: var(--ink);
        margin: .5rem 0 .1rem; }
    .section-caption { color: var(--muted); font-size: .78rem; margin-bottom: .65rem; }
    @media (max-width: 720px) {
        [data-testid="stSidebar"] {
            width: 236px !important;
            min-width: 236px !important;
            max-width: 236px !important;
        }
        [data-testid="stSidebarHeader"] {
            height: 28px !important;
            min-height: 28px !important;
        }
        .hero-panel { align-items: flex-start; flex-direction: column; padding: 1.15rem; }
        .hero-value { text-align: left; }
        .topbar { align-items: flex-start; flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    "<div class='sidebar-brand'>"
    "<div class='sidebar-brand-kicker'>DIGITAL ASSET RESEARCH</div>"
    "<div class='sidebar-brand-name'>AURUM<span>PULSE</span></div>"
    "<div class='sidebar-brand-meta'>MARKET INTELLIGENCE · INR</div>"
    "</div>",
    unsafe_allow_html=True,
)
crypto_labels = {
    "BTC-USD": "Bitcoin (BTC)",
    "ETH-USD": "Ethereum (ETH)",
    "DOGE-USD": "Dogecoin (DOGE)",
    "SOL-USD": "Solana (SOL)",
    "XRP-USD": "XRP (XRP)",
}
navigation = [
    "Market Overview",
    "Exploratory Analysis",
    "Volatility & Sentiment",
    "Forecast Lab",
]
if "workspace_page" not in st.session_state:
    st.session_state["workspace_page"] = navigation[0]


def _navigate_to(page_name):
    st.session_state["workspace_page"] = page_name


for navigation_page in navigation:
    if navigation_page == "Market Overview":
        st.sidebar.markdown(
            "<div class='sidebar-section-label sidebar-workspace-label'>Workspace</div>",
            unsafe_allow_html=True,
        )
    st.sidebar.button(
        navigation_page,
        key=f"navigate_{navigation_page}",
        type=(
            "primary"
            if st.session_state["workspace_page"] == navigation_page
            else "secondary"
        ),
        on_click=_navigate_to,
        args=(navigation_page,),
        use_container_width=True,
    )

page = st.session_state["workspace_page"]
with st.sidebar.container(key="sidebar-market-filters"):
    st.markdown(
        "<div class='sidebar-section-label'>Market filters</div>",
        unsafe_allow_html=True,
    )
    st.selectbox(
        "Asset",
        list(crypto_labels),
        format_func=crypto_labels.get,
        key="market_asset",
    )
    st.date_input(
        "From",
        pd.Timestamp("2019-01-01"),
        key="market_start_date",
    )
    st.date_input(
        "To",
        pd.Timestamp.today().normalize(),
        key="market_end_date",
    )
    st.caption("Prices converted to INR using historical USD/INR rates.")
ticker = st.session_state["market_asset"]
start_date = st.session_state["market_start_date"]
end_date = st.session_state["market_end_date"]
st.markdown(
    "<div class='topbar'><div>AURUMPULSE <strong>/</strong> CRYPTO MARKET DESK</div>"
    "<div class='market-status'>HISTORICAL MARKET DATA · INR</div></div>",
    unsafe_allow_html=True,
)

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
    latest_volume = frame["Volume"].iloc[-1]
    volume_label = f"{latest_volume:,.0f}" if pd.notna(latest_volume) else "Unavailable"
    change_class = "positive" if daily_change >= 0 else "negative"

    st.markdown(
        "<div class='topbar'><div>WORKSPACE <strong>/</strong> MARKET OVERVIEW</div>"
        f"<div class='market-status'><span class='status-dot'></span>"
        f"Latest available close · {frame.index[-1]:%d %b %Y}</div></div>"
        "<section class='hero-panel'>"
        "<div class='hero-copy-block'>"
        f"<div class='eyebrow'>MARKET DESK / {short_ticker}</div>"
        f"<h1 class='hero-title'>{crypto_labels[ticker]} overview</h1>"
        "<p class='hero-description'>Price action, risk and market activity — "
        "with historical prices shown in INR.</p>"
        "</div>"
        "<div class='hero-value'>"
        f"<span class='hero-value-label'>Latest close · {frame.index[-1]:%d %b %Y}</span>"
        f"<strong>{_format_inr(latest)}</strong>"
        f"<span class='hero-change {change_class}'>{daily_change:+.2f}% · 24h</span>"
        "</div></section>",
        unsafe_allow_html=True,
    )

    metrics = st.columns(4)
    metrics[1].metric("24-hour change", f"{daily_change:+.2f}%")
    metrics[2].metric("30-day change", f"{month_change:+.2f}%")
    metrics[3].metric("30-day annualized volatility", f"{annualized_volatility:.1f}%")
    metrics[0].metric("Latest trading volume", volume_label)

    left, right = st.columns([1.8, 1])
    with left:
        st.markdown("<div class='section-title'>Price performance</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-caption'>Closing price and moving averages · INR</div>",
            unsafe_allow_html=True,
        )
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
                increasing_line_color=GREEN,
                increasing_fillcolor=GREEN,
                decreasing_line_color=CORAL,
                decreasing_fillcolor=CORAL,
            ))
        else:
            price_fig.add_trace(go.Scatter(
                x=history.index,
                y=history["Close"],
                mode="lines",
                name=f"{short_ticker} close",
                line=dict(color=TEAL, width=3),
                fill="tozeroy",
                fillcolor=TEAL_FILL,
                hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.2f}<extra></extra>",
            ))
            for column, label, color in (
                ("MA50", "50-day average", AMBER),
                ("MA200", "200-day average", BLUE),
            ):
                if history[column].notna().any():
                    price_fig.add_trace(go.Scatter(
                        x=history.index,
                        y=history[column],
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=2.5),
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
            template="plotly_dark",
            font=dict(color="#e8eef2"),
            colorway=[TEAL, BLUE, AMBER],
            yaxis=dict(
                title="Price (INR)",
                tickprefix="₹",
                tickformat=",.0f",
                range=[price_floor * 0.98, price_ceiling * 1.02],
                gridcolor="#38434a",
                zerolinecolor="#38434a",
            ),
            xaxis=dict(title=None, rangeslider_visible=False, gridcolor="#38434a"),
            legend=dict(orientation="h", y=1.08, x=0, font=dict(color="#d5dfe3")),
        )
        style_plotly_figure(price_fig)
        st.plotly_chart(price_fig, width="stretch")

    with right:
        st.markdown("<div class='section-title'>Daily returns</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-caption'>Recent month · day-over-day change</div>",
            unsafe_allow_html=True,
        )
        returns = frame["Daily Return"].dropna().tail(30) * 100
        returns_fig = go.Figure(go.Bar(
            x=returns.index,
            y=returns,
            marker_color=[GREEN if value >= 0 else CORAL for value in returns],
            marker_line_width=0,
            opacity=0.9,
            hovertemplate="%{x|%d %b}<br>%{y:+.2f}%<extra></extra>",
        ))
        returns_fig.add_hline(y=0, line_color="#87949b", line_width=1.2)
        returns_fig.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=16, b=12),
            template="plotly_dark",
            font=dict(color="#e8eef2"),
            yaxis=dict(title="Daily return (%)", ticksuffix="%", gridcolor="#38434a"),
            xaxis=dict(title=None, gridcolor="#38434a"),
            showlegend=False,
        )
        style_plotly_figure(returns_fig)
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
