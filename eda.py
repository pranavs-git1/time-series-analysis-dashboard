import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

from chart_theme import (
    AMBER,
    BLUE,
    CORAL,
    GREEN,
    GRID,
    MUTED,
    PLOT_BACKGROUND,
    TEAL,
    TEXT,
    style_plotly_figure,
)


def show_eda_page(df):
    """
    Main function to display the EDA page content.
    """
    st.header("Exploratory Data Analysis (EDA)")
    st.write(
        "This section provides a deep dive into the historical data, visualizing trends, volume, and statistical properties.")

    st.subheader("Interactive Price Chart (Candlestick & Volume)")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.1, row_heights=[0.7, 0.3])

    fig.add_trace(go.Candlestick(x=df.index,
                                 open=df['Open'],
                                 high=df['High'],
                                 low=df['Low'],
                                 close=df['Close'],
                                 name='Price',
                                 increasing_line_color=GREEN,
                                 increasing_fillcolor=GREEN,
                                 decreasing_line_color=CORAL,
                                 decreasing_fillcolor=CORAL),
                  row=1, col=1)

    fig.add_trace(go.Bar(
        x=df.index,
        y=df['Volume'],
        name='Volume',
        marker_color=[GREEN if close >= open_price else CORAL
                      for open_price, close in zip(df['Open'], df['Close'])],
        marker_line_width=0,
        opacity=0.72,
    ),
                  row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        font=dict(color=TEXT),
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
        yaxis2_title='Volume',
        xaxis_rangeslider_visible=False,
        height=600,
        margin=dict(l=18, r=18, t=64, b=24),
    )
    style_plotly_figure(fig)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Trend Analysis: Moving Averages (50-day vs 200-day)")
    fig_ma = px.line(df, y=['Close', 'MA50', 'MA200'],
                     color_discrete_map={
                         "Close": TEAL,
                         "MA50": AMBER,
                         "MA200": BLUE,
                     })
    fig_ma.update_traces(line=dict(width=2.5))
    fig_ma.update_layout(
        template="plotly_dark",
        font=dict(color=TEXT),
        legend=dict(
            orientation="h",
            x=0,
            y=1.12,
            xanchor="left",
            yanchor="bottom",
            font=dict(color=TEXT),
        ),
        yaxis_title='Price (INR)',
        yaxis_tickprefix='₹',
        yaxis_tickformat=',.0f',
        legend_title='Metric',
        margin=dict(l=18, r=18, t=64, b=24),
    )
    style_plotly_figure(fig_ma)
    st.plotly_chart(fig_ma, width="stretch")

    st.subheader("Price Distribution (Daily Returns)")
    st.write(
        "The bars show the daily return distribution and the amber curve is a smoothed density estimate. Crypto returns often have heavy tails.")

    fig_hist, ax = plt.subplots(figsize=(10, 4), facecolor=PLOT_BACKGROUND)
    ax.set_facecolor(PLOT_BACKGROUND)
    sns.histplot(
        df['Daily Return'].dropna(),
        ax=ax,
        bins=100,
        color=TEAL,
        alpha=0.82,
        edgecolor=PLOT_BACKGROUND,
        linewidth=0.45,
        stat="density",
    )
    sns.kdeplot(
        df['Daily Return'].dropna(),
        ax=ax,
        color=AMBER,
        linewidth=2.8,
        zorder=3,
    )
    ax.set_title('Distribution of Daily Returns')
    ax.set_xlabel('Daily Return')
    ax.set_ylabel('Probability density')
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(color=GRID, alpha=.7)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    st.pyplot(fig_hist)

    st.subheader("Feature Correlation Heatmap")
    st.write(
        "This heatmap shows how different variables relate to each other. Values close to 1 or -1 indicate a strong positive or negative correlation.")

    corr_df = df[['Close', 'Volume', 'Daily Return', 'MA50', 'MA200', 'Volatility', 'Sentiment Score']]
    corr_matrix = corr_df.corr()

    fig_heatmap, ax = plt.subplots(figsize=(10, 7))
    fig_heatmap.patch.set_facecolor(PLOT_BACKGROUND)
    ax.set_facecolor(PLOT_BACKGROUND)
    heatmap_cmap = sns.color_palette("icefire", as_cmap=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        center=0,
        cmap=heatmap_cmap,
        ax=ax,
        annot_kws={"color": TEXT, "fontsize": 9},
        linecolor=PLOT_BACKGROUND,
        linewidths=0.6,
        vmin=-1,
        vmax=1,
        cbar_kws={"label": "Correlation", "ticks": [-1, -0.5, 0, 0.5, 1]},
    )
    for annotation, value in zip(ax.texts, corr_matrix.to_numpy().ravel()):
        red, green, blue, _ = heatmap_cmap((value + 1) / 2)
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        annotation.set_color("#152026" if luminance > 0.55 else TEXT)
    ax.set_title('Correlation Matrix of Key Features')
    ax.tick_params(colors=MUTED)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.collections[0].colorbar.ax.yaxis.label.set_color(TEXT)
    ax.collections[0].colorbar.ax.tick_params(colors=MUTED)
    fig_heatmap.tight_layout()
    st.pyplot(fig_heatmap)
