import streamlit as st
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_theme import (
    AMBER,
    BLUE,
    CORAL,
    PLOT_BACKGROUND,
    TEAL,
    TEXT,
    VIOLET,
    style_plotly_figure,
)


def _create_sentiment_analyzer():
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        if not nltk.download("vader_lexicon", quiet=True):
            raise RuntimeError(
                "The VADER lexicon is missing and could not be downloaded."
            )
        try:
            return SentimentIntensityAnalyzer()
        except LookupError as error:
            raise RuntimeError(
                "The VADER lexicon download completed, but NLTK still cannot find it."
            ) from error


@st.cache_resource(show_spinner="Preparing the VADER sentiment analyzer...")
def _get_sentiment_analyzer():
    return _create_sentiment_analyzer()


def _build_sentiment_example_figure(headlines, scores):
    labels = ["Positive example", "Negative example"]
    score_names = [
        ("neg", "Negative", CORAL),
        ("neu", "Neutral", BLUE),
        ("pos", "Positive", TEAL),
    ]
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        column_widths=[0.68, 0.32],
        horizontal_spacing=0.14,
        subplot_titles=("Score components", "Compound score"),
    )

    for score_key, score_name, color in score_names:
        values = [score[score_key] for score in scores]
        figure.add_trace(
            go.Bar(
                x=values,
                y=labels,
                name=score_name,
                orientation="h",
                marker_color=color,
                text=[f"{value:.0%}" if value >= 0.08 else "" for value in values],
                textposition="inside",
                customdata=headlines,
                hovertemplate=(
                    "%{customdata}<br>"
                    f"{score_name}: " + "%{x:.1%}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    compound_scores = [score["compound"] for score in scores]
    figure.add_trace(
        go.Scatter(
            x=compound_scores,
            y=labels,
            mode="markers+text",
            name="Compound",
            marker=dict(
                size=13,
                color=[TEAL if score >= 0 else CORAL for score in compound_scores],
                line=dict(color="#11161a", width=1.5),
            ),
            text=[f"{score:+.2f}" for score in compound_scores],
            textposition="top center",
            customdata=headlines,
            hovertemplate=(
                "%{customdata}<br>Compound score: %{x:+.3f}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    figure.add_vline(
        x=0,
        line_color=TEXT,
        line_dash="dot",
        line_width=1,
        row=1,
        col=2,
    )
    figure.update_layout(
        barmode="stack",
        height=300,
        margin=dict(l=18, r=24, t=58, b=24),
        legend=dict(
            orientation="h",
            x=0,
            y=1.13,
            xanchor="left",
            yanchor="bottom",
            font=dict(color=TEXT),
        ),
    )
    figure.update_xaxes(
        range=[0, 1],
        tickformat=".0%",
        title_text="Score share",
        row=1,
        col=1,
    )
    figure.update_xaxes(
        range=[-1, 1],
        tickvals=[-1, -0.5, 0, 0.5, 1],
        title_text="Negative ← 0 → Positive",
        row=1,
        col=2,
    )
    figure.update_yaxes(autorange="reversed", row=1, col=1)
    figure.update_yaxes(showticklabels=False, row=1, col=2)
    return style_plotly_figure(figure)


def get_simulated_sentiment(df):
    """
    Simulates sentiment data. In a real project, you would replace this
    with an NLP model analyzing real-time news/social media.
    """
    sentiment = df['Daily Return'].apply(lambda x: np.clip(x * 10 + np.random.normal(0, 0.1), -1, 1))
    df['Sentiment Score'] = sentiment.rolling(window=7).mean().fillna(0)  
    return df


def show_sentiment_demo():
    """
    Shows VADER score components for two example headlines.
    """
    st.subheader("Headline Sentiment Breakdown")
    st.caption("Example headlines only; no live news feed is connected.")
    try:
        sid = _get_sentiment_analyzer()
    except RuntimeError as error:
        st.error(f"VADER sentiment analysis is unavailable: {error}")
        return

    headlines = [
        "Bitcoin hits new all-time high, huge gains for investors!",
        "Bitcoin plunged after a terrible crash, leaving investors worried and fearful.",
    ]
    scores = [sid.polarity_scores(headline) for headline in headlines]
    figure = _build_sentiment_example_figure(headlines, scores)
    st.plotly_chart(figure, width="stretch")


def show_sentiment_page(df):
    """
    Main function to display the sentiment page content.
    """
    st.header("Volatility & Sentiment Analysis")
    st.markdown("This section analyzes price fluctuations (volatility) and integrates NLP-based sentiment analysis.")
    st.subheader("Rolling 30-Day Volatility")
    volatility_fig = go.Figure(go.Scatter(
        x=df.index,
        y=df['Volatility'],
        mode="lines",
        name="30-day volatility",
        line=dict(color=AMBER, width=3),
        fill="tozeroy",
        fillcolor="rgba(255, 200, 87, 0.13)",
    ))
    volatility_fig.update_layout(
        template="plotly_dark",
        font=dict(color=TEXT),
        yaxis_title="Daily return volatility",
        xaxis_title="Date",
        height=360,
        margin=dict(l=12, r=12, t=16, b=12),
    )
    style_plotly_figure(volatility_fig)
    st.plotly_chart(volatility_fig, width="stretch")
    st.write(
        "Volatility measures the standard deviation of daily returns, indicating price stability. Higher values mean more risk and price fluctuation.")
    st.subheader("Simulated Sentiment Score vs. Price")
    st.write(
        "This chart plots the (simulated) daily market sentiment against the closing price. In a real-world application, this score would be generated by analyzing thousands of news articles and social media posts.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Close'],
            name="Close Price (INR)",
            line=dict(color=TEAL, width=3),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Sentiment Score'],
            name="Sentiment Score",
            line=dict(color=VIOLET, width=2.5),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        template="plotly_dark",
        font=dict(color=TEXT),
        legend=dict(
            orientation="h",
            x=0,
            y=1.14,
            xanchor="left",
            yanchor="bottom",
            font=dict(color=TEXT),
        ),
        height=430,
        margin=dict(l=18, r=36, t=58, b=24),
    )

    fig.update_xaxes(title_text="Date")

    fig.update_yaxes(
        title_text="<b>Close Price (INR)</b>",
        tickprefix="₹",
        tickformat=",.0f",
        secondary_y=False,
    )
    fig.update_yaxes(title_text="<b>Sentiment Score</b>", secondary_y=True)
    style_plotly_figure(fig)

    st.plotly_chart(fig, width="stretch")

    show_sentiment_demo()

    #viz 3
    st.subheader("Sentiment Word Cloud Example")
    st.write(
        "A word cloud visually represents the most frequent and important words from text data. This would be used on news headlines.")

    example_text = "Bitcoin Ethereum profit gain bull market rally moon buy safe investment secure great opportunity loss risk scam bubble crash bear market sell warning dangerous volatile"

    try:
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color=PLOT_BACKGROUND,
            colormap="plasma",
        ).generate(example_text)
        fig, ax = plt.subplots(facecolor=PLOT_BACKGROUND)
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error generating word cloud: {e}")
