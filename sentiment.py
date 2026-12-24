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
