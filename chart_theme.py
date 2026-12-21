import plotly.graph_objects as go


TEAL = "#39E0C5"
BLUE = "#8EADFF"
AMBER = "#FFC857"
GREEN = "#38D996"
CORAL = "#FF6B7A"
VIOLET = "#C99AF5"
TEXT = "#E8EEF2"
MUTED = "#BBC6CC"
GRID = "#38434A"
PLOT_BACKGROUND = "#171D21"

TEAL_FILL = "rgba(57, 224, 197, 0.14)"
BLUE_FILL = "rgba(142, 173, 255, 0.16)"
AMBER_FILL = "rgba(255, 200, 87, 0.14)"
VIOLET_FILL = "rgba(201, 154, 245, 0.14)"


def style_plotly_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        font=dict(color=TEXT),
        colorway=[TEAL, BLUE, AMBER, VIOLET, GREEN, CORAL],
        paper_bgcolor=PLOT_BACKGROUND,
        plot_bgcolor=PLOT_BACKGROUND,
        legend=dict(font=dict(color=TEXT)),
    )
    figure.update_xaxes(
        color=MUTED,
        gridcolor=GRID,
        linecolor=GRID,
        zerolinecolor=GRID,
        title_font=dict(color=TEXT),
    )
    figure.update_yaxes(
        color=MUTED,
        gridcolor=GRID,
        linecolor=GRID,
        zerolinecolor=GRID,
        title_font=dict(color=TEXT),
    )
    return figure
