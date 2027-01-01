"""Shared visual theme + small styling helpers for the ReviewSense Streamlit UI.

Import :func:`inject_theme` at the top of every page so the custom CSS applies
consistently (Streamlit re-runs each page script independently, so the styles
must be injected per page). :func:`hero`, :func:`page_header`, :func:`badge`,
and :func:`sidebar_brand` keep the markup consistent and safely escaped, while
:func:`style_plotly_fig` keeps every Plotly chart visually identical.
"""

from __future__ import annotations

import html

import streamlit as st

# --- Brand palette (single source of truth for UI + charts) ----------------
PALETTE = {
    "canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "ink": "#0F172A",
    "slate": "#475569",
    "muted": "#64748B",
    "faint": "#94A3B8",
    "border": "#E2E8F0",
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "primary_soft": "#EFF6FF",
    "positive": "#16A34A",
    "positive_soft": "#DCFCE7",
    "neutral": "#64748B",
    "neutral_soft": "#F1F5F9",
    "negative": "#DC2626",
    "negative_soft": "#FEE2E2",
    "warn": "#D97706",
    "warn_soft": "#FEF3C7",
    "compare_b": "#F59E0B",
}

# Canonical sentiment colours used EVERYWHERE (KPIs, badges, charts, highlights).
SENTIMENT_COLORS = {
    "positive": PALETTE["positive"],
    "neutral": PALETTE["neutral"],
    "negative": PALETTE["negative"],
}

# (soft background, dark foreground) pairs for sentiment pills/callouts.
SENTIMENT_BADGES = {
    "positive": (PALETTE["positive_soft"], "#166534"),
    "neutral": (PALETTE["neutral_soft"], "#334155"),
    "negative": (PALETTE["negative_soft"], "#991B1B"),
}

# System-first sans stack so charts + UI match even without the web font.
FONT_STACK = (
    "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "Helvetica, Arial, sans-serif"
)

THEME_CSS = """
<style>
/* --- Base canvas & typography ------------------------------------------ */
html, body, .stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }
.stApp { background: #F8FAFC; }
code, pre, kbd, samp { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }

/* Tighter, executive-dashboard spacing — reduces vertical bloat */
div[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 2.1rem;
    padding-bottom: 3rem;
    max-width: 1300px;
}

/* Headings */
h1, h2, h3, h4, h5 { color: #0F172A; letter-spacing: -0.02em; font-weight: 700; }
h1 { font-weight: 800; }
h2 { font-weight: 800; }
h3 { font-size: 1.18rem; }

/* Subtle section dividers */
div[data-testid="stDivider"] { margin: 0.65rem 0; }
div[data-testid="stDivider"] hr { border-color: #E2E8F0; background: #E2E8F0; }

/* --- KPI metric cards -------------------------------------------------- */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.85rem 1rem 0.7rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 22px -16px rgba(15, 23, 42, 0.30);
    transition: box-shadow 0.16s ease, transform 0.16s ease, border-color 0.16s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: #CBD5E1;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 14px 26px -16px rgba(15, 23, 42, 0.38);
    transform: translateY(-2px);
}
div[data-testid="stMetricLabel"] p {
    color: #64748B;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.7rem;
}
div[data-testid="stMetricValue"] {
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    font-size: 1.72rem;
    line-height: 1.15;
    overflow-wrap: anywhere;
    white-space: normal;
    text-overflow: clip;
}
div[data-testid="stMetricDelta"] {
    font-weight: 700;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.02rem 0.5rem;
    width: fit-content;
    margin-top: 0.15rem;
}

/* --- Rounded containers / expanders / forms ---------------------------- */
div[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
    background: #FFFFFF;
}
div[data-testid="stExpander"] summary { font-weight: 600; color: #0F172A; }
div[data-testid="stForm"] {
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.1rem 1.2rem;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}

/* --- Buttons ----------------------------------------------------------- */
button[data-testid^="baseButton"] {
    border-radius: 10px;
    font-weight: 650;
    transition: transform 0.12s ease, box-shadow 0.16s ease, background 0.16s ease, border-color 0.16s ease;
}
button[data-testid^="baseButton"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 20px -12px rgba(37, 99, 235, 0.65);
}
button[data-testid="baseButton-primary"] {
    background: #2563EB;
    border-color: #2563EB;
}
button[data-testid="baseButton-primary"]:hover {
    background: #1D4ED8;
    border-color: #1D4ED8;
}

/* --- Tabs (crisp underline highlight) ---------------------------------- */
div[data-baseweb="tab-list"] {
    gap: 0.15rem;
    border-bottom: 1px solid #E2E8F0;
}
button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    font-weight: 650;
    color: #64748B;
    padding: 0.45rem 0.65rem;
    transition: color 0.14s ease, background 0.14s ease;
}
button[data-baseweb="tab"]:hover { color: #2563EB; background: #F8FAFC; }
button[data-baseweb="tab"][aria-selected="true"] { color: #2563EB; }
div[data-baseweb="tab-highlight"] { background-color: #2563EB; }
div[data-baseweb="tab-border"] { background-color: #E2E8F0; }

/* --- Sidebar ----------------------------------------------------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 1.1rem;
}
section[data-testid="stSidebar"] h3 { letter-spacing: -0.01em; }

/* --- Custom building blocks ------------------------------------------- */
.rs-logo {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.7rem 0.75rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 70%, #2563EB 100%);
    box-shadow: 0 10px 24px -16px rgba(15, 23, 42, 0.85);
}
.rs-logo-mark {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 2.05rem;
    height: 2.05rem;
    border-radius: 11px;
    background: rgba(255, 255, 255, 0.16);
    font-size: 1.1rem;
    line-height: 1;
}
.rs-logo-title { color: #FFFFFF; font-weight: 800; font-size: 1.02rem; letter-spacing: -0.02em; }
.rs-logo-sub { color: #BFDBFE; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.02em; }

.rs-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
    color: #F8FAFC;
    padding: 2rem 2.2rem;
    border-radius: 18px;
    margin-bottom: 1.4rem;
    box-shadow: 0 18px 40px -26px rgba(15, 23, 42, 0.75);
}
.rs-hero h1 { color: #FFFFFF; margin: 0 0 0.4rem 0; font-size: 2.05rem; font-weight: 800; letter-spacing: -0.03em; }
.rs-hero p { color: #DBEAFE; margin: 0; font-size: 1.02rem; line-height: 1.5; }

.rs-pagehead {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    padding: 0.15rem 0 0.9rem 0;
    margin-bottom: 1.05rem;
    border-bottom: 1px solid #E2E8F0;
}
.rs-pagehead-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 2.7rem;
    height: 2.7rem;
    border-radius: 13px;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    font-size: 1.35rem;
    line-height: 1;
    flex: 0 0 auto;
}
.rs-pagehead h1 { font-size: 1.5rem; margin: 0; line-height: 1.2; }
.rs-pagehead p { margin: 0.15rem 0 0 0; color: #64748B; font-size: 0.92rem; line-height: 1.35; }

.rs-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 22px -18px rgba(15, 23, 42, 0.35);
    height: 100%;
    transition: box-shadow 0.16s ease, transform 0.16s ease, border-color 0.16s ease;
}
.rs-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 14px 30px -18px rgba(15, 23, 42, 0.42);
    transform: translateY(-2px);
}
.rs-card h4 { margin: 0 0 0.35rem 0; color: #0F172A; font-size: 1rem; }
.rs-card p { margin: 0; color: #475569; font-size: 0.9rem; line-height: 1.45; }

.rs-badge {
    display: inline-block;
    padding: 0.15rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
}
.rs-badge--positive { background: #DCFCE7; color: #166534; border-color: #BBF7D0; }
.rs-badge--neutral  { background: #F1F5F9; color: #334155; border-color: #E2E8F0; }
.rs-badge--negative { background: #FEE2E2; color: #991B1B; border-color: #FECACA; }
.rs-badge--warn     { background: #FEF3C7; color: #92400E; border-color: #FDE68A; }
</style>
"""


def get_css() -> str:
    """Return the global CSS string (useful for tests)."""
    return THEME_CSS


def inject_theme() -> None:
    """Inject the ReviewSense custom CSS into the current Streamlit page."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle_html: str) -> None:
    """Render the gradient hero banner with a safely escaped title."""
    st.markdown(
        f'<div class="rs-hero"><h1>{html.escape(title)}</h1><p>{subtitle_html}</p></div>',
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle_html: str = "") -> None:
    """Render a compact branded page header (icon + title + one-line subtitle)."""
    st.markdown(
        f'<div class="rs-pagehead">'
        f'<div class="rs-pagehead-icon">{html.escape(icon)}</div>'
        f"<div><h1>{html.escape(title)}</h1><p>{subtitle_html}</p></div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def sidebar_brand(title: str, subtitle: str) -> None:
    """Render the crisp sidebar app badge/logo block in the sidebar."""
    st.sidebar.markdown(
        f'<div class="rs-logo">'
        f'<div class="rs-logo-mark">📊</div>'
        f'<div><div class="rs-logo-title">{html.escape(title)}</div>'
        f'<div class="rs-logo-sub">{html.escape(subtitle)}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def badge(label: str, kind: str = "info") -> str:
    """Return a crisp pill badge as an HTML string (``kind`` = positive/neutral/negative/warn/info)."""
    return f'<span class="rs-badge rs-badge--{kind}">{html.escape(label)}</span>'


def style_plotly_fig(
    fig,
    *,
    height: int | None = None,
    horizontal: bool = False,
    showlegend: bool = True,
    grid: bool = True,
):
    """Apply the shared ReviewSense look to a Plotly figure and return it.

    Transparent background, Inter/system sans font, subtle ``#E2E8F0`` gridlines,
    a top-aligned horizontal legend, and generous margins so no label truncates.
    """
    line = {"linecolor": PALETTE["border"], "ticks": "outside", "tickcolor": PALETTE["border"]}
    gridlines = {"showgrid": True, "gridcolor": PALETTE["border"], "gridwidth": 1, "zeroline": False}
    plain = {"showgrid": False, "zeroline": False}

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_STACK, "size": 13, "color": PALETTE["slate"]},
        margin={"t": 54, "b": 30, "l": 16, "r": 26},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
        },
        showlegend=showlegend,
        hoverlabel={
            "font": {"family": FONT_STACK, "size": 12},
            "bgcolor": "#FFFFFF",
            "bordercolor": PALETTE["border"],
        },
    )

    # Value axis gets the gridlines; category axis stays clean but auto-margined.
    value_grid = gridlines if grid else plain
    if horizontal:
        fig.update_xaxes(**value_grid, automargin=True, **line)
        fig.update_yaxes(**plain, automargin=True, ticks="")
    else:
        fig.update_yaxes(**value_grid, automargin=True, **line)
        fig.update_xaxes(**plain, automargin=True)

    if height is not None:
        fig.update_layout(height=height)
    return fig
