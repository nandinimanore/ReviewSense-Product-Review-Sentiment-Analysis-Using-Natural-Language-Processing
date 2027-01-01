"""Shared visual theme + small styling helpers for the ReviewSense Streamlit UI.

Import :func:`inject_theme` at the top of every page so the custom CSS applies
consistently (Streamlit re-runs each page script independently, so the styles
must be injected per page). :func:`hero` and :func:`badge` keep the markup
consistent and safely escaped.
"""

from __future__ import annotations

import html

import streamlit as st

# Brand palette shared across cards, badges, and charts.
PALETTE = {
    "ink": "#0F172A",
    "slate": "#475569",
    "border": "#E2E8F0",
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "positive": "#10B981",
    "neutral": "#64748B",
    "negative": "#EF4444",
}

THEME_CSS = """
<style>
/* --- KPI metric cards -------------------------------------------------- */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.9rem 1.05rem 0.7rem 1.05rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}
div[data-testid="stMetric"]:hover {
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.10);
    transform: translateY(-1px);
}
div[data-testid="stMetricValue"] {
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.01em;
}
div[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    font-size: 0.72rem;
}

/* --- Rounded containers / expanders / forms ---------------------------- */
div[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}
div[data-testid="stForm"] {
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.1rem;
    background: #FFFFFF;
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}

/* --- Buttons ----------------------------------------------------------- */
div.stButton > button, div.stDownloadButton > button, button[kind="primary"] {
    border-radius: 10px;
    font-weight: 600;
}

/* --- Sidebar branding -------------------------------------------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F8FAFC 0%, #EEF2F7 100%);
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] h3 {
    letter-spacing: -0.01em;
}

/* --- Custom building blocks ------------------------------------------- */
.rs-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
    color: #F8FAFC;
    padding: 2rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.14);
}
.rs-hero h1 { color: #FFFFFF; margin: 0 0 0.4rem 0; font-size: 2.05rem; font-weight: 800; }
.rs-hero p { color: #DBEAFE; margin: 0; font-size: 1.02rem; line-height: 1.5; }
.rs-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    height: 100%;
    transition: box-shadow 0.15s ease, transform 0.15s ease;
}
.rs-card:hover {
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.10);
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


def badge(label: str, kind: str = "info") -> str:
    """Return a crisp pill badge as an HTML string (``kind`` = positive/neutral/negative/warn/info)."""
    return f'<span class="rs-badge rs-badge--{kind}">{html.escape(label)}</span>'
