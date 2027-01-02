"""Shared visual theme + component helpers for the ReviewSense Streamlit UI.

Inject :func:`inject_theme` at the top of every page so the custom CSS applies
consistently (Streamlit re-runs each page script independently, so the styles
must be injected per page). :func:`render_page_header`, :func:`render_kpi_card`,
:func:`panel_label`, :func:`sidebar_brand` and :func:`badge` keep the markup
consistent and safely escaped, while :func:`style_plotly_fig` keeps every Plotly
chart visually identical.
"""

from __future__ import annotations

import html
import io

import streamlit as st
from wordcloud import WordCloud

# --- Brand palette (single source of truth for UI + charts) ----------------
PALETTE = {
    "canvas": "#EEF2F7",
    "surface": "#FFFFFF",
    "ink": "#0F172A",
    "slate": "#475569",
    "muted": "#64748B",
    "faint": "#94A3B8",
    "border": "#E2E8F0",
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "indigo": "#4F46E5",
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
    "sidebar_from": "#0B1220",
    "sidebar_to": "#111C33",
    "glow": "#3B82F6",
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

# Typography — Plus Jakarta Sans for headings/KPIs, Inter for body copy.
FONT_HEAD = (
    "'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', "
    "Roboto, Helvetica, Arial, sans-serif"
)
FONT_BODY = (
    "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "Helvetica, Arial, sans-serif"
)
FONT_STACK = FONT_BODY

# Modern, high-contrast chart colorway shared by every Plotly figure.
CHART_COLORWAY = ["#10B981", "#64748B", "#EF4444", "#3B82F6", "#8B5CF6"]

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

/* --- Base canvas & typography ------------------------------------------ */
html, body, .stApp, [data-testid="stAppViewContainer"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }
.stApp { background: #EEF2F7; }
code, pre, kbd, samp { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }

footer, [data-testid="stFooter"] { display: none !important; }

/* Tighten the top header whitespace */
div[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

h1, h2, h3, h4, h5 {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: #0F172A;
    letter-spacing: -0.02em;
    font-weight: 700;
}
h1 { font-weight: 800; }
h2 { font-weight: 800; }
h3 { font-size: 1.15rem; }

/* Subtle section dividers */
div[data-testid="stDivider"] { margin: 0.75rem 0; }
div[data-testid="stDivider"] hr { border-color: #E2E8F0; background: #E2E8F0; }

/* --- Legacy st.metric (kept consistent with the KPI cards) -------------- */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 0.85rem 1rem 0.7rem 1rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
}
div[data-testid="stMetricLabel"] p {
    color: #64748B; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.7rem;
}
div[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 800; color: #0F172A; letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums; font-size: 1.72rem; line-height: 1.15;
    overflow-wrap: anywhere; white-space: normal; text-overflow: clip;
}
div[data-testid="stMetricDelta"] {
    font-weight: 700; font-size: 0.78rem; font-variant-numeric: tabular-nums;
    background: #F1F5F9; border: 1px solid #E2E8F0; border-radius: 999px;
    padding: 0.02rem 0.5rem; width: fit-content; margin-top: 0.15rem;
}

/* --- Elevated panel cards (targeted via st.container key=) -------------- */
/* Elevated panels: `st.container(key="rs-panel-…")`. Streamlit 1.58 applies a
   `st-key-<key>` class to the `stVerticalBlock` node it already renders, while
   other versions expose a dedicated border-wrapper testid, so both are matched. */
div[data-testid="stVerticalBlock"][class*="st-key-rs-panel-"],
div[data-testid="stVerticalBlockBorderWrapper"][class*="st-key-rs-panel-"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    padding: 1.1rem 1.25rem 1.25rem 1.25rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
    transition: box-shadow 0.18s ease, border-color 0.18s ease;
}
div[data-testid="stVerticalBlock"][class*="st-key-rs-panel-"]:hover,
div[data-testid="stVerticalBlockBorderWrapper"][class*="st-key-rs-panel-"]:hover {
    border-color: #CBD5E1;
    box-shadow: 0 18px 38px -22px rgba(15, 23, 42, 0.40);
}
.rs-panel-label {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.72rem; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.09em; color: #64748B; margin: 0 0 0.6rem 0;
}

/* --- Rounded containers / expanders / forms ---------------------------- */
div[data-testid="stExpander"] {
    border: 1px solid #E2E8F0; border-radius: 14px; overflow: hidden;
    background: #FFFFFF; box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
}
div[data-testid="stExpander"] summary { font-weight: 600; color: #0F172A; }
div[data-testid="stForm"] {
    border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.1rem 1.2rem;
    background: #FFFFFF; box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border-radius: 14px; overflow: hidden; border: 1px solid #E2E8F0;
    background: #FFFFFF;
}

/* --- Buttons (gradient primary) ---------------------------------------- */
button[data-testid^="baseButton"] {
    border-radius: 10px; font-weight: 650;
    transition: transform 0.14s ease, box-shadow 0.16s ease, filter 0.16s ease;
}
button[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
    border: none !important; color: #FFFFFF !important;
    box-shadow: 0 8px 20px -12px rgba(79, 70, 229, 0.85);
}
button[data-testid="baseButton-primary"]:hover {
    background: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 14px 28px -12px rgba(79, 70, 229, 0.95);
}
button[data-testid="baseButton-primary"] * { color: #FFFFFF !important; }
button[data-testid="baseButton-secondary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 22px -14px rgba(15, 23, 42, 0.55);
}

/* --- Pill tabs --------------------------------------------------------- */
div[data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: none !important; background: transparent; }
button[data-baseweb="tab"] {
    border-radius: 999px; padding: 0.4rem 0.95rem; background: #F1F5F9; color: #475569;
    font-weight: 650; border: none !important;
    transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}
button[data-baseweb="tab"]:hover { background: #E2E8F0; color: #1D4ED8; }
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%); color: #FFFFFF !important;
    box-shadow: 0 8px 20px -12px rgba(79, 70, 229, 0.85);
}
button[data-baseweb="tab"][aria-selected="true"] * { color: #FFFFFF !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none !important; }
div[data-baseweb="tab-panel"] { padding-top: 0.6rem; }

/* --- Sleek dark executive sidebar -------------------------------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1220 0%, #111C33 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.9rem; }

/* Every sidebar text element stays light — never dark-on-dark. */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: #E2E8F0 !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(148, 163, 184, 0.16); background: rgba(148, 163, 184, 0.16); }

/* Sidebar surfaces become translucent dark cards. */
section[data-testid="stSidebar"] div[data-testid="stExpander"],
section[data-testid="stSidebar"] div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: none;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary,
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary * { color: #E2E8F0; }

/* Sidebar inputs: translucent dark fields with light values. */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.07) !important;
    border-color: rgba(148, 163, 184, 0.24) !important;
    color: #F8FAFC !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] * { color: #F8FAFC !important; }
section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder { color: #94A3B8 !important; }

/* Sidebar alerts keep dark text on their light surfaces. */
section[data-testid="stSidebar"] [data-testid="stAlert"],
section[data-testid="stSidebar"] [data-testid="stAlert"] * { color: #0F172A !important; }

section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    color: #F8FAFC !important;
}

/* Sidebar navigation links as rounded pills with a glowing active state. */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] { padding-top: 0.35rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
    border-radius: 12px; padding: 0.45rem 0.6rem; color: #CBD5E1 !important; font-weight: 600;
    transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a * { color: inherit !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
    background: rgba(59, 130, 246, 0.16); color: #FFFFFF !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.34) 0%, rgba(79, 70, 229, 0.30) 100%);
    color: #FFFFFF !important;
    box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.55), 0 10px 24px -14px rgba(59, 130, 246, 0.95);
}

/* --- Custom building blocks ------------------------------------------- */
.rs-brand {
    display: flex; align-items: center; gap: 0.7rem;
    padding: 0.75rem 0.8rem; border-radius: 16px;
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.30) 0%, rgba(37, 99, 235, 0.16) 100%);
    border: 1px solid rgba(129, 140, 248, 0.35);
    box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.12), 0 14px 30px -18px rgba(59, 130, 246, 0.85);
}
.rs-brand-mark {
    display: flex; align-items: center; justify-content: center;
    width: 2.3rem; height: 2.3rem; border-radius: 12px; font-size: 1.15rem; line-height: 1;
    background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%);
    box-shadow: 0 8px 20px -8px rgba(79, 70, 229, 0.9);
}
.rs-brand-name {
    color: #FFFFFF; font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 800; font-size: 1.05rem; letter-spacing: -0.02em; line-height: 1.15;
}
.rs-brand-sub { color: #93C5FD; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.02em; }

/* --- Sidebar signed-in user card -------------------------------------- */
section[data-testid="stSidebar"] .rs-user-card {
    display: flex; flex-direction: column; gap: 0.1rem;
    padding: 0.7rem 0.8rem; border-radius: 14px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(148, 163, 184, 0.20);
}
section[data-testid="stSidebar"] .rs-user-name {
    color: #FFFFFF !important; font-weight: 700; font-size: 0.95rem; line-height: 1.2;
}
section[data-testid="stSidebar"] .rs-user-email {
    color: #94A3B8 !important; font-size: 0.72rem; word-break: break-all;
}
section[data-testid="stSidebar"] .rs-user-role { margin-top: 0.35rem; }

/* --- Gradient hero / page header -------------------------------------- */
.rs-ph {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    flex-wrap: wrap;
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 45%, #1D4ED8 100%);
    border-radius: 18px;
    padding: 1.7rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 24px 48px -28px rgba(15, 23, 42, 0.85);
}
.rs-ph::after {
    content: "";
    position: absolute;
    top: -70%; right: -6%;
    width: 420px; height: 420px;
    background: radial-gradient(circle, rgba(59, 130, 246, 0.55) 0%, rgba(59, 130, 246, 0) 65%);
    pointer-events: none;
}
.rs-ph-body { position: relative; z-index: 1; max-width: 62ch; }
.rs-ph-eyebrow {
    color: #93C5FD; font-size: 0.7rem; font-weight: 800;
    letter-spacing: 0.16em; text-transform: uppercase; margin: 0 0 0.45rem 0;
}
.rs-ph h1 {
    color: #FFFFFF; font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.95rem; font-weight: 800; letter-spacing: -0.03em; margin: 0 0 0.45rem 0; line-height: 1.15;
}
.rs-ph .rs-ph-sub { color: #BFDBFE; margin: 0; font-size: 0.97rem; line-height: 1.5; }
.rs-ph-badges { position: relative; z-index: 1; display: flex; gap: 0.45rem; flex-wrap: wrap; }
.rs-ph-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(191, 219, 254, 0.30);
    color: #E0E7FF; padding: 0.28rem 0.75rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.03em; white-space: nowrap;
}

/* --- Custom SaaS KPI cards -------------------------------------------- */
.rs-kpi {
    position: relative;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.05rem 1.1rem 1.1rem 1.1rem;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
    min-height: 8.2rem;
    overflow: hidden;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.rs-kpi:hover {
    transform: translateY(-2px);
    border-color: #CBD5E1;
    box-shadow: 0 16px 34px -20px rgba(15, 23, 42, 0.42);
}
.rs-kpi-bar {
    position: absolute; top: 0; left: 0; right: 0; height: 4px;
    background: var(--rs-accent, #2563EB);
}
.rs-kpi-top { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.6rem; }
.rs-kpi-icon {
    display: flex; align-items: center; justify-content: center;
    width: 1.95rem; height: 1.95rem; border-radius: 11px; font-size: 1rem; line-height: 1;
    background: var(--rs-accent-soft, rgba(37, 99, 235, 0.12));
}
.rs-kpi-label {
    color: #64748B; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; font-size: 0.68rem; line-height: 1.3;
}
.rs-kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 2rem; font-weight: 800; color: #0F172A;
    letter-spacing: -0.03em; font-variant-numeric: tabular-nums; line-height: 1.1;
    overflow-wrap: anywhere;
}
.rs-kpi-delta {
    display: inline-block; margin-top: 0.55rem; padding: 0.16rem 0.6rem;
    border-radius: 999px; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.01em;
}
.rs-kpi-delta--positive { background: #DCFCE7; color: #166534; }
.rs-kpi-delta--negative { background: #FEE2E2; color: #991B1B; }
.rs-kpi-delta--warn     { background: #FEF3C7; color: #92400E; }
.rs-kpi-delta--info     { background: #DBEAFE; color: #1D4ED8; }
.rs-kpi-delta--neutral  { background: #F1F5F9; color: #334155; }

.rs-badge {
    display: inline-block; padding: 0.15rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700;
    background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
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


def _rgba(hex_color: str, alpha: float) -> str:
    """Convert a hex colour to an ``rgba()`` string (for soft tints)."""
    value = hex_color.lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str = "",
    badges: list[str] | None = None,
) -> None:
    """Render the navy-to-indigo gradient hero header with status pills."""
    badge_html = "".join(
        f'<span class="rs-ph-badge">{html.escape(str(b))}</span>' for b in (badges or [])
    )
    badges_block = f'<div class="rs-ph-badges">{badge_html}</div>' if badge_html else ""
    st.markdown(
        f'<div class="rs-ph">'
        f'<div class="rs-ph-body">'
        f'<p class="rs-ph-eyebrow">{html.escape(eyebrow)}</p>'
        f"<h1>{html.escape(title)}</h1>"
        f'<p class="rs-ph-sub">{html.escape(subtitle)}</p>'
        f"</div>"
        f"{badges_block}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    accent_color: str | None = None,
    icon: str = "📊",
    delta_kind: str = "neutral",
) -> None:
    """Render one elevated SaaS KPI card (accent bar, tinted icon, bold numeral, delta pill)."""
    accent = accent_color or PALETTE["primary"]
    delta_html = (
        f'<span class="rs-kpi-delta rs-kpi-delta--{delta_kind}">{html.escape(str(delta))}</span>'
        if delta
        else ""
    )
    st.markdown(
        f'<div class="rs-kpi" style="--rs-accent:{accent};--rs-accent-soft:{_rgba(accent, 0.12)};">'
        f'<span class="rs-kpi-bar"></span>'
        f'<div class="rs-kpi-top">'
        f'<span class="rs-kpi-icon">{html.escape(icon)}</span>'
        f'<span class="rs-kpi-label">{html.escape(label)}</span>'
        f"</div>"
        f'<div class="rs-kpi-value">{html.escape(str(value))}</div>'
        f"{delta_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def panel_label(text: str) -> None:
    """Render a subtle uppercase micro-label for a chart/table panel."""
    st.markdown(f'<p class="rs-panel-label">{html.escape(text)}</p>', unsafe_allow_html=True)


def sidebar_brand(title: str, subtitle: str) -> None:
    """Render the glowing brand logo block at the top of the sidebar."""
    st.sidebar.markdown(
        f'<div class="rs-brand">'
        f'<div class="rs-brand-mark">📊</div>'
        f"<div>"
        f'<div class="rs-brand-name">{html.escape(title)}</div>'
        f'<div class="rs-brand-sub">{html.escape(subtitle)}</div>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def badge(label: str, kind: str = "info") -> str:
    """Return a crisp pill badge as an HTML string (``kind`` = positive/neutral/negative/warn/info)."""
    return f'<span class="rs-badge rs-badge--{kind}">{html.escape(label)}</span>'


def wordcloud_png_bytes(
    corpus: str,
    *,
    colormap: str,
    stopwords: frozenset[str] | set[str] | None = None,
    width: int = 1000,
    height: int = 420,
    max_words: int = 120,
) -> bytes:
    """Render ``corpus`` into an in-memory PNG and return the raw bytes.

    The image is drawn with :meth:`WordCloud.to_image` and encoded by Pillow
    straight into an :class:`io.BytesIO` buffer, so :func:`streamlit.image`
    always receives fresh, self-contained PNG bytes — never a numpy array, a
    stale file path or an already-closed buffer. ``ValueError`` is raised when
    the payload is empty or does not carry the PNG signature.
    """
    cloud = WordCloud(
        width=width,
        height=height,
        background_color="white",
        colormap=colormap,
        max_words=max_words,
        stopwords=stopwords or frozenset(),
        prefer_horizontal=0.95,
        collocations=False,
        random_state=42,
    ).generate(corpus)

    buffer = io.BytesIO()
    cloud.to_image().save(buffer, format="PNG")
    buffer.seek(0)
    png_bytes = buffer.getvalue()
    if not png_bytes or not png_bytes.startswith(b"\x89PNG"):
        raise ValueError("Word cloud PNG encoding failed: missing PNG signature.")
    return png_bytes


def style_plotly_fig(
    fig,
    *,
    height: int | None = None,
    horizontal: bool = False,
    showlegend: bool = True,
    grid: bool = True,
):
    """Apply the shared ReviewSense look to a Plotly figure and return it.

    Modern colorway, transparent background, Inter/system font, subtle dashed
    gridlines, a top-aligned horizontal legend, soft hover tooltips, and
    auto-margined axes so no label ever truncates.
    """
    line = {"linecolor": PALETTE["border"], "ticks": "outside", "tickcolor": PALETTE["border"]}
    gridlines = {
        "showgrid": True,
        "gridcolor": "#E9EEF5",
        "gridwidth": 1,
        "griddash": "dash",
        "zeroline": False,
    }
    plain = {"showgrid": False, "zeroline": False}

    fig.update_layout(
        template="plotly_white",
        colorway=CHART_COLORWAY,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_BODY, "size": 13, "color": PALETTE["slate"]},
        margin={"t": 56, "b": 34, "l": 16, "r": 28},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 12, "color": PALETTE["slate"]},
        },
        showlegend=showlegend,
        hoverlabel={
            "font": {"family": FONT_BODY, "size": 12, "color": PALETTE["ink"]},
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
