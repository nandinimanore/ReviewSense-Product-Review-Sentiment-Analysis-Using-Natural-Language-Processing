"""Page 1 — Overview Dashboard (KPIs, Donut, Trend Line, Aspect Bars)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aspect_service import summarize_aspects  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db import init_db, list_products, query_reviews_df, seed_demo_data  # noqa: E402
from src.insight_service import (  # noqa: E402
    build_aspect_cooccurrence,
    compute_network_layout,
    compute_root_cause,
)
from src.ml_service import load_metadata  # noqa: E402
from src.report_service import generate_executive_pdf  # noqa: E402
from src.text_cleaning import clean_text  # noqa: E402
from src.ui_theme import (  # noqa: E402
    PALETTE,
    SENTIMENT_COLORS,
    inject_theme,
    panel_label,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
    wordcloud_png_bytes,
)

st.set_page_config(page_title="Overview Dashboard — ReviewSense", page_icon="📈", layout="wide")
inject_theme()


@st.cache_data(show_spinner="Building executive PDF report…")
def _build_executive_pdf(
    workspace_name: str,
    model_version: str,
    macro_f1: float,
    _df: pd.DataFrame,
) -> bytes:
    """Cache the generated PDF so widget re-runs do not rebuild it every time."""
    return generate_executive_pdf(
        workspace_name,
        _df,
        model_version=model_version,
        macro_f1=macro_f1,
    )


# Common English + e-commerce boilerplate words filtered out of the word clouds.
_WORDCLOUD_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for",
        "with", "as", "by", "from", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "have", "has", "had", "i", "me", "my", "we", "our",
        "you", "your", "he", "she", "it", "its", "they", "them", "their", "this", "that",
        "these", "those", "so", "than", "then", "too", "very", "just", "also", "not",
        "no", "all", "any", "some", "more", "most", "much", "many", "out", "up", "down",
        "over", "again", "only", "own", "same", "such", "can", "will", "would", "could",
        "should", "may", "might", "must", "one", "two", "get", "got", "really", "even",
        "product", "amazon", "review", "item", "buy", "bought", "purchase", "purchased",
        "use", "used", "using", "br", "nbsp", "quot", "amp",
    }
)

_WORDCLOUD_COLORMAPS = {
    "positive": "Greens",
    "neutral": "Blues",
    "negative": "Reds",
    "all": "viridis",
}

init_db()
seed_demo_data()

render_page_header(
    "Analytics",
    "Overview Dashboard",
    "Executive sentiment pulse across ratings, trends, mismatches, and product aspects.",
    badges=["LIVE NLP", "LogReg v1", "0.7583 F1"],
)

products = list_products()
if not products:
    st.warning("No product workspaces found. Visit Home to create one.")
    st.stop()

options = {p["id"]: f"{p['name']} ({p['review_count']:,} reviews)" for p in products}
ids = list(options.keys())
default_id = st.session_state.get("active_product_id")
if default_id not in options:
    default_id = ids[0]

col_ws, col_gran = st.columns([2.2, 1.0])
with col_ws:
    selected_id = st.selectbox(
        "Workspace",
        options=ids,
        index=ids.index(default_id),
        format_func=lambda pid: options[pid],
    )
    st.session_state["active_product_id"] = selected_id
with col_gran:
    granularity = st.radio(
        "Trend Granularity",
        options=["Monthly", "Weekly"],
        horizontal=True,
    )

df = query_reviews_df(product_id=selected_id, limit=25_000)
if df.empty:
    st.info("This workspace has no analyzed reviews yet. Upload a CSV on **Analyze Reviews**.")
    st.stop()

total = len(df)
sent_counts = df["sentiment_label"].value_counts()
pos_pct = (sent_counts.get("positive", 0) / total) * 100.0
neu_pct = (sent_counts.get("neutral", 0) / total) * 100.0
neg_pct = (sent_counts.get("negative", 0) / total) * 100.0
rated = df["star_rating"].dropna()
avg_rating = float(rated.mean()) if not rated.empty else None
mismatch_count = int(df["is_mismatch"].sum())

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card("Total Reviews", f"{total:,}", icon="📝", accent_color=PALETTE["primary"])
with k2:
    render_kpi_card(
        "Positive",
        f"{pos_pct:.1f}%",
        delta=f"{int(sent_counts.get('positive', 0)):,}",
        accent_color=SENTIMENT_COLORS["positive"],
        icon="👍",
        delta_kind="positive",
    )
with k3:
    render_kpi_card(
        "Neutral",
        f"{neu_pct:.1f}%",
        delta=f"{int(sent_counts.get('neutral', 0)):,}",
        accent_color=SENTIMENT_COLORS["neutral"],
        icon="😐",
        delta_kind="neutral",
    )
with k4:
    render_kpi_card(
        "Negative",
        f"{neg_pct:.1f}%",
        delta=f"{int(sent_counts.get('negative', 0)):,}",
        accent_color=SENTIMENT_COLORS["negative"],
        icon="👎",
        delta_kind="negative",
    )
with k5:
    render_kpi_card(
        "Avg Star Rating",
        f"{avg_rating:.2f} / 5" if avg_rating is not None else "N/A",
        accent_color=PALETTE["warn"],
        icon="⭐",
    )
with k6:
    render_kpi_card(
        "Mismatch Alerts",
        f"{mismatch_count:,}",
        delta=f"{(mismatch_count / total) * 100:.1f}%",
        accent_color=PALETTE["negative"],
        icon="⚠️",
        delta_kind="warn",
    )

st.divider()

chart_left, chart_right = st.columns([1.0, 1.8], gap="large")
with chart_left.container(key="rs-panel-sentiment-dist"):
    panel_label("Sentiment Distribution")
    donut_df = pd.DataFrame(
        {
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Count": [
                int(sent_counts.get("positive", 0)),
                int(sent_counts.get("neutral", 0)),
                int(sent_counts.get("negative", 0)),
            ],
            "Color": [
                SENTIMENT_COLORS["positive"],
                SENTIMENT_COLORS["neutral"],
                SENTIMENT_COLORS["negative"],
            ],
        }
    )
    fig_donut = go.Figure(
        data=[
            go.Pie(
                labels=donut_df["Sentiment"],
                values=donut_df["Count"],
                hole=0.58,
                marker={"colors": donut_df["Color"], "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig_donut.update_layout(
        annotations=[
            {
                "text": f"<b>{total:,}</b><br>Reviews",
                "showarrow": False,
                "font": {"size": 17, "color": "#0F172A"},
            }
        ],
    )
    st.plotly_chart(style_plotly_fig(fig_donut, height=360), width="stretch")

with chart_right.container(key="rs-panel-trend"):
    panel_label(f"{granularity} Sentiment Trend")
    dated = df.dropna(subset=["review_date"]).copy()
    if dated.empty:
        st.info("No timestamps available in this workspace to plot trends.")
    else:
        dated["review_date"] = pd.to_datetime(dated["review_date"], errors="coerce")
        dated = dated.dropna(subset=["review_date"])
        dated["period"] = dated["review_date"].dt.to_period("M" if granularity == "Monthly" else "W").dt.start_time
        trend = (
            dated.groupby(["period", "sentiment_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        fig_trend = px.line(
            trend,
            x="period",
            y="count",
            color="sentiment_label",
            color_discrete_map=SENTIMENT_COLORS,
            markers=True,
            labels={"period": "Period", "count": "Reviews", "sentiment_label": "Sentiment"},
        )
        fig_trend.update_layout(hovermode="x unified")
        st.plotly_chart(style_plotly_fig(fig_trend, height=360), width="stretch")

st.divider()

with st.container(key="rs-panel-aspect"):
    panel_label("Aspect-Level Sentiment Breakdown")
    aspect_df = summarize_aspects(
        zip(df["aspects"].tolist(), df["sentiment_label"].tolist(), strict=True)
    )
    if aspect_df.empty:
        st.info("No configured product/food aspects matched in this workspace.")
    else:
        top_n = aspect_df.head(10).sort_values("total", ascending=True)
        fig_asp = go.Figure()
        fig_asp.add_trace(
            go.Bar(
                y=top_n["aspect"],
                x=top_n["positive"],
                name="Positive",
                orientation="h",
                marker_color=SENTIMENT_COLORS["positive"],
            )
        )
        fig_asp.add_trace(
            go.Bar(
                y=top_n["aspect"],
                x=top_n["neutral"],
                name="Neutral",
                orientation="h",
                marker_color=SENTIMENT_COLORS["neutral"],
            )
        )
        fig_asp.add_trace(
            go.Bar(
                y=top_n["aspect"],
                x=top_n["negative"],
                name="Negative",
                orientation="h",
                marker_color=SENTIMENT_COLORS["negative"],
            )
        )
        fig_asp.update_layout(barmode="stack", xaxis_title="Mentions", yaxis_title="")
        st.plotly_chart(
            style_plotly_fig(fig_asp, height=max(320, 42 * len(top_n)), horizontal=True),
            width="stretch",
        )

        with st.expander("View Aspect Metrics Table"):
            st.dataframe(
                aspect_df[
                    ["aspect", "total", "positive", "neutral", "negative", "positive_pct", "negative_pct"]
                ],
                width="stretch",
                hide_index=True,
            )

st.divider()
st.subheader("🧭 Sentiment Root-Cause & Aspect Network")
st.caption(
    "Left: which aspects customers mention together. Right: which aspects actually moved the "
    "negative rate between the most recent window and the equal period before it."
)

net_left, net_right = st.columns([1.25, 1.0], gap="large")

nodes_df, edges_df = build_aspect_cooccurrence(df["aspects"].tolist())
with net_left.container(key="rs-panel-network"):
    if nodes_df.empty or edges_df.empty:
        st.info("Not enough co-occurring aspects in this workspace to draw a network.")
    else:
        positions = compute_network_layout(nodes_df)
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        for _, edge in edges_df.iterrows():
            x0, y0 = positions[edge["source"]]
            x1, y1 = positions[edge["target"]]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
        max_mentions = max(1, int(nodes_df["mentions"].max()))
        fig_net = go.Figure()
        fig_net.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 1.2, "color": "#CBD5E1"},
                hoverinfo="none",
                showlegend=False,
            )
        )
        fig_net.add_trace(
            go.Scatter(
                x=[positions[a][0] for a in nodes_df["aspect"]],
                y=[positions[a][1] for a in nodes_df["aspect"]],
                mode="markers+text",
                text=nodes_df["aspect"],
                textposition="top center",
                textfont={"size": 11},
                marker={
                    "size": nodes_df["mentions"],
                    "sizemode": "area",
                    "sizeref": 2.0 * max_mentions / (42.0**2),
                    "color": nodes_df["mentions"],
                    "colorscale": "Blues",
                    "showscale": False,
                    "line": {"color": "#1D4ED8", "width": 1},
                },
                hovertext=[
                    f"{aspect} — {mentions} mentions"
                    for aspect, mentions in zip(nodes_df["aspect"], nodes_df["mentions"], strict=True)
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )
        fig_net.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
        st.plotly_chart(
            style_plotly_fig(fig_net, height=430, showlegend=False, grid=False),
            width="stretch",
        )

with net_right.container(key="rs-panel-rootcause"):
    root_cause = compute_root_cause(df, recent_days=30, prior_days=30)
    if root_cause.empty:
        # Fall back to a data-driven split so shorter demo ranges still yield insight.
        dated = pd.to_datetime(df["review_date"], errors="coerce").dropna()
        if not dated.empty:
            span_days = max(1, int((dated.max() - dated.min()).days))
            window = max(1, span_days // 2)
            root_cause = compute_root_cause(df, recent_days=window, prior_days=window)

    if root_cause.empty:
        st.info("Not enough dated reviews across two comparison windows to compute root-cause drivers.")
    else:
        reference = root_cause.attrs.get("reference_date")
        st.markdown("**Drivers of Change**")
        if reference is not None:
            st.caption(f"Comparing the most recent window against the equal period ending {reference}.")
        worsening = root_cause[root_cause["verdict"] == "Worsening"]
        if worsening.empty:
            st.success("No aspect is statistically worsening in the most recent window.")
        else:
            top = worsening.iloc[0]
            st.error(
                f"Top declining aspect: **{top['aspect']}** — negative share up "
                f"**{top['delta_pp']:+.1f} pts** (p={top['p_value']:.3f}, n={int(top['recent_total'])})."
            )
        st.dataframe(
            root_cause[
                [
                    "aspect",
                    "prior_total",
                    "recent_total",
                    "prior_neg_rate",
                    "recent_neg_rate",
                    "delta_pp",
                    "p_value",
                    "verdict",
                ]
            ].head(8),
            width="stretch",
            hide_index=True,
        )

st.divider()
st.subheader("☁️ Word Clouds by Sentiment")
st.caption("Most frequent terms per sentiment bucket, rendered from cleaned review text.")

_wc_segments: dict[str, str | None] = {
    "Positive": "positive",
    "Neutral": "neutral",
    "Negative": "negative",
    "All Reviews": None,
}
with st.container(key="rs-panel-wordcloud"):
    panel_label("Term Frequency by Sentiment")
    _wc_tabs = st.tabs(list(_wc_segments.keys()))
    for _tab, (_title, _label) in zip(_wc_tabs, _wc_segments.items(), strict=True):
        with _tab:
            _subset = df if _label is None else df[df["sentiment_label"] == _label]
            _corpus = " ".join(
                clean_text(b) for b in _subset["body"].tolist() if isinstance(b, str) and b.strip()
            )
            if len(_corpus.split()) < 15:
                st.info("Not enough review text in this segment to render a word cloud.")
                continue
            # Rendered into a fresh in-memory PNG buffer: never a numpy array,
            # a stale path or a closed buffer, so the image always displays.
            try:
                _png_bytes = wordcloud_png_bytes(
                    _corpus,
                    colormap=_WORDCLOUD_COLORMAPS["all" if _label is None else _label],
                    stopwords=_WORDCLOUD_STOPWORDS,
                )
            except (ValueError, OSError) as exc:
                st.warning(f"Word cloud for this segment is unavailable: {exc}")
                continue
            st.image(_png_bytes, width="stretch")

settings = get_settings()
st.divider()
st.subheader("Executive Snapshot")
# "Top complaint" = highest negative-share aspect (min 5 mentions so a single
# unlucky review cannot crown an aspect as the worst offender).
_eligible_complaints = aspect_df[aspect_df["total"] >= 5]
_ranked_complaints = _eligible_complaints if not _eligible_complaints.empty else aspect_df
top_complaint = (
    _ranked_complaints.sort_values(["negative_pct", "negative"], ascending=False).iloc[0]["aspect"]
    if not _ranked_complaints.empty
    else "N/A"
)
top_strength = (
    aspect_df.sort_values(["positive", "positive_pct"], ascending=False).iloc[0]["aspect"]
    if not aspect_df.empty
    else "N/A"
)
st.info(
    f"**Local Deterministic Summary:** Across **{total:,}** reviews, **{pos_pct:.1f}%** are positive "
    f"and **{neg_pct:.1f}%** are negative, with **{mismatch_count:,}** rating-vs-sentiment mismatch alerts. "
    f"Top praised aspect: **{top_strength}** · Top complaint aspect: **{top_complaint}**."
)
if settings.has_gemini:
    st.caption("`GEMINI_API_KEY` detected — optional AI executive summary ready for integration.")
else:
    st.caption("Optional: set `GEMINI_API_KEY` in `.env` or Streamlit secrets to unlock AI-written narratives.")

# --- One-click executive PDF report -----------------------------------------
st.divider()
st.subheader("📄 Executive Report")
st.caption("Download a polished 1–2 page PDF summary of this workspace — KPI table, aspect highlights, and recommended actions.")

_workspace_name = next((p["name"] for p in products if p["id"] == selected_id), "Workspace")
_meta = load_metadata()
try:
    _pdf_bytes = _build_executive_pdf(
        _workspace_name,
        str(_meta.get("model_version", "sentiment_logreg_v1")),
        float(_meta.get("macro_f1", 0.0)),
        df,
    )
    st.download_button(
        "⬇️ Download Executive PDF Report",
        data=_pdf_bytes,
        file_name=f"reviewsense_executive_report_workspace_{selected_id}.pdf",
        mime="application/pdf",
        width="stretch",
    )
except Exception as exc:  # pragma: no cover - defensive: never break the dashboard
    st.warning(f"Executive PDF report is temporarily unavailable: {exc}")
