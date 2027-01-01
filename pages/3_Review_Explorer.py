"""Page 3 — Review Explorer (Search, Filter, Safe Word Highlighting & CSV Export)."""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_service import to_safe_csv_bytes  # noqa: E402
from src.db import init_db, list_products, query_reviews_df, seed_demo_data  # noqa: E402
from src.integrity_service import score_integrity, summarize_integrity  # noqa: E402
from src.ml_service import render_highlighted_review_html  # noqa: E402
from src.ui_theme import (  # noqa: E402
    PALETTE,
    SENTIMENT_BADGES,
    inject_theme,
    panel_label,
    render_kpi_card,
    render_page_header,
)

st.set_page_config(page_title="Review Explorer — ReviewSense", page_icon="🔎", layout="wide")
inject_theme()

init_db()
seed_demo_data()

render_page_header(
    "Data Explorer",
    "Review Explorer",
    "Search, slice by sentiment/rating/mismatch, inspect highlighted trigger words, and export safe CSVs.",
    badges=["Integrity Screening", "CSV Export", "Explainable"],
)

products = list_products()
if not products:
    st.warning("No workspaces found.")
    st.stop()

options = {p["id"]: f"{p['name']} ({p['review_count']:,})" for p in products}
ids = list(options.keys())
default_id = st.session_state.get("active_product_id")
if default_id not in options:
    default_id = ids[0]

f1, f2, f3, f4, f5 = st.columns([1.8, 1.0, 1.1, 0.9, 0.9])
selected_id = f1.selectbox(
    "Workspace",
    options=ids,
    index=ids.index(default_id),
    format_func=lambda pid: options[pid],
)
sentiment_filter = f2.selectbox("Sentiment", options=["All", "positive", "neutral", "negative"])
rating_filter = f3.multiselect("Star Rating", options=[1, 2, 3, 4, 5], default=[])
mismatch_only = f4.toggle("Mismatch Only", value=False)
suspicious_only = f5.toggle("Suspicious Only", value=False)

keyword = st.text_input("Keyword Search (title or body)", placeholder="e.g., stale, delicious, packaging...")

df = query_reviews_df(
    product_id=selected_id,
    sentiment=None if sentiment_filter == "All" else sentiment_filter,
    ratings=rating_filter or None,
    mismatch_only=mismatch_only,
    keyword=keyword or None,
    limit=10_000,
)

# Screen the fetched reviews for fake/spam/duplicate signals (in-memory).
df = score_integrity(df)
if suspicious_only and not df.empty:
    df = df[df["is_suspicious"]].reset_index(drop=True)

if not df.empty:
    integrity = summarize_integrity(df)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Screened Reviews", f"{integrity['total']:,}", icon="🔎", accent_color=PALETTE["primary"])
    with s2:
        render_kpi_card(
            "Suspicious",
            f"{integrity['suspicious']:,}",
            icon="🚩",
            accent_color=PALETTE["negative"],
            delta_kind="negative",
        )
    with s3:
        render_kpi_card(
            "Duplicate Signals",
            f"{integrity['duplicates']:,}",
            icon="🧬",
            accent_color=PALETTE["warn"],
            delta_kind="warn",
        )
    with s4:
        render_kpi_card(
            "Burst / Bot Signals",
            f"{integrity['bursts'] + integrity['over_confident']:,}",
            icon="🤖",
            accent_color=PALETTE["indigo"],
        )
    st.caption(
        "Integrity screening flags exact/near-duplicate text, over-confident predictions, reviewer "
        "bursts, same-day review bursts, and extreme ratings with very short text."
    )

c_info, c_dl = st.columns([2.2, 1.0])
c_info.markdown(f"Showing **{len(df):,}** matching reviews.")
if not df.empty:
    export_cols = [
        "review_id",
        "external_product_id",
        "reviewer_name",
        "star_rating",
        "review_date",
        "sentiment_label",
        "confidence",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
        "is_mismatch",
        "mismatch_reason",
        "is_suspicious",
        "fake_score",
        "fake_reason",
        "aspects_text",
        "summary",
        "body",
    ]
    c_dl.download_button(
        "⬇️ Download Filtered CSV",
        data=to_safe_csv_bytes(df[export_cols]),
        file_name="reviewsense_filtered_reviews.csv",
        mime="text/csv",
        width="stretch",
    )

if df.empty:
    st.info("No reviews match your current filters.")
    st.stop()

page_size = st.selectbox("Rows per page", options=[10, 25, 50], index=0)
total_pages = max(1, math.ceil(len(df) / page_size))
page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
start = (int(page_num) - 1) * int(page_size)
end = start + int(page_size)
page_df = df.iloc[start:end].copy()

display_cols = [
    "review_id",
    "external_product_id",
    "star_rating",
    "sentiment_label",
    "confidence",
    "is_mismatch",
    "is_suspicious",
    "fake_score",
    "fake_reason",
    "aspects_text",
    "summary",
]
with st.container(key="rs-panel-explorer-table"):
    panel_label("Filtered Reviews")
    st.dataframe(
        page_df[display_cols].rename(
            columns={
                "review_id": "ID",
                "external_product_id": "Product",
                "star_rating": "Stars",
                "sentiment_label": "Sentiment",
                "confidence": "Confidence",
                "is_mismatch": "Mismatch",
                "is_suspicious": "Suspicious",
                "fake_score": "Fake Score",
                "fake_reason": "Integrity Signals",
                "aspects_text": "Aspects",
                "summary": "Summary",
            }
        ),
        width="stretch",
        hide_index=True,
    )

st.divider()
st.subheader(f"Detailed Review Cards (Page {int(page_num)} / {total_pages})")

BADGE_MAP = dict(SENTIMENT_BADGES)

for _, row in page_df.iterrows():
    label = str(row["sentiment_label"])
    bg, fg = BADGE_MAP.get(label, ("#F1F5F9", "#334155"))
    stars_txt = f"{int(row['star_rating'])}★" if row["star_rating"] is not None else "N/A"
    prefix_parts = []
    if row["is_mismatch"]:
        prefix_parts.append("⚠️ MISMATCH")
    if row["is_suspicious"]:
        prefix_parts.append("🚩 SUSPICIOUS")
    alert_prefix = " · ".join(prefix_parts) + " · " if prefix_parts else ""
    expander_title = (
        f"{alert_prefix}[{label.upper()} {row['confidence']:.0%}] {stars_txt} — "
        f"{row['summary'] or row['body'][:60]}"
    )
    with st.expander(expander_title):
        triggers = row["triggers"] if isinstance(row["triggers"], dict) else {}
        pos_tr = triggers.get("positive", []) or []
        neg_tr = triggers.get("negative", []) or []
        safe_body_html = render_highlighted_review_html(row["body"], pos_tr, neg_tr)

        # Single self-contained block: the wrapper <div> opens and closes inside
        # this one st.markdown call, so nothing leaks into later DOM nodes.
        st.markdown(
            f"<div>"
            f"<span style='background:{bg};color:{fg};padding:2px 8px;border-radius:999px;"
            f"font-size:0.78rem;font-weight:700;'>{label.upper()}</span> &nbsp; "
            f"<strong>Product:</strong> {html.escape(str(row['external_product_id'] or '—'))} &nbsp;·&nbsp; "
            f"<strong>Reviewer:</strong> {html.escape(str(row['reviewer_name']))} &nbsp;·&nbsp; "
            f"<strong>Rating:</strong> {stars_txt}"
            f"</div>",
            unsafe_allow_html=True,
        )
        if row["is_mismatch"] and row["mismatch_reason"]:
            st.warning(row["mismatch_reason"])
        if row["is_suspicious"]:
            st.warning(
                f"🚩 **Integrity flag** (fake score {int(row['fake_score'])}/100): {row['fake_reason']}"
            )
        st.markdown(
            f"<div style='margin-top:0.5rem;padding:0.85rem;background:#F8FAFC;"
            f"border:1px solid #E2E8F0;border-radius:8px;line-height:1.65;'>{safe_body_html}</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Probabilities — Neg: {row['prob_negative']:.1%} | Neu: {row['prob_neutral']:.1%} | "
            f"Pos: {row['prob_positive']:.1%} | Aspects: {row['aspects_text'] or 'None'}"
        )
