"""Page 5 — Compare Products (side-by-side workspace benchmarking)."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aspect_service import summarize_aspects  # noqa: E402
from src.compare_service import (  # noqa: E402
    compute_metrics,
    metric_deltas,
    overall_winner,
    shared_aspect_negative,
    split_workspace_for_comparison,
)
from src.db import init_db, list_products, query_reviews_df, seed_demo_data  # noqa: E402
from src.ui_theme import PALETTE, badge, inject_theme, page_header, style_plotly_fig  # noqa: E402

st.set_page_config(page_title="Compare Products — ReviewSense", page_icon="⚖️", layout="wide")
inject_theme()

_COLOR_A = PALETTE["primary"]
_COLOR_B = PALETTE["compare_b"]


def _delta_card(label: str, value_a: str, value_b: str, delta: float, higher_better: bool | None) -> None:
    """Render one themed metric card showing A → B plus a colour-coded delta pill."""
    if delta == 0 or higher_better is None:
        kind, arrow = "neutral", "="
    else:
        is_better = (delta > 0) if higher_better else (delta < 0)
        kind = "positive" if is_better else "negative"
        arrow = "▲" if delta > 0 else "▼"
    st.markdown(
        f'<div class="rs-card">'
        f'<p style="margin:0 0 .3rem 0;color:{PALETTE["muted"]};font-weight:600;text-transform:uppercase;'
        f'font-size:.72rem;letter-spacing:.03em;">{html.escape(label)}</p>'
        f'<h4 style="margin:0 0 .5rem 0;">{html.escape(value_a)} '
        f'<span style="color:{PALETTE["faint"]};">→</span> {html.escape(value_b)}</h4>'
        f'{badge(f"{arrow} {delta:+.1f}", kind)}'
        f"</div>",
        unsafe_allow_html=True,
    )


init_db()
seed_demo_data()

page_header(
    "⚖️",
    "Compare Products",
    "Benchmark two workspaces head-to-head on sentiment, ratings, trust signals, and aspect-level risk.",
)

products = list_products()
if not products:
    st.warning("No product workspaces found. Visit Home to create one.")
    st.stop()

compare_mode = "Two workspaces"
if len(products) >= 2:
    options = {p["id"]: f"{p['name']} ({p['review_count']:,})" for p in products}
    ids = list(options.keys())
    c_left, c_right = st.columns(2)
    a_id = c_left.selectbox("Product A (baseline)", options=ids, index=0, format_func=lambda pid: options[pid])
    b_id = c_right.selectbox("Product B (challenger)", options=ids, index=1, format_func=lambda pid: options[pid])

    if a_id == b_id:
        st.warning("Product A and Product B are the same workspace — showing an automatic internal split instead.")
        full = query_reviews_df(product_id=a_id, limit=25_000)
        df_a, df_b, name_a, name_b = split_workspace_for_comparison(full)
        compare_mode = "Split comparison"
    else:
        df_a = query_reviews_df(product_id=a_id, limit=25_000)
        df_b = query_reviews_df(product_id=b_id, limit=25_000)
        name_a = next(p["name"] for p in products if p["id"] == a_id)
        name_b = next(p["name"] for p in products if p["id"] == b_id)
        st.caption(f"Comparing **{name_a}** vs **{name_b}**.")
else:
    only = products[0]
    full = query_reviews_df(product_id=only["id"], limit=25_000)
    df_a, df_b, name_a, name_b = split_workspace_for_comparison(full)
    compare_mode = "Split comparison"
    st.caption(
        f"Only one workspace (**{only['name']}**) is available — showing an automatic split comparison: "
        f"**{name_a}** vs **{name_b}**."
    )

if df_a.empty or df_b.empty:
    st.info("Not enough reviews on both sides to build a comparison yet. Upload a CSV on **Analyze Reviews**.")
    st.stop()

metrics_a = compute_metrics(df_a)
metrics_b = compute_metrics(df_b)
deltas = metric_deltas(metrics_a, metrics_b)
wins_a, wins_b = overall_winner(metrics_a, metrics_b)

st.divider()
st.subheader("Metric Deltas")
st.caption(f"Values read `{name_a} → {name_b}`; the pill shows the change from A to B.")

card_specs = [
    ("Total Reviews", f"{metrics_a['total_reviews']:,}", f"{metrics_b['total_reviews']:,}", deltas["total_reviews"], None),
    ("Positive Share", f"{metrics_a['pos_pct']:.1f}%", f"{metrics_b['pos_pct']:.1f}%", deltas["pos_pct"], True),
    ("Negative Share", f"{metrics_a['neg_pct']:.1f}%", f"{metrics_b['neg_pct']:.1f}%", deltas["neg_pct"], False),
    ("Avg Star Rating", f"{metrics_a['avg_rating']:.2f}", f"{metrics_b['avg_rating']:.2f}", deltas["avg_rating"], True),
    ("Mismatch Rate", f"{metrics_a['mismatch_pct']:.1f}%", f"{metrics_b['mismatch_pct']:.1f}%", deltas["mismatch_pct"], False),
    ("Suspicious Rate", f"{metrics_a['suspicious_pct']:.1f}%", f"{metrics_b['suspicious_pct']:.1f}%", deltas["suspicious_pct"], False),
]
for start in range(0, len(card_specs), 3):
    columns = st.columns(3)
    for column, spec in zip(columns, card_specs[start : start + 3], strict=False):
        with column:
            _delta_card(*spec)

st.divider()
with st.container(border=True):
    st.subheader("Sentiment Mix")
    fig_sent = go.Figure(
        data=[
            go.Bar(
                name=name_a,
                x=["Positive", "Neutral", "Negative"],
                y=[metrics_a["pos_pct"], metrics_a["neu_pct"], metrics_a["neg_pct"]],
                marker_color=_COLOR_A,
            ),
            go.Bar(
                name=name_b,
                x=["Positive", "Neutral", "Negative"],
                y=[metrics_b["pos_pct"], metrics_b["neu_pct"], metrics_b["neg_pct"]],
                marker_color=_COLOR_B,
            ),
        ]
    )
    fig_sent.update_layout(barmode="group", yaxis_title="% of reviews")
    st.plotly_chart(style_plotly_fig(fig_sent, height=380), width="stretch")

st.divider()
with st.container(border=True):
    st.subheader("Aspect Risk — Negative Rate")
    aspect_a = summarize_aspects(
        zip(df_a["aspects"].tolist(), df_a["sentiment_label"].tolist(), strict=True)
    )
    aspect_b = summarize_aspects(
        zip(df_b["aspects"].tolist(), df_b["sentiment_label"].tolist(), strict=True)
    )
    shared = shared_aspect_negative(aspect_a, aspect_b)
    if shared.empty:
        st.info("No product/food aspects are mentioned in both selections, so no aspect comparison is available.")
    else:
        plot_df = shared.sort_values("neg_a", ascending=True)
        fig_asp = go.Figure(
            data=[
                go.Bar(
                    name=name_a, y=plot_df["aspect"], x=plot_df["neg_a"],
                    orientation="h", marker_color=_COLOR_A,
                ),
                go.Bar(
                    name=name_b, y=plot_df["aspect"], x=plot_df["neg_b"],
                    orientation="h", marker_color=_COLOR_B,
                ),
            ]
        )
        fig_asp.update_layout(barmode="group", xaxis_title="Negative rate (%)", yaxis_title="")
        st.plotly_chart(
            style_plotly_fig(fig_asp, height=max(320, 46 * len(plot_df)), horizontal=True),
            width="stretch",
        )

st.divider()
st.subheader("Automated Verdict")
if wins_a == wins_b:
    st.info(
        f"**{name_a}** and **{name_b}** are level overall — each leads **{wins_a}** of the "
        f"{wins_a + wins_b} directional metrics."
    )
elif wins_b > wins_a:
    st.success(
        f"**{name_b}** leads overall — winning **{wins_b} of {wins_a + wins_b}** directional metrics "
        f"against **{name_a}**."
    )
else:
    st.success(
        f"**{name_a}** leads overall — winning **{wins_a} of {wins_a + wins_b}** directional metrics "
        f"against **{name_b}**."
    )

if not shared.empty:
    a_weakest = shared.sort_values("delta_pp", ascending=True).iloc[0]
    b_weakest = shared.sort_values("delta_pp", ascending=False).iloc[0]
    if a_weakest["delta_pp"] < 0:
        st.markdown(
            f"- **{name_a}** trails most on **{a_weakest['aspect']}** — negative rate "
            f"**{a_weakest['neg_a']:.0f}%** vs **{a_weakest['neg_b']:.0f}%** for {name_b}."
        )
    if b_weakest["delta_pp"] > 0:
        st.markdown(
            f"- **{name_b}** trails most on **{b_weakest['aspect']}** — negative rate "
            f"**{b_weakest['neg_b']:.0f}%** vs **{b_weakest['neg_a']:.0f}%** for {name_a}."
        )

with st.expander("View full metric comparison table"):
    st.dataframe(
        pd.DataFrame(
            {
                "Metric": [
                    "Total Reviews",
                    "Positive Share",
                    "Neutral Share",
                    "Negative Share",
                    "Avg Star Rating",
                    "Mismatch Rate",
                    "Suspicious Rate",
                ],
                name_a: [
                    f"{metrics_a['total_reviews']:,}",
                    f"{metrics_a['pos_pct']:.1f}%",
                    f"{metrics_a['neu_pct']:.1f}%",
                    f"{metrics_a['neg_pct']:.1f}%",
                    f"{metrics_a['avg_rating']:.2f}",
                    f"{metrics_a['mismatch_pct']:.1f}%",
                    f"{metrics_a['suspicious_pct']:.1f}%",
                ],
                name_b: [
                    f"{metrics_b['total_reviews']:,}",
                    f"{metrics_b['pos_pct']:.1f}%",
                    f"{metrics_b['neu_pct']:.1f}%",
                    f"{metrics_b['neg_pct']:.1f}%",
                    f"{metrics_b['avg_rating']:.2f}",
                    f"{metrics_b['mismatch_pct']:.1f}%",
                    f"{metrics_b['suspicious_pct']:.1f}%",
                ],
                "Δ (B − A)": [
                    f"{deltas['total_reviews']:+.1f}",
                    f"{deltas['pos_pct']:+.1f}",
                    f"{deltas['neu_pct']:+.1f}",
                    f"{deltas['neg_pct']:+.1f}",
                    f"{deltas['avg_rating']:+.2f}",
                    f"{deltas['mismatch_pct']:+.1f}",
                    f"{deltas['suspicious_pct']:+.1f}",
                ],
            }
        ),
        width="stretch",
        hide_index=True,
    )

st.caption(f"Comparison mode: **{compare_mode}** · both sides use the same active sentiment model for a fair, apples-to-apples read.")
