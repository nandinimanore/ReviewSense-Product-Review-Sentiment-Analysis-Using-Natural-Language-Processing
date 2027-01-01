"""Page 2 — Analyze Reviews (Single Review Live Analyzer + Batch CSV Uploader)."""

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

from src.aspect_service import extract_aspects  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.data_service import (  # noqa: E402
    auto_map_columns,
    process_dataframe,
    to_safe_csv_bytes,
    validate_csv_upload,
)
from src.db import (  # noqa: E402
    get_session,
    init_db,
    list_products,
    save_analysis_batch,
    seed_demo_data,
)
from src.api_client import predict_review  # noqa: E402
from src.ml_service import render_highlighted_review_html  # noqa: E402
from src.sarcasm_service import detect_sarcasm  # noqa: E402
from src.ui_theme import (  # noqa: E402
    PALETTE,
    SENTIMENT_BADGES,
    SENTIMENT_COLORS,
    inject_theme,
    panel_label,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)

st.set_page_config(page_title="Analyze Reviews — ReviewSense", page_icon="🔍", layout="wide")
inject_theme()

init_db()
seed_demo_data()
settings = get_settings()

render_page_header(
    "NLP Workbench",
    "Analyze Reviews",
    "Inspect a single review with word-level attribution or run batch sentiment scoring on CSV files.",
    badges=["LIVE NLP", "Word Attribution", "Batch CSV"],
)

products = list_products()
options = {p["id"]: p["name"] for p in products}
ids = list(options.keys()) if options else []

BADGE_STYLES = {
    label: (SENTIMENT_BADGES[label][0], SENTIMENT_BADGES[label][1], SENTIMENT_COLORS[label])
    for label in ("positive", "neutral", "negative")
}

tab_single, tab_batch = st.tabs(["Single Review Analyzer", "Batch CSV Uploader"])

with tab_single:
    st.subheader("Try a Sample or Paste Your Own")
    ex1, ex2, ex3, ex4, ex5 = st.columns(5)
    if ex1.button("😍 Glowing Review", width="stretch"):
        st.session_state["sr_summary"] = "Best coffee beans ever!"
        st.session_state["sr_body"] = (
            "Fresh, rich aroma and delicious smooth taste. Arrived fast in sturdy packaging. "
            "Definitely worth the price and great value!"
        )
        st.session_state["sr_score"] = 5
    if ex2.button("😡 Negative + Negation", width="stretch"):
        st.session_state["sr_summary"] = "Not good at all"
        st.session_state["sr_body"] = (
            "I did not like this tea. The flavor was bitter and stale, and the box arrived crushed.<br />"
            "I will never buy this again."
        )
        st.session_state["sr_score"] = 1
    if ex3.button("😐 Neutral Review", width="stretch"):
        st.session_state["sr_summary"] = "Okay for the price"
        st.session_state["sr_body"] = (
            "Nothing special but acceptable for everyday use. Delivery was average and taste is mild."
        )
        st.session_state["sr_score"] = 3
    if ex4.button("⚠️ 5★ Mismatch", width="stretch"):
        st.session_state["sr_summary"] = "Horrible stale smell"
        st.session_state["sr_body"] = (
            "Completely moldy and expired upon arrival. Terrible quality and leaked inside the shipping box. "
            "Waste of money!"
        )
        st.session_state["sr_score"] = 5
    if ex5.button("🙃 Sarcastic", width="stretch"):
        st.session_state["sr_summary"] = "Thanks for nothing!"
        st.session_state["sr_body"] = (
            "Oh great, another 'premium' product. It broke on day one and stopped working immediately. "
            "Absolutely brilliant quality 👎"
        )
        st.session_state["sr_score"] = 5

    c_sum, c_rat = st.columns([2.2, 1.0])
    summary_in = c_sum.text_input(
        "Review Title / Summary (optional)",
        value=st.session_state.get("sr_summary", ""),
        placeholder="e.g., Fresh aroma and fast delivery",
    )
    score_choice = c_rat.selectbox(
        "Star Rating (optional)",
        options=[None, 1, 2, 3, 4, 5],
        index=0 if st.session_state.get("sr_score") is None else int(st.session_state["sr_score"]),
        format_func=lambda v: "Not provided" if v is None else f"{'⭐' * v} ({v}/5)",
    )
    body_in = st.text_area(
        "Review Body",
        value=st.session_state.get("sr_body", ""),
        height=140,
        placeholder="Paste customer review text here...",
    )

    if st.button("Analyze Review", type="primary"):
        if not body_in.strip() and not summary_in.strip():
            st.warning("Please enter a review summary or body to analyze.")
        else:
            res = predict_review(body_in, summary=summary_in, score=score_choice, top_k=8)
            aspects = extract_aspects(f"{summary_in} {body_in}")
            sarcasm = detect_sarcasm(body_in, summary_in)
            bg, fg, bar_color = BADGE_STYLES[res["label"]]

            st.divider()
            top_l, top_r = st.columns([1.15, 1.0], gap="large")
            with top_l:
                st.markdown(
                    f"""
                    <div style="background:{bg};color:{fg};padding:1rem 1.3rem;border-radius:12px;
                    border-left:6px solid {bar_color};margin-bottom:0.8rem;">
                        <div style="font-size:0.85rem;font-weight:600;text-transform:uppercase;">Predicted Sentiment</div>
                        <div style="font-size:1.85rem;font-weight:800;text-transform:capitalize;">
                            {res['label']} &nbsp;<span style="font-size:1.1rem;font-weight:600;">({res['confidence']:.1%} confidence)</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if res["mismatch"]:
                    st.error(f"⚠️ **Rating-vs-Sentiment Mismatch Detected:** {res['mismatch_reason']}")

                if sarcasm["is_sarcastic"]:
                    st.warning(
                        f"🙃 **Possible Sarcasm Detected** ({sarcasm['score']:.0%} confidence) — "
                        "the literal words look positive but the context signals a complaint. "
                        "Treat the polarity above with caution."
                    )
                    st.caption("Signals: " + " · ".join(sarcasm["signals"]))

                st.markdown("**Highlighted Trigger Words** *(green = positive, red = negative)*")
                raw_display = f"{summary_in} — {body_in}" if summary_in and body_in else (summary_in or body_in)
                safe_html = render_highlighted_review_html(
                    raw_display, res["positive_triggers"], res["negative_triggers"]
                )
                st.markdown(
                    f"<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;"
                    f"padding:1rem;line-height:1.7;color:#0F172A;'>{safe_html}</div>",
                    unsafe_allow_html=True,
                )

                st.write("")
                st.markdown("**Detected Aspects:**")
                if aspects:
                    # Wrapper div and pills are emitted in ONE st.markdown call so
                    # no <div> ever stays open across Streamlit DOM nodes.
                    _pills = " ".join(
                        f"<span style='display:inline-block;background:{PALETTE['primary_soft']};"
                        f"color:{PALETTE['primary_dark']};border:1px solid #BFDBFE;"
                        f"padding:0.2rem 0.65rem;border-radius:999px;"
                        f"font-size:0.82rem;font-weight:600;margin-right:0.35rem;margin-bottom:0.35rem;'>"
                        f"{html.escape(a.title())}</span>"
                        for a in aspects
                    )
                    st.markdown(f"<div>{_pills}</div>", unsafe_allow_html=True)
                else:
                    st.caption("No specific product/food aspects matched.")

            with top_r:
                with st.container(key="rs-panel-prob"):
                    panel_label("Class Probability Breakdown")
                    probs = res["probabilities"]
                    fig_prob = go.Figure(
                        data=[
                            go.Bar(
                                x=[probs["negative"] * 100, probs["neutral"] * 100, probs["positive"] * 100],
                                y=["Negative", "Neutral", "Positive"],
                                orientation="h",
                                marker_color=[
                                    SENTIMENT_COLORS["negative"],
                                    SENTIMENT_COLORS["neutral"],
                                    SENTIMENT_COLORS["positive"],
                                ],
                                text=[
                                    f"{probs['negative']:.1%}",
                                    f"{probs['neutral']:.1%}",
                                    f"{probs['positive']:.1%}",
                                ],
                                textposition="auto",
                                textfont={"color": PALETTE["ink"]},
                            )
                        ]
                    )
                    fig_prob.update_layout(xaxis={"range": [0, 100], "title": "Probability (%)"})
                    st.plotly_chart(
                        style_plotly_fig(fig_prob, height=210, horizontal=True, showlegend=False),
                        width="stretch",
                    )

                tc1, tc2 = st.columns(2)
                with tc1:
                    with st.container(key="rs-panel-trig-pos"):
                        panel_label("Top Positive Triggers")
                        if res["positive_triggers"]:
                            st.dataframe(
                                pd.DataFrame(res["positive_triggers"]),
                                width="stretch",
                                hide_index=True,
                            )
                        else:
                            st.caption("None detected.")
                with tc2:
                    with st.container(key="rs-panel-trig-neg"):
                        panel_label("Top Negative Triggers")
                        if res["negative_triggers"]:
                            st.dataframe(
                                pd.DataFrame(res["negative_triggers"]),
                                width="stretch",
                                hide_index=True,
                            )
                        else:
                            st.caption("None detected.")

with tab_batch:
    st.subheader("Upload & Score a CSV Batch")
    st.caption(
        f"Limits: max **{settings.max_upload_mb} MB** and **{settings.max_upload_rows:,} rows** per CSV. "
        "Columns are auto-mapped (`Text`/`body`/`review`, `Summary`/`title`, `Score`/`rating`, `Time`/`date`, `ProductId`)."
    )

    if not ids:
        st.warning("Create a workspace from the Home page sidebar before uploading batches.")
        st.stop()

    default_ws = st.session_state.get("active_product_id")
    if default_ws not in options:
        default_ws = ids[0]

    target_ws = st.selectbox(
        "Target Workspace for Persistence",
        options=ids,
        index=ids.index(default_ws),
        format_func=lambda pid: options[pid],
        key="batch_target_ws",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"], accept_multiple_files=False)
    use_demo_btn = st.button("Load Demo 500 Real Food Reviews CSV")

    raw_bytes: bytes | None = None
    filename = ""
    if use_demo_btn and settings.demo_seed_csv.exists():
        raw_bytes = settings.demo_seed_csv.read_bytes()
        filename = settings.demo_seed_csv.name
        st.session_state["batch_demo_bytes"] = raw_bytes
        st.session_state["batch_demo_name"] = filename
    elif uploaded is not None:
        raw_bytes = uploaded.getvalue()
        filename = uploaded.name
        st.session_state.pop("batch_demo_bytes", None)
        st.session_state.pop("batch_demo_name", None)
    elif "batch_demo_bytes" in st.session_state:
        raw_bytes = st.session_state["batch_demo_bytes"]
        filename = st.session_state["batch_demo_name"]

    if raw_bytes is not None:
        try:
            df_in = validate_csv_upload(raw_bytes, filename)
        except ValueError as exc:
            st.error(f"Upload validation failed: {exc}")
            st.stop()

        st.success(f"Loaded **{filename}** — **{len(df_in):,}** rows × **{len(df_in.columns)}** columns.")
        auto_map = auto_map_columns(df_in.columns)
        col_choices = [None, *list(df_in.columns)]

        st.markdown("**Confirm Column Mapping**")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)

        def _pick(col_ui, label: str, key: str) -> str | None:
            suggested = auto_map.get(key)
            idx = col_choices.index(suggested) if suggested in col_choices else 0
            return col_ui.selectbox(
                label,
                options=col_choices,
                index=idx,
                format_func=lambda c: "— None —" if c is None else c,
                key=f"map_{key}",
            )

        map_text = _pick(mc1, "Review Text *", "text")
        map_summary = _pick(mc2, "Title / Summary", "summary")
        map_score = _pick(mc3, "Star Rating", "score")
        map_time = _pick(mc4, "Date / Timestamp", "time")
        map_pid = _pick(mc5, "Product ID", "product_id")

        with st.expander("Preview Uploaded Data (first 5 rows)"):
            st.dataframe(df_in.head(5), width="stretch", hide_index=True)

        if st.button("Run Batch Sentiment Analysis & Save", type="primary"):
            if not map_text:
                st.error("Please map a Review Text column to continue.")
            else:
                final_map = {
                    **auto_map,
                    "text": map_text,
                    "summary": map_summary,
                    "score": map_score,
                    "time": map_time,
                    "product_id": map_pid,
                }
                progress = st.progress(0.15, text="Running NLP sentiment & aspect extraction...")
                enriched = process_dataframe(df_in, final_map)
                progress.progress(0.75, text="Persisting predictions to database...")

                user = st.session_state.get("user")
                with get_session() as session:
                    job = save_analysis_batch(
                        session,
                        product_id=target_ws,
                        user_id=int(user["id"]) if user else None,
                        actor_email=user["email"] if user else "anonymous",
                        source_filename=filename,
                        enriched_df=enriched,
                        job_type="batch_csv",
                    )
                    job_id = job.id
                progress.progress(1.0, text="Done!")

                st.success(f"Saved Job **#{job_id}** — analyzed **{len(enriched):,}** reviews!")
                vc = enriched["sentiment_label"].value_counts()
                s1, s2, s3, s4 = st.columns(4)
                with s1:
                    render_kpi_card(
                        "Positive",
                        f"{int(vc.get('positive', 0)):,}",
                        icon="👍",
                        accent_color=SENTIMENT_COLORS["positive"],
                    )
                with s2:
                    render_kpi_card(
                        "Neutral",
                        f"{int(vc.get('neutral', 0)):,}",
                        icon="😐",
                        accent_color=SENTIMENT_COLORS["neutral"],
                    )
                with s3:
                    render_kpi_card(
                        "Negative",
                        f"{int(vc.get('negative', 0)):,}",
                        icon="👎",
                        accent_color=SENTIMENT_COLORS["negative"],
                    )
                with s4:
                    render_kpi_card(
                        "Mismatches",
                        f"{int(enriched['is_mismatch'].sum()):,}",
                        icon="⚠️",
                        accent_color=PALETTE["warn"],
                        delta_kind="warn",
                    )

                preview_cols = [
                    "external_product_id",
                    "star_rating",
                    "sentiment_label",
                    "confidence",
                    "is_mismatch",
                    "aspects",
                    "summary",
                    "body",
                ]
                st.dataframe(enriched[preview_cols].head(25), width="stretch", hide_index=True)

                export_df = enriched[
                    [
                        "external_review_id",
                        "external_product_id",
                        "star_rating",
                        "sentiment_label",
                        "confidence",
                        "prob_negative",
                        "prob_neutral",
                        "prob_positive",
                        "is_mismatch",
                        "mismatch_reason",
                        "aspects",
                        "summary",
                        "body",
                    ]
                ]
                st.download_button(
                    "⬇️ Download Analyzed CSV (Formula-Safe)",
                    data=to_safe_csv_bytes(export_df),
                    file_name=f"reviewsense_{Path(filename).stem}_analyzed.csv",
                    mime="text/csv",
                )
