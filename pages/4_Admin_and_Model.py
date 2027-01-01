"""Page 4 — Admin & Model (Metrics, Confusion Matrix, DB Stats, Audit Logs)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.db import get_table_counts, init_db, list_audit_logs, seed_demo_data  # noqa: E402
from src.ml_service import load_metadata  # noqa: E402
from src.ui_theme import PALETTE, inject_theme, page_header, style_plotly_fig  # noqa: E402

st.set_page_config(page_title="Admin & Model — ReviewSense", page_icon="🛠️", layout="wide")
inject_theme()

# Short display names for the KPI card (full name shown as a tooltip).
_ALGORITHM_LABELS = {
    "LogisticRegression": "LogReg",
    "MultinomialNB": "NaiveBayes",
    "CalibratedLinearSVC": "LinearSVC",
}

init_db()
seed_demo_data()
settings = get_settings()
meta = load_metadata()

page_header(
    "🛠️",
    "Admin & Model Telemetry",
    "Model evaluation metrics, benchmark comparison, interactive confusion matrix, database health, and audit log.",
)

if not meta:
    st.warning("No model metadata found at `models/model_metadata.json`. Run `scripts/train.py` first.")
else:
    m1, m2, m3, m4, m5 = st.columns(5)
    algorithm = str(meta.get("algorithm", "—"))
    # Compact label so wide names like "LogisticRegression" are not truncated to "LogisticRe...".
    algorithm_short = _ALGORITHM_LABELS.get(algorithm, algorithm)
    m1.metric("Active Algorithm", algorithm_short, help=f"Full name: {algorithm}")
    m2.metric("Test Macro F1", f"{float(meta.get('macro_f1', 0)):.4f}")
    m3.metric("Test Accuracy", f"{float(meta.get('accuracy', 0)):.4f}")
    m4.metric("Latency / Review", f"{float(meta.get('latency_ms_per_review', 0)):.3f} ms")
    m5.metric("Artifact Size", f"{float(meta.get('artifact_size_mb', 0)):.2f} MB")

    st.caption(
        f"Model Version: `{meta.get('model_version')}` · Trained: `{meta.get('trained_at_utc')}`  \n"
        f"**Selection Rationale:** {meta.get('selection_reason', '')}"
    )

    st.divider()
    c_cm, c_cls = st.columns([1.05, 1.0], gap="large")
    with c_cm.container(border=True):
        st.subheader("Held-Out Test Confusion Matrix")
        cm = np.array(meta.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
        labels = [str(x).title() for x in meta.get("label_names", ["negative", "neutral", "positive"])]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = (cm / row_sums) * 100.0
        text_matrix = [[f"{cm[i, j]:,}<br>({cm_pct[i, j]:.1f}%)" for j in range(3)] for i in range(3)]

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_pct,
                x=labels,
                y=labels,
                text=text_matrix,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=True,
                colorbar={"title": "Row %"},
            )
        )
        fig_cm.update_layout(
            xaxis_title="Predicted Sentiment",
            yaxis_title="True Sentiment",
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(style_plotly_fig(fig_cm, height=380, showlegend=False, grid=False), width="stretch")

    with c_cls.container(border=True):
        st.subheader("Per-Class Precision / Recall / F1")
        per_class = meta.get("per_class", {})
        pc_rows = [
            {
                "Class": cls_name.title(),
                "Precision": vals.get("precision", 0.0),
                "Recall": vals.get("recall", 0.0),
                "F1": vals.get("f1", 0.0),
                "Support": vals.get("support", 0),
            }
            for cls_name, vals in per_class.items()
        ]
        pc_df = pd.DataFrame(pc_rows)
        if not pc_df.empty:
            fig_pc = go.Figure()
            for metric_name, color in [
                ("Precision", PALETTE["primary"]),
                ("Recall", PALETTE["positive"]),
                ("F1", PALETTE["warn"]),
            ]:
                fig_pc.add_trace(
                    go.Bar(name=metric_name, x=pc_df["Class"], y=pc_df[metric_name], marker_color=color)
                )
            fig_pc.update_layout(barmode="group", yaxis={"range": [0, 1.0], "title": "Score"})
            st.plotly_chart(style_plotly_fig(fig_pc, height=300), width="stretch")
            st.dataframe(pc_df, width="stretch", hide_index=True)

    bench = meta.get("benchmark", [])
    if bench:
        st.subheader(f"{int(meta.get('cv_folds', 3))}-Fold StratifiedKFold Benchmark Comparison")
        st.dataframe(pd.DataFrame(bench), width="stretch", hide_index=True)

    with st.expander("Dataset Splits & Hyperparameters"):
        st.json(
            {
                "dataset_splits": meta.get("dataset_splits", {}),
                "best_hyperparameters": meta.get("best_hyperparameters", {}),
                "tuning_grid_results": meta.get("tuning_grid_results", []),
            }
        )

st.divider()
st.subheader("Database Table Row Counts")
counts = get_table_counts()
db_df = pd.DataFrame([{"Table": k, "Rows": v} for k, v in counts.items()])
col_tbl, col_info = st.columns([1.2, 1.0])
col_tbl.dataframe(db_df, width="stretch", hide_index=True)
with col_info:
    st.markdown("**Runtime Environment**")
    st.write(f"- Database backend: `{'SQLite' if settings.is_sqlite else 'PostgreSQL'}`")
    st.write(f"- Max upload size: `{settings.max_upload_mb} MB` / `{settings.max_upload_rows:,} rows`")
    st.write(f"- Mismatch confidence threshold: `{settings.mismatch_threshold}`")
    st.write(f"- `GEMINI_API_KEY`: `{'configured' if settings.has_gemini else 'unset (offline)'}`")
    st.write(f"- `HF_TOKEN`: `{'configured' if settings.has_hf else 'unset (local only)'}`")

st.divider()
st.subheader("Recent Audit Log")
logs_df = list_audit_logs(limit=100)
if logs_df.empty:
    st.info("No audit events logged yet.")
else:
    st.dataframe(logs_df, width="stretch", hide_index=True)
