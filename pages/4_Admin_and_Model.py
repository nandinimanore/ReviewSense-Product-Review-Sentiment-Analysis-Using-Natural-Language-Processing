"""Page 4 — Admin & Users (Metrics, Confusion Matrix, Users, DB Stats, Audit Logs)."""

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

from src.auth import is_admin  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db import (  # noqa: E402
    get_table_counts,
    get_user_activity_stats,
    init_db,
    list_audit_logs,
    list_auth_activity,
    list_users,
    seed_demo_data,
)
from src.ml_service import load_metadata  # noqa: E402
from src.ui_theme import (  # noqa: E402
    PALETTE,
    inject_theme,
    panel_label,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)

st.set_page_config(page_title="Admin & Users — ReviewSense", page_icon="🛠️", layout="wide")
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

_meta_algorithm = str((meta or {}).get("algorithm", "LogisticRegression"))
_meta_f1 = float((meta or {}).get("macro_f1", 0.7583))
render_page_header(
    "Model Ops",
    "Admin & Users",
    "Model evaluation metrics, benchmark comparison, interactive confusion matrix, user sign-in "
    "activity, database health, and audit log.",
    badges=[
        f"{_ALGORITHM_LABELS.get(_meta_algorithm, _meta_algorithm)} v1",
        f"{_meta_f1:.4f} F1",
        "Deterministic",
    ],
)

if not meta:
    st.warning("No model metadata found at `models/model_metadata.json`. Run `scripts/train.py` first.")
else:
    m1, m2, m3, m4, m5 = st.columns(5)
    algorithm = str(meta.get("algorithm", "—"))
    # Compact label so wide names like "LogisticRegression" are not truncated to "LogisticRe...".
    algorithm_short = _ALGORITHM_LABELS.get(algorithm, algorithm)
    with m1:
        render_kpi_card("Active Algorithm", algorithm_short, icon="🧠", accent_color=PALETTE["primary"])
    with m2:
        render_kpi_card(
            "Test Macro F1",
            f"{float(meta.get('macro_f1', 0)):.4f}",
            icon="🎯",
            accent_color=PALETTE["positive"],
            delta_kind="positive",
        )
    with m3:
        render_kpi_card(
            "Test Accuracy",
            f"{float(meta.get('accuracy', 0)):.4f}",
            icon="✅",
            accent_color=PALETTE["indigo"],
        )
    with m4:
        render_kpi_card(
            "Latency / Review",
            f"{float(meta.get('latency_ms_per_review', 0)):.3f} ms",
            icon="⚡",
            accent_color=PALETTE["warn"],
        )
    with m5:
        render_kpi_card(
            "Artifact Size",
            f"{float(meta.get('artifact_size_mb', 0)):.2f} MB",
            icon="💾",
            accent_color=PALETTE["slate"],
        )

    st.caption(
        f"Active algorithm: `{algorithm}` · Model Version: `{meta.get('model_version')}` · "
        f"Trained: `{meta.get('trained_at_utc')}`  \n"
        f"**Selection Rationale:** {meta.get('selection_reason', '')}"
    )

    st.divider()
    c_cm, c_cls = st.columns([1.05, 1.0], gap="large")
    with c_cm.container(key="rs-panel-cm"):
        panel_label("Held-Out Test Confusion Matrix")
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

    with c_cls.container(key="rs-panel-perclass"):
        panel_label("Per-Class Precision / Recall / F1")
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
        with st.container(key="rs-panel-benchmark"):
            panel_label(f"{int(meta.get('cv_folds', 3))}-Fold StratifiedKFold Benchmark Comparison")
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
with col_tbl:
    with st.container(key="rs-panel-dbcounts"):
        panel_label("Table Row Counts")
        st.dataframe(db_df, width="stretch", hide_index=True)
with col_info:
    st.markdown("**Runtime Environment**")
    st.write(f"- Database backend: `{'SQLite' if settings.is_sqlite else 'PostgreSQL'}`")
    st.write(f"- Max upload size: `{settings.max_upload_mb} MB` / `{settings.max_upload_rows:,} rows`")
    st.write(f"- Mismatch confidence threshold: `{settings.mismatch_threshold}`")
    st.write(f"- `GEMINI_API_KEY`: `{'configured' if settings.has_gemini else 'unset (offline)'}`")
    st.write(f"- `HF_TOKEN`: `{'configured' if settings.has_hf else 'unset (local only)'}`")

st.divider()
st.subheader("Users & Sign-In Activity")
_current_user = st.session_state.get("user")
if not is_admin(_current_user):
    st.info(
        "🔒 The **Registered & Signed-In Users** view is restricted to administrators. "
        "Sign in with an admin account (`admin@reviewsense.local`) to review accounts and "
        "sign-in activity."
    )
else:
    _stats = get_user_activity_stats()
    u1, u2, u3, u4 = st.columns(4)
    with u1:
        render_kpi_card(
            "Total Users", f"{_stats['total_users']:,}", icon="👥", accent_color=PALETTE["primary"]
        )
    with u2:
        render_kpi_card(
            "Signed In Today",
            f"{_stats['signed_in_today']:,}",
            icon="✅",
            accent_color=PALETTE["positive"],
        )
    with u3:
        render_kpi_card(
            "Total Sign-Ins", f"{_stats['total_sign_ins']:,}", icon="🔑", accent_color=PALETTE["indigo"]
        )
    with u4:
        render_kpi_card(
            "Active Workspaces",
            f"{_stats['active_workspaces']:,}",
            icon="🗂️",
            accent_color=PALETTE["warn"],
        )

    st.write("")
    _col_users, _col_activity = st.columns([1.35, 1.0], gap="large")
    with _col_users.container(key="rs-panel-users"):
        panel_label("Registered & Signed-In Users")
        _users_df = list_users()
        if _users_df.empty:
            st.info("No registered users yet.")
        else:
            st.dataframe(_users_df, width="stretch", hide_index=True)
    with _col_activity.container(key="rs-panel-authactivity"):
        panel_label("Recent Sign-In / Sign-Out Activity")
        _auth_df = list_auth_activity(limit=25)
        if _auth_df.empty:
            st.info("No sign-in activity recorded yet.")
        else:
            st.dataframe(_auth_df, width="stretch", hide_index=True)
    st.caption("Passwords and password hashes are never stored in the audit log or displayed here.")

st.divider()
st.subheader("Recent Audit Log")
logs_df = list_audit_logs(limit=100)
if logs_df.empty:
    st.info("No audit events logged yet.")
else:
    with st.container(key="rs-panel-auditlog"):
        st.dataframe(logs_df, width="stretch", hide_index=True)
