"""ReviewSense — Multi-page Streamlit Entrypoint (Home, Auth Gate, Workspace Selector)."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auth import authenticate_user, get_demo_user, is_admin, register_user  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db import create_product, get_table_counts, init_db, list_products, seed_demo_data  # noqa: E402

st.set_page_config(
    page_title="ReviewSense — Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.rs-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
    color: #F8FAFC;
    padding: 2rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.14);
}
.rs-hero h1 { color: #FFFFFF; margin: 0 0 0.4rem 0; font-size: 2.15rem; font-weight: 800; }
.rs-hero p { color: #DBEAFE; margin: 0; font-size: 1.05rem; }
.rs-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.rs-card h4 { margin: 0 0 0.35rem 0; color: #0F172A; font-size: 1rem; }
.rs-card p { margin: 0; color: #475569; font-size: 0.9rem; line-height: 1.45; }
.rs-badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
}
</style>
"""


@st.cache_resource(show_spinner="Initializing ReviewSense workspace database...")
def _bootstrap_database() -> bool:
    init_db()
    seed_demo_data()
    return True


def _ensure_session_defaults() -> None:
    if "user" not in st.session_state:
        st.session_state["user"] = None
    if "active_product_id" not in st.session_state:
        st.session_state["active_product_id"] = None


def _render_sidebar() -> None:
    settings = get_settings()
    with st.sidebar:
        st.markdown(f"### 📊 {html.escape(settings.app_name)}")
        st.caption(f"v{settings.version} · NLP Review Intelligence")
        st.divider()

        user = st.session_state.get("user")
        if user:
            role_label = "Admin" if is_admin(user) else "Analyst"
            st.markdown(
                f"**{html.escape(user['display_name'])}**  \n"
                f"<span class='rs-badge'>{role_label}</span>",
                unsafe_allow_html=True,
            )
            st.caption(user["email"])

            products = list_products()
            if products:
                options = {p["id"]: f"{p['name']} ({p['review_count']:,})" for p in products}
                ids = list(options.keys())
                current_id = st.session_state.get("active_product_id")
                if current_id not in options:
                    current_id = ids[0]
                    st.session_state["active_product_id"] = current_id
                selected_id = st.selectbox(
                    "Active Workspace",
                    options=ids,
                    index=ids.index(current_id),
                    format_func=lambda pid: options[pid],
                )
                st.session_state["active_product_id"] = selected_id

            with st.expander("➕ New Workspace"):
                with st.form("sidebar_new_ws", clear_on_submit=True):
                    ws_name = st.text_input("Workspace Name", placeholder="e.g., Q4 Coffee Line")
                    ws_sku = st.text_input("SKU / Tag (optional)", placeholder="COF-2026")
                    submitted = st.form_submit_button("Create", width="stretch")
                    if submitted:
                        if not ws_name.strip():
                            st.error("Enter a workspace name.")
                        else:
                            created = create_product(
                                ws_name,
                                owner_id=int(user["id"]),
                                sku=ws_sku or None,
                                actor_email=user["email"],
                            )
                            st.session_state["active_product_id"] = created["id"]
                            st.success(f"Created '{created['name']}'")
                            st.rerun()

            st.divider()
            if st.button("Sign Out", width="stretch"):
                st.session_state["user"] = None
                st.session_state["active_product_id"] = None
                st.rerun()
        else:
            st.info("Sign in or click **Try Demo Workspace** to explore preloaded insights.")

        st.divider()
        db_mode = "SQLite (Local)" if settings.is_sqlite else "PostgreSQL (Cloud)"
        st.caption(f"Storage: **{db_mode}**")
        st.caption(
            f"AI Summary: **{'Enabled (Gemini)' if settings.has_gemini else 'Offline Mode'}**"
        )


def _render_auth_gate() -> None:
    st.markdown(
        """
        <div class="rs-hero">
            <h1>ReviewSense</h1>
            <p>Product Review Sentiment Analysis Using Natural Language Processing —
            calibrated polarity, word-level explainability, aspect mining &amp; mismatch alerts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        st.subheader("What you can do right now")
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.markdown(
                """<div class="rs-card">
                <h4>📈 Overview Dashboard</h4>
                <p>Track sentiment split, rating averages, weekly/monthly trends, and aspect health.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with r1c2:
            st.markdown(
                """<div class="rs-card">
                <h4>🔍 Single &amp; Batch NLP</h4>
                <p>Analyze individual reviews with highlighted trigger words or upload CSVs up to 25k rows.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        st.write("")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.markdown(
                """<div class="rs-card">
                <h4>⚠️ Mismatch Detection</h4>
                <p>Catch 5-star reviews hiding complaints and 1-star reviews expressing praise automatically.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with r2c2:
            st.markdown(
                """<div class="rs-card">
                <h4>🛡️ Safe &amp; Explainable</h4>
                <p>100% local TF-IDF + calibrated linear inference, bcrypt auth, and formula-safe exports.</p>
                </div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        if st.button("🚀 Try Demo Workspace (500 Real Reviews)", type="primary", width="stretch"):
            demo = get_demo_user()
            if demo is None:
                st.error("Demo account could not be initialized. Check logs.")
            else:
                st.session_state["user"] = demo
                prods = list_products()
                if prods:
                    st.session_state["active_product_id"] = prods[0]["id"]
                st.rerun()

    with col_right:
        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])
        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="demo@reviewsense.local")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submit_login = st.form_submit_button("Sign In", width="stretch")
                if submit_login:
                    profile = authenticate_user(email, password)
                    if profile:
                        st.session_state["user"] = profile
                        prods = list_products()
                        if prods:
                            st.session_state["active_product_id"] = prods[0]["id"]
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")
            st.caption(
                "Demo credentials: `demo@reviewsense.local` / `DemoPass123!`  \n"
                "Admin credentials: `admin@reviewsense.local` / `AdminPass123!`"
            )

        with tab_signup:
            with st.form("signup_form"):
                new_name = st.text_input("Display Name", placeholder="Alex Rivera")
                new_email = st.text_input("Email Address", placeholder="alex@company.com")
                new_pw = st.text_input("Password (min 6 chars)", type="password")
                new_pw2 = st.text_input("Confirm Password", type="password")
                submit_signup = st.form_submit_button("Create Account", width="stretch")
                if submit_signup:
                    if new_pw != new_pw2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, profile = register_user(new_email, new_pw, new_name, role="user")
                        if ok and profile:
                            st.session_state["user"] = profile
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


def _render_home_signed_in() -> None:
    user = st.session_state["user"]
    counts = get_table_counts()
    products = list_products()
    active_id = st.session_state.get("active_product_id")
    active_prod = next((p for p in products if p["id"] == active_id), products[0] if products else None)

    st.markdown(
        f"""
        <div class="rs-hero">
            <h1>Welcome back, {html.escape(user['display_name'])}</h1>
            <p>Active workspace: <strong>{html.escape(active_prod['name'] if active_prod else 'None selected')}</strong>
            — explore dashboards, run batch CSV sentiment analysis, or inspect model metrics from the sidebar.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Workspaces", f"{len(products):,}")
    m2.metric("Total Stored Reviews", f"{counts.get('reviews', 0):,}")
    m3.metric("Saved Predictions", f"{counts.get('predictions', 0):,}")
    m4.metric("Analysis Jobs", f"{counts.get('analysis_jobs', 0):,}")

    st.write("")
    st.subheader("Quick Navigation")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.page_link("pages/1_Overview_Dashboard.py", label="📈 Overview Dashboard", width="stretch")
        st.caption("KPIs, Donut, Trends, and Aspect sentiment bars.")
    with c2:
        st.page_link("pages/2_Analyze_Reviews.py", label="🔍 Analyze Reviews", width="stretch")
        st.caption("Single review live highlighter & Batch CSV uploader.")
    with c3:
        st.page_link("pages/3_Review_Explorer.py", label="🔎 Review Explorer", width="stretch")
        st.caption("Search, filter mismatches & formula-safe CSV export.")
    with c4:
        st.page_link("pages/4_Admin_and_Model.py", label="🛠️ Admin & Model", width="stretch")
        st.caption("Confusion matrix, benchmarks, DB stats & audit log.")

    st.write("")
    with st.expander("Your Workspaces Summary", expanded=True):
        if products:
            st.dataframe(
                [
                    {
                        "ID": p["id"],
                        "Workspace": p["name"],
                        "SKU": p["sku"] or "—",
                        "Reviews": p["review_count"],
                        "Description": p["description"] or "",
                    }
                    for p in products
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No workspaces yet. Create one from the sidebar.")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _bootstrap_database()
    _ensure_session_defaults()
    _render_sidebar()

    if st.session_state.get("user") is None:
        _render_auth_gate()
    else:
        _render_home_signed_in()


if __name__ == "__main__":
    main()
