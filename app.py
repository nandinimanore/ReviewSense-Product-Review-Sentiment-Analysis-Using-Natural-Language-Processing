"""ReviewSense — Streamlit entrypoint & router (Home, Auth Gate, Workspace Selector).

Pages are declared explicitly through :func:`streamlit.navigation` so the
sidebar shows clean, human labels ("Home" instead of the lowercase "app"
filename label) while every existing page keeps its original URL path.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auth import (  # noqa: E402
    authenticate_user,
    get_demo_user,
    is_admin,
    register_user,
    sign_out_user,
)
from src.config import get_settings  # noqa: E402
from src.db import create_product, get_table_counts, init_db, list_products, seed_demo_data  # noqa: E402
from src.ui_theme import (  # noqa: E402
    PALETTE,
    badge,
    inject_theme,
    render_kpi_card,
    render_page_header,
    sidebar_brand,
)

st.set_page_config(
    page_title="ReviewSense — Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Every session-state key that makes up "who is signed in". Sign Out clears the
# whole set, so the app drops straight back to the Home / Sign In screen.
_AUTH_SESSION_KEYS = ("user", "role", "authenticated", "active_product_id")

# Explicit page registry (short handle -> st.Page), populated by `_register_pages`.
_PAGES: dict[str, st.Page] = {}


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


def _register_pages() -> list[st.Page]:
    """Build the sidebar page list, in display order, with explicit clean titles."""
    _PAGES.clear()
    _PAGES.update(
        {
            "home": st.Page(_render_home, title="Home", icon="🏠", default=True),
            "overview": st.Page(
                "pages/1_Overview_Dashboard.py", title="Overview Dashboard", icon="📈"
            ),
            "analyze": st.Page("pages/2_Analyze_Reviews.py", title="Analyze Reviews", icon="🔍"),
            "explorer": st.Page("pages/3_Review_Explorer.py", title="Review Explorer", icon="🔎"),
            "compare": st.Page("pages/5_Compare_Products.py", title="Compare Products", icon="⚖️"),
            "admin": st.Page("pages/4_Admin_and_Model.py", title="Admin & Users", icon="🛠️"),
        }
    )
    return list(_PAGES.values())


def _role_badge_label(user: dict) -> str:
    """Sidebar role badge text: ``User`` / ``Admin`` / ``Demo``."""
    if user.get("is_demo"):
        return "Demo"
    return "Admin" if is_admin(user) else "User"


def _sign_out(active_page_key: str) -> None:
    """Log the sign-out, clear every auth key, and return to the Home / Sign In gate."""
    user = st.session_state.get("user")
    if user:
        sign_out_user(user)

    for key in _AUTH_SESSION_KEYS:
        st.session_state.pop(key, None)

    # Sign Out sits in the shared sidebar, so it can be pressed from any page.
    # Switching back to Home guarantees the Sign In screen is shown immediately.
    if active_page_key != "home" and "home" in _PAGES:
        st.switch_page(_PAGES["home"])
    st.rerun()


def _render_sidebar(active_page_key: str) -> None:
    settings = get_settings()
    with st.sidebar:
        sidebar_brand(settings.app_name, f"v{settings.version} · Sentiment Intelligence")
        st.divider()

        user = st.session_state.get("user")
        if user:
            st.markdown(
                f'<div class="rs-user-card">'
                f'<div class="rs-user-name">{html.escape(str(user["display_name"]))}</div>'
                f'<div class="rs-user-email">{html.escape(str(user["email"]))}</div>'
                f'<div class="rs-user-role">{badge(_role_badge_label(user))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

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
            if st.button("Sign Out", type="primary", width="stretch"):
                _sign_out(active_page_key)
        else:
            st.info("Sign in or click **Try Demo Workspace** to explore preloaded insights.")

        st.divider()
        db_mode = "SQLite (Local)" if settings.is_sqlite else "PostgreSQL (Cloud)"
        st.caption(f"Storage: **{db_mode}**")
        st.caption(
            f"AI Summary: **{'Enabled (Gemini)' if settings.has_gemini else 'Offline Mode'}**"
        )


def _render_auth_gate() -> None:
    render_page_header(
        "ReviewSense Platform",
        "Product Review Sentiment Analysis Using NLP",
        "Calibrated polarity, word-level explainability, aspect mining & mismatch alerts.",
        badges=["LIVE NLP", "LogReg v1", "0.7583 F1"],
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        st.subheader("What you can do right now")
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            with st.container(key="rs-panel-feat-overview"):
                st.markdown("#### 📈 Overview Dashboard")
                st.caption("Track sentiment split, rating averages, weekly/monthly trends, and aspect health.")
        with r1c2:
            with st.container(key="rs-panel-feat-nlp"):
                st.markdown("#### 🔍 Single & Batch NLP")
                st.caption("Analyze individual reviews with highlighted trigger words or upload CSVs up to 25k rows.")
        st.write("")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            with st.container(key="rs-panel-feat-mismatch"):
                st.markdown("#### ⚠️ Mismatch Detection")
                st.caption("Catch 5-star reviews hiding complaints and 1-star reviews expressing praise automatically.")
        with r2c2:
            with st.container(key="rs-panel-feat-safe"):
                st.markdown("#### 🛡️ Safe & Explainable")
                st.caption("100% local TF-IDF + calibrated linear inference, bcrypt auth, and formula-safe exports.")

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
            st.caption("Demo credentials: `demo@reviewsense.local` / `DemoPass123!`")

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

    active_name = active_prod["name"] if active_prod else "None selected"
    render_page_header(
        "Command Center",
        f"Welcome back, {user['display_name']}",
        f"Active workspace: {active_name} — explore dashboards, run batch CSV sentiment "
        "analysis, or inspect model metrics from the sidebar.",
        badges=["LIVE NLP", "LogReg v1", "0.7583 F1"],
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Workspaces", f"{len(products):,}", icon="🗂️", accent_color=PALETTE["primary"])
    with m2:
        render_kpi_card("Stored Reviews", f"{counts.get('reviews', 0):,}", icon="📝", accent_color=PALETTE["indigo"])
    with m3:
        render_kpi_card("Saved Predictions", f"{counts.get('predictions', 0):,}", icon="🤖", accent_color=PALETTE["positive"])
    with m4:
        render_kpi_card("Analysis Jobs", f"{counts.get('analysis_jobs', 0):,}", icon="⚙️", accent_color=PALETTE["warn"])

    st.write("")
    st.subheader("Quick Navigation")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.page_link(_PAGES["overview"], label="📈 Overview Dashboard", width="stretch")
        st.caption("KPIs, Donut, Trends, and Aspect sentiment bars.")
    with c2:
        st.page_link(_PAGES["analyze"], label="🔍 Analyze Reviews", width="stretch")
        st.caption("Single review live highlighter & Batch CSV uploader.")
    with c3:
        st.page_link(_PAGES["explorer"], label="🔎 Review Explorer", width="stretch")
        st.caption("Search, filter mismatches & formula-safe CSV export.")
    with c4:
        st.page_link(_PAGES["admin"], label="🛠️ Admin & Users", width="stretch")
        st.caption("Confusion matrix, benchmarks, sign-in activity & audit log.")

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


def _render_home() -> None:
    """Home page: sign-in gate when signed out, workspace overview when signed in."""
    if st.session_state.get("user") is None:
        _render_auth_gate()
    else:
        _render_home_signed_in()


def main() -> None:
    inject_theme()
    _bootstrap_database()
    _ensure_session_defaults()

    page = st.navigation(_register_pages(), position="sidebar")
    active_page_key = next((key for key, value in _PAGES.items() if value is page), "home")
    _render_sidebar(active_page_key)
    page.run()


if __name__ == "__main__":
    main()
