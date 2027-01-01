# ReviewSense — Execution Progress (GSD Tracking) — 100% Complete

## Extension Status Note
- **GSD:** CLI/extension not detected in shell; executed GSD-aligned spec-driven tracking in `.agent/CONTEXT.md`, `.agent/PROGRESS.md`, and `docs/ACCEPTANCE_CRITERIA.md`.
- **Ralph Loop:** CLI/extension not detected in shell; executed iterative build → test → diagnose → fix loops directly (fixed slow Windows CV/training config, unused notebook import, and verified all gates green).
- **CodeRabbit:** CLI/extension not detected in shell; executed `ruff check .` + manual security/edge-case reviews across Phases 3, 4, 5, and 6 (verified `html.escape()` XSS protection, `bcrypt` 5.0 72-byte safety, SQL parameterization, CSV formula-injection neutralization, upload caps, and `.gitignore` exclusions).

## Phase Checklist

- [x] **Phase 1 — Workspace Audit, Exact Folder Structure & Setup**
  - Audited `Reviews.csv` (300,904,694 B), `database.sqlite` (372,798,464 B), `hashes.txt` (277 B)
  - Created full `reviewsense/` directory hierarchy
  - Safely moved all 3 raw files into `data/raw/` and verified MD5 hashes unchanged
  - Created `.gitignore`, `.env.example`, `.streamlit/config.toml`, `config/settings.yaml`, `requirements.txt`, and `.venv`
  - Ran full 568,454-row EDA audit (`logs/raw_dataset_audit.json`)

- [x] **Phase 2 — All 16 Blueprint Markdown Files & Agent Memory**
  - Generated all 16 documents under `docs/` grounded in actual `Reviews.csv` & `database.sqlite` stats
  - Created `.agent/CONTEXT.md` and `.agent/PROGRESS.md`

- [x] **Phase 3 — Data Engineering & ML Pipeline (`Reviews.csv`)**
  - Implemented `src/text_cleaning.py` (HTML/URL stripping, negation preservation)
  - Generated `data/sample/synthetic_reviews.csv` (300 rows)
  - Ran `scripts/preprocess.py`: 568,454 raw → 394,356 unique deduplicated texts → 75,000 balanced 70/15/15 splits (`52,500` / `11,250` / `11,250`) + `data/sample/demo_food_reviews_500.csv`
  - Ran optimized `scripts/train.py` (98.3s CPU, 3-fold CV benchmark):
    - `MultinomialNB`: CV F1 `0.7358 ± 0.0010`, Test Macro F1 `0.7331`
    - **`LogisticRegression` (Winner):** CV F1 `0.7555 ± 0.0013`, Test Macro F1 **`0.7583`**, Test Accuracy **`0.7583`**, Latency **`0.2327 ms/rev`**
    - `CalibratedLinearSVC`: CV F1 `0.7492 ± 0.0004`, Test Macro F1 `0.7559`
  - Saved `models/sentiment_logreg_v1.joblib` (**0.43 MB**, < 50 MB limit) and `models/model_metadata.json`
  - Created `notebooks/01_eda_reviews.ipynb` and `notebooks/02_model_benchmark.ipynb`

- [x] **Phase 4 — Core Services, Database & Auth**
  - Implemented `src/config.py`, `src/db.py` (7 tables + idempotent 500-review demo seeding), `src/auth.py` (bcrypt), `src/ml_service.py` (cached inference + token attribution + mismatch detection + safe HTML highlighting), `src/aspect_service.py` (9 food/product aspects), `src/data_service.py` (validation, alias mapping, batch scoring, formula-safe CSV export)

- [x] **Phase 5 — Multi-Page Streamlit Application**
  - Implemented `app.py` and all 4 pages (`1_Overview_Dashboard.py`, `2_Analyze_Reviews.py`, `3_Review_Explorer.py`, `4_Admin_and_Model.py`)

- [x] **Phase 6 — Testing, Code Review, CI/CD & Final Verification**
  - Wrote 4 `pytest` test modules -> **28/28 passed (`14.71s`)**
  - `ruff check .` -> **All checks passed!**
  - `py_compile` -> **20/20 files OK**
  - Headless Streamlit `AppTest` -> **5/5 pages OK (`exceptions=0`)**
  - Created `.github/workflows/ci.yml` and `README.md`
  - Verified `.gitignore` excludes `data/raw/`, `data/processed/`, `data/*.db`, `.env`, `.streamlit/secrets.toml`, `logs/`
  - Updated `docs/DATASET_SPECIFICATION.md` and `.agent/PROGRESS.md` with real measured metrics

## Resumption Checkpoint — Verification & Hardening Pass
- **Verified Previous Checkpoint:** Re-ran all claimed gates on the untouched codebase before changing anything — `pytest` **28/28 passed**, `ruff check .` **All checks passed**, `py_compile` **20/20 OK**, headless Streamlit `AppTest` **5/5 pages rendered with 0 exceptions**. Claims confirmed against actual code.
- **Finding (fixed) — Deprecated Streamlit API:** `use_container_width=True` emits `DeprecationWarning: will be removed after 2025-12-31` (now past deadline) on Streamlit `1.58.0`. Migrated all **31 occurrences** across `app.py`, `pages/1_Overview_Dashboard.py`, `pages/2_Analyze_Reviews.py`, `pages/3_Review_Explorer.py`, `pages/4_Admin_and_Model.py` to the supported `width="stretch"` API. Confirmed every affected widget (`button`, `form_submit_button`, `download_button`, `dataframe`, `plotly_chart`, `page_link`) exposes the `width` parameter.
- **Finding (fixed) — Documentation Drift:** `docs/TASK_BREAKDOWN.md` left Phase 3–6 unchecked and `docs/DEVELOPMENT_ROADMAP.md` reported Phase 3 "In Progress" / Phases 4–6 "Planned" despite the verified-complete implementation. Both synced to **Complete**.
- **Post-Fix Gates (re-run):** `pytest` **28/28 passed**, `ruff check .` **All checks passed**, `py_compile` **20/20 OK**, `AppTest` **5/5 pages clean with zero deprecation warnings**.
- **Next Execution Step:** Project meets its defined v1.0 completion criteria. Remaining actions are optional/user-gated only — push to GitHub and deploy on Streamlit Community Cloud (requires user credentials; never performed autonomously).

## Resumption Checkpoint 2 — Dependency Floor & Metric-Label Consistency Pass
- **Verified Previous Checkpoint (untouched codebase):** `pytest` **28/28 passed**, `ruff check .` **All checks passed**, `py_compile` **OK**, headless Streamlit `AppTest` **5/5 pages, 0 exceptions** (re-verified with `DeprecationWarning` promoted to error — zero warnings). Git state confirmed: branch `main`, working tree clean, `0` ahead / `0` behind `origin/main` (repo already pushed to GitHub).
- **Finding (fixed) — Under-permissive dependency floor:** `requirements.txt` allowed `streamlit>=1.39.0`, but the app calls `width="stretch"` on `st.plotly_chart`/`st.dataframe`/`st.button`/`st.download_button`/`st.form_submit_button`/`st.page_link`. The `width` parameter on `st.plotly_chart` was **introduced in Streamlit 1.51.0**, so installing 1.39–1.50 would raise `TypeError`. Raised the floor to `streamlit>=1.51.0,<2.0.0`.
- **Finding (fixed) — CV fold-count label drift:** The production model uses **3-fold** stratified CV (`models/model_metadata.json` `cv_folds: 3`; `scripts/train.py` `CV_FOLDS = 3`), but five surfaces still claimed "5-fold": Admin page subheader, `docs/DEVELOPMENT_ROADMAP.md`, `docs/PROJECT_OVERVIEW.md`, `docs/ARCHITECTURE.md`, and `notebooks/02_model_benchmark.ipynb`. The Admin page subheader is now rendered dynamically from `meta["cv_folds"]` (drift-proof); all prose/notebook references synced to **3-fold**.
- **Post-Fix Gates (re-run):** `pytest` **28/28 passed**, `ruff check .` **All checks passed**, `py_compile` **OK**, notebook JSON **valid**, `AppTest` **5/5 pages, 0 exceptions**. Confirmed zero residual "5-fold" references repo-wide.
- **Next Execution Step:** No pending code work. Optional/user-gated only — deploy on Streamlit Community Cloud (requires user credentials; never performed autonomously).

## Resumption Checkpoint 3 — New Feature: Sentiment Word Clouds (Dashboard)
- **Trigger:** User requested a visible new feature (no errors existed; app was already complete).
- **Feature added:** A new **"☁️ Word Clouds by Sentiment"** section on the Overview Dashboard with 4 tabs (**Positive**, **Neutral**, **Negative**, **All Reviews**), rendered from cleaned review `body` text via `src.text_cleaning.clean_text` with an e-commerce/English stopword filter and per-sentiment colormaps.
- **Files modified:** `pages/1_Overview_Dashboard.py` (new section + imports), `requirements.txt` (added `wordcloud>=1.9.0,<2.0.0`), `README.md`, `docs/PRD.md` (FR-05), `docs/TECH_STACK.md` (stack row + Streamlit floor `>=1.51.0`), `docs/DEPLOYMENT_PLAN.md` (verification checklist).
- **New dependency:** `wordcloud==1.9.6` installed into `.venv` (wheel, no compiler needed) and pinned in `requirements.txt`.
- **Bug found & fixed during implementation:** Initial colormap `"Viridis"` raised `ValueError: 'Viridis' is not a valid value for name` on the "All Reviews" tab (matplotlib colormap names are case-sensitive → must be lowercase `"viridis"`). Caught by `AppTest`, corrected, re-verified.
- **Post-Feature Gates (re-run):** `pytest` **28/28 passed**, `ruff check .` **All checks passed**, `AppTest` **5/5 pages, 0 exceptions** (Dashboard renders **4 word-cloud images** + **4 tabs**, zero deprecation warnings). Live server `http://localhost:8501` healthy (`/_stcore/health` → `200 ok`).
- **Next Execution Step:** Feature is complete and uncommitted. Optional/user-gated: commit + push, or deploy on Streamlit Community Cloud (requires user credentials).

## Resumption Checkpoint 4 — Three Differentiator Features (Integrity, Sarcasm, Root-Cause Network)
- **Trigger:** User asked what could make the project unique vs. comparable student projects, then selected three features to build: **#1 Fake/Spam Detector**, **#3 Root-Cause + Aspect Co-occurrence Graph**, **#2 Sarcasm Detector**.
- **#1 Review Integrity / Fake-Spam Detector — new `src/integrity_service.py`:**
  - Detects exact duplicates, **near-duplicates (MinHash + LSH banding:** word 3-shingles, Mersenne prime `2^31-1`, 24 permutations, 8 bands, Jaccard ≥ 0.80 confirmation), over-confident predictions (≥ 0.995), reviewer bursts (≥ 6), single-day review floods (≥ 10), and extreme-rating short text (≤ 15 chars).
  - Adds columns `duplicate_count`, `fake_score` (0–100, weighted), `fake_flags`, `fake_reason`, `is_suspicious`. Any single conclusive signal (`STRONG_FLAGS` = exact/near duplicate, over-confident) forces `is_suspicious=True`; otherwise the weighted sum ≥ `SUSPICIOUS_THRESHOLD` (50). Near-dup stage capped at `max_near_dup_docs=4000` for latency.
  - Integrated into `pages/3_Review_Explorer.py`: new **Suspicious Only** toggle, 4 integrity metrics (Screened / Suspicious / Duplicate Signals / Burst-Bot Signals), integrity columns in the table + CSV export, and a per-review flag warning in the expanded card.
- **#2 Sarcasm & Tricky-Review Detector — new `src/sarcasm_service.py`:**
  - `detect_sarcasm(text, summary)` / `detect_sarcasm_batch(...)` returning `is_sarcastic`, `score` (0–1), `signals`, `note` (`SARCASM_THRESHOLD = 0.5`).
  - 7 signals: explicit idioms, praise + negative event, praise + negative emoji, laughter emoji, gratitude + complaint, quoted praise, trailing ellipsis.
  - Integrated into `pages/2_Analyze_Reviews.py`: new **🙃 Sarcastic** example button (5-column row) and a sarcasm warning callout.
- **#3 Sentiment Root-Cause & Aspect Network — new `src/insight_service.py`:**
  - `build_aspect_cooccurrence()` (nodes/edges, alphabetically-canonical edge keys), `compute_network_layout()` (deterministic circular layout), `compute_root_cause()` using a **two-proportion z-test** via `math.erfc` (no SciPy), and `two_proportion_z_test()`.
  - Root-cause columns: `aspect, prior_total, recent_total, prior_neg_rate, recent_neg_rate, delta_pp, p_value, significant, verdict` (Worsening / Improving / Stable).
  - Integrated into `pages/1_Overview_Dashboard.py` as **"🧭 Sentiment Root-Cause & Aspect Network"**: Plotly co-occurrence graph (nodes sized by mentions) + "Drivers of Change" table, with a data-driven fallback window split when the 30/30-day windows yield no rows.
  - `result.attrs["reference_date"]` stored as a **string** to avoid the pandas `attrs` JSON-serialization `UserWarning`.
- **New tests:** `tests/test_integrity_service.py` (7), `tests/test_sarcasm_service.py` (7), `tests/test_insight_service.py` (6) — **+20** tests.
- **Bugs found & fixed during implementation:**
  1. Single strong signals scored below the sum threshold — raised `WEIGHT_EXACT_DUPLICATE` 40 → 50 and added `STRONG_FLAGS` so any conclusive signal forces suspicion.
  2. Co-occurrence edge-key ordering — edges canonicalize the pair alphabetically (`"Flavor|Taste"`), test corrected accordingly.
  3. Ruff `F841` unused `lowered` in `sarcasm_service.py` — removed.
  4. Pandas `attrs` `Timestamp` serialization warning — stored `reference_date` as string.
- **Post-Feature Gates (re-run, all green):** `pytest` **48/48 passed (24.02s)**, `ruff check .` **All checks passed!**, `py_compile` **exit 0**, headless Streamlit `AppTest` **5/5 pages, 0 exceptions** (DeprecationWarning promoted to error).
- **Functional verification on real demo data (500 reviews):** root-cause computes rows (all "Stable" — correct for demo data), network = 9 nodes / 36 edges, integrity = `{total: 500, suspicious: 2, duplicates: 0, over_confident: 2, bursts: 0}`, sarcasm correctly flags the test review at 100% with 3 signals, `attrs` serializable = True.
- **Docs updated:** `README.md` (Key Features + structure), `.agent/PROGRESS.md` (this checkpoint).
- **Next Execution Step:** Features complete. Optional/user-gated: commit + push to GitHub, or deploy on Streamlit Community Cloud (requires user credentials; never performed autonomously).

## Resumption Checkpoint 5 — FastAPI REST API + UI Theme Polish
- **Trigger:** User requested a FastAPI REST layer over the existing services, an optional API client with graceful local fallback, a cohesive dashboard UI theme, targeted UI fixes, API tests, and README API docs.
- **New `api/` package (FastAPI + Pydantic v2 + CORS):**
  - `api/main.py` wraps the EXISTING `src/` services (no logic duplication): `/health` (service status + active model version/algorithm), `POST /api/v1/predict` (sentiment + probabilities + highlighted trigger HTML + aspects + sarcasm + optional star-rating mismatch), `POST /api/v1/predict/batch` (up to `MAX_BATCH_SIZE = 500`, `413` when exceeded), `POST /api/v1/integrity/check` (fake_score & integrity flags), `GET /api/v1/analytics/{product_id}` (KPIs, aspect breakdown, aspect network, drivers of change; `404` when empty), `GET /api/v1/model/metrics` (contents of `models/model_metadata.json`; `404` when absent).
  - `CORSMiddleware(allow_origins=["*"])`, `lifespan` context manager runs `init_db()`, auto Swagger UI at `/docs`, OpenAPI at `/openapi.json`.
- **New `src/api_client.py`:** `predict_review(...)` routes to FastAPI when `API_BASE_URL` is set and `/health` is reachable (`lru_cache`d 1.5 s probe); on ANY failure it seamlessly falls back to local `src.ml_service.predict_review`, so Streamlit Community Cloud (no `API_BASE_URL`) never breaks. httpx import is optional/defensive.
- **New `src/ui_theme.py`:** shared `THEME_CSS` + `inject_theme()`/`get_css()` (polished KPI metric cards, rounded containers/expanders/forms, subtle borders, crisp badges, sidebar branding) plus `hero()` and `badge()` helpers (both `html.escape()`-safe). Imported into `app.py` and all 4 pages.
- **Targeted UI fixes (features/logic preserved):**
  1. `pages/4_Admin_and_Model.py` — algorithm KPI now renders a short label via `_ALGORITHM_LABELS` (`LogisticRegression → LogReg`, `MultinomialNB → NaiveBayes`, `CalibratedLinearSVC → LinearSVC`) with the full name in the tooltip, fixing the "LogisticRe…" truncation.
  2. `pages/1_Overview_Dashboard.py` — Executive Snapshot "Top complaint aspect" now selected by **highest negative % rate** (min 5 mentions), not raw negative count.
  3. `app.py` — Admin credentials removed from the public login caption (only the Demo user credentials remain).
  4. `pages/2_Analyze_Reviews.py` — single-review path now calls `predict_review` from `src.api_client` (with automatic local fallback).
  5. Replaced inline `CUSTOM_CSS` in `app.py` with the shared `inject_theme()`.
- **`requirements.txt`:** added `fastapi>=0.115.0,<1.0.0`, `uvicorn[standard]>=0.30.0,<1.0.0`, `httpx>=0.27.0,<1.0.0`; kept `streamlit>=1.51.0,<2.0.0`.
- **New tests:** `tests/test_api.py` (8 tests via `fastapi.testclient.TestClient`) covering `/health`, `/api/v1/predict` (happy path + sarcasm + rating mismatch), `/api/v1/predict/batch` (+ oversized `422`), `/api/v1/integrity/check`, `/api/v1/model/metrics`.
- **Functional verification:** `uvicorn api.main:app --port 8000` starts cleanly; `/health` → `{status: ok, model_version: sentiment_logreg_v1, algorithm: LogisticRegression, database: sqlite}`; `/docs` → 200; `/openapi.json` lists all 6 endpoints; `/api/v1/analytics/1` → 200 with real demo data (500 reviews, 9 aspects, 9 nodes, 36 edges, 8 drivers, 3 mismatches).
- **Post-Change Gates (all green):** `pytest` **56/56 passed** (48 prior + 8 API), `ruff check .` **All checks passed!**, `py_compile` **exit 0**, headless Streamlit `AppTest` **5/5 pages, 0 exceptions**.
- **Docs updated:** `README.md` (new REST API section with endpoint table, Swagger `/docs` screenshot guide, and a Python `httpx` example), `.agent/PROGRESS.md` (this checkpoint).
- **Next Execution Step:** API + UI polish complete. Optional/user-gated: commit + push to GitHub, or deploy on Streamlit Community Cloud (requires user credentials; never performed autonomously).

## Resumption Checkpoint 6 — Executive PDF Report + Side-by-Side Product Comparison
- **Trigger:** User requested two portfolio-grade features (one-click PDF executive report + product comparison page), plus tests/verification, with no regression to existing functionality, tests, or Streamlit Community Cloud compatibility.
- **#1 One-Click Executive PDF Report — new `src/report_service.py`** (pure-Python `reportlab`, zero API keys):
  - Deterministic helpers: `compute_kpis(df)` (total, pos/neu/neg %, avg rating, mismatch alerts/% , suspicious reviews/%), `pick_top_aspects(aspect_df)` (praised = max positive; complaint = **highest negative % rate with ≥ 5 mentions**), `build_takeaways(...)` (KPI-derived bullets), and `generate_executive_pdf(workspace_name, df, *, model_version, macro_f1, generated_at) -> bytes`.
  - Renders a 1–2 page A4 report: title, workspace + generation timestamp, active model version & Macro F1, a KPI table, a top praised/complaint aspect table, numbered recommended actions, and a footnote. Reuses existing `summarize_aspects` / `score_integrity` / `summarize_integrity`.
  - **Overview Dashboard integration:** added a cached builder `_build_executive_pdf(...)` (`@st.cache_data`, underscore-prefixed `_df` to skip hashing) and a **"⬇️ Download Executive PDF Report"** `st.download_button` in a new "📄 Executive Report" section, wrapped in a graceful `try/except` warning fallback.
- **#2 Side-by-Side Product Comparison — new `pages/5_Compare_Products.py` + `src/compare_service.py`:**
  - `compare_service.py` (Streamlit-free, unit-testable): `compute_metrics(df)`, `metric_deltas(a, b)` (**B − A**), `overall_winner(a, b)` (directional count via `HIGHER_IS_BETTER`, ties/neutral skipped), `shared_aspect_negative(aspect_a, aspect_b)` (inner-join on shared aspects with `delta_pp`, sorted desc), and `split_workspace_for_comparison(df)` (prefers top-2 `external_product_id` with ≥ 5 reviews, else early/recent half split by `review_date`).
  - `5_Compare_Products.py`: two-workspace mode with A/B selectboxes (auto internal split if same workspace selected) plus **single-workspace demo fallback** so the page is never empty; 6 metric delta cards (HTML-escaped), grouped Plotly sentiment-% bar chart, grouped horizontal aspect-negative-% bar chart, automated **Winner/Verdict** block (`st.success`/`st.info`), weakest-aspect callouts, and a full comparison table in an expander — all styled via `src/ui_theme.py`.
- **New dependency:** `reportlab>=4.0.0,<5.0.0` added to `requirements.txt` (pure Python → works on Windows + Streamlit Cloud; installed `reportlab==4.5.1`).
- **New tests:** `tests/test_report_and_compare.py` (**9 tests**) — PDF bytes start with `b"%PDF"` and are non-empty; empty-workspace PDF still valid; KPI accuracy; `pick_top_aspects` uses negative rate + min mentions; metric delta accuracy; `overall_winner` directional count (`(0, 3)`); `shared_aspect_negative` deltas; single-workspace split fallback; top-2 ProductId split preference.
- **Functional verification on real demo data (500 reviews):** single workspace "Amazon Fine Food — Demo Catalog" → `split_workspace_for_comparison` produced **Early Period (250) vs Recent Period (250)**; metrics A `{pos 54.0, neu 22.0, neg 24.0, avg 3.56, mismatch 0.8, suspicious 0.8}` vs B `{pos 52.8, neu 23.2, neg 24.0, avg 3.58, mismatch 0.4, suspicious 0.0}`; `overall_winner` = `(1, 3)`; 9 shared aspects; PDF = **3302 bytes**, magic `b'%PDF-'`.
- **Post-Feature Gates (all green):** `pytest` **65/65 passed** (56 prior + 9 new), `ruff check .` **All checks passed!**, `py_compile` **exit 0 (32 files)**, headless Streamlit `AppTest` **6/6 pages, 0 exceptions**.
- **Docs updated:** `README.md` (two new Key Features bullets + `pages/` & `src/` structure lines), `.agent/PROGRESS.md` (this checkpoint).
- **Next Execution Step:** Both features complete and committed. Optional/user-gated: deploy on Streamlit Community Cloud (requires user credentials; never performed autonomously).
