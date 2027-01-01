# Product Requirements Document (PRD) — ReviewSense

## 1. Product Vision

Empower small-to-medium e-commerce teams, food brands, and analysts to turn raw customer reviews into measurable, explainable product decisions in seconds—without infrastructure overhead or paid AI APIs.

## 2. Problem Statement

E-commerce catalogs accumulate thousands of unstructured customer reviews whose star ratings frequently disagree with the written feedback. Manual triage fails to:

- Detect rising negative sentiment around specific aspects (`packaging`, `delivery`, `freshness`, `taste`).
- Identify mismatched ratings (e.g., 5 stars with complaints about mold or leaking jars).
- Provide transparent evidence behind automated sentiment labels.
- Consolidate historical CSV exports into a searchable, auditable workspace.

## 3. Product Goals & Non-Goals

### In Scope (v1.0)
- Account registration, login, logout (`bcrypt` hashed credentials), plus one-click **Try Demo Workspace**.
- Multi-workspace product catalog scoping (`products` table).
- Pre-seeded demo workspace loaded with 500 real Amazon Fine Food Reviews analyzed at bootstrap.
- Single-review live analysis with probability bars, highlighted trigger words, aspect tags, and mismatch alert.
- Batch CSV upload (`<= 50 MB`, `<= 25,000 rows`) with automatic column alias mapping, progress tracking, DB persistence, and summary preview.
- Overview Dashboard with KPIs, Sentiment Donut, weekly/monthly Trend Line, Positive vs. Negative Aspect Bars, and per-sentiment Word Clouds.
- Review Explorer with keyword search, sentiment filter, star-rating filter, mismatch-only toggle, paginated grid, expandable safe detail view, and formula-safe CSV export.
- Admin & Model console with active model metrics, interactive Confusion Matrix, DB table counts, and audit log viewer.
- Optional env-gated hooks for `GEMINI_API_KEY` (executive summary) and `HF_TOKEN` (remote transformer comparison).

### Out of Scope (v1.0)
- Real-time scraping of Amazon or third-party marketplaces.
- Fine-tuning large language models on GPU clusters.
- Multi-tenant billing/subscription flows.

## 4. Functional Requirements

| ID | Feature | Priority | Description |
| --- | --- | --- | --- |
| FR-01 | Authentication & Demo Gate | P0 | Users can sign up, sign in, or click **Try Demo Workspace** with zero setup. |
| FR-02 | Product Workspaces | P0 | Authenticated users can select or create product workspaces to isolate uploads. |
| FR-03 | Single Review Analyzer | P0 | Paste title, body, and optional star rating (1–5) to see label, probabilities, confidence, trigger words, aspects, and mismatch flag. |
| FR-04 | Batch CSV Upload | P0 | Validate size/row limits, auto-map aliases, run batched inference, save jobs/reviews/predictions to DB. |
| FR-05 | Overview Dashboard | P0 | Render 6 KPIs, Donut chart, Weekly/Monthly Trend Line, Aspect Positive vs. Negative bars, and per-sentiment Word Clouds. |
| FR-06 | Review Explorer | P0 | Search, multi-filter, paginate, inspect highlighted words safely, and export sanitized CSV. |
| FR-07 | Admin & Model Console | P1 | Display `model_metadata.json` metrics, benchmark comparison, interactive Confusion Matrix, DB stats, and audit logs. |
| FR-08 | Optional AI Summary | P2 | When `GEMINI_API_KEY` is configured, offer one-click executive summary generation; otherwise display graceful offline notice. |

## 5. Success Metrics

- **Model Quality:** Macro F1 ≥ 0.72 on held-out 15% stratified test split across 3 classes (`negative`, `neutral`, `positive`).
- **Inference Speed:** Average live inference latency < 5 ms per review on CPU.
- **Artifact Size:** Serialized model `< 50 MB` for fast GitHub & Streamlit Community Cloud cold starts.
- **Reliability:** 100% pass rate on `pytest` suite and `ruff check .` with zero syntax errors.
- **Deployment Cost:** `$0/month` on Streamlit Community Cloud with SQLite (or Neon/Supabase free tier for PostgreSQL).
