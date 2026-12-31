# Software Requirements Specification (SRS) — ReviewSense

## 1. System Overview

ReviewSense is a Python 3.11+ web application built on **Streamlit**, **Plotly**, **scikit-learn**, and **SQLAlchemy 2.0**. It serves both interactive single-review analysis and high-throughput batch CSV classification over a persistent relational database.

## 2. Functional Requirements

### 2.1 Text Preprocessing & Cleaning (`src/text_cleaning.py`)
- Convert text to lowercase.
- Replace `<br />` tags with whitespace and strip all remaining HTML tags; decode HTML entities.
- Remove URLs (`http://`, `https://`, `www.`) and ASCII control characters.
- Normalize smart apostrophes (`’`, `‘`) to `'`.
- Preserve negation words (`no`, `not`, `never`, `don't`, `won't`, `can't`, etc.).
- Provide identical cleaning logic during offline model training and online Streamlit inference.

### 2.2 Sentiment Inference & Explainability (`src/ml_service.py`)
- Load `models/sentiment_logreg_v1.joblib` once via cached singleton (`@st.cache_resource` wrapper safe for non-Streamlit contexts).
- Output per review:
  - `label`: `negative` (0), `neutral` (1), or `positive` (2)
  - `probabilities`: dict mapping each class to calibrated probability summing to `1.0`
  - `confidence`: max class probability in `[0, 1]`
  - `positive_triggers` / `negative_triggers`: top weighted tokens derived from `coef_ * tfidf_value`
  - `mismatch`: boolean flag when provided star rating (`1–5`) strongly disagrees with predicted sentiment polarity (`1–2` vs `positive`, or `4–5` vs `negative`, with confidence ≥ `mismatch_threshold`).

### 2.3 Aspect Extraction (`src/aspect_service.py`)
- Load keyword dictionaries from `config/settings.yaml`.
- Match 9 food/product aspects using word-boundary regular expressions.
- Aggregate mention counts and sentiment breakdowns per aspect across DataFrames or DB records.

### 2.4 Data Ingestion & Safe Export (`src/data_service.py`)
- Reject non-CSV files, files exceeding `50 MB`, or files exceeding `25,000 rows`.
- Auto-map column aliases case-insensitively:
  - Text: `Text`, `text`, `body`, `review`, `review_text`, `content`, `comment`
  - Summary: `Summary`, `summary`, `title`, `headline`
  - Score: `Score`, `score`, `rating`, `stars`, `star_rating`
  - Time: `Time`, `time`, `date`, `timestamp`, `created_at`
  - ProductId: `ProductId`, `product_id`, `asin`, `sku`, `item_id`
- Parse Unix timestamps and ISO date strings into UTC datetimes.
- On CSV export, neutralize formula injection by prefixing values starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with a single quote (`'`).

### 2.5 Persistence (`src/db.py`)
- Manage 7 normalized tables via SQLAlchemy 2.0 ORM: `users`, `products`, `analysis_jobs`, `reviews`, `predictions`, `model_registry`, `audit_logs`.
- Auto-create SQLite database at `data/reviewsense.db` if `DATABASE_URL` is unset; support PostgreSQL URLs transparently.
- Auto-seed demo user, demo workspace, active model record, and analyzed `demo_food_reviews_500.csv` rows idempotently on first launch.

### 2.6 Authentication & Security (`src/auth.py`)
- Hash passwords with `bcrypt` (cost factor 12, UTF-8 byte-length validated/truncated safely for `bcrypt >= 5.0`).
- Support `user` and `admin` roles.
- Never interpolate unescaped user review content into raw HTML (`html.escape` applied to every token rendered inside highlight spans).

## 3. Non-Functional Requirements

| Category | Requirement |
| --- | --- |
| **Performance** | Batch inference of 500 reviews completes in < 3 seconds on standard CPU hardware. |
| **Reliability** | App starts cleanly even when optional API keys are absent or invalid. |
| **Portability** | Works identically on Windows, macOS, Linux, and Streamlit Community Cloud. |
| **Maintainability** | Passes `ruff check .` with zero errors; modular `src/` packages decoupled from Streamlit widgets. |
| **Data Integrity** | Original `data/raw/` datasets are never mutated or committed to Git. |
| **Accessibility** | High-contrast semantic colors (positive emerald, neutral slate, negative rose) with textual labels (never color-only meaning). |
