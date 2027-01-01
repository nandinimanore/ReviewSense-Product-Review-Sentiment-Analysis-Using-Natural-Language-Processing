# ReviewSense — Product Review Sentiment Analysis

**ReviewSense** is a production-oriented, multi-page **Streamlit** web application for **Product Review Sentiment Analysis Using Natural Language Processing**, trained on the **Amazon Fine Food Reviews** corpus (`568,454` raw reviews → `394,356` deduplicated unique texts → `75,000` balanced 70/15/15 splits) and designed for **\$0/month Streamlit Community Cloud** deployment.

## Key Features

- **Calibrated 3-Class Sentiment NLP:** Distinguishes `negative` (1–2★), `neutral` (3★), and `positive` (4–5★) reviews with negation-preserving text cleaning (`not`, `no`, `never`, `don't`, `won't`, `can't`).
- **Achieved Model Performance (`models/sentiment_logreg_v1.joblib`, `0.43 MB`):** `LogisticRegression` won 3-fold CV (`0.7555 ± 0.0013`) with **Test Accuracy `75.83%`**, **Test Macro F1 `0.7583`**, and **`0.233 ms/review`** latency across `11,250` held-out balanced reviews.
- **Word-Level Explainability:** Highlights positive and negative trigger words using native `coef_ * tfidf_value` attribution (safely escaped via `html.escape()` against XSS).
- **Aspect-Based Sentiment Mining:** Tracks 9 product/food dimensions (`taste`, `flavor`, `freshness`, `quality`, `packaging`, `delivery`, `price`, `value`, `ingredients`).
- **Interactive Sentiment Word Clouds:** Per-sentiment (`positive`/`neutral`/`negative`) and combined word clouds on the Overview Dashboard, rendered from cleaned review text with e-commerce stopword filtering.
- **Rating-vs-Sentiment Mismatch Detection:** Flags high-star reviews with strongly negative text and low-star reviews with glowing praise.
- **🚩 Review Integrity / Fake-Spam Detector:** Screens incoming reviews for **exact & near-duplicate text** (MinHash + LSH banding, word 3-shingles, Jaccard confirmation), **over-confident predictions**, **reviewer bursts**, **single-day review floods**, and **extreme-rating short text** — producing a per-review `fake_score` (0–100) and explainable flags on the Review Explorer.
- **🙃 Sarcasm & Tricky-Review Detector:** Flags ironic reviews where praise wraps a negative event ("*Great machine… broke on day one*"), laughter emoji, gratitude-plus-complaint, quoted praise, and trailing-ellipsis hedging — surfaced with plain-language signals on the Analyze page.
- **🧭 Sentiment Root-Cause & Aspect Network:** A Plotly co-occurrence graph linking the 9 product aspects, plus a **two-proportion z-test** "Drivers of Change" table that statistically separates **worsening vs improving** aspects between a prior and recent window.
- **📄 One-Click Executive PDF Report:** Generates a polished 1–2 page PDF (pure-Python `reportlab`, no API keys required) with a KPI table (totals, sentiment shares, avg rating, mismatch & suspicious counts), top praised / top complaint aspects, and deterministic recommended actions — downloadable straight from the Overview Dashboard.
- **⚖️ Side-by-Side Product Comparison:** A dedicated page benchmarking two workspaces head-to-head on sentiment mix, ratings, mismatch %, suspicious %, and shared-aspect negative rates, with an automatic "Winner / Verdict" summary. When only one workspace exists it falls back to a built-in split comparison (top-2 product IDs, else early vs. recent period) so the page is never empty.
- **Batch CSV Upload & Persistence:** Auto-maps column aliases (`Text`/`body`/`review`, `Summary`/`title`, `Score`/`rating`, `Time`/`date`, `ProductId`), validates `<= 50 MB` / `<= 25,000 rows`, saves to SQLite (`data/reviewsense.db`) or PostgreSQL (`DATABASE_URL`), and exports formula-injection-safe CSVs.
- **Optional REST API (FastAPI):** The same NLP pipeline is exposed over HTTP with auto-generated Swagger docs at `/docs`. The Streamlit app calls it automatically when `API_BASE_URL` is set, and silently falls back to in-process inference otherwise.
- **Auth & Demo Workspace:** `bcrypt`-hashed login/signup plus one-click **Try Demo Workspace** preloaded with **500 real analyzed Amazon Fine Food Reviews**.
- **Zero Mandatory API Keys:** 100% local core operation. Optional env-gated hooks for `GEMINI_API_KEY` and `HF_TOKEN`.

## Quickstart (Local)

```powershell
# 1. Activate environment (or create venv and install requirements)
pip install -r requirements.txt

# 2. Run Streamlit app
streamlit run app.py
```

Open `http://localhost:8501` and click **Try Demo Workspace (500 Real Reviews)**.

- **Demo credentials:** `demo@reviewsense.local` / `DemoPass123!`
- **Admin credentials:** `admin@reviewsense.local` / `AdminPass123!`

## Reproducing the ML Pipeline

```powershell
python scripts/generate_synthetic_reviews.py   # Writes data/sample/synthetic_reviews.csv (300 rows)
python scripts/preprocess.py                   # Cleans Reviews.csv, deduplicates, builds 70/15/15 splits
python scripts/train.py                        # Benchmarks NB / LogReg / LinearSVC & saves winning .joblib
```

## REST API (FastAPI, Optional)

The identical pipeline runs as a standalone HTTP service, reusing the same `src/` service functions — no logic is duplicated.

```powershell
uvicorn api.main:app --port 8000 --reload
```

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status + active model version |
| `POST` | `/api/v1/predict` | Single review: sentiment, probabilities, highlighted triggers, aspects, sarcasm, optional star-rating mismatch |
| `POST` | `/api/v1/predict/batch` | Analyze up to **500** reviews in one JSON request |
| `POST` | `/api/v1/integrity/check` | `fake_score` + integrity flags per review |
| `GET` | `/api/v1/analytics/{product_id}` | KPIs, aspect breakdown, co-occurrence network, drivers of change |
| `GET` | `/api/v1/model/metrics` | Contents of `models/model_metadata.json` |

### Interactive Swagger docs

Open **http://localhost:8000/docs** for the built-in Swagger UI (auto-generated from the Pydantic v2 schemas).

1. Expand `POST /api/v1/predict` → **Try it out**.
2. Paste a body, e.g. a sarcastic 5-star review:

```json
{
  "text": "Oh great, another \"premium\" product. It broke on day one. Brilliant quality 👎",
  "summary": "Thanks for nothing!",
  "star_rating": 5
}
```

3. Click **Execute** — the response includes `label`, `probabilities`, `positive_triggers`, `negative_triggers`, `highlighted_html`, `aspects`, `sarcasm`, and `mismatch`.
4. Screenshot tip: capture the `/docs` page with the expanded endpoint to document the API in your report.

### Example: single prediction

```python
import httpx

resp = httpx.post(
    "http://localhost:8000/api/v1/predict",
    json={"text": "Delicious and fresh, great value!", "star_rating": 5},
    timeout=10,
)
print(resp.json())
```

### Streamlit ↔ API integration

Set `API_BASE_URL` (e.g. `http://localhost:8000`) and the Streamlit app routes single-review inference through FastAPI via `src/api_client.py`. When the variable is unset — or the service is unreachable — every call transparently falls back to local, in-process inference, so the Streamlit Community Cloud deployment never breaks.

## Quality Checks

```powershell
pytest -v
ruff check .
```

## Project Structure

```text
reviewsense/
├── .streamlit/config.toml        # Theme & 50 MB upload cap
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff + pytest + py_compile)
├── .agent/                       # Agent context & GSD progress tracking
├── config/settings.yaml          # Non-secret defaults & aspect keyword dictionary
├── data/
│   ├── raw/                      # Preserved datasets (gitignored)
│   ├── processed/                # Train/val/test parquet splits (gitignored)
│   └── sample/                   # Committed synthetic_reviews.csv & demo_food_reviews_500.csv
├── docs/                         # Complete 16-document blueprint
├── models/                       # sentiment_logreg_v1.joblib (<50 MB) & model_metadata.json
├── notebooks/                    # 01_eda_reviews.ipynb & 02_model_benchmark.ipynb
├── pages/                        # Overview, Analyze, Explorer, Admin & Model, Compare Products
├── scripts/                      # generate_synthetic_reviews.py, preprocess.py, train.py
├── src/                          # config, text_cleaning, ml, aspect, data, db, auth, integrity, sarcasm, insight, report, compare
├── tests/                        # Unit & integration pytest suite
└── app.py                        # Streamlit entrypoint
```

## Deploying to Streamlit Community Cloud (4 Steps)

1. Push the repository to GitHub (ensure `.gitignore` excludes `data/raw/`, `data/processed/`, `*.db`, `.env`, and `.streamlit/secrets.toml`).
2. Visit [https://share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your repo/branch and set **Main file path** to `app.py` (Python **3.11**).
4. Click **Deploy** *(optional: add `DATABASE_URL`, `GEMINI_API_KEY`, or `HF_TOKEN` under App Settings → Secrets)*.
