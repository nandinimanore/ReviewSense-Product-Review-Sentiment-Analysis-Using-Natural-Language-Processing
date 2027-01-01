# Deployment Plan — Streamlit Community Cloud

## Prerequisites

- A GitHub account with a repository containing the `reviewsense/` project.
- Confirm `.gitignore` excludes `data/raw/`, `data/processed/`, `data/*.db`, `.env`, `.streamlit/secrets.toml`, and `logs/`.
- Confirm `models/sentiment_logreg_v1.joblib` is `< 50 MB` and `models/model_metadata.json` is committed.
- Confirm `data/sample/demo_food_reviews_500.csv` and `data/sample/synthetic_reviews.csv` are committed.

## 4-Step Deployment Guide

1. **Push repository to GitHub:**
   Commit the `reviewsense/` source, `models/`, `config/`, `data/sample/`, `docs/`, `tests/`, `.streamlit/config.toml`, and `requirements.txt` to your GitHub repo (`main` branch).
2. **Open Streamlit Community Cloud:**
   Sign in at [https://share.streamlit.io](https://share.streamlit.io) using your GitHub account and click **Create app**.
3. **Configure App Entrypoint:**
   - Select your repository and branch (`main`).
   - Set **Main file path** to `app.py` (or `reviewsense/app.py` if deployed from a monorepo root).
   - Under **Advanced settings**, choose Python **3.11** (or **3.12**).
4. **Deploy & Optional Secrets:**
   - Click **Deploy**. On first startup, ReviewSense creates `data/reviewsense.db`, seeds the demo workspace with 500 real analyzed reviews, and loads the cached model.
   - *(Optional)* To persist user uploads across container restarts, add a free Neon or Supabase PostgreSQL URI in **App Settings → Secrets**:

```toml
# .streamlit/secrets.toml (configured in Streamlit Cloud UI, NEVER committed)
DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@HOST/DBNAME?sslmode=require"
# Optional AI integrations:
# GEMINI_API_KEY = "your-gemini-api-key"
# HF_TOKEN = "your-huggingface-token"
```

## Post-Deployment Verification Checklist

- [ ] App loads with zero stack traces and displays login/signup + **Try Demo Workspace**.
- [ ] Overview Dashboard renders KPIs, Donut, Trend Line, Aspect bars, and per-sentiment Word Clouds from seeded demo data.
- [ ] Single Review Analyzer classifies negative negated reviews (e.g., `"not good at all"`) as `negative` and displays highlighted trigger words.
- [ ] Batch CSV Uploader accepts `data/sample/demo_food_reviews_500.csv` and persists results cleanly.
- [ ] Review Explorer filters by mismatch and exports formula-safe CSV.
- [ ] Admin & Model page displays active model metrics and interactive Confusion Matrix.
