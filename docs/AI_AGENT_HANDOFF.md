# AI Agent Handoff — ReviewSense

## Purpose

This document enables any future engineer or autonomous coding agent to pick up **ReviewSense** immediately with full context and zero re-discovery overhead.

## Key Paths

- **Project Root:** `reviewsense/`
- **Raw Datasets (gitignored, DO NOT MODIFY):**
  - `data/raw/Reviews.csv` (Amazon Fine Food Reviews, 568,454 rows)
  - `data/raw/database.sqlite` (identical `Reviews` table snapshot)
  - `data/raw/hashes.txt` (original MD5 checksums)
- **Sample Data (committed):**
  - `data/sample/synthetic_reviews.csv` (300 rows for fast CI/tests)
  - `data/sample/demo_food_reviews_500.csv` (500 real reviews for instant demos)
- **Winning Model Artifacts:**
  - `models/sentiment_logreg_v1.joblib`
  - `models/model_metadata.json`
- **Configuration:**
  - `config/settings.yaml` (non-secret defaults & aspect keyword dictionary)
  - `.streamlit/config.toml` (theme & 50 MB upload cap)
  - `.env.example` (template for optional `DATABASE_URL`, `GEMINI_API_KEY`, `HF_TOKEN`)
- **Agent Memory:**
  - `.agent/CONTEXT.md`
  - `.agent/PROGRESS.md`

## Core Conventions

1. **Always import text cleaning from `src/text_cleaning.py`.** Never duplicate regex logic inside scripts or UI pages.
2. **Never pass unescaped review text into `st.markdown(..., unsafe_allow_html=True)`.** Always wrap text with `html.escape()`.
3. **Neutralize CSV exports with `src.data_service.to_safe_csv_bytes()`.**
4. **Never commit `data/raw/`, `data/processed/`, `data/*.db`, `.env`, or `.streamlit/secrets.toml`.**
5. **Preserve Windows/Linux path compatibility** via `pathlib.Path`.

## Common Commands

```powershell
# Re-run preprocessing & training
.venv\Scripts\python.exe scripts/preprocess.py
.venv\Scripts\python.exe scripts/train.py

# Run quality gates
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m ruff check .

# Launch app locally
.venv\Scripts\streamlit.exe run app.py
```
