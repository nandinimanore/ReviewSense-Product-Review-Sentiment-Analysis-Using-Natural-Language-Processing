# ReviewSense — Agent Context Memory

## Mission
Build **ReviewSense — Product Review Sentiment Analysis Using Natural Language Processing** as a complete, production-oriented multi-page **Streamlit** web application ready for **Streamlit Community Cloud** (`$0/month`).

## Environment & Tooling Audit (Phase 1)
- **OS:** Windows (PowerShell 5.1)
- **Project Root:** `C:\Users\Pratiksha\OneDrive\Desktop\Sentiment Analysis\reviewsense`
- **Python:** `3.14.6` via Anaconda (`C:\Users\Pratiksha\anaconda3\python.exe`), mirrored into `.venv` (`--system-site-packages`)
- **Installed Core Libraries:** `pandas 3.0.3`, `numpy 2.4.6`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `plotly 6.7.0`, `SQLAlchemy 2.0.51`, `bcrypt 5.0.0`, `streamlit 1.58.0`, `pytest 9.0.3`, `ruff`, `PyYAML 6.0.3`, `python-dotenv`, `pyarrow 23.0.1`
- **Extension / CLI Availability Check:**
  - `gsd`: Not installed as CLI / VS Code extension -> using `.agent/CONTEXT.md` + `.agent/PROGRESS.md` GSD-structured phase/acceptance tracking locally.
  - `ralph`: Not installed as CLI / VS Code extension -> executing native iterative build -> test -> diagnose -> fix Ralph Loops directly in terminal.
  - `coderabbit` / `cr`: Not installed as CLI / VS Code extension -> performing thorough local static analysis with `ruff check .`, `py_compile`, and manual security/edge-case code review after Phases 3, 4, 5, and 6.
  - `git`: Not installed on PATH (`NOT_FOUND`). Deployment docs include standard GitHub push steps for the user once Git is available.

## Preserved Raw Datasets (`data/raw/`, Gitignored — Never Modify)
- `data/raw/Reviews.csv` — `300,904,694` bytes (`286.97 MiB`), `568,454` rows, MD5 `C3C950AE0BE8B0736477C89D052D33FD` (verified)
- `data/raw/database.sqlite` — `372,798,464` bytes (`355.53 MiB`), table `Reviews` (`568,454` rows), MD5 `A50334684F230502A9CE984CB749514F` (verified)
- `data/raw/hashes.txt` — `277` bytes (reference manifest)

## Key Architecture Decisions
1. **Unified Cleaning:** `src/text_cleaning.py` preserves negations (`not`, `no`, `never`, `don't`, `won't`, `can't`, etc.) and strips `<br />`, HTML tags, and URLs. Used identically in training and live serving.
2. **Leakage Prevention:** Deduplicate on `(ProductId, normalized_text)` and remove cross-variant duplicate texts (`UserId, Time, Text` = `174,562` duplicate rows in raw data!) before stratified 70/15/15 split.
3. **Model Footprint:** Winning scikit-learn `Pipeline` saved to `models/sentiment_logreg_v1.joblib` must be `< 50 MB` for GitHub & Streamlit Community Cloud.
4. **Security Floor:** `bcrypt` password hashing (UTF-8 safe truncation for `bcrypt 5.0`), `html.escape()` on all rendered user review tokens, `<= 50 MB` / `<= 25,000 rows` CSV upload limits, and formula-injection neutralization (`'`).
5. **Zero Mandatory API Keys:** `GEMINI_API_KEY` and `HF_TOKEN` remain optional and env-gated.
