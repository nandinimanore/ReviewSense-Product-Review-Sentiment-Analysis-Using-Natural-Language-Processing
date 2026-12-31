# Acceptance Criteria — ReviewSense

| ID | Criterion | Verification Method |
| --- | --- | --- |
| AC-01 | Original dataset files remain intact inside `data/raw/` with unchanged MD5 checksums | `Get-FileHash` vs `data/raw/hashes.txt` |
| AC-02 | `data/raw/`, `data/processed/`, `*.db`, `.env`, `.streamlit/secrets.toml`, `logs/` are ignored by Git | Inspect `.gitignore` |
| AC-03 | `clean_text()` strips `<br />`, HTML tags, and URLs while preserving `not`, `no`, `never`, `don't`, `won't`, `can't` | `tests/test_text_cleaning.py` |
| AC-04 | Deduplication on `(ProductId, normalized_text)` runs strictly before train/val/test split | Code inspection + `scripts/preprocess.py` logs |
| AC-05 | Model artifact `models/sentiment_logreg_v1.joblib` exists, loads cleanly, and is `< 50 MB` | File size check + `tests/test_ml_pipeline.py` |
| AC-06 | `models/model_metadata.json` records benchmark comparison, Macro F1, Accuracy, per-class metrics, confusion matrix, and latency | Inspect JSON + Admin page render |
| AC-07 | SQLite DB initializes automatically with all 7 tables and seeds 500 demo analyzed reviews idempotently | `tests/test_db_and_auth.py` |
| AC-08 | `bcrypt` password hashing works securely without storing plaintext credentials | `tests/test_db_and_auth.py` |
| AC-09 | Batch CSV upload enforces `<= 50 MB` and `<= 25,000 rows`, auto-maps aliases, and flags rating-vs-sentiment mismatches | `tests/test_data_service.py` |
| AC-10 | Exported CSVs neutralize formula injection (`=`, `+`, `-`, `@` prefixed with `'`) | `tests/test_data_service.py` |
| AC-11 | User review text never renders unescaped raw HTML in Streamlit pages | Static code audit (`html.escape`) |
| AC-12 | `pytest -v`, `ruff check .`, `py_compile`, and Streamlit `AppTest` smoke checks pass 100% | Terminal exit code `0` |
