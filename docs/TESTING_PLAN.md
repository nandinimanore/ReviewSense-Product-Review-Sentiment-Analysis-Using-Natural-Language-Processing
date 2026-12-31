# Testing Plan — ReviewSense

## Test Pyramid

| Layer | Suite File | Coverage Focus |
| --- | --- | --- |
| **Unit — NLP Cleaner** | `tests/test_text_cleaning.py` | `<br />` stripping, HTML tag & entity cleanup, URL removal, whitespace collapse, negation preservation, NaN/null guards, deduplication key |
| **Integration — ML Pipeline** | `tests/test_ml_pipeline.py` | Model artifact existence & `< 50 MB` size, metadata schema, positive/negative/negated predictions, probability sum = 1, word-level trigger attribution, mismatch detection, batch inference |
| **Unit/Integration — Data Service** | `tests/test_data_service.py` | Extension/size/row validation, alias auto-mapping (`body`, `review`, `rating`, `title`, `date`), UTC date parsing, batch DataFrame processing, CSV formula-injection neutralization |
| **Integration — DB & Auth** | `tests/test_db_and_auth.py` | Temp SQLite engine creation, all 7 tables present, idempotent demo seeding, `bcrypt` hashing/verification, wrong-password rejection, duplicate email rejection, workspace creation, audit logs, dashboard aggregation |
| **Static Quality & CI** | `.github/workflows/ci.yml` | `ruff check .`, `python -m py_compile`, `pytest -v` on Python 3.11 |
| **UI Smoke Test** | Headless `streamlit.testing.v1.AppTest` | Clean startup of `app.py` and verification that all `pages/*.py` compile and load without uncaught exceptions |

## Ralph Loop Verification Gate

Every phase follows a strict iterative loop:
1. Build / modify modules cleanly.
2. Run targeted verification (`pytest`, `ruff check`, compile check).
3. Diagnose root cause of any failure immediately.
4. Patch and re-run until exit code is `0`.

## Running Tests Locally

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m ruff check .
```
