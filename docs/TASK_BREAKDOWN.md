# Task Breakdown — ReviewSense

## Phase 1 — Setup
- [x] Audit workspace files (`Reviews.csv`, `database.sqlite`, `hashes.txt`) and installed tools
- [x] Create exact `reviewsense/` directory hierarchy
- [x] Move raw datasets safely into `data/raw/` and verify MD5 integrity
- [x] Write `.gitignore`, `.env.example`, `.streamlit/config.toml`, `config/settings.yaml`, `requirements.txt`
- [x] Create `.venv` and confirm core dependencies

## Phase 2 — Documentation & Memory
- [x] Write all 16 blueprint markdown documents under `docs/`
- [x] Populate `.agent/CONTEXT.md` and `.agent/PROGRESS.md`

## Phase 3 — Data Engineering & ML Pipeline
- [x] Implement `src/text_cleaning.py` with negation preservation
- [x] Generate `data/sample/synthetic_reviews.csv` (300 rows)
- [x] Run `scripts/preprocess.py` on `data/raw/Reviews.csv` (dedup before split, 70/15/15)
- [x] Export `data/sample/demo_food_reviews_500.csv`
- [x] Run `scripts/train.py` benchmarking Multinomial NB, Logistic Regression, and calibrated LinearSVC
- [x] Save `models/sentiment_logreg_v1.joblib` (< 50 MB) and `models/model_metadata.json`
- [x] Create EDA & benchmark notebooks under `notebooks/`

## Phase 4 — Core Services, DB & Auth
- [x] Implement `src/config.py`
- [x] Implement `src/db.py` (7 tables, auto-init SQLite, idempotent demo seeding)
- [x] Implement `src/auth.py` (bcrypt register/login, role checks)
- [x] Implement `src/ml_service.py` (cached loader, prediction, token attribution, mismatch flag)
- [x] Implement `src/aspect_service.py` (9 product/food aspects + summary aggregation)
- [x] Implement `src/data_service.py` (upload validation, alias mapping, batch inference, formula-safe export)

## Phase 5 — Multi-Page Streamlit App
- [x] Implement `app.py` (Auth gate, Try Demo Workspace, Workspace selector/creator)
- [x] Implement `pages/1_Overview_Dashboard.py`
- [x] Implement `pages/2_Analyze_Reviews.py`
- [x] Implement `pages/3_Review_Explorer.py`
- [x] Implement `pages/4_Admin_and_Model.py`

## Phase 6 — Testing, Review & CI/CD
- [x] Write `tests/test_text_cleaning.py`, `test_ml_pipeline.py`, `test_data_service.py`, `test_db_and_auth.py`
- [x] Achieve 100% pass on `pytest -v` and `ruff check .`
- [x] Configure `.github/workflows/ci.yml`
- [x] Run headless Streamlit `AppTest` and `py_compile` smoke tests
- [x] Verify `.gitignore` coverage and model artifact size (< 50 MB)
- [x] Write `README.md` and final summary
