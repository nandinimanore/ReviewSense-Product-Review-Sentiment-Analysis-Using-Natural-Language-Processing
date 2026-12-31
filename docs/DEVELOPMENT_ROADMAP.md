# Development Roadmap — ReviewSense

| Phase | Milestone | Key Deliverables | Status |
| --- | --- | --- | --- |
| **Phase 1** | Workspace Audit & Foundation | Exact `reviewsense/` folder layout, raw dataset preservation (`MD5` verified), `.gitignore`, `.env.example`, `.streamlit/config.toml`, `requirements.txt`, `.venv` | Complete |
| **Phase 2** | Blueprint Docs & Agent Memory | All 16 engineering markdown specs in `docs/` + `.agent/CONTEXT.md` + `.agent/PROGRESS.md` grounded in real dataset stats | Complete |
| **Phase 3** | Data Engineering & ML Pipeline | `src/text_cleaning.py`, `synthetic_reviews.csv`, leakage-free `preprocess.py`, `train.py` (5-fold CV benchmark), `.joblib` + `model_metadata.json`, `demo_food_reviews_500.csv` | Complete |
| **Phase 4** | Core Services, Database & Auth | `config.py`, `db.py` (7 tables + auto-seed), `auth.py` (bcrypt), `ml_service.py`, `aspect_service.py`, `data_service.py` | Complete |
| **Phase 5** | Multi-Page Streamlit App | `app.py` + 4 interactive pages (`Overview`, `Analyze`, `Explorer`, `Admin & Model`) | Complete |
| **Phase 6** | QA, CI/CD & Final Hardening | `pytest` suite, `ruff check .`, static/code review, `.github/workflows/ci.yml`, headless Streamlit smoke test, deployment checklist | Complete |

## Post-v1.0 Future Enhancements

- Optional multilingual sentiment routing when `HF_TOKEN` is configured.
- Scheduled drift monitoring comparing incoming batch confidence distributions against baseline test scores.
- Automated email/Slack alerts when product-level negative aspect spikes cross configured thresholds.
- Fine-tuned DistilBERT / DeBERTa comparison benchmark notebook for GPU environments.
