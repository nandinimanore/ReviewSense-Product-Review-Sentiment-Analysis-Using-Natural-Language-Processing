# ReviewSense — Project Overview

## Executive Summary

**ReviewSense** is a production-oriented **Product Review Sentiment Analysis** platform powered by Natural Language Processing (NLP) and delivered as a responsive multi-page **Streamlit** web application ready for free **Streamlit Community Cloud** hosting.

It transforms raw, high-volume customer review feedback (trained on the **Amazon Fine Food Reviews** corpus of **568,454** reviews) into actionable business intelligence:

- **3-class Sentiment Classification** (`negative`, `neutral`, `positive`) with calibrated class probabilities.
- **Word-Level Explainability** highlighting the exact positive and negative trigger words driving every prediction (`coef_ * tfidf_value`).
- **Aspect-Based Sentiment Extraction** across 9 product/food dimensions (`taste`, `flavor`, `freshness`, `quality`, `packaging`, `delivery`, `price`, `value`, `ingredients`).
- **Rating-vs-Sentiment Mismatch Detection** flagging contradictory reviews (e.g., 5-star reviews with strongly negative text, or 1-star reviews with glowing praise) to catch accidental ratings, sarcasm, or review fraud.
- **Batch CSV Processing & Persistence** with automatic column mapping, validation, SQLite/PostgreSQL storage, and formula-injection-safe CSV exports.

## Objectives

1. **Zero-Cost, Single-Stack Deployment:** Ship a complete interactive dashboard, live analyzer, explorer, and admin console with Streamlit alone—no separate Node/React server or paid cloud tier required.
2. **Offline-First Core:** All core ML inference, database persistence, authentication, and visualization run 100% locally with zero API keys required. Optional `GEMINI_API_KEY` and `HF_TOKEN` integrations remain cleanly env-gated.
3. **Explainable & Trustworthy NLP:** Favor a transparent, fast, calibrated TF-IDF + linear model (`< 50 MB` artifact) over opaque heavy transformers for baseline production inference, providing exact per-token attribution in milliseconds.
4. **Leakage-Free ML Rigor:** Deduplicate reviews on `(ProductId, normalized_text)` before stratified splitting, preserve negation tokens (`not`, `no`, `never`, `don't`, `won't`, `can't`), and benchmark multiple estimators via 3-fold stratified cross-validation.
5. **Security by Default:** Hash passwords with `bcrypt`, prevent raw HTML injection of user reviews, cap uploads (`<= 50 MB`, `<= 25,000 rows`), and neutralize CSV formula injection (`=`, `+`, `-`, `@`) on export.

## Target Users

| Persona | Primary Need | Key Pages Used |
| --- | --- | --- |
| **Product / Brand Manager** | Track sentiment shifts, top complaint aspects, and rating anomalies across SKUs | Overview Dashboard, Review Explorer |
| **Customer Experience Analyst** | Analyze single reviews, upload monthly CSV batches, export filtered reports | Analyze Reviews, Review Explorer |
| **ML Engineer / Administrator** | Audit model metrics, confusion matrix, database health, and activity logs | Admin & Model |
| **Portfolio / Stakeholder Reviewer** | Explore live insights immediately without signup friction | Try Demo Workspace |

## Repository Layout

The application is structured inside `reviewsense/` with strict separation between:

- `src/` — reusable core services (`config`, `text_cleaning`, `ml_service`, `aspect_service`, `data_service`, `db`, `auth`)
- `scripts/` — offline synthetic data generation, preprocessing, and model training
- `pages/` — multi-page Streamlit UI views
- `models/` — serialized winning pipeline (`sentiment_logreg_v1.joblib`) and evaluation metadata (`model_metadata.json`)
- `data/` — isolated `raw/` (gitignored), `processed/` (gitignored), and committed `sample/` CSVs
- `tests/` — automated `pytest` verification suite
- `docs/` — full 16-document engineering blueprint
