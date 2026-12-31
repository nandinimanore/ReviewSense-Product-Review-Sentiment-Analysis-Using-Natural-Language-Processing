# Architecture — ReviewSense

## 1. High-Level Streamlit Application Architecture

```mermaid
flowchart LR
    U[User / Analyst / Admin] --> APP[Streamlit Multi-Page App]
    subgraph UI["Streamlit Presentation Layer"]
        APP --> P0[app.py: Auth Gate & Workspace]
        APP --> P1[1_Overview_Dashboard.py]
        APP --> P2[2_Analyze_Reviews.py]
        APP --> P3[3_Review_Explorer.py]
        APP --> P4[4_Admin_and_Model.py]
    end

    subgraph SVC["Core Python Services (src/)"]
        CFG[config.py]
        AUTH[auth.py]
        ML[ml_service.py]
        ASP[aspect_service.py]
        DATA[data_service.py]
        CLEAN[text_cleaning.py]
        DB[db.py - SQLAlchemy 2.0]
    end

    UI --> SVC
    ML --> CLEAN
    DATA --> CLEAN
    ML --> MOD[(models/sentiment_logreg_v1.joblib)]
    DB --> SQL[(SQLite data/reviewsense.db or PostgreSQL)]
    CFG -. optional .-> GEM[Gemini API]
    CFG -. optional .-> HF[Hugging Face API]
```

## 2. Offline ML Training & Promotion Pipeline

```mermaid
flowchart TD
    RAW[(data/raw/Reviews.csv)] --> PREP[scripts/preprocess.py]
    PREP --> CLEAN[src/text_cleaning.py]
    CLEAN --> DEDUP["Deduplicate on (ProductId, normalized_text)"]
    DEDUP --> MAP["Map Score: 1-2 neg, 3 neu, 4-5 pos"]
    MAP --> SPLIT["Balanced Stratified Split: 70% Train / 15% Val / 15% Test"]
    SPLIT --> PROC[(data/processed/*.parquet)]
    SPLIT --> DEMO[(data/sample/demo_food_reviews_500.csv)]
    PROC --> TRAIN[scripts/train.py]
    TRAIN --> CV["5-fold StratifiedKFold Benchmark: NB vs LogReg vs LinearSVC"]
    CV --> BEST["Save Best Pipeline < 50 MB"]
    BEST --> JOBLIB[(models/sentiment_logreg_v1.joblib)]
    BEST --> META[(models/model_metadata.json)]
```

## 3. Batch CSV Analysis Flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as 2_Analyze_Reviews.py
    participant DS as data_service.py
    participant ML as ml_service.py
    participant AS as aspect_service.py
    participant DB as db.py

    U->>UI: Upload CSV (<=50 MB, <=25k rows)
    UI->>DS: validate_csv_upload(bytes, filename)
    DS-->>UI: Validated DataFrame + auto-mapped aliases
    U->>UI: Confirm mapping & click Run Batch Analysis
    UI->>DS: process_dataframe(...)
    DS->>ML: predict_batch(texts, summaries, scores)
    ML-->>DS: labels, probs, triggers, mismatch flags
    DS->>AS: extract_aspects(text)
    AS-->>DS: matched aspect tags
    DS-->>UI: Enriched results DataFrame
    UI->>DB: save_analysis_batch(job, reviews, predictions)
    DB-->>UI: Persisted job summary
    UI-->>U: Success banner + KPIs + preview table
```

## 4. Key Architectural Invariants

1. **Single Source of Truth for Text Cleaning:** Both `scripts/preprocess.py` and `src/ml_service.py` import `src/text_cleaning.py`, eliminating train/serve skew.
2. **Cached Model Loading:** The `.joblib` pipeline is loaded once per server process via `@st.cache_resource` (with a safe fallback cache outside Streamlit).
3. **Zero Raw HTML Injection:** Review text rendered in Streamlit highlighters escapes every character with `html.escape()` before wrapping matched trigger tokens in `<span>` tags.
4. **Decoupled Services:** Every module under `src/` can be imported and unit-tested cleanly without launching a Streamlit server.
