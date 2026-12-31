# API & Internal Service Contract Catalog — ReviewSense

ReviewSense runs as a unified Streamlit application without exposing a separate REST microservice. Instead, it maintains clean, strictly typed **internal Python service contracts** under `src/` plus two optional env-gated external HTTP integrations.

## 1. Internal Python Service Contracts

### 1.1 `src.config.Settings`
- `get_settings() -> Settings`: Loads configuration from `config/settings.yaml`, environment variables / `.env`, and `st.secrets` (when running inside Streamlit).
- Fields: `database_url`, `model_path`, `model_metadata_path`, `max_upload_mb`, `max_upload_rows`, `mismatch_threshold`, `aspects`, `gemini_api_key`, `hf_token`.

### 1.2 `src.text_cleaning`
- `clean_text(text: object, *, preserve_punctuation: bool = False) -> str`
- `combine_summary_and_text(summary: object, body: object) -> str`
- `batch_clean_texts(texts: Iterable[object]) -> list[str]`
- `normalize_for_dedup(text: str) -> str`

### 1.3 `src.ml_service`
- `load_model(model_path: str | Path | None = None) -> Pipeline`: Loads serialized joblib pipeline once (cached).
- `load_metadata(metadata_path: str | Path | None = None) -> dict[str, Any]`: Reads `models/model_metadata.json`.
- `predict_review(text: str, summary: str = "", score: int | None = None, *, top_k: int = 8) -> dict[str, Any]`:
  Returns:
  ```json
  {
    "label": "positive",
    "label_id": 2,
    "confidence": 0.9412,
    "probabilities": {"negative": 0.0182, "neutral": 0.0406, "positive": 0.9412},
    "positive_triggers": [{"token": "delicious", "weight": 1.84}],
    "negative_triggers": [],
    "mismatch": false,
    "mismatch_reason": null,
    "cleaned_text": "...",
    "model_version": "sentiment_logreg_v1"
  }
  ```
- `predict_batch(texts: list[str], summaries: list[str] | None = None, scores: list[int | None] | None = None) -> list[dict[str, Any]]`

### 1.4 `src.aspect_service`
- `extract_aspects(text: str) -> list[str]`: Returns sorted list of matched aspect names.
- `summarize_aspects(records: Iterable[tuple[str, str]]) -> pd.DataFrame`: Aggregates `(text, sentiment_label)` tuples into positive/neutral/negative counts per aspect.

### 1.5 `src.data_service`
- `validate_csv_upload(file_bytes: bytes, filename: str, max_mb: int = 50, max_rows: int = 25000) -> pd.DataFrame`
- `auto_map_columns(columns: Iterable[str]) -> dict[str, str | None]`
- `process_dataframe(df: pd.DataFrame, mapping: dict[str, str | None], ...) -> pd.DataFrame`
- `neutralize_csv_formula(value: object) -> object`
- `to_safe_csv_bytes(df: pd.DataFrame) -> bytes`

### 1.6 `src.db`
- `init_db(database_url: str | None = None) -> Engine`: Creates tables if missing and returns engine.
- `seed_demo_data(session: Session) -> None`: Idempotently creates demo user, demo product workspace, active model registry entry, and analyzed `demo_food_reviews_500.csv`.
- `get_session() -> Iterator[Session]`: Context manager with commit/rollback safety.
- Query & write helpers: `create_product`, `list_products`, `save_analysis_batch`, `query_reviews`, `compute_dashboard_stats`, `log_audit_event`, `get_table_counts`, `list_audit_logs`.

### 1.7 `src.auth`
- `hash_password(password: str) -> str`
- `verify_password(password: str, password_hash: str) -> bool`
- `register_user(email: str, password: str, display_name: str, role: str = "user") -> tuple[bool, str]`
- `authenticate_user(email: str, password: str) -> dict[str, Any] | None`

## 2. Optional External HTTP APIs (Env-Gated)

| Provider | Env Var | Endpoint | Purpose | Fallback when Unset |
| --- | --- | --- | --- | --- |
| Google Gemini | `GEMINI_API_KEY` | `generativelanguage.googleapis.com` | Executive narrative summary of current dashboard filters | Button disabled with clear info banner; deterministic summary stats shown |
| Hugging Face | `HF_TOKEN` | `api-inference.huggingface.co` | Optional comparison against a hosted transformer | Local `.joblib` pipeline remains 100% active |
