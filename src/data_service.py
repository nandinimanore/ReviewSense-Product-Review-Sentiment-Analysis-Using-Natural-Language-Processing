"""CSV upload validation, column auto-mapping, batch enrichment, and safe export."""

from __future__ import annotations

import io
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.aspect_service import extract_aspects_batch
from src.config import get_settings
from src.ml_service import predict_batch

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "text": ("text", "body", "review", "review_text", "content", "comment", "feedback", "message"),
    "summary": ("summary", "title", "headline", "subject", "review_title"),
    "score": ("score", "rating", "stars", "star_rating", "overall"),
    "time": ("time", "date", "timestamp", "created_at", "review_date", "review_time"),
    "product_id": ("productid", "product_id", "asin", "sku", "item_id", "product"),
    "review_id": ("id", "review_id", "external_id"),
    "reviewer": ("profilename", "profile_name", "reviewer", "author", "user_name", "username"),
    "helpful_yes": ("helpfulnessnumerator", "helpful_yes", "helpful_votes"),
    "helpful_total": ("helpfulnessdenominator", "helpful_total", "total_votes"),
}

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def neutralize_csv_formula(value: object) -> object:
    """Prevent spreadsheet formula injection by prefixing risky cells with ``'``."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_dataframe_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with all string columns neutralized against formula injection."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if safe_df[col].dtype == object or str(safe_df[col].dtype).startswith("str"):
            safe_df[col] = safe_df[col].map(neutralize_csv_formula)
    return safe_df


def to_safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes with formula-injection neutralization."""
    safe_df = sanitize_dataframe_for_export(df)
    return safe_df.to_csv(index=False).encode("utf-8")


def validate_csv_upload(
    file_bytes: bytes,
    filename: str,
    *,
    max_mb: int | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Validate uploaded CSV size, extension, encoding, and row limits."""
    settings = get_settings()
    limit_mb = max_mb if max_mb is not None else settings.max_upload_mb
    limit_rows = max_rows if max_rows is not None else settings.max_upload_rows

    if not filename or not filename.lower().endswith(".csv"):
        raise ValueError("Only `.csv` files are accepted.")

    if not file_bytes:
        raise ValueError("The uploaded CSV file is empty.")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > limit_mb:
        raise ValueError(
            f"File size ({size_mb:.2f} MB) exceeds the {limit_mb} MB upload limit."
        )

    df: pd.DataFrame | None = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df is None:
        raise ValueError("Could not decode CSV file as UTF-8 or Latin-1.")

    if len(df) == 0:
        raise ValueError("The uploaded CSV contains zero data rows.")

    if len(df) > limit_rows:
        raise ValueError(
            f"CSV has {len(df):,} rows, exceeding the maximum allowed {limit_rows:,} rows."
        )

    return df


def auto_map_columns(columns: Iterable[str]) -> dict[str, str | None]:
    """Match arbitrary CSV headers to canonical ReviewSense fields."""
    col_list = list(columns)
    lower_lookup = {c.strip().lower(): c for c in col_list}
    mapping: dict[str, str | None] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        matched: str | None = None
        for alias in aliases:
            if alias in lower_lookup:
                matched = lower_lookup[alias]
                break
        mapping[canonical] = matched
    return mapping


def parse_review_date(value: object) -> datetime | None:
    """Parse Unix epoch timestamps or ISO date strings into naive UTC datetimes."""
    if value is None or (not isinstance(value, str) and value != value):
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value
    # Numeric Unix epoch seconds (or milliseconds).
    if isinstance(value, (int, float)):
        try:
            ts = float(value)
            if ts > 1e12:
                ts /= 1000.0
            if ts <= 0:
                return None
            return datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None)
        except (OSError, OverflowError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return parse_review_date(int(text))
    try:
        dt = pd.to_datetime(text, utc=True, errors="coerce")
        if pd.isna(dt):
            return None
        return dt.to_pydatetime().replace(tzinfo=None)
    except Exception:
        return None


def _safe_int(value: object) -> int | None:
    if value is None or (not isinstance(value, str) and value != value):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def process_dataframe(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    *,
    model_path: str | None = None,
) -> pd.DataFrame:
    """Run batch sentiment prediction, explainability, mismatch, and aspect extraction."""
    text_col = mapping.get("text")
    if not text_col or text_col not in df.columns:
        raise ValueError("A valid review text column mapping is required.")

    summary_col = mapping.get("summary")
    score_col = mapping.get("score")
    time_col = mapping.get("time")
    product_col = mapping.get("product_id")
    review_id_col = mapping.get("review_id")
    reviewer_col = mapping.get("reviewer")
    help_yes_col = mapping.get("helpful_yes")
    help_tot_col = mapping.get("helpful_total")

    texts = ["" if pd.isna(v) else str(v) for v in df[text_col].tolist()]
    summaries = (
        ["" if pd.isna(v) else str(v) for v in df[summary_col].tolist()]
        if summary_col and summary_col in df.columns
        else [""] * len(texts)
    )
    scores: list[int | None] = (
        [_safe_int(v) for v in df[score_col].tolist()]
        if score_col and score_col in df.columns
        else [None] * len(texts)
    )

    preds = predict_batch(texts, summaries=summaries, scores=scores, model_path=model_path)
    combined_for_aspects = [f"{s} {b}".strip() for s, b in zip(summaries, texts, strict=True)]
    aspects_list = extract_aspects_batch(combined_for_aspects)

    dates = (
        [parse_review_date(v) for v in df[time_col].tolist()]
        if time_col and time_col in df.columns
        else [None] * len(texts)
    )
    ext_pids = (
        [None if pd.isna(v) else str(v) for v in df[product_col].tolist()]
        if product_col and product_col in df.columns
        else [None] * len(texts)
    )
    ext_rids = (
        [None if pd.isna(v) else str(v) for v in df[review_id_col].tolist()]
        if review_id_col and review_id_col in df.columns
        else [None] * len(texts)
    )
    reviewers = (
        ["Anonymous" if pd.isna(v) else str(v) for v in df[reviewer_col].tolist()]
        if reviewer_col and reviewer_col in df.columns
        else ["Anonymous"] * len(texts)
    )
    help_yes = (
        [_safe_int(v) or 0 for v in df[help_yes_col].tolist()]
        if help_yes_col and help_yes_col in df.columns
        else [0] * len(texts)
    )
    help_tot = (
        [_safe_int(v) or 0 for v in df[help_tot_col].tolist()]
        if help_tot_col and help_tot_col in df.columns
        else [0] * len(texts)
    )

    rows: list[dict[str, Any]] = []
    for idx, pred in enumerate(preds):
        triggers_payload = {
            "positive": pred["positive_triggers"],
            "negative": pred["negative_triggers"],
        }
        rows.append(
            {
                "external_review_id": ext_rids[idx],
                "external_product_id": ext_pids[idx],
                "reviewer_name": reviewers[idx],
                "star_rating": scores[idx],
                "helpful_yes": help_yes[idx],
                "helpful_total": help_tot[idx],
                "summary": summaries[idx],
                "body": texts[idx],
                "cleaned_text": pred["cleaned_text"],
                "review_date": dates[idx],
                "sentiment_label": pred["label"],
                "label_id": pred["label_id"],
                "confidence": pred["confidence"],
                "prob_negative": pred["probabilities"]["negative"],
                "prob_neutral": pred["probabilities"]["neutral"],
                "prob_positive": pred["probabilities"]["positive"],
                "is_mismatch": pred["mismatch"],
                "mismatch_reason": pred["mismatch_reason"],
                "aspects_json": json.dumps(aspects_list[idx]),
                "aspects": ", ".join(aspects_list[idx]),
                "triggers_json": json.dumps(triggers_payload),
                "model_version": pred["model_version"],
            }
        )
    return pd.DataFrame(rows)
