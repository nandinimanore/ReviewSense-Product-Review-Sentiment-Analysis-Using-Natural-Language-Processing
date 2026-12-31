"""Tests for CSV upload validation, column mapping, batch scoring, and formula-safe export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_service import (
    auto_map_columns,
    neutralize_csv_formula,
    parse_review_date,
    process_dataframe,
    to_safe_csv_bytes,
    validate_csv_upload,
)

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CSV = ROOT / "data" / "sample" / "synthetic_reviews.csv"


def test_validate_csv_upload_accepts_synthetic() -> None:
    raw_bytes = SYNTHETIC_CSV.read_bytes()
    df = validate_csv_upload(raw_bytes, "synthetic_reviews.csv")
    assert len(df) == 300
    assert "Text" in df.columns


def test_validate_csv_upload_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match=r"\.csv"):
        validate_csv_upload(b"a,b\n1,2", "data.xlsx")

    with pytest.raises(ValueError, match="empty"):
        validate_csv_upload(b"", "empty.csv")

    with pytest.raises(ValueError, match="row"):
        small = "Text\n" + "\n".join(f"review {i}" for i in range(10))
        validate_csv_upload(small.encode("utf-8"), "too_many.csv", max_rows=5)

    with pytest.raises(ValueError, match="MB"):
        validate_csv_upload(b"Text\n" + b"a" * (2 * 1024 * 1024), "huge.csv", max_mb=1)


def test_auto_map_columns_aliases() -> None:
    headers = ["review_id", "ASIN", "Title", "body", "rating", "date"]
    mapping = auto_map_columns(headers)
    assert mapping["review_id"] == "review_id"
    assert mapping["product_id"] == "ASIN"
    assert mapping["summary"] == "Title"
    assert mapping["text"] == "body"
    assert mapping["score"] == "rating"
    assert mapping["time"] == "date"


def test_parse_review_date_variants() -> None:
    dt_unix = parse_review_date(1303862400)
    assert dt_unix is not None and dt_unix.year == 2011

    dt_iso = parse_review_date("2024-06-15T10:30:00Z")
    assert dt_iso is not None and dt_iso.year == 2024 and dt_iso.month == 6

    assert parse_review_date(None) is None
    assert parse_review_date("not-a-date") is None


def test_formula_injection_neutralization() -> None:
    assert neutralize_csv_formula("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert neutralize_csv_formula("+1+2") == "'+1+2"
    assert neutralize_csv_formula("-2+3") == "'-2+3"
    assert neutralize_csv_formula("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert neutralize_csv_formula("normal review") == "normal review"

    df = pd.DataFrame({"summary": ["=HYPERLINK('http://evil')", "Great product"]})
    csv_text = to_safe_csv_bytes(df).decode("utf-8")
    assert "'=HYPERLINK" in csv_text
    assert "Great product" in csv_text


def test_process_dataframe_on_synthetic_subset() -> None:
    df = pd.read_csv(SYNTHETIC_CSV).head(20)
    mapping = auto_map_columns(df.columns)
    enriched = process_dataframe(df, mapping)
    assert len(enriched) == 20
    assert set(enriched["sentiment_label"].unique()).issubset({"positive", "neutral", "negative"})
    assert "aspects_json" in enriched.columns
    assert "triggers_json" in enriched.columns
    assert "is_mismatch" in enriched.columns
