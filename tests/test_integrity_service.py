"""Unit tests for fake/spam/duplicate review screening."""

from __future__ import annotations

import pandas as pd

from src.integrity_service import score_integrity, summarize_integrity

_ORIGINAL = (
    "the coffee beans arrived fresh and the aroma was wonderful plus the packaging was "
    "sturdy and delivery was quick overall this product is a great value for the price "
    "and i would buy it again"
)


def _base_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_clean_reviews_are_not_flagged() -> None:
    df = _base_df(
        [
            {
                "review_id": 1,
                "reviewer_name": "Alice",
                "body": "The tea is lovely and the packaging stayed intact on arrival.",
                "summary": "Lovely tea",
                "star_rating": 4,
                "confidence": 0.82,
                "review_date": "2024-03-01",
            },
            {
                "review_id": 2,
                "reviewer_name": "Bob",
                "body": "Delivery was slow but the flavor of the coffee was rich and bold.",
                "summary": "Rich coffee",
                "star_rating": 3,
                "confidence": 0.71,
                "review_date": "2024-03-02",
            },
        ]
    )
    scored = score_integrity(df)
    assert not scored["is_suspicious"].any()
    assert (scored["fake_score"] == 0).all()


def test_exact_duplicates_are_flagged() -> None:
    df = _base_df(
        [
            {
                "reviewer_name": f"user{i}",
                "body": _ORIGINAL,
                "summary": "",
                "star_rating": 5,
                "confidence": 0.6,
                "review_date": "2024-03-01",
            }
            for i in range(3)
        ]
    )
    scored = score_integrity(df)
    assert scored["is_suspicious"].all()
    assert (scored["duplicate_count"] == 2).all()
    assert scored["fake_flags"].map(lambda f: "Exact duplicate text" in f).all()


def test_near_duplicates_are_detected() -> None:
    near = _ORIGINAL.replace("buy it again", "buy it once more")
    assert near != _ORIGINAL
    df = _base_df(
        [
            {
                "reviewer_name": "A",
                "body": _ORIGINAL,
                "summary": "",
                "star_rating": 5,
                "confidence": 0.6,
                "review_date": "2024-03-01",
            },
            {
                "reviewer_name": "B",
                "body": near,
                "summary": "",
                "star_rating": 5,
                "confidence": 0.6,
                "review_date": "2024-03-02",
            },
        ]
    )
    scored = score_integrity(df)
    assert scored["is_suspicious"].all()
    assert (scored["duplicate_count"] >= 1).all()


def test_over_confident_prediction_is_flagged() -> None:
    df = _base_df(
        [
            {
                "reviewer_name": "Bot",
                "body": "Serviceable enough for the price point I paid overall.",
                "summary": "",
                "star_rating": 4,
                "confidence": 0.9999,
                "review_date": "2024-03-01",
            }
        ]
    )
    scored = score_integrity(df)
    assert scored.loc[0, "is_suspicious"]
    assert "Over-confident prediction" in scored.loc[0, "fake_flags"]


def test_reviewer_burst_is_flagged() -> None:
    rows = [
        {
            "reviewer_name": "Spammy",
            "body": f"Review number {i} about this totally reasonable product here.",
            "summary": "",
            "star_rating": 5,
            "confidence": 0.7,
            "review_date": "2024-03-01",
        }
        for i in range(10)
    ]
    scored = score_integrity(pd.DataFrame(rows))
    assert scored["fake_flags"].map(lambda f: "Reviewer posting burst" in f).all()


def test_summarize_integrity_counts() -> None:
    df = _base_df(
        [
            {
                "reviewer_name": f"user{i}",
                "body": _ORIGINAL,
                "summary": "",
                "star_rating": 5,
                "confidence": 0.6,
                "review_date": "2024-03-01",
            }
            for i in range(2)
        ]
        + [
            {
                "reviewer_name": "Clean",
                "body": "A perfectly normal review that should not be flagged by any rule here.",
                "summary": "",
                "star_rating": 4,
                "confidence": 0.7,
                "review_date": "2024-03-05",
            }
        ]
    )
    summary = summarize_integrity(score_integrity(df))
    assert summary["total"] == 3
    assert summary["suspicious"] == 2
    assert summary["duplicates"] >= 2


def test_empty_dataframe_is_safe() -> None:
    scored = score_integrity(pd.DataFrame())
    assert scored.empty
    assert summarize_integrity(scored)["total"] == 0
