"""Tests for the executive PDF report and the product-comparison helpers."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.compare_service import (
    compute_metrics,
    metric_deltas,
    overall_winner,
    shared_aspect_negative,
    split_workspace_for_comparison,
)
from src.report_service import compute_kpis, generate_executive_pdf, pick_top_aspects


def _sample_df() -> pd.DataFrame:
    """Four reviews: 2 positive, 1 neutral, 1 negative, with one rating mismatch."""
    return pd.DataFrame(
        [
            {
                "sentiment_label": "positive",
                "star_rating": 5,
                "is_mismatch": False,
                "confidence": 0.91,
                "body": "Wonderful taste and a fresh flavor, packaging arrived intact.",
                "summary": "Loved it",
                "reviewer_name": "Alice",
                "review_date": "2024-03-01",
                "aspects": ["taste", "flavor", "packaging"],
            },
            {
                "sentiment_label": "positive",
                "star_rating": 4,
                "is_mismatch": False,
                "confidence": 0.80,
                "body": "Good value for money and the delivery was quick this time.",
                "summary": "Solid",
                "reviewer_name": "Bob",
                "review_date": "2024-03-02",
                "aspects": ["value", "delivery"],
            },
            {
                "sentiment_label": "neutral",
                "star_rating": 3,
                "is_mismatch": False,
                "confidence": 0.60,
                "body": "It was fine — nothing special about the price or the size.",
                "summary": "Okay",
                "reviewer_name": "Cara",
                "review_date": "2024-03-03",
                "aspects": ["price"],
            },
            {
                "sentiment_label": "negative",
                "star_rating": 5,
                "is_mismatch": True,
                "confidence": 0.88,
                "body": "Stale and moldy on arrival despite the premium price tag.",
                "summary": "Disappointing",
                "reviewer_name": "Dan",
                "review_date": "2024-03-04",
                "aspects": ["freshness", "price"],
            },
        ]
    )


def _metrics_df(pos: int, neu: int, neg: int, ratings: list[int], *, mismatch: int = 0) -> pd.DataFrame:
    labels = ["positive"] * pos + ["neutral"] * neu + ["negative"] * neg
    rows = [
        {
            "sentiment_label": label,
            "star_rating": ratings[i],
            "is_mismatch": i < mismatch,
            "confidence": 0.7,
            "body": f"Review number {i} with a reasonably distinctive wording to avoid duplicates.",
            "summary": "",
            "reviewer_name": f"user{i}",
            "review_date": "2024-03-01",
            "aspects": ["taste"],
        }
        for i, label in enumerate(labels)
    ]
    return pd.DataFrame(rows)


def _aspect_df(rows: list[tuple[str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"aspect": aspect, "aspect_key": aspect.lower(), "negative_pct": negative_pct, "total": total}
            for aspect, negative_pct, total in rows
        ]
    )


# --- Executive PDF report ----------------------------------------------------


def test_generate_executive_pdf_returns_valid_pdf_bytes() -> None:
    pdf = generate_executive_pdf(
        "Amazon Fine Food — Demo Catalog",
        _sample_df(),
        model_version="sentiment_logreg_v1",
        macro_f1=0.7583,
        generated_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    assert isinstance(pdf, bytes)
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 1000


def test_generate_executive_pdf_handles_empty_workspace() -> None:
    pdf = generate_executive_pdf("Empty Workspace", pd.DataFrame())
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 500


def test_compute_kpis_matches_review_data() -> None:
    kpis = compute_kpis(_sample_df())
    assert kpis["total_reviews"] == 4
    assert kpis["pos_pct"] == 50.0
    assert kpis["neu_pct"] == 25.0
    assert kpis["neg_pct"] == 25.0
    assert kpis["mismatch_alerts"] == 1
    assert kpis["avg_rating"] == 4.25


def test_pick_top_aspects_uses_negative_rate_and_min_mentions() -> None:
    aspect_df = pd.DataFrame(
        [
            {"aspect": "Taste", "positive": 30, "negative": 2, "total": 40, "positive_pct": 75.0, "negative_pct": 5.0},
            {"aspect": "Freshness", "positive": 1, "negative": 6, "total": 8, "positive_pct": 12.5, "negative_pct": 75.0},
            # Single mention with 100% negative must NOT win (below the 5-mention floor).
            {"aspect": "Packaging", "positive": 0, "negative": 1, "total": 1, "positive_pct": 0.0, "negative_pct": 100.0},
        ]
    )
    praised, complaint = pick_top_aspects(aspect_df)
    assert praised == "Taste"
    assert complaint == "Freshness"


# --- Product comparison ------------------------------------------------------


def test_compute_metrics_and_deltas_are_accurate() -> None:
    df_a = _metrics_df(pos=2, neu=1, neg=1, ratings=[5, 4, 3, 2])
    df_b = _metrics_df(pos=4, neu=0, neg=0, ratings=[5, 5, 4, 4])

    metrics_a = compute_metrics(df_a)
    metrics_b = compute_metrics(df_b)

    assert metrics_a["total_reviews"] == 4
    assert metrics_a["pos_pct"] == 50.0
    assert metrics_a["neg_pct"] == 25.0
    assert metrics_a["avg_rating"] == 3.5

    assert metrics_b["pos_pct"] == 100.0
    assert metrics_b["neg_pct"] == 0.0
    assert metrics_b["avg_rating"] == 4.5

    deltas = metric_deltas(metrics_a, metrics_b)
    assert deltas["pos_pct"] == 50.0
    assert deltas["neg_pct"] == -25.0
    assert deltas["avg_rating"] == 1.0
    assert deltas["mismatch_pct"] == 0.0


def test_overall_winner_counts_directional_metrics() -> None:
    df_a = _metrics_df(pos=2, neu=1, neg=1, ratings=[5, 4, 3, 2])
    df_b = _metrics_df(pos=4, neu=0, neg=0, ratings=[5, 5, 4, 4])
    wins_a, wins_b = overall_winner(compute_metrics(df_a), compute_metrics(df_b))
    # B wins positive share, negative share (lower) and avg rating; ties are ignored.
    assert (wins_a, wins_b) == (0, 3)


def test_shared_aspect_negative_computes_deltas() -> None:
    shared = shared_aspect_negative(
        _aspect_df([("Taste", 20.0, 10), ("Delivery", 40.0, 5)]),
        _aspect_df([("Taste", 30.0, 8), ("Delivery", 10.0, 6), ("Price", 5.0, 4)]),
    )
    assert set(shared["aspect"]) == {"Taste", "Delivery"}
    by_aspect = shared.set_index("aspect")
    assert by_aspect.loc["Taste", "delta_pp"] == 10.0
    assert by_aspect.loc["Delivery", "delta_pp"] == -30.0
    # Sorted by delta descending -> Taste (B worse) first.
    assert shared.iloc[0]["aspect"] == "Taste"


def test_split_workspace_fallback_handles_single_workspace() -> None:
    df = pd.DataFrame(
        [
            {
                "sentiment_label": "positive",
                "star_rating": 5,
                "is_mismatch": False,
                "confidence": 0.7,
                "body": f"Distinct review text number {i} for the split fallback check.",
                "summary": "",
                "reviewer_name": f"user{i}",
                "aspects": ["taste"],
            }
            for i in range(6)
        ]
    )
    df_a, df_b, label_a, label_b = split_workspace_for_comparison(df)
    assert not df_a.empty
    assert not df_b.empty
    assert len(df_a) + len(df_b) == len(df)
    assert label_a and label_b


def test_split_workspace_prefers_top_two_product_ids() -> None:
    rows = []
    for i in range(8):
        rows.append(
            {
                "external_product_id": "AAA",
                "sentiment_label": "positive",
                "star_rating": 5,
                "is_mismatch": False,
                "confidence": 0.7,
                "body": f"Product AAA review {i} with enough unique words to stay distinct.",
                "summary": "",
                "reviewer_name": f"a{i}",
                "aspects": ["taste"],
            }
        )
    for i in range(6):
        rows.append(
            {
                "external_product_id": "BBB",
                "sentiment_label": "negative",
                "star_rating": 1,
                "is_mismatch": False,
                "confidence": 0.7,
                "body": f"Product BBB review {i} with enough unique words to stay distinct.",
                "summary": "",
                "reviewer_name": f"b{i}",
                "aspects": ["freshness"],
            }
        )
    df_a, df_b, label_a, label_b = split_workspace_for_comparison(pd.DataFrame(rows))
    assert len(df_a) == 8
    assert len(df_b) == 6
    assert label_a == "Product AAA"
    assert label_b == "Product BBB"
