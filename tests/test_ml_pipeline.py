"""Integration tests for trained model artifacts, inference, explainability, and aspects."""

from __future__ import annotations

import math
from pathlib import Path

from src.aspect_service import extract_aspects, summarize_aspects
from src.config import get_settings
from src.ml_service import (
    detect_mismatch,
    load_metadata,
    load_model,
    predict_batch,
    predict_review,
    render_highlighted_review_html,
)


def test_model_artifact_exists_and_under_github_limit() -> None:
    settings = get_settings()
    assert Path(settings.model_path).exists()
    size_mb = Path(settings.model_path).stat().st_size / (1024 * 1024)
    assert size_mb < 50.0, f"Model artifact too large: {size_mb:.2f} MB"
    pipeline = load_model()
    assert "tfidf" in pipeline.named_steps
    assert "clf" in pipeline.named_steps


def test_metadata_contains_required_metrics() -> None:
    meta = load_metadata()
    for key in (
        "model_version",
        "algorithm",
        "accuracy",
        "macro_f1",
        "per_class",
        "confusion_matrix",
        "latency_ms_per_review",
    ):
        assert key in meta
    assert len(meta["confusion_matrix"]) == 3
    assert meta["macro_f1"] >= 0.60


def test_predict_review_positive_and_negative_with_negation() -> None:
    pos = predict_review(
        "Absolutely delicious, super fresh, fast shipping, and great value for money!",
        summary="Love it",
        score=5,
    )
    assert pos["label"] == "positive"
    assert math.isclose(sum(pos["probabilities"].values()), 1.0, abs_tol=0.02)
    assert len(pos["positive_triggers"]) > 0
    assert pos["mismatch"] is False

    neg = predict_review(
        "I did not like this at all. Stale, bitter taste, broken packaging. Never buying again.",
        summary="Not good",
        score=1,
    )
    assert neg["label"] == "negative"
    assert len(neg["negative_triggers"]) > 0
    assert neg["mismatch"] is False


def test_mismatch_detection() -> None:
    flagged_high, reason_high = detect_mismatch(5, "negative", 0.90, threshold=0.55)
    assert flagged_high is True
    assert reason_high is not None and "5/5" in reason_high

    flagged_low, reason_low = detect_mismatch(1, "positive", 0.85, threshold=0.55)
    assert flagged_low is True
    assert reason_low is not None and "1/5" in reason_low

    ok_flag, ok_reason = detect_mismatch(5, "positive", 0.92, threshold=0.55)
    assert ok_flag is False
    assert ok_reason is None


def test_predict_batch_matches_input_length() -> None:
    texts = [
        "Fresh and tasty coffee beans, arrived fast.",
        "Moldy and expired, worst purchase ever.",
        "Average flavor, decent price.",
        "",
    ]
    preds = predict_batch(texts, scores=[5, 5, 3, None])
    assert len(preds) == 4
    assert preds[0]["label"] == "positive"
    assert preds[1]["label"] == "negative"
    assert preds[1]["mismatch"] is True
    assert preds[3]["label"] == "neutral"


def test_highlighted_html_escapes_script_injection() -> None:
    malicious = "<script>alert('xss')</script> delicious coffee"
    rendered = render_highlighted_review_html(
        malicious,
        positive_triggers=[{"token": "delicious", "weight": 1.2}],
        negative_triggers=[],
    )
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "delicious" in rendered


def test_aspect_extraction_and_summary() -> None:
    aspects = extract_aspects("Delicious flavor, fast delivery, but overpriced packaging.")
    assert {"flavor", "delivery", "price", "packaging"}.issubset(set(aspects))

    summary_df = summarize_aspects(
        [
            (aspects, "positive"),
            (["delivery", "packaging"], "negative"),
        ]
    )
    assert not summary_df.empty
    assert "aspect" in summary_df.columns
    delivery_row = summary_df[summary_df["aspect_key"] == "delivery"].iloc[0]
    assert delivery_row["total"] == 2
    assert delivery_row["positive"] == 1
    assert delivery_row["negative"] == 1
