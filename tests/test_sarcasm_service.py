"""Unit tests for sarcasm / tricky-review detection."""

from __future__ import annotations

from src.sarcasm_service import SARCASM_THRESHOLD, detect_sarcasm, detect_sarcasm_batch


def test_detects_praise_plus_failure() -> None:
    result = detect_sarcasm("Great product! It broke after two days and stopped working completely.")
    assert result["is_sarcastic"] is True
    assert result["score"] >= SARCASM_THRESHOLD
    assert result["signals"]


def test_detects_explicit_idiom() -> None:
    result = detect_sarcasm("Yeah right, that will definitely last more than a week.")
    assert result["is_sarcastic"] is True
    assert any("idiom" in signal.lower() for signal in result["signals"])


def test_detects_praise_with_negative_emoji() -> None:
    result = detect_sarcasm("Absolutely perfect build quality 👎 it broke on day one and I returned it.")
    assert result["is_sarcastic"] is True


def test_genuine_negative_is_not_sarcastic() -> None:
    result = detect_sarcasm("Terrible. The seal was broken and the product arrived leaking everywhere.")
    assert result["is_sarcastic"] is False


def test_genuine_positive_is_not_sarcastic() -> None:
    result = detect_sarcasm("Excellent coffee, delicious flavor, and it arrived quickly. Highly recommend!")
    assert result["is_sarcastic"] is False


def test_handles_empty_input() -> None:
    result = detect_sarcasm(None, None)
    assert result["is_sarcastic"] is False
    assert result["score"] == 0.0


def test_batch_preserves_order_and_padding() -> None:
    results = detect_sarcasm_batch(
        ["Great, it broke immediately.", "Wonderful and delicious, arrived fast."],
        ["Excellent"],
    )
    assert len(results) == 2
    assert results[0]["is_sarcastic"] is True
    assert results[1]["is_sarcastic"] is False
