"""Unit tests for shared text cleaning and negation preservation."""

from __future__ import annotations

import pytest

from src.text_cleaning import (
    NEGATION_WORDS,
    batch_clean_texts,
    clean_text,
    combine_summary_and_text,
    normalize_for_dedup,
)


def test_strips_html_br_and_tags() -> None:
    raw = "Great tea!<br /><b>Really</b> loved&nbsp;it &amp; will reorder."
    cleaned = clean_text(raw)
    assert "<br" not in cleaned
    assert "<b>" not in cleaned
    assert "great tea" in cleaned
    assert "really loved it" in cleaned


def test_strips_urls() -> None:
    raw = "Check out https://example.com/item?id=1 or www.shop.test for details!"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "example.com" not in cleaned
    assert "www.shop.test" not in cleaned
    assert "check out" in cleaned


@pytest.mark.parametrize("word", ["not", "no", "never", "don't", "won't", "can't"])
def test_preserves_negation_words(word: str) -> None:
    raw = f"I {word} like stale coffee."
    cleaned = clean_text(raw)
    assert word in cleaned.split()


def test_normalizes_smart_apostrophes_and_whitespace() -> None:
    raw = "  I   don\u2019t   think\tit\u2019s\nfresh.  "
    assert clean_text(raw) == "i don't think it's fresh"


def test_handles_null_nan_and_empty_inputs() -> None:
    assert clean_text(None) == ""
    assert clean_text("") == ""
    assert clean_text(float("nan")) == ""
    assert clean_text(12345) == "12345"


def test_combine_summary_and_text() -> None:
    assert combine_summary_and_text("Great", "Fresh beans") == "Great Fresh beans"
    assert combine_summary_and_text(float("nan"), "Only body") == "Only body"
    assert combine_summary_and_text("Only summary", None) == "Only summary"
    assert combine_summary_and_text("", "") == ""


def test_batch_clean_and_dedup_key() -> None:
    items = ["HELLO<br />World!", "  hello   world  "]
    cleaned = batch_clean_texts(items)
    assert cleaned == ["hello world", "hello world"]
    assert normalize_for_dedup(items[0]) == normalize_for_dedup(items[1])
    assert "not" in NEGATION_WORDS
