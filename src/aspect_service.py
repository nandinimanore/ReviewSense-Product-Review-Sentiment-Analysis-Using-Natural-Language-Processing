"""Aspect/topic extraction and sentiment aggregation for product reviews."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache

import pandas as pd

from src.config import get_settings
from src.text_cleaning import clean_text


@lru_cache(maxsize=1)
def _compiled_aspect_patterns() -> dict[str, re.Pattern[str]]:
    """Compile word-boundary regex patterns for every configured aspect."""
    aspects = get_settings().aspects
    compiled: dict[str, re.Pattern[str]] = {}
    for aspect_name, keywords in aspects.items():
        if not keywords:
            continue
        # Match longer multi-word phrases before shorter tokens.
        sorted_kw = sorted(set(k.strip().lower() for k in keywords if k.strip()), key=len, reverse=True)
        alternation = "|".join(re.escape(k) for k in sorted_kw)
        compiled[aspect_name] = re.compile(rf"\b(?:{alternation})\b", flags=re.IGNORECASE)
    return compiled


def extract_aspects(text: str) -> list[str]:
    """Return sorted list of product/food aspects mentioned in ``text``."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    patterns = _compiled_aspect_patterns()
    return sorted(name for name, pat in patterns.items() if pat.search(cleaned))


def extract_aspects_batch(texts: Iterable[str]) -> list[list[str]]:
    """Extract aspect lists for an iterable of texts preserving order."""
    patterns = _compiled_aspect_patterns()
    results: list[list[str]] = []
    for raw in texts:
        cleaned = clean_text(raw)
        if not cleaned:
            results.append([])
            continue
        results.append(sorted(name for name, pat in patterns.items() if pat.search(cleaned)))
    return results


def summarize_aspects(records: Iterable[tuple[list[str] | str, str]]) -> pd.DataFrame:
    """Aggregate aspect mentions by sentiment label.

    Args:
        records: Iterable of ``(aspects_or_text, sentiment_label)`` tuples.
            If the first item is a string, aspects are extracted automatically;
            if it is already a list of aspect names, it is used directly.

    Returns:
        DataFrame with columns: ``aspect``, ``positive``, ``neutral``,
        ``negative``, ``total``, ``negative_pct``, ``positive_pct``.
    """
    counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"positive": 0, "neutral": 0, "negative": 0}
    )
    for item, sentiment in records:
        label = str(sentiment).lower()
        if label not in ("positive", "neutral", "negative"):
            continue
        aspects = extract_aspects(item) if isinstance(item, str) else list(item)
        for asp in aspects:
            counts[asp][label] += 1

    rows = []
    for asp, bucket in counts.items():
        total = bucket["positive"] + bucket["neutral"] + bucket["negative"]
        rows.append(
            {
                "aspect": asp.title(),
                "aspect_key": asp,
                "positive": bucket["positive"],
                "neutral": bucket["neutral"],
                "negative": bucket["negative"],
                "total": total,
                "positive_pct": round((bucket["positive"] / total) * 100.0, 1) if total else 0.0,
                "negative_pct": round((bucket["negative"] / total) * 100.0, 1) if total else 0.0,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "aspect",
                "aspect_key",
                "positive",
                "neutral",
                "negative",
                "total",
                "positive_pct",
                "negative_pct",
            ]
        )

    return pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
