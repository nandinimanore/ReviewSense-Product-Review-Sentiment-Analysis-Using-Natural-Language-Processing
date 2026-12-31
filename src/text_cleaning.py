"""Shared text-cleaning utilities used by both training and live inference.

Preserves negation words ("not", "no", "never", "don't", "won't", "can't", etc.)
because stripping negations collapses sentiment polarity on short reviews.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

# Precompiled regex patterns for high-throughput batch cleaning.
_HTML_BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_NON_PRINTABLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SMART_APOS_RE = re.compile(r"[\u2018\u2019\u02bc]")
_KEEP_CHARS_RE = re.compile(r"[^a-z0-9'\s!?.,-]")
_MULTISPACE_RE = re.compile(r"\s+")

# Canonical negation tokens that must never be dropped by custom preprocessing.
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "none",
        "nobody",
        "nothing",
        "neither",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "can't",
        "won't",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "haven't",
        "hasn't",
        "hadn't",
        "wouldn't",
        "shouldn't",
        "couldn't",
        "mustn't",
        "shan't",
        "ain't",
    }
)


def clean_text(text: object, *, preserve_punctuation: bool = False) -> str:
    """Normalize raw review text while keeping negation cues intact.

    Args:
        text: Raw review string (or nullable/non-string value from pandas).
        preserve_punctuation: When False (default), strips extraneous symbols
            while keeping apostrophes inside contractions (e.g. ``don't``)
            and letters/digits.

    Returns:
        Normalized lowercase string, or ``""`` for empty/null input.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        # Guard against float('nan') and numeric cells in pandas DataFrames.
        if text != text:  # noqa: PLR0124 — fast NaN check without importing math
            return ""
        text = str(text)

    if not text:
        return ""

    # Replace HTML break tags with spaces so words don't glue together.
    cleaned = _HTML_BR_RE.sub(" ", text)
    # Strip remaining HTML tags and decode entities (&amp;, &quot;, etc.).
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    # Remove URLs and control characters.
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_PRINTABLE_RE.sub(" ", cleaned)
    # Normalize curly apostrophes so contractions match consistently.
    cleaned = _SMART_APOS_RE.sub("'", cleaned)
    # Lowercase.
    cleaned = cleaned.lower()

    if not preserve_punctuation:
        cleaned = _KEEP_CHARS_RE.sub(" ", cleaned)
        # Keep apostrophes inside words (don't) while trimming stray quotes.
        cleaned = re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned)
        # Collapse repeated punctuation into spaces for clean TF-IDF tokenization.
        cleaned = re.sub(r"[!?.,-]+", " ", cleaned)

    # Collapse whitespace.
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def combine_summary_and_text(summary: object, body: object) -> str:
    """Concatenate review title/summary and body safely."""
    s = "" if summary is None or (not isinstance(summary, str) and summary != summary) else str(summary)
    b = "" if body is None or (not isinstance(body, str) and body != body) else str(body)
    s = s.strip()
    b = b.strip()
    if s and b:
        return f"{s} {b}"
    return s or b


def batch_clean_texts(texts: Iterable[object]) -> list[str]:
    """Clean an iterable of review texts preserving order."""
    return [clean_text(t) for t in texts]


def normalize_for_dedup(text: str) -> str:
    """Produce a tight alphanumeric key for exact-duplicate detection."""
    cleaned = clean_text(text)
    return re.sub(r"\s+", " ", cleaned).strip()
