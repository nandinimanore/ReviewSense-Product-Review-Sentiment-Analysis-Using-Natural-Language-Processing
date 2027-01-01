"""Sarcasm / "tricky review" detection for product reviews.

Sarcasm inverts polarity: *"Great, it broke in two days 👍"* is negative even
though a polarity model sees strong positive words. This module uses a
transparent rule-based scorer (no extra dependencies) that combines:

1. Explicit sarcasm idioms ("yeah right", "thanks for nothing", "10/10 would not").
2. Praise words co-occurring with a negative event ("love" + "broke").
3. Praise paired with a negative emoji (👎, 🤮).
4. Laughter emoji next to praise (mocking tone).
5. Gratitude phrasing next to a complaint ("thanks" + "refund").
6. Quoted praise ("great") beside a negative event.
7. Trailing ellipsis after praise ("perfect...") in a complaining review.

Every signal returns a human-readable label so the UI can *explain* the flag.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from src.text_cleaning import clean_text, combine_summary_and_text

SARCASM_THRESHOLD = 0.5

_PRAISE_WORDS: tuple[str, ...] = (
    "great", "excellent", "amazing", "perfect", "wonderful", "fantastic", "awesome",
    "brilliant", "superb", "delightful", "love", "loved", "best", "flawless",
    "impressed", "fantastic", "fabulous", "phenomenal", "outstanding", "wow",
    "genius", "top notch", "10/10", "5 stars", "five stars",
)

_NEGATIVE_EVENTS: tuple[str, ...] = (
    "broke", "broken", "broke down", "stopped working", "stopped", "died", "dead",
    "failed", "faulty", "defective", "returned", "return", "refund", "waste",
    "useless", "garbage", "trash", "terrible", "awful", "horrible", "worst",
    "leaked", "leaking", "cracked", "ruined", "moldy", "expired", "stale",
    "damaged", "missing", "late", "dirty", "stinks", "smells", "disappointed",
    "not working", "doesn't work", "didn't work", "cheap", "scam", "rip off",
)

_EXPLICIT_SARCASM: tuple[str, ...] = (
    "yeah right", "as if", "sure it did", "sure, and", "good luck with that",
    "thanks for nothing", "thanks a lot", "thanks obama", "just what i needed",
    "way to go", "oh great", "oh joy", "oh wonderful", "big surprise",
    "what a surprise", "shocking", "who would have thought", "color me surprised",
    "10/10 would not", "would not recommend", "imagine that", "go figure",
    "love that for me", "my favorite part", "best part is", "what a treat",
    "because that makes sense", "totally worth it", "so glad",
)

_POSITIVE_EMOJI = ("😂", "🤣", "🙄", "👏", "👍", "😍", "❤", "😅", "😆", "🤡")
_NEGATIVE_EMOJI = ("👎", "🤮", "💩", "😡", "🤢", "😤", "👎🏽", "🤬")
_LAUGHTER_EMOJI = ("😂", "🤣", "😆", "😅", "🤭")

_QUOTED_PRAISE_RE = re.compile(r"[\"'“”‘’]\s*(?:so\s+)?(?:great|good|amazing|perfect|excellent)\s*[\"'“”‘’]")
_ELLIPSIS_PRAISE_RE = re.compile(r"\b(?:great|perfect|amazing|excellent|love(?:d)?|wonderful)\b\s*(?:\.{3,}|…)", re.IGNORECASE)


def _word_pattern(words: Iterable[str]) -> re.Pattern[str]:
    escaped = sorted((re.escape(word) for word in words), key=len, reverse=True)
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(escaped)})(?![a-z0-9])", flags=re.IGNORECASE)


_PRAISE_RE = _word_pattern(_PRAISE_WORDS)
_NEGATIVE_EVENT_RE = _word_pattern(_NEGATIVE_EVENTS)


def detect_sarcasm(text: object, summary: object = "") -> dict[str, object]:
    """Score a single review for sarcastic / tricky phrasing.

    Returns a dict with ``is_sarcastic``, ``score`` (0-1), ``signals`` (list of
    explanation strings) and a ``note`` summary sentence.
    """
    raw = combine_summary_and_text(summary, text)
    if not raw or not raw.strip():
        return {"is_sarcastic": False, "score": 0.0, "signals": [], "note": ""}

    cleaned = clean_text(raw)
    if not cleaned:
        return {"is_sarcastic": False, "score": 0.0, "signals": [], "note": ""}

    signals: list[str] = []
    score = 0.0

    has_praise = bool(_PRAISE_RE.search(cleaned))
    has_negative_event = bool(_NEGATIVE_EVENT_RE.search(cleaned))

    # 1. Explicit sarcasm idioms.
    matched_idioms = [phrase for phrase in _EXPLICIT_SARCASM if phrase in cleaned]
    if matched_idioms:
        score += 0.6
        signals.append(f"Sarcastic idiom: \"{matched_idioms[0]}\"")

    # 2. Praise + negative event in the same review.
    if has_praise and has_negative_event:
        score += 0.55
        signals.append("Positive praise used while describing a failure")

    # 3. Praise paired with a negative emoji.
    if has_praise and any(emoji in raw for emoji in _NEGATIVE_EMOJI):
        score += 0.4
        signals.append("Praise text paired with a negative emoji")

    # 4. Laughter emoji next to praise (mocking tone).
    if has_praise and any(emoji in raw for emoji in _LAUGHTER_EMOJI):
        score += 0.25
        signals.append("Laughter emoji used alongside praise")

    # 5. Gratitude phrasing next to a complaint.
    if has_negative_event and re.search(r"(?<![a-z0-9])thanks?(?:\s+you)?(?![a-z0-9])", cleaned):
        score += 0.3
        signals.append("Thanking tone combined with a complaint")

    # 6. Quoted praise beside a negative event.
    if _QUOTED_PRAISE_RE.search(raw) and has_negative_event:
        score += 0.15
        signals.append("Praise in quotes followed by a problem")

    # 7. Trailing ellipsis after praise.
    if _ELLIPSIS_PRAISE_RE.search(raw) and has_negative_event:
        score += 0.1
        signals.append("Trailing ellipsis after praise")

    final_score = round(min(1.0, score), 2)
    is_sarcastic = final_score >= SARCASM_THRESHOLD
    note = ""
    if is_sarcastic:
        note = (
            f"Likely sarcastic ({final_score:.0%} confidence) — the literal words are "
            "positive but the context signals a complaint."
        )
    return {
        "is_sarcastic": is_sarcastic,
        "score": final_score,
        "signals": signals,
        "note": note,
    }


def detect_sarcasm_batch(
    texts: Iterable[object], summaries: Iterable[object] | None = None
) -> list[dict[str, object]]:
    """Batch wrapper preserving input order (summary list is optional/padded)."""
    text_list = list(texts)
    summary_list = list(summaries) if summaries is not None else []
    if len(summary_list) < len(text_list):
        summary_list.extend([""] * (len(text_list) - len(summary_list)))
    return [
        detect_sarcasm(text, summary)
        for text, summary in zip(text_list, summary_list, strict=False)
    ]
