"""Review-integrity screening: fake, spam and duplicate review detection.

This module is deliberately dependency-light (pandas + numpy + stdlib) so it can
be unit-tested without Streamlit, a database, or a trained model.

Signals implemented
-------------------
* **Exact duplicate** – identical normalized text posted more than once.
* **Near duplicate** – MinHash + LSH banding over word 3-shingles, confirmed
  with a Jaccard similarity check (catches copy-paste spam with tiny edits).
* **Over-confident prediction** – model probability >= 99.5% is a classic
  bot/astroturf signature.
* **Reviewer burst** – the same reviewer posting many reviews in one workspace.
* **Same-day rating burst** – many reviews landing on a single calendar day
  ("review bombing").
* **Extreme rating + very short text** – one-liners like "5 stars" / "1 star".

Each matched signal contributes a weighted score; reviews at or above
``SUSPICIOUS_THRESHOLD`` are marked ``is_suspicious``.
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.text_cleaning import combine_summary_and_text, normalize_for_dedup

# --- Tunable thresholds -------------------------------------------------------
SUSPICIOUS_THRESHOLD = 50

WEIGHT_EXACT_DUPLICATE = 50
WEIGHT_NEAR_DUPLICATE = 30
WEIGHT_OVER_CONFIDENT = 25
WEIGHT_REVIEWER_BURST = 20
WEIGHT_DAY_BURST = 20
WEIGHT_EXTREME_SHORT = 15

# Signals that are individually conclusive: any one of these marks the review
# as suspicious even when the summed score stays below the threshold.
STRONG_FLAGS: frozenset[str] = frozenset(
    {"Exact duplicate text", "Near-duplicate text", "Over-confident prediction"}
)

# Duplicates are only meaningful for non-trivial text (avoids flagging the
# thousands of legitimate "good product" one-liners as copy-paste spam).
MIN_DUPLICATE_LENGTH = 20
REVIEWER_BURST_MIN = 6
DAY_BURST_MIN = 10
OVER_CONFIDENT_MIN = 0.995
EXTREME_SHORT_MAX_LEN = 15

# --- MinHash / LSH configuration ---------------------------------------------
_NEAR_DUP_MAX_DOCS = 4000
_NEAR_DUP_THRESHOLD = 0.80
_SHINGLE_SIZE = 3
_NUM_PERM = 24
_NUM_BANDS = 8
_ROWS_PER_BAND = _NUM_PERM // _NUM_BANDS
_MERSENNE_PRIME = (1 << 31) - 1

_ANONYMOUS = {"", "anonymous", "anon", "unknown", "n/a"}

_OUTPUT_COLUMNS = ["fake_score", "fake_flags", "fake_reason", "is_suspicious", "duplicate_count"]


def _stable_hash(token: str) -> int:
    """Deterministic 32-bit hash (stable across processes, unlike ``hash()``)."""
    return zlib.crc32(token.encode("utf-8"))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text)


def _shingle_set(text: str) -> set[int]:
    """Return the set of hashed word n-grams for ``text``."""
    tokens = _tokenize(text)
    if len(tokens) < _SHINGLE_SIZE:
        return set()
    return {
        _stable_hash(" ".join(tokens[i : i + _SHINGLE_SIZE]))
        for i in range(len(tokens) - _SHINGLE_SIZE + 1)
    }


def _minhash_signatures(shingle_sets: list[set[int]]) -> np.ndarray:
    """Compute a (n_docs, _NUM_PERM) MinHash signature matrix (vectorized)."""
    n = len(shingle_sets)
    sentinel = np.iinfo(np.int64).max
    signatures = np.full((n, _NUM_PERM), sentinel, dtype=np.int64)

    doc_ids: list[int] = []
    values: list[int] = []
    for idx, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            doc_ids.append(idx)
            values.append(shingle)
    if not doc_ids:
        return signatures

    doc_ids_arr = np.asarray(doc_ids, dtype=np.int64)
    # Mask to 31 bits so a[k] * value stays well inside int64.
    values_arr = np.asarray(values, dtype=np.int64) & _MERSENNE_PRIME

    rng = np.random.default_rng(42)
    coefficients_a = rng.integers(1, _MERSENNE_PRIME, size=_NUM_PERM, dtype=np.int64)
    coefficients_b = rng.integers(0, _MERSENNE_PRIME, size=_NUM_PERM, dtype=np.int64)

    for k in range(_NUM_PERM):
        hashed = (coefficients_a[k] * values_arr + coefficients_b[k]) % _MERSENNE_PRIME
        np.minimum.at(signatures[:, k], doc_ids_arr, hashed)

    signatures[signatures == sentinel] = -1
    return signatures


class _UnionFind:
    """Minimal union-find used to group near-duplicate reviews."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, item: int) -> int:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self._parent[root_right] = root_left


def _near_duplicate_groups(
    shingle_sets: list[set[int]],
    *,
    threshold: float = _NEAR_DUP_THRESHOLD,
) -> list[set[int]]:
    """Group review indices whose text is near-identical (Jaccard >= threshold)."""
    n = len(shingle_sets)
    populated = [idx for idx in range(n) if shingle_sets[idx]]
    if len(populated) < 2:
        return []

    signatures = _minhash_signatures(shingle_sets)

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for idx in populated:
        for band in range(_NUM_BANDS):
            start = band * _ROWS_PER_BAND
            key = (band, tuple(int(v) for v in signatures[idx, start : start + _ROWS_PER_BAND]))
            buckets[key].append(idx)

    uf = _UnionFind(n)
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                left, right = members[i], members[j]
                if uf.find(left) == uf.find(right):
                    continue
                a, b = shingle_sets[left], shingle_sets[right]
                intersection = len(a & b)
                if intersection == 0:
                    continue
                union = len(a) + len(b) - intersection
                if union and (intersection / union) >= threshold:
                    uf.union(left, right)

    groups: dict[int, set[int]] = defaultdict(set)
    for idx in populated:
        groups[uf.find(idx)].add(idx)
    return [members for members in groups.values() if len(members) > 1]


def _normalized_texts(df: pd.DataFrame) -> list[str]:
    if "body" not in df.columns:
        return [""] * len(df)
    summaries: Iterable[object] = df["summary"] if "summary" in df.columns else [""] * len(df)
    return [
        normalize_for_dedup(combine_summary_and_text(summary, body))
        for summary, body in zip(summaries, df["body"], strict=False)
    ]


def score_integrity(
    df: pd.DataFrame,
    *,
    max_near_dup_docs: int = _NEAR_DUP_MAX_DOCS,
) -> pd.DataFrame:
    """Return ``df`` with fake/spam screening columns appended.

    Added columns: ``duplicate_count``, ``fake_score`` (0-100), ``fake_flags``
    (list of matched signal labels), ``fake_reason`` (human-readable string) and
    ``is_suspicious`` (bool).
    """
    if df is None or df.empty:
        empty = df.copy() if df is not None else pd.DataFrame()
        for column in _OUTPUT_COLUMNS:
            empty[column] = pd.Series(dtype=object)
        return empty

    out = df.copy().reset_index(drop=True)
    n = len(out)
    texts = _normalized_texts(out)

    # --- Exact duplicates -----------------------------------------------------
    duplicate_count = np.zeros(n, dtype=int)
    exact_duplicate = np.zeros(n, dtype=bool)
    by_text: dict[str, list[int]] = defaultdict(list)
    for idx, text in enumerate(texts):
        if len(text) >= MIN_DUPLICATE_LENGTH:
            by_text[text].append(idx)
    for members in by_text.values():
        if len(members) < 2:
            continue
        for idx in members:
            duplicate_count[idx] = len(members) - 1
            exact_duplicate[idx] = True

    # --- Near duplicates (LSH over 3-shingles) ---------------------------------
    near_duplicate = np.zeros(n, dtype=bool)
    if n <= max_near_dup_docs:
        shingle_sets = [_shingle_set(text) for text in texts]
        for group in _near_duplicate_groups(shingle_sets):
            members = sorted(group)
            for idx in members:
                if not exact_duplicate[idx]:
                    near_duplicate[idx] = True
                duplicate_count[idx] = max(duplicate_count[idx], len(members) - 1)

    # --- Over-confident predictions -------------------------------------------
    if "confidence" in out.columns:
        confidence = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
        over_confident = (confidence >= OVER_CONFIDENT_MIN).to_numpy()
    else:
        over_confident = np.zeros(n, dtype=bool)

    # --- Reviewer burst --------------------------------------------------------
    reviewer_burst = np.zeros(n, dtype=bool)
    if "reviewer_name" in out.columns:
        names = out["reviewer_name"].fillna("").astype(str).str.strip().str.lower()
        counts = names.map(names.value_counts())
        reviewer_burst = ((counts >= REVIEWER_BURST_MIN) & (~names.isin(_ANONYMOUS))).to_numpy()

    # --- Same-day rating burst -------------------------------------------------
    day_burst = np.zeros(n, dtype=bool)
    if "review_date" in out.columns:
        dates = pd.to_datetime(out["review_date"], errors="coerce")
        days = dates.dt.date
        valid = days.notna()
        day_counts = days[valid].value_counts()
        burst_days = set(day_counts[day_counts >= DAY_BURST_MIN].index)
        day_burst = days.isin(burst_days).to_numpy()

    # --- Extreme rating + very short text -------------------------------------
    extreme_short = np.zeros(n, dtype=bool)
    if "star_rating" in out.columns:
        ratings = pd.to_numeric(out["star_rating"], errors="coerce")
        is_extreme_rating = ratings.isin([1, 5]).fillna(False).to_numpy()
        short_text = np.asarray([len(text) < EXTREME_SHORT_MAX_LEN for text in texts])
        extreme_short = is_extreme_rating & short_text

    # --- Weighted score --------------------------------------------------------
    contributions: list[tuple[str, int, np.ndarray]] = [
        ("Exact duplicate text", WEIGHT_EXACT_DUPLICATE, exact_duplicate),
        ("Near-duplicate text", WEIGHT_NEAR_DUPLICATE, near_duplicate),
        ("Over-confident prediction", WEIGHT_OVER_CONFIDENT, over_confident),
        ("Reviewer posting burst", WEIGHT_REVIEWER_BURST, reviewer_burst),
        ("Same-day review burst", WEIGHT_DAY_BURST, day_burst),
        ("Extreme rating with very short text", WEIGHT_EXTREME_SHORT, extreme_short),
    ]
    scores = np.zeros(n, dtype=int)
    for _, weight, mask in contributions:
        scores = scores + (mask.astype(int) * weight)

    flags_per_row: list[list[str]] = []
    suspicious_per_row: list[bool] = []
    for idx in range(n):
        row_flags = [label for label, _, mask in contributions if mask[idx]]
        flags_per_row.append(row_flags)
        suspicious_per_row.append(scores[idx] >= SUSPICIOUS_THRESHOLD or bool(STRONG_FLAGS.intersection(row_flags)))

    out["duplicate_count"] = duplicate_count
    out["fake_score"] = np.clip(scores, 0, 100)
    out["fake_flags"] = flags_per_row
    out["fake_reason"] = ["; ".join(flags) for flags in flags_per_row]
    out["is_suspicious"] = suspicious_per_row
    return out


def summarize_integrity(scored: pd.DataFrame) -> dict[str, int]:
    """Aggregate headline integrity counts for dashboards."""
    if scored is None or scored.empty or "fake_flags" not in scored.columns:
        return {"total": 0, "suspicious": 0, "duplicates": 0, "over_confident": 0, "bursts": 0}

    flags = scored["fake_flags"]

    def _count(label: str) -> int:
        return int(flags.map(lambda items, lab=label: lab in (items or [])).sum())

    return {
        "total": int(len(scored)),
        "suspicious": int(scored["is_suspicious"].sum()),
        "duplicates": _count("Exact duplicate text") + _count("Near-duplicate text"),
        "over_confident": _count("Over-confident prediction"),
        "bursts": _count("Reviewer posting burst") + _count("Same-day review burst"),
    }
