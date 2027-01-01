"""Analytical insights: aspect co-occurrence networks and root-cause drivers.

Both capabilities are pure-pandas/Plotly-free so they can be unit tested in
isolation. The Streamlit pages own the actual chart rendering.

* :func:`build_aspect_cooccurrence` – which aspects are mentioned together.
* :func:`compute_network_layout` – deterministic circular layout for the graph.
* :func:`compute_root_cause` – which aspects drove a change in negative
  sentiment between a recent window and the preceding period, with a
  two-proportion z-test so noise is not reported as a trend.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from datetime import timedelta
from typing import Any

import pandas as pd

from src.aspect_service import extract_aspects

_COOCCURRENCE_NODE_COLUMNS = ["aspect", "aspect_key", "mentions"]
_COOCCURRENCE_EDGE_COLUMNS = ["source", "target", "weight"]
_ROOT_CAUSE_COLUMNS = [
    "aspect",
    "aspect_key",
    "prior_total",
    "recent_total",
    "prior_neg_rate",
    "recent_neg_rate",
    "delta_pp",
    "p_value",
    "significant",
    "verdict",
]


def two_proportion_z_test(successes_a: int, total_a: int, successes_b: int, total_b: int) -> float:
    """Two-sided p-value for a difference in two proportions (pooled z-test)."""
    if total_a <= 0 or total_b <= 0:
        return 1.0
    rate_a = successes_a / total_a
    rate_b = successes_b / total_b
    pooled = (successes_a + successes_b) / (total_a + total_b)
    if pooled <= 0.0 or pooled >= 1.0:
        return 1.0
    standard_error = math.sqrt(pooled * (1.0 - pooled) * (1.0 / total_a + 1.0 / total_b))
    if standard_error == 0.0:
        return 1.0
    z_score = (rate_a - rate_b) / standard_error
    # Two-sided p-value via the complementary error function (no SciPy needed).
    return math.erfc(abs(z_score) / math.sqrt(2.0))


def build_aspect_cooccurrence(
    records: Iterable[list[str] | str],
    *,
    min_mentions: int = 1,
    min_edge_weight: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build aspect node/edge tables from per-review aspect lists (or raw text).

    Returns:
        ``(nodes_df, edges_df)`` where nodes carry mention counts and edges carry
        the number of reviews in which two aspects appear together.
    """
    mentions: dict[str, int] = defaultdict(int)
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)

    for item in records:
        aspects = extract_aspects(item) if isinstance(item, str) else list(item)
        unique = sorted({str(a).lower() for a in aspects if str(a).strip()})
        if not unique:
            continue
        for aspect in unique:
            mentions[aspect] += 1
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                pair_counts[(unique[i], unique[j])] += 1

    node_rows = [
        {"aspect": key.title(), "aspect_key": key, "mentions": count}
        for key, count in mentions.items()
        if count >= min_mentions
    ]
    if not node_rows:
        return (
            pd.DataFrame(columns=_COOCCURRENCE_NODE_COLUMNS),
            pd.DataFrame(columns=_COOCCURRENCE_EDGE_COLUMNS),
        )

    nodes_df = (
        pd.DataFrame(node_rows)
        .sort_values("mentions", ascending=False)
        .reset_index(drop=True)
    )
    kept = set(nodes_df["aspect_key"])

    edge_rows = [
        {"source": left.title(), "target": right.title(), "weight": count}
        for (left, right), count in pair_counts.items()
        if count >= min_edge_weight and left in kept and right in kept
    ]
    edges_df = (
        pd.DataFrame(edge_rows, columns=_COOCCURRENCE_EDGE_COLUMNS)
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
        if edge_rows
        else pd.DataFrame(columns=_COOCCURRENCE_EDGE_COLUMNS)
    )
    return nodes_df, edges_df


def compute_network_layout(nodes_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Deterministic circular layout: most-mentioned aspect starts at the top."""
    if nodes_df is None or nodes_df.empty:
        return {}
    ordered = nodes_df.sort_values(["mentions", "aspect"], ascending=[False, True])
    labels = ordered["aspect"].tolist()
    total = len(labels)
    positions: dict[str, tuple[float, float]] = {}
    for idx, label in enumerate(labels):
        angle = (2.0 * math.pi * idx / total) - (math.pi / 2.0)
        positions[label] = (round(math.cos(angle), 4), round(math.sin(angle), 4))
    return positions


def _normalize_aspects(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).lower() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [part.strip().lower() for part in value.split(",") if part.strip()]
    return []


def compute_root_cause(
    df: pd.DataFrame,
    *,
    recent_days: int = 30,
    prior_days: int = 30,
    aspect_col: str = "aspects",
    sentiment_col: str = "sentiment_label",
    date_col: str = "review_date",
    min_delta_pp: float = 5.0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Identify which aspects drove the change in negative sentiment.

    Compares the most recent ``recent_days`` window against the preceding
    ``prior_days`` window and ranks aspects by their contribution to the shift
    (``delta`` in negative-rate points × recent volume).

    Returns an empty, correctly-typed DataFrame when dates are unavailable.
    """
    if df is None or df.empty or date_col not in df.columns:
        return pd.DataFrame(columns=_ROOT_CAUSE_COLUMNS)

    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col], errors="coerce")
    working = working.dropna(subset=[date_col])
    if working.empty:
        return pd.DataFrame(columns=_ROOT_CAUSE_COLUMNS)

    reference = working[date_col].max()
    recent_start = reference - timedelta(days=recent_days)
    prior_start = recent_start - timedelta(days=prior_days)

    recent = working[working[date_col] > recent_start]
    prior = working[(working[date_col] > prior_start) & (working[date_col] <= recent_start)]

    stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"prior_total": 0, "prior_neg": 0, "recent_total": 0, "recent_neg": 0}
    )

    def _accumulate(frame: pd.DataFrame, prefix: str) -> None:
        for aspects, label in zip(frame[aspect_col], frame[sentiment_col], strict=False):
            is_negative = str(label).lower() == "negative"
            for aspect in _normalize_aspects(aspects):
                stats[aspect][f"{prefix}_total"] += 1
                if is_negative:
                    stats[aspect][f"{prefix}_neg"] += 1

    _accumulate(prior, "prior")
    _accumulate(recent, "recent")

    rows: list[dict[str, Any]] = []
    for aspect, bucket in stats.items():
        prior_total, prior_neg = bucket["prior_total"], bucket["prior_neg"]
        recent_total, recent_neg = bucket["recent_total"], bucket["recent_neg"]
        if prior_total == 0 or recent_total == 0:
            continue
        prior_rate = prior_neg / prior_total
        recent_rate = recent_neg / recent_total
        delta_pp = (recent_rate - prior_rate) * 100.0
        p_value = two_proportion_z_test(recent_neg, recent_total, prior_neg, prior_total)
        significant = bool(p_value < alpha and abs(delta_pp) >= min_delta_pp)
        if significant and delta_pp > 0:
            verdict = "Worsening"
        elif significant and delta_pp < 0:
            verdict = "Improving"
        else:
            verdict = "Stable"
        rows.append(
            {
                "aspect": aspect.title(),
                "aspect_key": aspect,
                "prior_total": prior_total,
                "recent_total": recent_total,
                "prior_neg_rate": round(prior_rate * 100.0, 1),
                "recent_neg_rate": round(recent_rate * 100.0, 1),
                "delta_pp": round(delta_pp, 1),
                "p_value": round(p_value, 4),
                "significant": significant,
                "verdict": verdict,
            }
        )

    if not rows:
        return pd.DataFrame(columns=_ROOT_CAUSE_COLUMNS)

    result = (
        pd.DataFrame(rows, columns=_ROOT_CAUSE_COLUMNS)
        .sort_values(["delta_pp", "recent_total"], ascending=[False, False])
        .reset_index(drop=True)
    )
    result.attrs["reference_date"] = reference.strftime("%Y-%m-%d")
    result.attrs["recent_days"] = recent_days
    result.attrs["prior_days"] = prior_days
    result.attrs["recent_count"] = int(len(recent))
    result.attrs["prior_count"] = int(len(prior))
    return result
