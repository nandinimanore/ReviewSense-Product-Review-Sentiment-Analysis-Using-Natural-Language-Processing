"""Side-by-side product comparison: metrics, deltas, and fallback splitting.

Kept free of Streamlit so the maths can be unit tested directly. The page layer
(``pages/5_Compare_Products.py``) owns only the rendering.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.integrity_service import score_integrity, summarize_integrity

# Whether a larger value is "better" for each tracked metric. ``None`` means the
# metric is neutral (neither direction is good or bad).
HIGHER_IS_BETTER: dict[str, bool | None] = {
    "total_reviews": None,
    "pos_pct": True,
    "neg_pct": False,
    "avg_rating": True,
    "mismatch_pct": False,
    "suspicious_pct": False,
}

_METRIC_KEYS = [
    "total_reviews",
    "pos_pct",
    "neu_pct",
    "neg_pct",
    "avg_rating",
    "mismatch_pct",
    "suspicious_pct",
]

# Minimum reviews a product must have before it can anchor one side of an
# automatic product-ID split.
MIN_SPLIT_GROUP = 5


def compute_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the headline comparison metrics for a single selection."""
    if df is None or df.empty:
        return {
            "total_reviews": 0,
            "pos_pct": 0.0,
            "neu_pct": 0.0,
            "neg_pct": 0.0,
            "avg_rating": 0.0,
            "mismatch_pct": 0.0,
            "suspicious_pct": 0.0,
        }

    total = int(len(df))
    counts = df["sentiment_label"].value_counts() if "sentiment_label" in df.columns else pd.Series(dtype=int)
    rated = (
        pd.to_numeric(df["star_rating"], errors="coerce").dropna()
        if "star_rating" in df.columns
        else pd.Series(dtype=float)
    )
    mismatch = int(df["is_mismatch"].sum()) if "is_mismatch" in df.columns else 0
    suspicious = int(summarize_integrity(score_integrity(df)).get("suspicious", 0))

    return {
        "total_reviews": total,
        "pos_pct": round(int(counts.get("positive", 0)) / total * 100.0, 1),
        "neu_pct": round(int(counts.get("neutral", 0)) / total * 100.0, 1),
        "neg_pct": round(int(counts.get("negative", 0)) / total * 100.0, 1),
        "avg_rating": round(float(rated.mean()), 2) if not rated.empty else 0.0,
        "mismatch_pct": round(mismatch / total * 100.0, 1),
        "suspicious_pct": round(suspicious / total * 100.0, 1),
    }


def metric_deltas(metrics_a: dict[str, Any], metrics_b: dict[str, Any]) -> dict[str, float]:
    """Return ``B − A`` for every tracked metric, rounded to one decimal place."""
    return {
        key: round(float(metrics_b.get(key, 0.0)) - float(metrics_a.get(key, 0.0)), 1)
        for key in _METRIC_KEYS
    }


def overall_winner(metrics_a: dict[str, Any], metrics_b: dict[str, Any]) -> tuple[int, int]:
    """Count directional metric wins for each side. Returns ``(wins_a, wins_b)``.

    Neutral metrics (e.g. total reviews) and exact ties contribute to neither
    side, so the totals may sum to fewer than the number of tracked metrics.
    """
    wins_a = wins_b = 0
    for key, higher_better in HIGHER_IS_BETTER.items():
        if higher_better is None:
            continue
        value_a = float(metrics_a.get(key, 0.0))
        value_b = float(metrics_b.get(key, 0.0))
        if value_a == value_b:
            continue
        a_wins = (value_a > value_b) if higher_better else (value_a < value_b)
        if a_wins:
            wins_a += 1
        else:
            wins_b += 1
    return wins_a, wins_b


def shared_aspect_negative(aspect_df_a: pd.DataFrame, aspect_df_b: pd.DataFrame) -> pd.DataFrame:
    """Compare negative rates across aspects mentioned in BOTH selections.

    Columns: ``aspect``, ``neg_a``, ``neg_b``, ``delta_pp`` (B − A), ``total_a``,
    ``total_b``. Sorted by ``delta_pp`` descending (B's biggest relative losses first).
    """
    columns = ["aspect", "neg_a", "neg_b", "delta_pp", "total_a", "total_b"]
    if aspect_df_a is None or aspect_df_b is None or aspect_df_a.empty or aspect_df_b.empty:
        return pd.DataFrame(columns=columns)

    left = aspect_df_a.set_index("aspect")[["negative_pct", "total"]]
    right = aspect_df_b.set_index("aspect")[["negative_pct", "total"]]
    joined = left.join(right, how="inner", lsuffix="_a", rsuffix="_b")
    if joined.empty:
        return pd.DataFrame(columns=columns)

    rows = [
        {
            "aspect": str(aspect),
            "neg_a": float(record["negative_pct_a"]),
            "neg_b": float(record["negative_pct_b"]),
            "delta_pp": round(float(record["negative_pct_b"]) - float(record["negative_pct_a"]), 1),
            "total_a": int(record["total_a"]),
            "total_b": int(record["total_b"]),
        }
        for aspect, record in joined.iterrows()
    ]
    return pd.DataFrame(rows, columns=columns).sort_values("delta_pp", ascending=False).reset_index(drop=True)


def split_workspace_for_comparison(
    df: pd.DataFrame,
    *,
    min_group: int = MIN_SPLIT_GROUP,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Split one workspace's reviews into two comparable halves.

    Preference order:
    1. The two most-reviewed ``external_product_id`` values (each with at least
       ``min_group`` reviews) — e.g. the top-2 items inside the demo catalog.
    2. The earlier vs. later half of the reviews (ordered by date when available,
       otherwise by row order).

    Returns ``(df_a, df_b, label_a, label_b)``. Both frames are reset to a clean
    index. Never raises on empty input.
    """
    if df is None or df.empty:
        empty = df.copy() if df is not None else pd.DataFrame()
        return empty, empty.copy(), "Product A", "Product B"

    if "external_product_id" in df.columns:
        ids = df["external_product_id"].fillna("").astype(str).str.strip()
        usable = ids[ids != ""]
        counts = usable.value_counts()
        eligible = counts[counts >= min_group]
        if len(eligible) >= 2:
            top_two = list(eligible.index[:2])
            df_a = df[ids == top_two[0]].reset_index(drop=True)
            df_b = df[ids == top_two[1]].reset_index(drop=True)
            return df_a, df_b, f"Product {top_two[0]}", f"Product {top_two[1]}"

    ordered = df
    if "review_date" in df.columns:
        ordered = df.assign(_rs_date=pd.to_datetime(df["review_date"], errors="coerce")).sort_values(
            "_rs_date", na_position="last"
        )
    midpoint = len(ordered) // 2
    df_a = ordered.iloc[:midpoint].reset_index(drop=True)
    df_b = ordered.iloc[midpoint:].reset_index(drop=True)
    return df_a, df_b, "Early Period", "Recent Period"
