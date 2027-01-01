"""Unit tests for aspect co-occurrence and root-cause analytics."""

from __future__ import annotations

import pandas as pd

from src.insight_service import (
    build_aspect_cooccurrence,
    compute_network_layout,
    compute_root_cause,
    two_proportion_z_test,
)


def test_two_proportion_z_test_bounds() -> None:
    # Identical proportions -> no evidence of a difference.
    assert two_proportion_z_test(20, 100, 20, 100) == 1.0
    # Large, clearly different proportions -> significant.
    assert two_proportion_z_test(70, 100, 20, 100) < 0.001
    # Degenerate inputs must not raise.
    assert two_proportion_z_test(0, 0, 1, 5) == 1.0


def test_build_aspect_cooccurrence() -> None:
    records = [
        ["taste", "flavor"],
        ["taste", "flavor"],
        ["taste"],
        ["packaging", "delivery"],
    ]
    nodes, edges = build_aspect_cooccurrence(records)
    assert set(nodes["aspect_key"]) == {"taste", "flavor", "packaging", "delivery"}
    weight = dict(zip(edges["source"] + "|" + edges["target"], edges["weight"], strict=False))
    assert weight["Flavor|Taste"] == 2
    assert {"Taste", "Flavor", "Packaging", "Delivery"} == set(nodes["aspect"])


def test_build_aspect_cooccurrence_accepts_raw_text() -> None:
    nodes, _ = build_aspect_cooccurrence(["the coffee had a stale taste and leaking packaging"])
    keys = set(nodes["aspect_key"])
    assert "taste" in keys
    assert "packaging" in keys


def test_network_layout_is_deterministic_and_complete() -> None:
    nodes, _ = build_aspect_cooccurrence([["taste", "flavor", "value"]])
    layout_a = compute_network_layout(nodes)
    layout_b = compute_network_layout(nodes)
    assert layout_a == layout_b
    assert set(layout_a) == set(nodes["aspect"])
    assert all(-1.01 <= x <= 1.01 and -1.01 <= y <= 1.01 for x, y in layout_a.values())


def _window_rows(day: str, aspect: str, negative_count: int, total: int) -> list[dict]:
    return [
        {
            "aspects": [aspect],
            "sentiment_label": "negative" if i < negative_count else "positive",
            "review_date": pd.Timestamp(day),
        }
        for i in range(total)
    ]


def test_root_cause_detects_worsening_aspect() -> None:
    rows = (
        _window_rows("2024-02-10", "taste", 4, 20)  # prior: 20% negative
        + _window_rows("2024-03-15", "taste", 14, 20)  # recent: 70% negative
        + _window_rows("2024-02-10", "delivery", 2, 20)  # stable
        + _window_rows("2024-03-15", "delivery", 2, 20)
    )
    result = compute_root_cause(pd.DataFrame(rows), recent_days=30, prior_days=30)
    assert not result.empty
    taste = result[result["aspect_key"] == "taste"].iloc[0]
    assert taste["delta_pp"] == 50.0
    assert taste["significant"]
    assert taste["verdict"] == "Worsening"

    delivery = result[result["aspect_key"] == "delivery"].iloc[0]
    assert delivery["verdict"] == "Stable"


def test_root_cause_without_dates_returns_typed_empty_frame() -> None:
    result = compute_root_cause(pd.DataFrame([{"aspects": ["taste"], "sentiment_label": "negative"}]))
    assert result.empty
    assert "verdict" in result.columns
