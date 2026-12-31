"""Cached ML inference, word-level explainability, and mismatch detection."""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src.config import get_settings
from src.text_cleaning import clean_text, combine_summary_and_text

LABEL_ID_TO_NAME: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}


@lru_cache(maxsize=2)
def _load_model_cached(model_path_str: str) -> Pipeline:
    """Process-level fallback cache used outside Streamlit runtime."""
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python scripts/train.py` first."
        )
    return joblib.load(path)


def load_model(model_path: str | Path | None = None) -> Pipeline:
    """Load the serialized scikit-learn pipeline once via Streamlit cache when available."""
    settings = get_settings()
    resolved = str(Path(model_path) if model_path is not None else settings.model_path)
    try:
        import streamlit as st  # noqa: PLC0415

        if st.runtime.exists():
            return _st_load_model(resolved)
    except Exception:
        pass
    return _load_model_cached(resolved)


def _st_load_model(model_path_str: str) -> Pipeline:
    import streamlit as st  # noqa: PLC0415

    @st.cache_resource(show_spinner="Loading sentiment model...")
    def _inner(path_str: str) -> Pipeline:
        return _load_model_cached(path_str)

    return _inner(model_path_str)


@lru_cache(maxsize=2)
def _load_metadata_cached(metadata_path_str: str) -> dict[str, Any]:
    path = Path(metadata_path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(metadata_path: str | Path | None = None) -> dict[str, Any]:
    """Load model evaluation metadata from JSON."""
    settings = get_settings()
    resolved = str(Path(metadata_path) if metadata_path is not None else settings.model_metadata_path)
    return _load_metadata_cached(resolved)


def _extract_linear_coef(pipeline: Pipeline) -> np.ndarray | None:
    """Return class coefficient matrix (n_classes, n_features) if available."""
    clf = pipeline.named_steps.get("clf")
    if clf is None:
        return None
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_)
    if isinstance(clf, CalibratedClassifierCV) and getattr(clf, "calibrated_classifiers_", None):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_))
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def detect_mismatch(
    score: int | float | None,
    predicted_label: str,
    confidence: float,
    threshold: float | None = None,
) -> tuple[bool, str | None]:
    """Flag strong contradictions between star rating and predicted review sentiment."""
    if score is None:
        return False, None
    try:
        numeric_score = float(score)
    except (TypeError, ValueError):
        return False, None
    if numeric_score != numeric_score:  # NaN check
        return False, None

    star = round(numeric_score)
    min_conf = threshold if threshold is not None else get_settings().mismatch_threshold

    if star >= 4 and predicted_label == "negative" and confidence >= min_conf:
        return True, f"High rating ({star}/5) contradicts negative text ({confidence:.0%} conf.)"
    if star <= 2 and predicted_label == "positive" and confidence >= min_conf:
        return True, f"Low rating ({star}/5) contradicts positive text ({confidence:.0%} conf.)"
    return False, None


def _compute_triggers_for_row(
    tfidf_row: Any,
    feature_names: np.ndarray,
    coef_matrix: np.ndarray | None,
    top_k: int,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    """Compute top positive and negative trigger terms using coef_ * tfidf_value."""
    if coef_matrix is None or coef_matrix.shape[0] < 3:
        return [], []

    indices = tfidf_row.indices
    values = tfidf_row.data
    if len(indices) == 0:
        return [], []

    # Polarity contribution: positive class coef minus negative class coef.
    pos_scores = values * coef_matrix[2, indices]
    neg_scores = values * coef_matrix[0, indices]
    polarity = pos_scores - neg_scores

    pos_items: list[dict[str, float | str]] = []
    neg_items: list[dict[str, float | str]] = []

    order_desc = np.argsort(polarity)[::-1]
    for pos in order_desc:
        score = float(polarity[pos])
        if score <= 0.01:
            break
        pos_items.append({"token": str(feature_names[indices[pos]]), "weight": round(score, 4)})
        if len(pos_items) >= top_k:
            break

    order_asc = np.argsort(polarity)
    for pos in order_asc:
        score = float(polarity[pos])
        if score >= -0.01:
            break
        neg_items.append({"token": str(feature_names[indices[pos]]), "weight": round(score, 4)})
        if len(neg_items) >= top_k:
            break

    return pos_items, neg_items


def predict_review(
    text: str,
    summary: str = "",
    score: int | float | None = None,
    *,
    top_k: int = 8,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run sentiment inference, word-level attribution, and mismatch check for one review."""
    pipeline = load_model(model_path)
    meta = load_metadata()
    model_version = str(meta.get("model_version", "sentiment_logreg_v1"))

    combined = combine_summary_and_text(summary, text)
    cleaned = clean_text(combined)
    if not cleaned:
        return {
            "label": "neutral",
            "label_id": 1,
            "confidence": 0.34,
            "probabilities": {"negative": 0.33, "neutral": 0.34, "positive": 0.33},
            "positive_triggers": [],
            "negative_triggers": [],
            "mismatch": False,
            "mismatch_reason": None,
            "cleaned_text": "",
            "model_version": model_version,
        }

    vectorizer = pipeline.named_steps["tfidf"]
    X_vec = vectorizer.transform([cleaned])
    probs = pipeline.named_steps["clf"].predict_proba(X_vec)[0]
    label_id = int(np.argmax(probs))
    label = LABEL_ID_TO_NAME[label_id]
    confidence = float(probs[label_id])

    feature_names = vectorizer.get_feature_names_out()
    coef_matrix = _extract_linear_coef(pipeline)
    pos_triggers, neg_triggers = _compute_triggers_for_row(X_vec[0], feature_names, coef_matrix, top_k)

    is_mismatch, reason = detect_mismatch(score, label, confidence)

    return {
        "label": label,
        "label_id": label_id,
        "confidence": round(confidence, 4),
        "probabilities": {
            "negative": round(float(probs[0]), 4),
            "neutral": round(float(probs[1]), 4),
            "positive": round(float(probs[2]), 4),
        },
        "positive_triggers": pos_triggers,
        "negative_triggers": neg_triggers,
        "mismatch": is_mismatch,
        "mismatch_reason": reason,
        "cleaned_text": cleaned,
        "model_version": model_version,
    }


def predict_batch(
    texts: list[str],
    summaries: list[str] | None = None,
    scores: list[int | float | None] | None = None,
    *,
    top_k: int = 5,
    model_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fast vectorized batch prediction with per-review top trigger words."""
    n = len(texts)
    if n == 0:
        return []

    pipeline = load_model(model_path)
    meta = load_metadata()
    model_version = str(meta.get("model_version", "sentiment_logreg_v1"))
    threshold = get_settings().mismatch_threshold

    sum_list = summaries if summaries is not None else [""] * n
    score_list = scores if scores is not None else [None] * n

    cleaned_list = [
        clean_text(combine_summary_and_text(s, b))
        for s, b in zip(sum_list, texts, strict=True)
    ]

    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    X_vec = vectorizer.transform(cleaned_list)
    probs_all = clf.predict_proba(X_vec)
    feature_names = vectorizer.get_feature_names_out()
    coef_matrix = _extract_linear_coef(pipeline)

    results: list[dict[str, Any]] = []
    for idx in range(n):
        cleaned = cleaned_list[idx]
        if not cleaned:
            results.append(
                {
                    "label": "neutral",
                    "label_id": 1,
                    "confidence": 0.34,
                    "probabilities": {"negative": 0.33, "neutral": 0.34, "positive": 0.33},
                    "positive_triggers": [],
                    "negative_triggers": [],
                    "mismatch": False,
                    "mismatch_reason": None,
                    "cleaned_text": "",
                    "model_version": model_version,
                }
            )
            continue

        probs = probs_all[idx]
        label_id = int(np.argmax(probs))
        label = LABEL_ID_TO_NAME[label_id]
        confidence = float(probs[label_id])
        pos_triggers, neg_triggers = _compute_triggers_for_row(
            X_vec[idx], feature_names, coef_matrix, top_k
        )
        is_mismatch, reason = detect_mismatch(score_list[idx], label, confidence, threshold=threshold)
        results.append(
            {
                "label": label,
                "label_id": label_id,
                "confidence": round(confidence, 4),
                "probabilities": {
                    "negative": round(float(probs[0]), 4),
                    "neutral": round(float(probs[1]), 4),
                    "positive": round(float(probs[2]), 4),
                },
                "positive_triggers": pos_triggers,
                "negative_triggers": neg_triggers,
                "mismatch": is_mismatch,
                "mismatch_reason": reason,
                "cleaned_text": cleaned,
                "model_version": model_version,
            }
        )
    return results


def render_highlighted_review_html(
    raw_text: str,
    positive_triggers: list[dict[str, Any]],
    negative_triggers: list[dict[str, Any]],
) -> str:
    """Safely render review text with highlighted trigger tokens.

    Every piece of user text is escaped via ``html.escape`` BEFORE injecting
    controlled ``<span>`` highlight tags, preventing XSS / raw HTML injection.
    """
    pos_tokens = {
        str(item["token"]).lower()
        for item in positive_triggers
        if " " not in str(item.get("token", ""))
    }
    neg_tokens = {
        str(item["token"]).lower()
        for item in negative_triggers
        if " " not in str(item.get("token", ""))
    }
    # Normalize <br /> breaks to spaces prior to safe escaping so display stays clean.
    display_text = re.sub(r"<br\s*/?>", " ", str(raw_text or ""), flags=re.IGNORECASE)
    parts = re.split(r"(\s+)", display_text)
    rendered_parts: list[str] = []
    for part in parts:
        if not part or part.isspace():
            rendered_parts.append(" ")
            continue
        safe_part = html.escape(part)
        key = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", part).lower()
        if key in pos_tokens:
            rendered_parts.append(
                f'<span style="background:#DCFCE7;color:#166534;padding:1px 5px;'
                f'border-radius:4px;font-weight:600;">{safe_part}</span>'
            )
        elif key in neg_tokens:
            rendered_parts.append(
                f'<span style="background:#FEE2E2;color:#991B1B;padding:1px 5px;'
                f'border-radius:4px;font-weight:600;">{safe_part}</span>'
            )
        else:
            rendered_parts.append(safe_part)
    return "".join(rendered_parts)
