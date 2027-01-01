"""Optional FastAPI client for the Streamlit app.

When ``API_BASE_URL`` is set **and** the FastAPI service is reachable, calls are
routed over HTTP. Otherwise every helper transparently falls back to the local
``src/`` services, so the Streamlit Community Cloud deployment (which has no
separate API process) keeps working unchanged.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from src.ml_service import predict_review as _local_predict_review

try:  # httpx is optional at runtime — absence just disables the remote path.
    import httpx
except Exception:  # pragma: no cover - defensive
    httpx = None  # type: ignore[assignment]

_HEALTH_TIMEOUT = 1.5
_REQUEST_TIMEOUT = 8.0


def api_base_url() -> str | None:
    """Return the configured API base URL (without a trailing slash), if any."""
    raw = os.getenv("API_BASE_URL", "").strip()
    return raw.rstrip("/") or None


@lru_cache(maxsize=1)
def is_api_available() -> bool:
    """Return True only when ``API_BASE_URL`` is set and its ``/health`` passes."""
    base = api_base_url()
    if not base or httpx is None:
        return False
    try:
        response = httpx.get(f"{base}/health", timeout=_HEALTH_TIMEOUT)
        return response.status_code == 200
    except Exception:
        return False


def remote_status() -> str:
    """Human-readable label describing the active inference backend."""
    if api_base_url() and is_api_available():
        return f"FastAPI ({api_base_url()})"
    if api_base_url():
        return "Local (API unreachable — fell back)"
    return "Local (in-process)"


def _normalize_predict_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Map an API /predict response onto the local ``ml_service.predict_review`` shape."""
    return {
        "label": data["label"],
        "label_id": data["label_id"],
        "confidence": data["confidence"],
        "probabilities": data["probabilities"],
        "positive_triggers": data.get("positive_triggers", []),
        "negative_triggers": data.get("negative_triggers", []),
        "mismatch": data.get("mismatch", False),
        "mismatch_reason": data.get("mismatch_reason"),
        "cleaned_text": data.get("cleaned_text", ""),
        "model_version": data.get("model_version", ""),
    }


def predict_review(
    text: str,
    summary: str = "",
    score: int | float | None = None,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Analyze one review via the FastAPI service, falling back to local inference.

    Returns the same dictionary shape as :func:`src.ml_service.predict_review`.
    """
    base = api_base_url()
    if base and is_api_available() and httpx is not None:
        try:
            response = httpx.post(
                f"{base}/api/v1/predict",
                json={"text": text, "summary": summary, "star_rating": score},
                timeout=_REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return _normalize_predict_payload(response.json())
        except Exception:
            # Any network/parse issue silently degrades to local inference.
            pass
    return _local_predict_review(text, summary=summary, score=score, top_k=top_k)
