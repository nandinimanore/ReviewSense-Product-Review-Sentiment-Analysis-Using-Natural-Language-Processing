"""Integration tests for the ReviewSense FastAPI layer (via ``TestClient``)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

_SARCastic_TEXT = (
    "Oh great, another \"premium\" product. It broke on day one and stopped working "
    "immediately. Absolutely brilliant quality 👎"
)
_NEGATIVE_TEXT = (
    "Completely moldy and expired upon arrival. Terrible quality and it leaked inside "
    "the shipping box. Waste of money, I want a refund."
)


def test_health_returns_status_and_model_version() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"]
    assert body["algorithm"]


def test_predict_single_review() -> None:
    response = client.post(
        "/api/v1/predict",
        json={
            "text": "Fresh, rich aroma and delicious smooth taste. Arrived fast in sturdy packaging.",
            "summary": "Best coffee beans ever!",
            "star_rating": 5,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"positive", "neutral", "negative"}
    assert set(body["probabilities"]) == {"negative", "neutral", "positive"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["aspects"], list)
    assert "highlighted_html" in body
    assert body["sarcasm"]["is_sarcastic"] is False


def test_predict_detects_sarcasm() -> None:
    response = client.post(
        "/api/v1/predict",
        json={"text": _SARCastic_TEXT, "summary": "Thanks for nothing!", "star_rating": 5},
    )
    assert response.status_code == 200
    sarcasm = response.json()["sarcasm"]
    assert sarcasm["is_sarcastic"] is True
    assert sarcasm["score"] >= 0.5
    assert sarcasm["signals"]


def test_predict_flags_rating_mismatch() -> None:
    response = client.post(
        "/api/v1/predict",
        json={"text": _NEGATIVE_TEXT, "summary": "Horrible stale smell", "star_rating": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "negative"
    assert body["mismatch"] is True
    assert body["mismatch_reason"]


def test_predict_batch() -> None:
    response = client.post(
        "/api/v1/predict/batch",
        json={
            "reviews": [
                {"text": "Delicious and fresh, great value.", "star_rating": 5},
                {"text": "Stale and moldy, terrible product.", "star_rating": 1},
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["results"]) == 2


def test_predict_batch_rejects_oversized_payload() -> None:
    response = client.post(
        "/api/v1/predict/batch",
        json={"reviews": [{"text": f"review {i}"} for i in range(501)]},
    )
    assert response.status_code == 422


def test_integrity_check_flags_duplicates() -> None:
    duplicate = (
        "This is a long copied review text about coffee beans, aroma and packaging "
        "that was posted more than once by the same reviewer."
    )
    response = client.post(
        "/api/v1/integrity/check",
        json={
            "reviews": [
                {"body": duplicate, "reviewer_name": "Bot", "star_rating": 5},
                {"body": duplicate, "reviewer_name": "Bot", "star_rating": 5},
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["duplicates"] >= 2
    assert body["results"][0]["is_suspicious"] is True
    assert "Exact duplicate text" in body["results"][0]["flags"]


def test_model_metrics_returns_metadata() -> None:
    response = client.get("/api/v1/model/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"]
    assert "macro_f1" in body
    assert "confusion_matrix" in body
