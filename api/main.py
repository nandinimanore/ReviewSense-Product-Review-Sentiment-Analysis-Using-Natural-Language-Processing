"""ReviewSense REST API — a thin FastAPI + Pydantic v2 layer over ``src/`` services.

The API deliberately reuses the exact same service functions the Streamlit app
calls (``ml_service``, ``sarcasm_service``, ``aspect_service``,
``integrity_service``, ``insight_service``, ``db``) so behaviour is identical
whether you use the UI or the HTTP interface.

Run locally::

    uvicorn api.main:app --port 8000 --reload

Interactive Swagger docs: http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.aspect_service import extract_aspects, summarize_aspects  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db import init_db, query_reviews_df  # noqa: E402
from src.insight_service import build_aspect_cooccurrence, compute_root_cause  # noqa: E402
from src.integrity_service import score_integrity, summarize_integrity  # noqa: E402
from src.ml_service import load_metadata, predict_batch, predict_review  # noqa: E402
from src.ml_service import render_highlighted_review_html  # noqa: E402
from src.sarcasm_service import detect_sarcasm  # noqa: E402

MAX_BATCH_SIZE = 500


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure the database schema exists before serving requests."""
    init_db()
    yield


app = FastAPI(
    title="ReviewSense API",
    description=(
        "Product Review Sentiment Analysis Using NLP — sentiment, word-level "
        "explainability, aspect mining, sarcasm detection, and review-integrity "
        "screening served over HTTP."
    ),
    version=get_settings().version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Pydantic v2 schemas
# --------------------------------------------------------------------------- #
class ReviewIn(BaseModel):
    """A single review submission."""

    text: str = Field(..., description="Review body text.")
    summary: str = Field("", description="Review title/summary (optional).")
    star_rating: float | None = Field(
        None, ge=1, le=5, description="Optional star rating (1-5) for mismatch detection."
    )


class PredictResponse(BaseModel):
    """Full analysis of one review."""

    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]
    positive_triggers: list[dict[str, Any]]
    negative_triggers: list[dict[str, Any]]
    highlighted_html: str
    aspects: list[str]
    sarcasm: dict[str, Any]
    mismatch: bool
    mismatch_reason: str | None
    model_version: str


class BatchIn(BaseModel):
    """Batch of reviews (max 500 per request)."""

    reviews: list[ReviewIn] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    count: int
    results: list[PredictResponse]


class IntegrityReviewIn(BaseModel):
    """A review as stored, for integrity screening."""

    body: str
    summary: str = ""
    reviewer_name: str | None = None
    star_rating: float | None = None
    review_date: str | None = None
    confidence: float | None = None


class IntegrityIn(BaseModel):
    reviews: list[IntegrityReviewIn] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class IntegrityResult(BaseModel):
    fake_score: int
    flags: list[str]
    reason: str
    is_suspicious: bool
    duplicate_count: int


class IntegrityResponse(BaseModel):
    summary: dict[str, int]
    results: list[IntegrityResult]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _analyze_one(text: str, summary: str, star_rating: float | None) -> PredictResponse:
    """Run the shared sentiment + sarcasm + aspect + highlight pipeline on one review."""
    result = predict_review(text, summary=summary, score=star_rating)
    aspects = extract_aspects(f"{summary} {text}")
    sarcasm = detect_sarcasm(text, summary)
    raw_display = f"{summary} — {text}" if summary and text else (summary or text)
    highlighted = render_highlighted_review_html(
        raw_display, result["positive_triggers"], result["negative_triggers"]
    )
    return PredictResponse(
        label=result["label"],
        label_id=result["label_id"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        positive_triggers=result["positive_triggers"],
        negative_triggers=result["negative_triggers"],
        highlighted_html=highlighted,
        aspects=aspects,
        sarcasm=sarcasm,
        mismatch=result["mismatch"],
        mismatch_reason=result["mismatch_reason"],
        model_version=result["model_version"],
    )


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    """Service status plus the active model version."""
    settings = get_settings()
    meta = load_metadata()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.version,
        "model_version": meta.get("model_version"),
        "algorithm": meta.get("algorithm"),
        "database": "sqlite" if settings.is_sqlite else "postgresql",
    }


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["sentiment"])
def predict_single(payload: ReviewIn) -> PredictResponse:
    """Analyze a single review: sentiment, probabilities, triggers, aspects, sarcasm."""
    return _analyze_one(payload.text, payload.summary, payload.star_rating)


@app.post("/api/v1/predict/batch", response_model=BatchResponse, tags=["sentiment"])
def predict_many(payload: BatchIn) -> BatchResponse:
    """Analyze up to 500 reviews in one JSON request."""
    if len(payload.reviews) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Batch too large: {len(payload.reviews)} reviews (max {MAX_BATCH_SIZE}).",
        )

    texts = [item.text for item in payload.reviews]
    summaries = [item.summary for item in payload.reviews]
    scores = [item.star_rating for item in payload.reviews]

    results = predict_batch(texts, summaries=summaries, scores=scores)
    output: list[PredictResponse] = []
    for item, result in zip(payload.reviews, results, strict=True):
        aspects = extract_aspects(f"{item.summary} {item.text}")
        sarcasm = detect_sarcasm(item.text, item.summary)
        raw_display = (
            f"{item.summary} — {item.text}" if item.summary and item.text else (item.summary or item.text)
        )
        highlighted = render_highlighted_review_html(
            raw_display, result["positive_triggers"], result["negative_triggers"]
        )
        output.append(
            PredictResponse(
                label=result["label"],
                label_id=result["label_id"],
                confidence=result["confidence"],
                probabilities=result["probabilities"],
                positive_triggers=result["positive_triggers"],
                negative_triggers=result["negative_triggers"],
                highlighted_html=highlighted,
                aspects=aspects,
                sarcasm=sarcasm,
                mismatch=result["mismatch"],
                mismatch_reason=result["mismatch_reason"],
                model_version=result["model_version"],
            )
        )
    return BatchResponse(count=len(output), results=output)


@app.post("/api/v1/integrity/check", response_model=IntegrityResponse, tags=["integrity"])
def integrity_check(payload: IntegrityIn) -> IntegrityResponse:
    """Screen reviews for fake/spam/duplicate signals and return per-review scores."""
    frame = pd.DataFrame(
        [
            {
                "body": item.body,
                "summary": item.summary,
                "reviewer_name": item.reviewer_name,
                "star_rating": item.star_rating,
                "review_date": item.review_date,
                "confidence": item.confidence,
            }
            for item in payload.reviews
        ]
    )
    scored = score_integrity(frame)
    results = [
        IntegrityResult(
            fake_score=int(row["fake_score"]),
            flags=list(row["fake_flags"]),
            reason=str(row["fake_reason"]),
            is_suspicious=bool(row["is_suspicious"]),
            duplicate_count=int(row["duplicate_count"]),
        )
        for _, row in scored.iterrows()
    ]
    return IntegrityResponse(summary=summarize_integrity(scored), results=results)


@app.get("/api/v1/analytics/{product_id}", tags=["analytics"])
def analytics(product_id: int) -> dict[str, Any]:
    """KPIs, aspect breakdown, aspect co-occurrence network, and drivers of change."""
    df = query_reviews_df(product_id=product_id, limit=25_000)
    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No analyzed reviews found for workspace {product_id}.",
        )

    total = len(df)
    sentiment_counts = df["sentiment_label"].value_counts()
    rated = df["star_rating"].dropna()

    kpis = {
        "total_reviews": total,
        "positive": int(sentiment_counts.get("positive", 0)),
        "neutral": int(sentiment_counts.get("neutral", 0)),
        "negative": int(sentiment_counts.get("negative", 0)),
        "positive_pct": round((sentiment_counts.get("positive", 0) / total) * 100.0, 2),
        "negative_pct": round((sentiment_counts.get("negative", 0) / total) * 100.0, 2),
        "avg_star_rating": round(float(rated.mean()), 3) if not rated.empty else None,
        "mismatch_count": int(df["is_mismatch"].sum()),
    }

    aspect_df = summarize_aspects(
        zip(df["aspects"].tolist(), df["sentiment_label"].tolist(), strict=True)
    )
    nodes_df, edges_df = build_aspect_cooccurrence(df["aspects"].tolist())

    root_cause = compute_root_cause(df, recent_days=30, prior_days=30)
    if root_cause.empty:
        dated = pd.to_datetime(df["review_date"], errors="coerce").dropna()
        if not dated.empty:
            window = max(1, int((dated.max() - dated.min()).days) // 2)
            root_cause = compute_root_cause(df, recent_days=window, prior_days=window)

    return {
        "product_id": product_id,
        "kpis": kpis,
        "aspects": aspect_df.to_dict(orient="records"),
        "network": {
            "nodes": nodes_df.to_dict(orient="records"),
            "edges": edges_df.to_dict(orient="records"),
        },
        "drivers": root_cause.to_dict(orient="records"),
        "reference_date": root_cause.attrs.get("reference_date"),
    }


@app.get("/api/v1/model/metrics", tags=["system"])
def model_metrics() -> dict[str, Any]:
    """Return the contents of ``models/model_metadata.json``."""
    meta = load_metadata()
    if not meta:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return meta
