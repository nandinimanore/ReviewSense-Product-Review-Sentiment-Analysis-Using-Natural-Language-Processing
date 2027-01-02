"""SQLAlchemy 2.0 ORM schema, session helpers, queries, and idempotent demo seeding.

Supports embedded SQLite locally (`data/reviewsense.db`) and PostgreSQL
(Neon/Supabase) automatically whenever `DATABASE_URL` is configured.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from src.config import get_settings


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Base declarative class for all ReviewSense ORM tables."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    login_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    products: Mapped[list[Product]] = relationship(back_populates="owner")


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    sku: Mapped[str | None] = mapped_column(String(80), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False)

    owner: Mapped[User] = relationship(back_populates="products")
    reviews: Mapped[list[Review]] = relationship(back_populates="product", cascade="all, delete-orphan")


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), nullable=False, index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    job_type: Mapped[str] = mapped_column(String(40), nullable=False, default="batch_csv")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False, index=True)


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    algorithm: Mapped[str] = mapped_column(String(80), nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    registered_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False)


class Review(Base):
    __tablename__ = "reviews"
    __table_args__ = (Index("ix_reviews_product_date", "product_id", "review_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), nullable=False, index=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_jobs.id"), nullable=True, index=True)
    external_review_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    external_product_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    reviewer_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    star_rating: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    helpful_yes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    helpful_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary: Mapped[str | None] = mapped_column(String(500), nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    review_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False)

    product: Mapped[Product] = relationship(back_populates="reviews")
    prediction: Mapped[Prediction | None] = relationship(
        back_populates="review", uselist=False, cascade="all, delete-orphan"
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    review_id: Mapped[int] = mapped_column(
        ForeignKey("reviews.id"), unique=True, nullable=False, index=True
    )
    model_id: Mapped[int | None] = mapped_column(ForeignKey("model_registry.id"), nullable=True)
    sentiment_label: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    label_id: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    prob_negative: Mapped[float] = mapped_column(Float, nullable=False)
    prob_neutral: Mapped[float] = mapped_column(Float, nullable=False)
    prob_positive: Mapped[float] = mapped_column(Float, nullable=False)
    is_mismatch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    mismatch_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    aspects_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    triggers_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    predicted_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False)

    review: Mapped[Review] = relationship(back_populates="prediction")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    entity_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow_naive, nullable=False, index=True)


@lru_cache(maxsize=4)
def _build_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        raw_path = database_url[len("sqlite:///") :]
        if raw_path and raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(database_url, pool_pre_ping=True, future=True)


def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    return _build_engine(url)


def init_db(database_url: str | None = None) -> Engine:
    """Create all database tables if they do not exist and return the engine."""
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    _ensure_user_activity_columns(engine)
    return engine


# Columns added to `users` after the first release. `create_all` never alters an
# existing table, so pre-existing SQLite/PostgreSQL databases are upgraded in
# place here. DDL types are kept portable across both backends.
_USER_ACTIVITY_COLUMNS: dict[str, str] = {
    "last_login_at": "TIMESTAMP",
    "login_count": "INTEGER NOT NULL DEFAULT 0",
}


def _ensure_user_activity_columns(engine: Engine) -> None:
    """Add missing sign-in tracking columns to an existing `users` table safely."""
    inspector = inspect(engine)
    if "users" not in inspector.get_table_names():
        return
    existing = {column["name"] for column in inspector.get_columns("users")}
    missing = {
        name: ddl for name, ddl in _USER_ACTIVITY_COLUMNS.items() if name not in existing
    }
    if not missing:
        return
    with engine.begin() as connection:
        for name, ddl in missing.items():
            connection.execute(text(f"ALTER TABLE users ADD COLUMN {name} {ddl}"))


@contextmanager
def get_session(database_url: str | None = None) -> Iterator[Session]:
    """Transactional session context manager with automatic commit/rollback."""
    engine = init_db(database_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def log_audit_event(
    session: Session,
    event_type: str,
    *,
    user_id: int | None = None,
    actor_email: str | None = None,
    entity_type: str | None = None,
    entity_id: str | None = None,
    details: str | None = None,
) -> None:
    """Record an operational or security audit log entry."""
    session.add(
        AuditLog(
            user_id=user_id,
            event_type=event_type,
            actor_email=actor_email,
            entity_type=entity_type,
            entity_id=entity_id,
            details=details,
        )
    )


def get_or_sync_active_model(session: Session) -> ModelRegistry | None:
    """Ensure the active model metadata JSON is registered in `model_registry`."""
    from src.ml_service import load_metadata  # noqa: PLC0415

    meta = load_metadata()
    version = str(meta.get("model_version", "sentiment_logreg_v1"))
    existing = session.scalar(select(ModelRegistry).where(ModelRegistry.version == version))
    if existing is not None:
        return existing
    if not meta:
        return None
    record = ModelRegistry(
        version=version,
        algorithm=str(meta.get("algorithm", "LogisticRegression")),
        artifact_path=str(meta.get("artifact_path", "models/sentiment_logreg_v1.joblib")),
        accuracy=float(meta["accuracy"]) if meta.get("accuracy") is not None else None,
        macro_f1=float(meta["macro_f1"]) if meta.get("macro_f1") is not None else None,
        latency_ms=(
            float(meta["latency_ms_per_review"])
            if meta.get("latency_ms_per_review") is not None
            else None
        ),
        is_active=True,
        metadata_json=json.dumps(meta),
    )
    session.add(record)
    session.flush()
    return record


def save_analysis_batch(
    session: Session,
    *,
    product_id: int,
    user_id: int | None,
    actor_email: str | None,
    source_filename: str,
    enriched_df: pd.DataFrame,
    job_type: str = "batch_csv",
) -> AnalysisJob:
    """Persist an enriched review DataFrame into analysis_jobs, reviews, and predictions."""
    model_rec = get_or_sync_active_model(session)
    model_id = model_rec.id if model_rec is not None else None

    job = AnalysisJob(
        product_id=product_id,
        user_id=user_id,
        source_filename=source_filename,
        job_type=job_type,
        status="completed",
        total_rows=int(len(enriched_df)),
        processed_rows=int(len(enriched_df)),
    )
    session.add(job)
    session.flush()

    records = enriched_df.to_dict(orient="records")
    for row in records:
        r_date = row.get("review_date")
        if pd.isna(r_date):
            r_date = None
        elif isinstance(r_date, pd.Timestamp):
            r_date = r_date.to_pydatetime().replace(tzinfo=None)

        star_val = row.get("star_rating")
        star_int = None if star_val is None or pd.isna(star_val) else int(star_val)

        review = Review(
            product_id=product_id,
            job_id=job.id,
            external_review_id=row.get("external_review_id"),
            external_product_id=row.get("external_product_id"),
            reviewer_name=row.get("reviewer_name") or "Anonymous",
            star_rating=star_int,
            helpful_yes=int(row.get("helpful_yes") or 0),
            helpful_total=int(row.get("helpful_total") or 0),
            summary=str(row.get("summary") or "")[:500],
            body=str(row.get("body") or ""),
            cleaned_text=str(row.get("cleaned_text") or ""),
            review_date=r_date,
        )
        session.add(review)
        session.flush()

        pred = Prediction(
            review_id=review.id,
            model_id=model_id,
            sentiment_label=str(row["sentiment_label"]),
            label_id=int(row["label_id"]),
            confidence=float(row["confidence"]),
            prob_negative=float(row["prob_negative"]),
            prob_neutral=float(row["prob_neutral"]),
            prob_positive=float(row["prob_positive"]),
            is_mismatch=bool(row["is_mismatch"]),
            mismatch_reason=row.get("mismatch_reason"),
            aspects_json=str(row.get("aspects_json") or "[]"),
            triggers_json=str(row.get("triggers_json") or "{}"),
        )
        session.add(pred)

    log_audit_event(
        session,
        "batch_analysis_saved",
        user_id=user_id,
        actor_email=actor_email,
        entity_type="analysis_job",
        entity_id=str(job.id),
        details=f"Processed {len(records)} reviews from {source_filename}",
    )
    return job


def seed_demo_data(database_url: str | None = None) -> None:
    """Idempotently bootstrap demo accounts, active model metadata, and 500 demo reviews."""
    from src.auth import hash_password  # noqa: PLC0415
    from src.data_service import auto_map_columns, process_dataframe  # noqa: PLC0415

    settings = get_settings()
    with get_session(database_url) as session:
        # 1. Ensure demo & admin accounts exist.
        demo_user = session.scalar(select(User).where(User.email == "demo@reviewsense.local"))
        if demo_user is None:
            demo_user = User(
                email="demo@reviewsense.local",
                display_name="Demo Analyst",
                password_hash=hash_password("DemoPass123!"),
                role="user",
                is_active=True,
            )
            session.add(demo_user)
            session.flush()

        admin_user = session.scalar(select(User).where(User.email == "admin@reviewsense.local"))
        if admin_user is None:
            admin_user = User(
                email="admin@reviewsense.local",
                display_name="ReviewSense Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                is_active=True,
            )
            session.add(admin_user)
            session.flush()

        # 2. Register active model if metadata exists.
        get_or_sync_active_model(session)

        # 3. Ensure default demo product workspace exists.
        demo_product = session.scalar(
            select(Product).where(Product.name == settings.demo_workspace_name)
        )
        if demo_product is None:
            demo_product = Product(
                owner_id=demo_user.id,
                name=settings.demo_workspace_name,
                sku="AMZN-FOOD-DEMO",
                description="Preloaded 500 real Amazon Fine Food Reviews analyzed on first boot.",
            )
            session.add(demo_product)
            session.flush()

        # 4. Seed demo reviews once if workspace is empty and files exist.
        existing_count = session.scalar(
            select(func.count(Review.id)).where(Review.product_id == demo_product.id)
        )
        if (existing_count or 0) == 0 and settings.demo_seed_csv.exists() and settings.model_path.exists():
            raw_df = pd.read_csv(settings.demo_seed_csv, low_memory=False)
            mapping = auto_map_columns(raw_df.columns)
            enriched_df = process_dataframe(raw_df, mapping)
            save_analysis_batch(
                session,
                product_id=demo_product.id,
                user_id=demo_user.id,
                actor_email=demo_user.email,
                source_filename=settings.demo_seed_csv.name,
                enriched_df=enriched_df,
                job_type="demo_seed",
            )


def list_products(database_url: str | None = None, owner_id: int | None = None) -> list[dict[str, Any]]:
    """List workspaces along with total review count."""
    with get_session(database_url) as session:
        stmt = select(Product).order_by(Product.id.asc())
        if owner_id is not None:
            stmt = stmt.where(Product.owner_id == owner_id)
        products = session.scalars(stmt).all()
        output: list[dict[str, Any]] = []
        for p in products:
            cnt = session.scalar(select(func.count(Review.id)).where(Review.product_id == p.id)) or 0
            output.append(
                {
                    "id": p.id,
                    "owner_id": p.owner_id,
                    "name": p.name,
                    "sku": p.sku,
                    "description": p.description,
                    "review_count": int(cnt),
                    "created_at": p.created_at,
                }
            )
        return output


def create_product(
    name: str,
    owner_id: int,
    *,
    sku: str | None = None,
    description: str | None = None,
    actor_email: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Create a new product workspace."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Workspace name cannot be empty.")
    with get_session(database_url) as session:
        prod = Product(
            owner_id=owner_id,
            name=clean_name[:200],
            sku=sku.strip()[:80] if sku else None,
            description=description.strip() if description else None,
        )
        session.add(prod)
        session.flush()
        log_audit_event(
            session,
            "workspace_created",
            user_id=owner_id,
            actor_email=actor_email,
            entity_type="product",
            entity_id=str(prod.id),
            details=f"Created workspace '{prod.name}'",
        )
        return {"id": prod.id, "name": prod.name, "sku": prod.sku, "review_count": 0}


def query_reviews_df(
    product_id: int | None = None,
    *,
    sentiment: str | None = None,
    ratings: list[int] | None = None,
    mismatch_only: bool = False,
    keyword: str | None = None,
    limit: int = 5000,
    database_url: str | None = None,
) -> pd.DataFrame:
    """Fetch joined reviews + predictions as a pandas DataFrame with optional filters."""
    with get_session(database_url) as session:
        stmt = (
            select(Review, Prediction)
            .join(Prediction, Prediction.review_id == Review.id)
            .order_by(Review.review_date.desc().nulls_last(), Review.id.desc())
            .limit(limit)
        )
        if product_id is not None:
            stmt = stmt.where(Review.product_id == product_id)
        if sentiment and sentiment.lower() in ("positive", "neutral", "negative"):
            stmt = stmt.where(Prediction.sentiment_label == sentiment.lower())
        if ratings:
            stmt = stmt.where(Review.star_rating.in_(ratings))
        if mismatch_only:
            stmt = stmt.where(Prediction.is_mismatch.is_(True))
        if keyword and keyword.strip():
            pattern = f"%{keyword.strip().lower()}%"
            stmt = stmt.where(
                func.lower(Review.body).like(pattern) | func.lower(func.coalesce(Review.summary, "")).like(pattern)
            )

        rows = session.execute(stmt).all()
        data: list[dict[str, Any]] = []
        for rev, pred in rows:
            try:
                aspects = json.loads(pred.aspects_json or "[]")
            except json.JSONDecodeError:
                aspects = []
            try:
                triggers = json.loads(pred.triggers_json or "{}")
            except json.JSONDecodeError:
                triggers = {}
            data.append(
                {
                    "review_id": rev.id,
                    "product_id": rev.product_id,
                    "external_product_id": rev.external_product_id or "",
                    "reviewer_name": rev.reviewer_name or "Anonymous",
                    "star_rating": rev.star_rating,
                    "summary": rev.summary or "",
                    "body": rev.body,
                    "review_date": rev.review_date,
                    "sentiment_label": pred.sentiment_label,
                    "confidence": pred.confidence,
                    "prob_negative": pred.prob_negative,
                    "prob_neutral": pred.prob_neutral,
                    "prob_positive": pred.prob_positive,
                    "is_mismatch": pred.is_mismatch,
                    "mismatch_reason": pred.mismatch_reason or "",
                    "aspects": aspects,
                    "aspects_text": ", ".join(aspects),
                    "triggers": triggers,
                }
            )
        return pd.DataFrame(data)


def get_table_counts(database_url: str | None = None) -> dict[str, int]:
    """Return row counts across all 7 database tables."""
    with get_session(database_url) as session:
        tables = {
            "users": User,
            "products": Product,
            "analysis_jobs": AnalysisJob,
            "reviews": Review,
            "predictions": Prediction,
            "model_registry": ModelRegistry,
            "audit_logs": AuditLog,
        }
        return {name: int(session.scalar(select(func.count(model.id))) or 0) for name, model in tables.items()}


def list_audit_logs(limit: int = 100, database_url: str | None = None) -> pd.DataFrame:
    """Return most recent audit log events as a DataFrame."""
    with get_session(database_url) as session:
        rows = session.scalars(select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit)).all()
        return pd.DataFrame(
            [
                {
                    "id": r.id,
                    "timestamp": r.created_at,
                    "event_type": r.event_type,
                    "actor_email": r.actor_email or "system",
                    "entity_type": r.entity_type or "",
                    "entity_id": r.entity_id or "",
                    "details": r.details or "",
                }
                for r in rows
            ]
        )


# Event types that make up the admin "Recent Sign-In / Sign-Out Activity" table.
_AUTH_EVENT_TYPES = ("user_signed_in", "user_signed_out", "user_registered", "login_failed")

# Display columns for the admin user table — `password_hash` is deliberately absent.
_USER_TABLE_COLUMNS = [
    "ID",
    "Full Name",
    "Email",
    "Role",
    "Created At",
    "Last Sign-In",
    "Sign-In Count",
]


def mark_user_sign_in(session: Session, user: User) -> None:
    """Stamp the current sign-in time and increment the sign-in counter."""
    user.last_login_at = _utcnow_naive()
    user.login_count = int(user.login_count or 0) + 1
    session.flush()


def record_sign_out(
    user_id: int | None,
    actor_email: str | None = None,
    *,
    database_url: str | None = None,
) -> None:
    """Log a `user_signed_out` audit event (credentials are never recorded)."""
    with get_session(database_url) as session:
        log_audit_event(
            session,
            "user_signed_out",
            user_id=user_id,
            actor_email=actor_email,
            entity_type="user",
            entity_id=str(user_id) if user_id is not None else None,
            details="User signed out",
        )


def list_users(database_url: str | None = None) -> pd.DataFrame:
    """Return every registered user for the admin view.

    Only non-sensitive profile columns are selected into the frame; the stored
    ``password_hash`` is never read or exposed.
    """
    with get_session(database_url) as session:
        users = session.scalars(select(User).order_by(User.id.asc())).all()
        return pd.DataFrame(
            [
                {
                    "ID": u.id,
                    "Full Name": u.display_name,
                    "Email": u.email,
                    "Role": u.role,
                    "Created At": u.created_at,
                    "Last Sign-In": u.last_login_at,
                    "Sign-In Count": int(u.login_count or 0),
                }
                for u in users
            ],
            columns=_USER_TABLE_COLUMNS,
        )


def get_user_activity_stats(database_url: str | None = None) -> dict[str, int]:
    """Return KPI counts backing the admin Users & Sign-In Activity section."""
    start_of_today = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0, tzinfo=None
    )
    with get_session(database_url) as session:
        total_users = int(session.scalar(select(func.count(User.id))) or 0)
        signed_in_today = int(
            session.scalar(
                select(func.count(User.id)).where(User.last_login_at >= start_of_today)
            )
            or 0
        )
        total_sign_ins = int(
            session.scalar(select(func.coalesce(func.sum(User.login_count), 0))) or 0
        )
        active_workspaces = int(session.scalar(select(func.count(Product.id))) or 0)
    return {
        "total_users": total_users,
        "signed_in_today": signed_in_today,
        "total_sign_ins": total_sign_ins,
        "active_workspaces": active_workspaces,
    }


def list_auth_activity(limit: int = 50, database_url: str | None = None) -> pd.DataFrame:
    """Return recent sign-in / sign-out / registration events from `audit_logs`."""
    with get_session(database_url) as session:
        rows = session.scalars(
            select(AuditLog)
            .where(AuditLog.event_type.in_(_AUTH_EVENT_TYPES))
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
            .limit(limit)
        ).all()
        return pd.DataFrame(
            [
                {
                    "Timestamp": r.created_at,
                    "Event": r.event_type,
                    "User": r.actor_email or "system",
                    "Details": r.details or "",
                }
                for r in rows
            ],
            columns=["Timestamp", "Event", "User", "Details"],
        )
