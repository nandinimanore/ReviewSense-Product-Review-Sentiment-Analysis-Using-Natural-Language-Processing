"""Configuration loader supporting config/settings.yaml, .env, and st.secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_YAML_PATH = PROJECT_ROOT / "config" / "settings.yaml"

# Load local .env if present (never overrides explicit environment variables).
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_streamlit_secret(key: str) -> str | None:
    """Safely look up a key in Streamlit secrets without crashing outside runtime."""
    try:
        import streamlit as st  # noqa: PLC0415

        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else None
    except Exception:
        # Outside Streamlit or no secrets.toml configured.
        return None
    return None


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Resolve config key priority: env var -> st.secrets -> default."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    st_val = _read_streamlit_secret(key)
    if st_val:
        return st_val
    return default


def _load_yaml_settings(path: Path = SETTINGS_YAML_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for ReviewSense."""

    app_name: str = "ReviewSense"
    tagline: str = "Product Review Sentiment Analysis Using Natural Language Processing"
    version: str = "1.0.0"
    database_url: str = ""
    default_sqlite_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "reviewsense.db")
    demo_seed_csv: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "sample" / "demo_food_reviews_500.csv"
    )
    demo_workspace_name: str = "Amazon Fine Food — Demo Catalog"
    model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "sentiment_logreg_v1.joblib"
    )
    model_metadata_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "model_metadata.json"
    )
    max_upload_mb: int = 50
    max_upload_rows: int = 25_000
    mismatch_threshold: float = 0.55
    aspects: dict[str, list[str]] = field(default_factory=dict)
    gemini_api_key: str | None = None
    hf_token: str | None = None
    log_level: str = "INFO"
    app_env: str = "development"

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite:")

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_hf(self) -> bool:
        return bool(self.hf_token)


def _default_aspects() -> dict[str, list[str]]:
    return {
        "taste": ["taste", "tasty", "tasteless", "bitter", "sweet", "sour", "salty", "delicious", "bland"],
        "flavor": ["flavor", "flavour", "flavorful", "aroma", "smell", "spicy", "rich", "savory"],
        "freshness": ["fresh", "freshness", "stale", "expired", "mold", "moldy", "rancid", "crisp"],
        "quality": ["quality", "premium", "defective", "authentic", "organic", "natural", "terrible", "excellent"],
        "packaging": ["package", "packaging", "box", "bag", "sealed", "seal", "crushed", "broken", "leaked", "jar"],
        "delivery": ["delivery", "delivered", "shipping", "shipped", "arrived", "late", "fast", "delayed"],
        "price": ["price", "priced", "expensive", "cheap", "affordable", "overpriced", "cost", "refund"],
        "value": ["value", "worth", "money", "bargain", "deal", "waste", "portion", "size"],
        "ingredients": ["ingredient", "ingredients", "sugar", "sodium", "gluten", "preservative", "artificial"],
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance assembled from YAML + env + st.secrets."""
    raw = _load_yaml_settings()
    app_cfg = raw.get("app", {}) or {}
    uploads_cfg = raw.get("uploads", {}) or {}
    ml_cfg = raw.get("ml", {}) or {}
    db_cfg = raw.get("database", {}) or {}
    aspects_cfg = raw.get("aspects") or _default_aspects()

    sqlite_path = _resolve_path(db_cfg.get("default_sqlite_path", "data/reviewsense.db"))
    default_db_url = f"sqlite:///{sqlite_path.as_posix()}"
    db_url = _get_secret("DATABASE_URL", default_db_url) or default_db_url
    # Normalize legacy postgres:// scheme for SQLAlchemy 2.0 compatibility.
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://") :]

    model_path = _resolve_path(_get_secret("MODEL_PATH", ml_cfg.get("model_path", "models/sentiment_logreg_v1.joblib")) or "models/sentiment_logreg_v1.joblib")
    metadata_path = _resolve_path(_get_secret("MODEL_METADATA_PATH", ml_cfg.get("metadata_path", "models/model_metadata.json")) or "models/model_metadata.json")
    demo_csv = _resolve_path(db_cfg.get("demo_seed_csv", "data/sample/demo_food_reviews_500.csv"))

    max_mb = int(_get_secret("MAX_UPLOAD_MB", str(uploads_cfg.get("max_file_size_mb", 50))) or 50)
    max_rows = int(_get_secret("MAX_UPLOAD_ROWS", str(uploads_cfg.get("max_rows", 25_000))) or 25_000)

    return Settings(
        app_name=str(app_cfg.get("name", "ReviewSense")),
        tagline=str(app_cfg.get("tagline", "Product Review Sentiment Analysis Using Natural Language Processing")),
        version=str(app_cfg.get("version", "1.0.0")),
        database_url=db_url,
        default_sqlite_path=sqlite_path,
        demo_seed_csv=demo_csv,
        demo_workspace_name=str(db_cfg.get("demo_workspace_name", "Amazon Fine Food — Demo Catalog")),
        model_path=model_path,
        model_metadata_path=metadata_path,
        max_upload_mb=max_mb,
        max_upload_rows=max_rows,
        mismatch_threshold=float(ml_cfg.get("mismatch_threshold", 0.55)),
        aspects={str(k): [str(w).lower() for w in v] for k, v in aspects_cfg.items()},
        gemini_api_key=_get_secret("GEMINI_API_KEY"),
        hf_token=_get_secret("HF_TOKEN"),
        log_level=(_get_secret("LOG_LEVEL", "INFO") or "INFO").upper(),
        app_env=(_get_secret("APP_ENV", "development") or "development").lower(),
    )
