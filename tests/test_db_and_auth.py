"""Integration tests for SQLAlchemy 7-table schema, idempotent seeding, and bcrypt auth."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.auth import authenticate_user, hash_password, is_admin, register_user, verify_password
from src.db import (
    create_product,
    get_session,
    get_table_counts,
    init_db,
    list_audit_logs,
    list_products,
    query_reviews_df,
    save_analysis_batch,
    seed_demo_data,
)
from src.data_service import auto_map_columns, process_dataframe

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CSV = ROOT / "data" / "sample" / "synthetic_reviews.csv"


def _tmp_db_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'test_reviewsense.db').as_posix()}"


def test_bcrypt_hashing_and_verification() -> None:
    pw = "SuperSecret#2026"
    hashed = hash_password(pw)
    assert hashed != pw
    assert hashed.startswith("$2")
    assert verify_password(pw, hashed) is True
    assert verify_password("WrongPassword", hashed) is False

    # bcrypt 5.0 72-byte safety check (long passphrase does not raise).
    long_pw = "x" * 120
    long_hash = hash_password(long_pw)
    assert verify_password(long_pw, long_hash) is True


def test_schema_tables_and_auth_lifecycle(tmp_path: Path) -> None:
    db_url = _tmp_db_url(tmp_path)
    init_db(db_url)
    counts = get_table_counts(db_url)
    assert set(counts.keys()) == {
        "users",
        "products",
        "analysis_jobs",
        "reviews",
        "predictions",
        "model_registry",
        "audit_logs",
    }

    ok, _, user = register_user("alice@test.local", "Password123!", "Alice Test", database_url=db_url)
    assert ok is True and user is not None
    assert is_admin(user) is False

    # Duplicate email rejected.
    ok_dup, msg_dup, _ = register_user(
        "alice@test.local", "Password123!", "Alice Two", database_url=db_url
    )
    assert ok_dup is False
    assert "exists" in msg_dup.lower()

    # Authenticate valid & invalid passwords.
    auth_ok = authenticate_user("alice@test.local", "Password123!", database_url=db_url)
    assert auth_ok is not None and auth_ok["email"] == "alice@test.local"
    assert authenticate_user("alice@test.local", "BadPass!", database_url=db_url) is None

    # Create workspace and save synthetic batch.
    ws = create_product(
        "Test Workspace",
        owner_id=user["id"],
        sku="TST-01",
        actor_email=user["email"],
        database_url=db_url,
    )
    raw_df = pd.read_csv(SYNTHETIC_CSV).head(15)
    enriched = process_dataframe(raw_df, auto_map_columns(raw_df.columns))
    with get_session(db_url) as session:
        save_analysis_batch(
            session,
            product_id=ws["id"],
            user_id=user["id"],
            actor_email=user["email"],
            source_filename="synthetic_head15.csv",
            enriched_df=enriched,
        )

    fetched = query_reviews_df(product_id=ws["id"], database_url=db_url)
    assert len(fetched) == 15
    assert list_products(db_url)[0]["review_count"] == 15
    assert not list_audit_logs(database_url=db_url).empty


def test_seed_demo_data_is_idempotent(tmp_path: Path) -> None:
    db_url = _tmp_db_url(tmp_path)
    seed_demo_data(db_url)
    counts_first = get_table_counts(db_url)
    assert counts_first["users"] >= 2
    assert counts_first["reviews"] == 500
    assert counts_first["predictions"] == 500

    # Calling a second time must not duplicate demo rows.
    seed_demo_data(db_url)
    counts_second = get_table_counts(db_url)
    assert counts_second["reviews"] == 500
    assert counts_second["predictions"] == 500
