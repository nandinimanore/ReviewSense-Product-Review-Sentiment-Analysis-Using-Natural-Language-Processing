"""Integration tests for SQLAlchemy 7-table schema, idempotent seeding, and bcrypt auth."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import inspect, text

from src.auth import (
    authenticate_user,
    hash_password,
    is_admin,
    register_user,
    sign_out_user,
    verify_password,
)
from src.db import (
    create_product,
    get_session,
    get_table_counts,
    get_user_activity_stats,
    init_db,
    list_audit_logs,
    list_auth_activity,
    list_products,
    list_users,
    query_reviews_df,
    save_analysis_batch,
    seed_demo_data,
)
from src.data_service import auto_map_columns, process_dataframe

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CSV = ROOT / "data" / "sample" / "synthetic_reviews.csv"


def _tmp_db_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'test_reviewsense.db').as_posix()}"


def _audit_event_types(database_url: str) -> list[str]:
    """Return the event types recorded in `audit_logs`."""
    logs = list_audit_logs(limit=500, database_url=database_url)
    return [] if logs.empty else logs["event_type"].tolist()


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


def test_signup_creates_user_record_and_audit_event(tmp_path: Path) -> None:
    """Sign-up must persist the account and log a `user_registered` audit event."""
    db_url = _tmp_db_url(tmp_path)

    ok, msg, user = register_user(
        "signup@test.local", "Password123!", "Sign Up", database_url=db_url
    )
    assert ok is True and user is not None
    assert msg == "Account created successfully."

    users_df = list_users(db_url)
    assert "signup@test.local" in users_df["Email"].tolist()
    row = users_df[users_df["Email"] == "signup@test.local"].iloc[0]
    assert row["Role"] == "user"
    # Sign-up itself is the first sign-in, so the counter starts at 1.
    assert int(row["Sign-In Count"]) == 1
    assert pd.notna(row["Last Sign-In"])

    assert "user_registered" in _audit_event_types(db_url)


def test_signin_updates_activity_and_logs_audit_event(tmp_path: Path) -> None:
    """Every successful sign-in bumps `login_count`, stamps `last_login_at`, logs an event."""
    db_url = _tmp_db_url(tmp_path)
    register_user("tracked@test.local", "Password123!", "Tracked User", database_url=db_url)

    assert authenticate_user("tracked@test.local", "Password123!", database_url=db_url) is not None
    assert authenticate_user("tracked@test.local", "Password123!", database_url=db_url) is not None
    # A failed attempt must not change the counters.
    assert authenticate_user("tracked@test.local", "WrongPass", database_url=db_url) is None

    row = list_users(db_url).set_index("Email").loc["tracked@test.local"]
    # 1 (sign-up) + 2 successful sign-ins.
    assert int(row["Sign-In Count"]) == 3
    assert pd.notna(row["Last Sign-In"])

    events = _audit_event_types(db_url)
    assert events.count("user_signed_in") == 2
    assert "login_success" not in events

    stats = get_user_activity_stats(db_url)
    assert stats["total_users"] == 1
    assert stats["signed_in_today"] == 1
    assert stats["total_sign_ins"] == 3


def test_signout_logs_audit_event(tmp_path: Path) -> None:
    """Sign-out must append a `user_signed_out` row to `audit_logs`."""
    db_url = _tmp_db_url(tmp_path)
    _, _, user = register_user("exit@test.local", "Password123!", "Exit User", database_url=db_url)
    assert user is not None

    sign_out_user(user, database_url=db_url)

    assert "user_signed_out" in _audit_event_types(db_url)

    activity = list_auth_activity(database_url=db_url)
    assert "user_signed_out" in activity["Event"].tolist()


def test_user_queries_never_expose_password_hash(tmp_path: Path) -> None:
    """Neither the admin user table nor the audit log may leak password material."""
    db_url = _tmp_db_url(tmp_path)
    seed_demo_data(db_url)

    users_df = list_users(db_url)
    assert not users_df.empty
    assert list(users_df.columns) == [
        "ID",
        "Full Name",
        "Email",
        "Role",
        "Created At",
        "Last Sign-In",
        "Sign-In Count",
    ]
    assert not any("password" in str(column).lower() for column in users_df.columns)
    assert "$2b$" not in users_df.to_csv(index=False)

    logs_df = list_audit_logs(database_url=db_url)
    audit_blob = "" if logs_df.empty else logs_df.to_csv(index=False).lower()
    assert "password_hash" not in audit_blob
    assert "$2b$" not in audit_blob


def test_init_db_upgrades_legacy_users_table(tmp_path: Path) -> None:
    """Databases created before sign-in tracking existed are migrated in place."""
    db_url = _tmp_db_url(tmp_path)
    engine = init_db(db_url)

    # Simulate a legacy schema by removing the two newer columns.
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE users DROP COLUMN last_login_at"))
        connection.execute(text("ALTER TABLE users DROP COLUMN login_count"))

    legacy_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    assert "last_login_at" not in legacy_columns
    assert "login_count" not in legacy_columns

    init_db(db_url)  # re-running startup must backfill the missing columns

    migrated_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    assert {"last_login_at", "login_count"} <= migrated_columns

    # And the upgraded table keeps working end to end.
    ok, _, user = register_user("legacy@test.local", "Password123!", "Legacy", database_url=db_url)
    assert ok is True and user is not None
    assert authenticate_user("legacy@test.local", "Password123!", database_url=db_url) is not None
    row = list_users(db_url).set_index("Email").loc["legacy@test.local"]
    assert int(row["Sign-In Count"]) == 2
