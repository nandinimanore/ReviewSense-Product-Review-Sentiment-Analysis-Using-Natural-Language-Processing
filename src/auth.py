"""bcrypt authentication, registration, role checks, and safe Streamlit session helpers."""

from __future__ import annotations

import re
from typing import Any

import bcrypt
from sqlalchemy import select

from src.db import User, get_session, log_audit_event, mark_user_sign_in, record_sign_out

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_BCRYPT_MAX_BYTES = 72


def _normalize_password_bytes(password: str) -> bytes:
    """Encode password as UTF-8 and enforce bcrypt's 72-byte ceiling cleanly."""
    encoded = password.encode("utf-8")
    return encoded[:_BCRYPT_MAX_BYTES]


def hash_password(password: str) -> str:
    """Return a salted bcrypt hash for ``password``."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    pw_bytes = _normalize_password_bytes(password)
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its stored bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(_normalize_password_bytes(password), password_hash.encode("utf-8"))
    except ValueError:
        return False


def register_user(
    email: str,
    password: str,
    display_name: str,
    *,
    role: str = "user",
    database_url: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Create a new user account with validation and bcrypt hashing."""
    norm_email = (email or "").strip().lower()
    clean_name = (display_name or "").strip()

    if not _EMAIL_RE.match(norm_email):
        return False, "Please enter a valid email address.", None
    if len(clean_name) < 2:
        return False, "Display name must be at least 2 characters.", None
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters.", None
    if role not in ("user", "admin"):
        role = "user"

    pw_hash = hash_password(password)
    with get_session(database_url) as session:
        existing = session.scalar(select(User).where(User.email == norm_email))
        if existing is not None:
            return False, "An account with this email already exists.", None

        user = User(
            email=norm_email,
            display_name=clean_name[:120],
            password_hash=pw_hash,
            role=role,
            is_active=True,
        )
        session.add(user)
        session.flush()
        mark_user_sign_in(session, user)
        log_audit_event(
            session,
            "user_registered",
            user_id=user.id,
            actor_email=user.email,
            entity_type="user",
            entity_id=str(user.id),
            details=f"Registered account ({user.role})",
        )
        return (
            True,
            "Account created successfully.",
            {
                "id": user.id,
                "email": user.email,
                "display_name": user.display_name,
                "role": user.role,
            },
        )


def authenticate_user(
    email: str,
    password: str,
    *,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Authenticate an email/password pair and return safe user profile dict or None."""
    norm_email = (email or "").strip().lower()
    if not norm_email or not password:
        return None
    with get_session(database_url) as session:
        user = session.scalar(select(User).where(User.email == norm_email))
        if user is None or not user.is_active:
            return None
        if not verify_password(password, user.password_hash):
            log_audit_event(
                session,
                "login_failed",
                actor_email=norm_email,
                entity_type="user",
                details="Invalid password attempt",
            )
            return None
        mark_user_sign_in(session, user)
        log_audit_event(
            session,
            "user_signed_in",
            user_id=user.id,
            actor_email=user.email,
            entity_type="user",
            entity_id=str(user.id),
            details="User signed in",
        )
        return {
            "id": user.id,
            "email": user.email,
            "display_name": user.display_name,
            "role": user.role,
        }


def sign_out_user(
    user: dict[str, Any] | None,
    *,
    database_url: str | None = None,
) -> None:
    """Log a `user_signed_out` audit event for the session that just ended."""
    if not user:
        return
    raw_id = user.get("id")
    record_sign_out(
        int(raw_id) if raw_id is not None else None,
        user.get("email"),
        database_url=database_url,
    )


def get_demo_user(database_url: str | None = None) -> dict[str, Any] | None:
    """Return the seeded demo user profile for instant exploration."""
    with get_session(database_url) as session:
        user = session.scalar(select(User).where(User.email == "demo@reviewsense.local"))
        if user is None:
            return None
        return {
            "id": user.id,
            "email": user.email,
            "display_name": user.display_name,
            "role": user.role,
            "is_demo": True,
        }


def is_admin(user: dict[str, Any] | None) -> bool:
    """Check whether the active session user holds admin privileges."""
    return bool(user and user.get("role") == "admin")
