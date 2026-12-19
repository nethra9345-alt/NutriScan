"""Authentication, password hashing, and session management for NutriScan."""

from __future__ import annotations

import re
from typing import Any, MutableMapping

import bcrypt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from database import User, UserProfile, UserRecord, _to_user_record

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72

SESSION_USER_ID_KEY = "auth_user_id"
SESSION_USER_KEY = "auth_user"

# Keys cleared on logout/user switch so one user's analysis never leaks to another.
_USER_SCOPED_UI_KEYS: tuple[str, ...] = (
    "ingredient_input",
    "ocr_file_hash",
    "ocr_cached_image",
    "ocr_result",
    "ocr_nutrition_extraction",
    "ocr_error",
    "ocr_extracted_text",
    "ocr_fallback_product_name",
    "ocr_fallback_brand_name",
    "ocr_fallback_error",
    "product_search_query",
    "product_brand_query",
    "product_flavour_query",
    "product_quantity_query",
    "product_barcode_query",
    "product_search_results",
    "product_lookup_result",
    "product_search_error",
    "selected_dataset_product",
    "selected_dataset_key",
    "dataset_variant_selector",
    "dataset_product_confirmed",
    "dataset_ingredients_text",
    "last_prediction",
    "last_assessment",
    "last_recommendation",
    "last_analysis_id",
    "last_saved_signature",
    "profile_feedback",
    "nutrition_extraction",
    "confirmed_nutrition_facts",
    "mode_nutrition_snapshots",
    "last_nutrition_source_mode",
    "last_analyzed_fingerprint",
    "last_profile_fingerprint",
    "last_product_name",
    "active_nav",
    "_last_rendered_nav",
    "_persisted_input_mode",
    "_persisted_ingredient_input",
    "_persisted_ocr_extracted_text",
    "_persisted_dataset_ingredients_text",
    "_persisted_last_product_name",
    "_persisted_product_search_query",
    "_persisted_product_brand_query",
)


class AuthenticationError(ValueError):
    """Base error raised for authentication and registration validation failures."""


class DuplicateEmailError(AuthenticationError):
    """Raised when registering with an email that already exists."""


class InvalidCredentialsError(AuthenticationError):
    """Raised when login email or password verification fails."""


def normalize_email(email: str) -> str:
    """Normalize an email address for case-insensitive uniqueness."""
    return email.strip().lower() if isinstance(email, str) else ""


def validate_registration_inputs(name: str, email: str, password: str) -> tuple[str, str]:
    """Validate name, email format, and password constraints.

    Returns:
        Tuple of ``(cleaned_name, normalized_email)``.
    """
    cleaned_name = name.strip() if isinstance(name, str) else ""
    if len(cleaned_name) < 2:
        raise AuthenticationError("Full name must be at least 2 characters long.")

    normalized_email = normalize_email(email)
    if not normalized_email or not EMAIL_RE.match(normalized_email):
        raise AuthenticationError("Please enter a valid email address.")

    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AuthenticationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )

    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise AuthenticationError(
            f"Password must not exceed {MAX_PASSWORD_BYTES} bytes."
        )

    return cleaned_name, normalized_email


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using bcrypt with a fresh salt."""
    if not plain_password:
        raise AuthenticationError("Password cannot be empty.")
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > MAX_PASSWORD_BYTES:
        raise AuthenticationError(
            f"Password must not exceed {MAX_PASSWORD_BYTES} bytes."
        )
    hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plain-text password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > MAX_PASSWORD_BYTES:
        return False
    try:
        return bcrypt.checkpw(password_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False


def register_user(
    session_factory: sessionmaker[Session],
    name: str,
    email: str,
    password: str,
) -> UserRecord:
    """Register a new user with unique email validation and bcrypt password hashing."""
    cleaned_name, normalized_email = validate_registration_inputs(
        name=name,
        email=email,
        password=password,
    )
    password_hash = hash_password(password)

    with session_factory() as session:
        existing = session.scalar(
            select(User).where(User.email == normalized_email)
        )
        if existing is not None:
            raise DuplicateEmailError(
                "An account with this email address already exists."
            )

        user = User(
            name=cleaned_name,
            email=normalized_email,
            password_hash=password_hash,
        )
        session.add(user)
        try:
            session.flush()
            profile = UserProfile(user_id=user.user_id)
            session.add(profile)
            session.commit()
            session.refresh(user)
            return _to_user_record(user)
        except IntegrityError as exc:
            session.rollback()
            raise DuplicateEmailError(
                "An account with this email address already exists."
            ) from exc


def authenticate_user(
    session_factory: sessionmaker[Session],
    email: str,
    password: str,
) -> UserRecord:
    """Authenticate a user by email and password, returning safe UserRecord."""
    normalized_email = normalize_email(email)
    if not normalized_email or not password:
        raise InvalidCredentialsError("Please enter both email and password.")

    with session_factory() as session:
        user = session.scalar(
            select(User).where(User.email == normalized_email)
        )
        if user is None or not verify_password(password, user.password_hash):
            raise InvalidCredentialsError("Invalid email or password.")
        return _to_user_record(user)


def get_authenticated_user(
    session_factory: sessionmaker[Session],
    user_id: int,
) -> UserRecord | None:
    """Fetch the safe UserRecord for an active session user ID."""
    with session_factory() as session:
        user = session.scalar(select(User).where(User.user_id == user_id))
        return _to_user_record(user) if user is not None else None


_DYNAMIC_USER_PREFIXES: tuple[str, ...] = (
    "nut_",
    "edit_allergy_",
    "edit_res_",
    "save_allergy_",
    "del_allergy_",
    "save_res_",
    "del_res_",
)


def clear_user_scoped_state(session_state: MutableMapping[str, Any]) -> None:
    """Remove all user-specific UI state keys from the active session."""
    for key in _USER_SCOPED_UI_KEYS:
        session_state.pop(key, None)
    for key in list(session_state.keys()):
        if isinstance(key, str) and key.startswith(_DYNAMIC_USER_PREFIXES):
            session_state.pop(key, None)


def login_session(
    session_state: MutableMapping[str, Any],
    user: UserRecord,
) -> None:
    """Establish an authenticated session for ``user`` with clean isolated state."""
    clear_user_scoped_state(session_state)
    session_state[SESSION_USER_ID_KEY] = user.user_id
    session_state[SESSION_USER_KEY] = user


def logout_session(session_state: MutableMapping[str, Any]) -> None:
    """Terminate the current authenticated session and clear user-scoped state."""
    session_state.pop(SESSION_USER_ID_KEY, None)
    session_state.pop(SESSION_USER_KEY, None)
    clear_user_scoped_state(session_state)


def get_session_user(
    session_state: MutableMapping[str, Any],
    session_factory: sessionmaker[Session],
) -> UserRecord | None:
    """Return the currently authenticated UserRecord if session state is valid."""
    user_id = session_state.get(SESSION_USER_ID_KEY)
    if not isinstance(user_id, int):
        return None

    cached = session_state.get(SESSION_USER_KEY)
    if isinstance(cached, UserRecord) and cached.user_id == user_id:
        return cached

    user = get_authenticated_user(session_factory, user_id)
    if user is None:
        logout_session(session_state)
        return None

    session_state[SESSION_USER_KEY] = user
    return user


def is_authenticated(
    session_state: MutableMapping[str, Any],
    session_factory: sessionmaker[Session],
) -> bool:
    """Return True when a valid authenticated user session exists."""
    return get_session_user(session_state, session_factory) is not None
