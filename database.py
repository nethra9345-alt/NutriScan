"""SQLite and SQLAlchemy persistence layer for NutriScan multi-user support."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import os
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Date,
    DateTime,
    Engine,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    func,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "nutriscan.db"
ALLOWED_ALLERGY_SEVERITIES: tuple[str, ...] = ("Mild", "Moderate", "Severe")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base class for NutriScan SQLAlchemy ORM models."""


class User(Base):
    """Registered NutriScan user account."""

    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    profile: Mapped["UserProfile | None"] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )
    allergies: Mapped[list["UserAllergy"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    restrictions: Mapped[list["UserRestriction"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    analyses: Mapped[list["AnalysisHistory"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )


class UserProfile(Base):
    """Individual dietary and nutritional profile for a NutriScan user."""

    __tablename__ = "user_profiles"

    profile_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    dietary_preference: Mapped[str | None] = mapped_column(String(100), nullable=True)
    nutritional_goal: Mapped[str | None] = mapped_column(String(255), nullable=True)

    user: Mapped[User] = relationship(back_populates="profile")


class UserAllergy(Base):
    """Food allergy entry owned by a specific user."""

    __tablename__ = "user_allergies"

    allergy_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    allergen_name: Mapped[str] = mapped_column(String(120), nullable=False)
    severity: Mapped[str] = mapped_column(String(40), nullable=False, default="Moderate")

    user: Mapped[User] = relationship(back_populates="allergies")


class UserRestriction(Base):
    """Dietary restriction entry owned by a specific user."""

    __tablename__ = "user_restrictions"

    restriction_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    restriction_name: Mapped[str] = mapped_column(String(120), nullable=False)

    user: Mapped[User] = relationship(back_populates="restrictions")


class AnalysisHistory(Base):
    """Persisted food-label analysis record scoped to an individual user."""

    __tablename__ = "analysis_history"

    analysis_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    product_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    input_type: Mapped[str] = mapped_column(String(50), nullable=False)
    extracted_ingredients: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_result: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    user: Mapped[User] = relationship(back_populates="analyses")


@dataclass(frozen=True)
class UserRecord:
    """Safe public representation of an authenticated user (excludes password_hash)."""

    user_id: int
    name: str
    email: str
    created_at: datetime


@dataclass(frozen=True)
class UserProfileRecord:
    """Detached representation of a user's dietary profile."""

    profile_id: int
    user_id: int
    date_of_birth: date | None
    dietary_preference: str
    nutritional_goal: str


@dataclass(frozen=True)
class AllergyRecord:
    """Detached representation of a user allergy entry."""

    allergy_id: int
    user_id: int
    allergen_name: str
    severity: str


@dataclass(frozen=True)
class RestrictionRecord:
    """Detached representation of a user dietary restriction entry."""

    restriction_id: int
    user_id: int
    restriction_name: str


@dataclass(frozen=True)
class AnalysisHistoryRecord:
    """Detached representation of a saved label analysis."""

    analysis_id: int
    user_id: int
    product_name: str
    input_type: str
    extracted_ingredients: str
    analysis_result: str
    created_at: datetime


def resolve_database_url(db_url: str | None = None) -> str:
    """Resolve SQLAlchemy connection URL without overwriting existing database files."""
    if db_url:
        return db_url
    env_url = os.getenv("NUTRISCAN_DB_URL", "").strip()
    if env_url:
        return env_url
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _enable_sqlite_foreign_keys(engine: Engine) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def init_db(db_url: str | None = None) -> tuple[Engine, sessionmaker[Session]]:
    """Initialize SQLAlchemy engine, create missing tables safely, and return session factory."""
    resolved_url = resolve_database_url(db_url)
    connect_args = {"check_same_thread": False} if resolved_url.startswith("sqlite") else {}
    engine = create_engine(resolved_url, connect_args=connect_args, future=True)
    _enable_sqlite_foreign_keys(engine)

    # checkfirst=True (default) preserves any existing database file and rows.
    Base.metadata.create_all(bind=engine, checkfirst=True)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    return engine, session_factory


def _to_user_record(user: User) -> UserRecord:
    return UserRecord(
        user_id=user.user_id,
        name=user.name,
        email=user.email,
        created_at=user.created_at,
    )


def _to_profile_record(profile: UserProfile) -> UserProfileRecord:
    return UserProfileRecord(
        profile_id=profile.profile_id,
        user_id=profile.user_id,
        date_of_birth=profile.date_of_birth,
        dietary_preference=profile.dietary_preference or "",
        nutritional_goal=profile.nutritional_goal or "",
    )


def _to_allergy_record(allergy: UserAllergy) -> AllergyRecord:
    return AllergyRecord(
        allergy_id=allergy.allergy_id,
        user_id=allergy.user_id,
        allergen_name=allergy.allergen_name,
        severity=allergy.severity,
    )


def _to_restriction_record(restriction: UserRestriction) -> RestrictionRecord:
    return RestrictionRecord(
        restriction_id=restriction.restriction_id,
        user_id=restriction.user_id,
        restriction_name=restriction.restriction_name,
    )


def _to_analysis_record(item: AnalysisHistory) -> AnalysisHistoryRecord:
    return AnalysisHistoryRecord(
        analysis_id=item.analysis_id,
        user_id=item.user_id,
        product_name=item.product_name or "",
        input_type=item.input_type,
        extracted_ingredients=item.extracted_ingredients,
        analysis_result=item.analysis_result,
        created_at=item.created_at,
    )


def get_user_profile(
    session_factory: sessionmaker[Session],
    user_id: int,
) -> UserProfileRecord | None:
    """Return the profile belonging to ``user_id``."""
    with session_factory() as session:
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == user_id)
        )
        return _to_profile_record(profile) if profile is not None else None


def upsert_user_profile(
    session_factory: sessionmaker[Session],
    user_id: int,
    date_of_birth: date | None = None,
    dietary_preference: str = "",
    nutritional_goal: str = "",
) -> UserProfileRecord:
    """Create or update the profile belonging strictly to ``user_id``."""
    if date_of_birth is not None and date_of_birth > date.today():
        raise ValueError("Date of birth cannot be in the future.")

    cleaned_pref = dietary_preference.strip()
    cleaned_goal = nutritional_goal.strip()

    with session_factory() as session:
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == user_id)
        )
        if profile is None:
            profile = UserProfile(
                user_id=user_id,
                date_of_birth=date_of_birth,
                dietary_preference=cleaned_pref or None,
                nutritional_goal=cleaned_goal or None,
            )
            session.add(profile)
        else:
            profile.date_of_birth = date_of_birth
            profile.dietary_preference = cleaned_pref or None
            profile.nutritional_goal = cleaned_goal or None

        session.commit()
        session.refresh(profile)
        return _to_profile_record(profile)


def list_user_allergies(
    session_factory: sessionmaker[Session],
    user_id: int,
) -> list[AllergyRecord]:
    """List all allergy entries belonging to ``user_id``."""
    with session_factory() as session:
        rows = session.scalars(
            select(UserAllergy)
            .where(UserAllergy.user_id == user_id)
            .order_by(UserAllergy.allergy_id.asc())
        ).all()
        return [_to_allergy_record(row) for row in rows]


def add_user_allergy(
    session_factory: sessionmaker[Session],
    user_id: int,
    allergen_name: str,
    severity: str = "Moderate",
) -> AllergyRecord:
    """Add a new allergy entry for ``user_id``."""
    cleaned_name = allergen_name.strip()
    if not cleaned_name:
        raise ValueError("Allergen name cannot be empty.")

    cleaned_severity = severity.strip().title()
    if cleaned_severity not in ALLOWED_ALLERGY_SEVERITIES:
        raise ValueError(
            f"Severity must be one of: {', '.join(ALLOWED_ALLERGY_SEVERITIES)}."
        )

    with session_factory() as session:
        existing = session.scalar(
            select(UserAllergy).where(
                UserAllergy.user_id == user_id,
                func.lower(UserAllergy.allergen_name) == cleaned_name.lower(),
            )
        )
        if existing is not None:
            raise ValueError(f"Allergy '{cleaned_name}' is already in your list.")

        entry = UserAllergy(
            user_id=user_id,
            allergen_name=cleaned_name,
            severity=cleaned_severity,
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return _to_allergy_record(entry)


def update_user_allergy(
    session_factory: sessionmaker[Session],
    user_id: int,
    allergy_id: int,
    allergen_name: str,
    severity: str,
) -> AllergyRecord:
    """Update an existing allergy entry only if owned by ``user_id``."""
    cleaned_name = allergen_name.strip()
    if not cleaned_name:
        raise ValueError("Allergen name cannot be empty.")

    cleaned_severity = severity.strip().title()
    if cleaned_severity not in ALLOWED_ALLERGY_SEVERITIES:
        raise ValueError(
            f"Severity must be one of: {', '.join(ALLOWED_ALLERGY_SEVERITIES)}."
        )

    with session_factory() as session:
        entry = session.scalar(
            select(UserAllergy).where(
                UserAllergy.allergy_id == allergy_id,
                UserAllergy.user_id == user_id,
            )
        )
        if entry is None:
            raise LookupError("Allergy entry not found for the current user.")

        duplicate = session.scalar(
            select(UserAllergy).where(
                UserAllergy.user_id == user_id,
                UserAllergy.allergy_id != allergy_id,
                func.lower(UserAllergy.allergen_name) == cleaned_name.lower(),
            )
        )
        if duplicate is not None:
            raise ValueError(f"Allergy '{cleaned_name}' is already in your list.")

        entry.allergen_name = cleaned_name
        entry.severity = cleaned_severity
        session.commit()
        session.refresh(entry)
        return _to_allergy_record(entry)


def delete_user_allergy(
    session_factory: sessionmaker[Session],
    user_id: int,
    allergy_id: int,
) -> bool:
    """Delete an allergy entry only if owned by ``user_id``."""
    with session_factory() as session:
        entry = session.scalar(
            select(UserAllergy).where(
                UserAllergy.allergy_id == allergy_id,
                UserAllergy.user_id == user_id,
            )
        )
        if entry is None:
            return False
        session.delete(entry)
        session.commit()
        return True


def list_user_restrictions(
    session_factory: sessionmaker[Session],
    user_id: int,
) -> list[RestrictionRecord]:
    """List all dietary restrictions belonging to ``user_id``."""
    with session_factory() as session:
        rows = session.scalars(
            select(UserRestriction)
            .where(UserRestriction.user_id == user_id)
            .order_by(UserRestriction.restriction_id.asc())
        ).all()
        return [_to_restriction_record(row) for row in rows]


def _canonicalize_restriction_name(restriction_name: str) -> str:
    """Fix common spelling typos in saved dietary restriction names."""
    cleaned = restriction_name.strip()
    if cleaned.lower() == "no artificial sweetners":
        return "No artificial sweeteners"
    if cleaned.lower() == "no artificial sweetner":
        return "No artificial sweeteners"
    return cleaned


def add_user_restriction(
    session_factory: sessionmaker[Session],
    user_id: int,
    restriction_name: str,
) -> RestrictionRecord:
    """Add a new dietary restriction entry for ``user_id``."""
    cleaned_name = _canonicalize_restriction_name(restriction_name)
    if not cleaned_name:
        raise ValueError("Dietary restriction name cannot be empty.")

    with session_factory() as session:
        existing = session.scalar(
            select(UserRestriction).where(
                UserRestriction.user_id == user_id,
                func.lower(UserRestriction.restriction_name) == cleaned_name.lower(),
            )
        )
        if existing is not None:
            raise ValueError(f"Restriction '{cleaned_name}' is already in your list.")

        entry = UserRestriction(
            user_id=user_id,
            restriction_name=cleaned_name,
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return _to_restriction_record(entry)


def update_user_restriction(
    session_factory: sessionmaker[Session],
    user_id: int,
    restriction_id: int,
    restriction_name: str,
) -> RestrictionRecord:
    """Update a dietary restriction entry only if owned by ``user_id``."""
    cleaned_name = _canonicalize_restriction_name(restriction_name)
    if not cleaned_name:
        raise ValueError("Dietary restriction name cannot be empty.")

    with session_factory() as session:
        entry = session.scalar(
            select(UserRestriction).where(
                UserRestriction.restriction_id == restriction_id,
                UserRestriction.user_id == user_id,
            )
        )
        if entry is None:
            raise LookupError("Dietary restriction entry not found for the current user.")

        duplicate = session.scalar(
            select(UserRestriction).where(
                UserRestriction.user_id == user_id,
                UserRestriction.restriction_id != restriction_id,
                func.lower(UserRestriction.restriction_name) == cleaned_name.lower(),
            )
        )
        if duplicate is not None:
            raise ValueError(f"Restriction '{cleaned_name}' is already in your list.")

        entry.restriction_name = cleaned_name
        session.commit()
        session.refresh(entry)
        return _to_restriction_record(entry)


def delete_user_restriction(
    session_factory: sessionmaker[Session],
    user_id: int,
    restriction_id: int,
) -> bool:
    """Delete a dietary restriction entry only if owned by ``user_id``."""
    with session_factory() as session:
        entry = session.scalar(
            select(UserRestriction).where(
                UserRestriction.restriction_id == restriction_id,
                UserRestriction.user_id == user_id,
            )
        )
        if entry is None:
            return False
        session.delete(entry)
        session.commit()
        return True


def save_analysis_history(
    session_factory: sessionmaker[Session],
    user_id: int,
    product_name: str,
    input_type: str,
    extracted_ingredients: str,
    analysis_result: str,
) -> AnalysisHistoryRecord:
    """Persist an analysis entry scoped strictly to ``user_id``."""
    cleaned_ingredients = extracted_ingredients.strip()
    if not cleaned_ingredients:
        raise ValueError("Cannot save analysis history with empty ingredient text.")

    with session_factory() as session:
        entry = AnalysisHistory(
            user_id=user_id,
            product_name=product_name.strip() or None,
            input_type=input_type.strip() or "manual_text",
            extracted_ingredients=cleaned_ingredients,
            analysis_result=analysis_result,
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return _to_analysis_record(entry)


def update_analysis_history(
    session_factory: sessionmaker[Session],
    user_id: int,
    analysis_id: int,
    analysis_result: str,
    product_name: str | None = None,
) -> AnalysisHistoryRecord:
    """Update an existing analysis record only if owned by ``user_id``."""
    with session_factory() as session:
        entry = session.scalar(
            select(AnalysisHistory).where(
                AnalysisHistory.analysis_id == analysis_id,
                AnalysisHistory.user_id == user_id,
            )
        )
        if entry is None:
            raise LookupError("Analysis history entry not found for the current user.")

        entry.analysis_result = analysis_result
        if product_name is not None:
            entry.product_name = product_name.strip() or None
        session.commit()
        session.refresh(entry)
        return _to_analysis_record(entry)


def get_analysis_history_entry(
    session_factory: sessionmaker[Session],
    user_id: int,
    analysis_id: int,
) -> AnalysisHistoryRecord | None:
    """Fetch a single analysis history record only if owned by ``user_id``."""
    with session_factory() as session:
        entry = session.scalar(
            select(AnalysisHistory).where(
                AnalysisHistory.analysis_id == analysis_id,
                AnalysisHistory.user_id == user_id,
            )
        )
        return _to_analysis_record(entry) if entry is not None else None


def list_user_analysis_history(
    session_factory: sessionmaker[Session],
    user_id: int,
    limit: int = 20,
) -> list[AnalysisHistoryRecord]:
    """Return recent analysis history entries belonging strictly to ``user_id``."""
    with session_factory() as session:
        rows = session.scalars(
            select(AnalysisHistory)
            .where(AnalysisHistory.user_id == user_id)
            .order_by(AnalysisHistory.created_at.desc(), AnalysisHistory.analysis_id.desc())
            .limit(limit)
        ).all()
        return [_to_analysis_record(row) for row in rows]
