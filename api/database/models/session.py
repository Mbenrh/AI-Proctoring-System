
import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.database.base import Base


class ProctoringSession(Base):
    __tablename__ = "proctoring_sessions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )

    student_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )

    exam_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )

    attempt_id: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    closed: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    reset_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    source_statuses = relationship(
        "SourceStatus",
        back_populates="session",
        cascade="all, delete-orphan",
    )

    analysis_results = relationship(
        "AnalysisResult",
        back_populates="session",
        cascade="all, delete-orphan",
    )

    events = relationship(
        "ProctoringEvent",
        back_populates="session",
        cascade="all, delete-orphan",
    )
