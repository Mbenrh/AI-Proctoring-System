from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.database.models import (
    ProctoringSession,
    SourceStatus,
)


def create_session(
    db: Session,
    student_id: str,
    exam_id: str,
    attempt_id: str | None = None,
) -> ProctoringSession:
    session = ProctoringSession(
        student_id=student_id,
        exam_id=exam_id,
        attempt_id=attempt_id,
        closed=False,
    )

    db.add(session)
    db.flush()
    db.refresh(session)
    return session


def get_session_for_attempt(
    db: Session,
    attempt_id: str,
) -> ProctoringSession | None:
    statement = select(ProctoringSession).where(
        ProctoringSession.attempt_id == attempt_id
    )

    return db.execute(statement).scalar_one_or_none()


def get_session(
    db: Session,
    session_id: str,
) -> ProctoringSession | None:
    statement = select(ProctoringSession).where(
        ProctoringSession.id == session_id
    )

    return db.execute(statement).scalar_one_or_none()


def get_active_session(
    db: Session,
    session_id: str,
) -> ProctoringSession | None:
    statement = select(ProctoringSession).where(
        ProctoringSession.id == session_id,
        ProctoringSession.closed.is_(False),
    )

    return db.execute(statement).scalar_one_or_none()


def add_source_status(
    db: Session,
    session_id: str,
    status: str,
    message: str | None = None,
) -> SourceStatus:
    session = get_active_session(db, session_id)

    if session is None:
        raise ValueError("Session not found or closed.")

    source_status = SourceStatus(
        session_id=session_id,
        status=status,
        message=message,
    )

    db.add(source_status)
    db.flush()
    session.updated_at = datetime.now(timezone.utc)
    db.refresh(source_status)
    return source_status


def get_latest_source_status(
    db: Session,
    session_id: str,
) -> SourceStatus | None:
    statement = (
        select(SourceStatus)
        .where(SourceStatus.session_id == session_id)
        .order_by(SourceStatus.created_at.desc(), SourceStatus.id.desc())
        .limit(1)
    )

    return db.execute(statement).scalar_one_or_none()


def close_session(
    db: Session,
    session_id: str,
) -> ProctoringSession | None:
    session = get_active_session(db, session_id)

    if session is None:
        return None

    session.closed = True
    session.updated_at = datetime.now(timezone.utc)
    db.flush()
    db.refresh(session)
    return session
