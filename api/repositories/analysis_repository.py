
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.database.models import (
    AnalysisResult,
    ProctoringEvent,
    ProctoringSession,
)


def add_analysis_result(
    db: Session,
    session_id: str,
    result_data: dict[str, Any],
) -> AnalysisResult:
    session = db.execute(
        select(ProctoringSession).where(
            ProctoringSession.id == session_id,
            ProctoringSession.closed.is_(False),
        )
    ).scalar_one_or_none()

    if session is None:
        raise ValueError("Session not found or closed.")

    result = AnalysisResult(
        session_id=session_id,
        status=str(result_data.get("status", "UNKNOWN")),
        result_data=result_data,
    )

    db.add(result)

    return result


def add_proctoring_event(
    db: Session,
    session_id: str,
    event_type: str,
    event_data: dict[str, Any],
) -> ProctoringEvent:
    session = db.execute(
        select(ProctoringSession).where(
            ProctoringSession.id == session_id,
            ProctoringSession.closed.is_(False),
        )
    ).scalar_one_or_none()

    if session is None:
        raise ValueError("Session not found or closed.")

    event = ProctoringEvent(
        session_id=session_id,
        event_type=event_type,
        event_data=event_data,
    )

    db.add(event)

    return event


def get_latest_analysis(
    db: Session,
    session_id: str,
) -> AnalysisResult | None:
    statement = (
        select(AnalysisResult)
        .where(AnalysisResult.session_id == session_id)
        .order_by(
            AnalysisResult.analyzed_at.desc(),
            AnalysisResult.id.desc(),
        )
        .limit(1)
    )

    return db.execute(statement).scalar_one_or_none()


def get_analysis_history(
    db: Session,
    session_id: str,
    limit: int = 100,
    offset: int = 0,
) -> list[AnalysisResult]:
    statement = (
        select(AnalysisResult)
        .where(AnalysisResult.session_id == session_id)
        .order_by(
            AnalysisResult.analyzed_at.desc(),
            AnalysisResult.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )

    return list(db.execute(statement).scalars().all())


def get_session_events(
    db: Session,
    session_id: str,
    limit: int = 100,
    offset: int = 0,
) -> list[ProctoringEvent]:
    statement = (
        select(ProctoringEvent)
        .where(ProctoringEvent.session_id == session_id)
        .order_by(
            ProctoringEvent.created_at.desc(),
            ProctoringEvent.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )

    return list(db.execute(statement).scalars().all())
