
import os
import secrets
import asyncio
import time
import logging
import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.services.proctoring_engine import engine
from api.schemas import SourceStatusRequest

from api.database.session import get_db
from api.database.models import (
    AnalysisResult,
    ProctoringSession,
)

from api.repositories.session_repository import (
    create_session as db_create_session,
    get_session as db_get_session,
    get_active_session as db_get_active_session,
    get_session_for_attempt,
    add_source_status,
    get_latest_source_status,
    close_session as db_close_session,
)

from api.repositories.analysis_repository import (
    add_analysis_result,
    add_proctoring_event,
    get_analysis_history,
    get_session_events,
)

class CreateSessionRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=128)
    exam_id: str = Field(min_length=1, max_length=128)
    attempt_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


_rate_lock = threading.Lock()
_rate_requests: dict[str, list[float]] = defaultdict(list)
_RATE_LIMIT_REQUESTS = 120
_RATE_LIMIT_WINDOW_SECONDS = 60.0
logger = logging.getLogger("ai_proctoring.api")


def require_rate_limit(
    x_api_key: Optional[str] = Header(default=None),
):
    identity = x_api_key or "unauthenticated"
    now = time.monotonic()

    with _rate_lock:
        recent = [
            timestamp
            for timestamp in _rate_requests[identity]
            if now - timestamp < _RATE_LIMIT_WINDOW_SECONDS
        ]

        if len(recent) >= _RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded.",
            )

        recent.append(now)
        _rate_requests[identity] = recent


def require_api_key(
    x_api_key: Optional[str] = Header(default=None),
):
    expected = os.getenv("PROCTORING_API_KEY", "")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="PROCTORING_API_KEY is not configured.",
        )

    if not x_api_key or not secrets.compare_digest(
        x_api_key,
        expected,
    ):
        logger.warning("Rejected integration request with invalid API key")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )

    return True


router = APIRouter(
    prefix="/integration/v1",
    tags=["External Integration"],
    dependencies=[Depends(require_rate_limit)],
)


def get_active_session(
    db: Session,
    session_id: str,
) -> ProctoringSession:
    session = db_get_active_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found or closed.",
        )

    return session


def get_existing_session(
    db: Session,
    session_id: str,
) -> ProctoringSession:
    session = db_get_session(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found.",
        )

    return session


def datetime_to_ms(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def get_latest_result(
    db: Session,
    session: ProctoringSession,
):
    statement = select(AnalysisResult).where(
        AnalysisResult.session_id == session.id
    )

    if session.reset_at is not None:
        statement = statement.where(
            AnalysisResult.analyzed_at >= session.reset_at
        )

    statement = (
        statement
        .order_by(
            AnalysisResult.analyzed_at.desc(),
            AnalysisResult.id.desc(),
        )
        .limit(1)
    )

    result = db.execute(statement).scalar_one_or_none()

    return result.result_data if result is not None else None


def serialize_session(
    db: Session,
    session: ProctoringSession,
):
    response = {
        "session_id": session.id,
        "student_id": session.student_id,
        "exam_id": session.exam_id,
        "attempt_id": session.attempt_id,
        "created_at_ms": datetime_to_ms(session.created_at),
        "updated_at_ms": datetime_to_ms(session.updated_at),
        "closed": session.closed,
        "latest_result": get_latest_result(db, session),
    }

    source = get_latest_source_status(db, session.id)

    if source is not None:
        response["source_status"] = {
            "status": source.status,
            "message": source.message,
            "updated_at_ms": datetime_to_ms(source.created_at),
        }

    return response


@router.get(
    "/health",
    dependencies=[Depends(require_api_key)],
)
async def integration_health():
    return {
        "status": "ok" if engine.initialized else "not_initialized",
        "service": "AI Proctoring Engine",
        "timestamp_ms": int(time.time() * 1000),
    }


@router.post(
    "/sessions",
    dependencies=[Depends(require_api_key)],
)
async def create_session(
    payload: CreateSessionRequest,
    db: Session = Depends(get_db),
):
    if not engine.initialized:
        raise HTTPException(
            status_code=503,
            detail="Vision engine is not initialized.",
        )

    try:
        if payload.attempt_id:
            existing = get_session_for_attempt(db, payload.attempt_id)
            if existing is not None:
                if (
                    existing.student_id != payload.student_id
                    or existing.exam_id != payload.exam_id
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="Attempt is associated with different session data.",
                    )
                return serialize_session(db, existing)

        session = db_create_session(
            db,
            student_id=payload.student_id,
            exam_id=payload.exam_id,
            attempt_id=payload.attempt_id,
        )
        db.commit()
        db.refresh(session)
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to create proctoring session")
        raise HTTPException(
            status_code=500,
            detail="Failed to create proctoring session.",
        ) from exc

    return serialize_session(db, session)


# READ: Active and closed sessions are allowed.
@router.get(
    "/sessions/{session_id}",
    dependencies=[Depends(require_api_key)],
)
async def get_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    session = get_existing_session(db, session_id)

    return serialize_session(db, session)


# READ: Active and closed sessions are allowed.
@router.get(
    "/sessions/{session_id}/history",
    dependencies=[Depends(require_api_key)],
)
async def get_session_history(
    session_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    get_existing_session(db, session_id)

    history = get_analysis_history(db, session_id, limit=limit, offset=offset)

    return {
        "session_id": session_id,
        "total": len(history),
        "limit": limit,
        "offset": offset,
        "history": [
            {
                "analysis_id": item.id,
                "status": item.status,
                "analyzed_at_ms": datetime_to_ms(item.analyzed_at),
                "result": item.result_data,
            }
            for item in history
        ],
    }


# READ: Active and closed sessions are allowed.
@router.get(
    "/sessions/{session_id}/events",
    dependencies=[Depends(require_api_key)],
)
async def get_session_event_history(
    session_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    get_existing_session(db, session_id)

    events = get_session_events(db, session_id, limit=limit, offset=offset)

    return {
        "session_id": session_id,
        "total": len(events),
        "limit": limit,
        "offset": offset,
        "events": [
            {
                "event_id": item.id,
                "event_type": item.event_type,
                "created_at_ms": datetime_to_ms(item.created_at),
                "data": item.event_data,
            }
            for item in events
        ],
    }


# WRITE: Active sessions only.
@router.post(
    "/sessions/{session_id}/source-status",
    dependencies=[Depends(require_api_key)],
)
async def update_source_status(
    session_id: str,
    payload: SourceStatusRequest,
    db: Session = Depends(get_db),
):
    get_active_session(db, session_id)

    try:
        source = add_source_status(
            db,
            session_id,
            payload.status,
            payload.message,
        )
        db.commit()
        db.refresh(source)
    except ValueError as exc:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to persist source status")
        raise HTTPException(
            status_code=500,
            detail="Failed to persist source status.",
        ) from exc

    return {
        "session_id": session_id,
        "source_status": {
            "status": source.status,
            "message": source.message,
            "updated_at_ms": datetime_to_ms(source.created_at),
        },
    }


# WRITE: Active sessions only.
@router.post(
    "/sessions/{session_id}/analyze",
    dependencies=[Depends(require_api_key)],
)
async def analyze_frame(
    session_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    session = get_active_session(db, session_id)

    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload JPEG, PNG, or WEBP.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded frame is empty.",
        )

    if len(image_bytes) > 8 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Frame exceeds 8 MB.",
        )

    try:
        result = await asyncio.to_thread(
            engine.analyze_bytes,
            image_bytes,
            session_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Frame analysis failed.",
        ) from exc

    analyzed_at_ms = int(time.time() * 1000)

    response = {
        **result,
        "session_id": session_id,
        "student_id": session.student_id,
        "exam_id": session.exam_id,
        "analyzed_at_ms": analyzed_at_ms,
    }

    try:
        add_analysis_result(
            db,
            session_id,
            response,
        )

        events = response.get("events", [])

        for event in events:
            if not isinstance(event, dict):
                continue

            event_type = (
                event.get("type")
                or event.get("event_type")
                or "UNKNOWN"
            )

            add_proctoring_event(
                db,
                session_id,
                str(event_type),
                event,
            )

        session.updated_at = datetime.now(timezone.utc)
        db.commit()

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to persist analysis results.",
        ) from exc

    return response


# WRITE: Active sessions only.
@router.post(
    "/sessions/{session_id}/reset",
    dependencies=[Depends(require_api_key)],
)
async def reset_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    session = get_active_session(db, session_id)

    now = datetime.now(timezone.utc)

    session.reset_at = now
    session.updated_at = now

    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to reset proctoring session %s", session_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to reset proctoring session.",
        ) from exc

    engine.reset_session(session_id)

    return {
        "session_id": session_id,
        "status": "reset",
    }


# WRITE: Active sessions only.
@router.post(
    "/sessions/{session_id}/close",
    dependencies=[Depends(require_api_key)],
)
async def close_session(
    session_id: str,
    db: Session = Depends(get_db),
):
    session = db_get_session(db, session_id)

    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not session.closed:
        closed = db_close_session(db, session_id)
        if closed is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found.",
            )
        try:
            db.commit()
            db.refresh(closed)
        except Exception as exc:
            db.rollback()
            logger.exception("Failed to close proctoring session %s", session_id)
            raise HTTPException(
                status_code=500,
                detail="Failed to close proctoring session.",
            ) from exc

    engine.reset_session(session_id)

    return {
        "session_id": session_id,
        "status": "closed",
    }
