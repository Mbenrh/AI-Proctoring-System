from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.database.models import (
    AnalysisResult,
    ProctoringEvent,
    ProctoringSession,
)


@dataclass(frozen=True)
class DemoAttempt:
    attempt_id: str
    student_id: str
    exam_id: str
    profile: str


DEMO_PROFILES = {
    "student_1": {
        "analysis_frames": 6,
        "events": (
            ("ATTENTION_SHIFT", {"direction": "LEFT", "duration_seconds": 8.4}),
            ("ATTENTION_SHIFT", {"direction": "RIGHT", "duration_seconds": 6.1}),
            ("FACE_NOT_FOUND", {"duration_seconds": 2.0}),
            ("MULTIPLE_FACES", {}),
        ),
    },
    "student_2": {
        "analysis_frames": 3,
        "events": (
            ("ATTENTION_SHIFT", {"direction": "LEFT", "duration_seconds": 3.2}),
        ),
    },
    "student_3": {
        "analysis_frames": 2,
        "events": (),
    },
}


def seed_demo_proctoring_data(
    db: Session,
    attempts: list[DemoAttempt],
) -> dict[str, str]:
    session_ids = {}
    created_at = datetime.now(timezone.utc)

    for attempt in attempts:
        profile = DEMO_PROFILES.get(attempt.profile)
        if profile is None:
            raise ValueError(f"Unknown proctoring demo profile: {attempt.profile}")

        expected_session_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"edulearn-proctoring-demo:{attempt.attempt_id}",
            )
        )
        session = db.execute(
            select(ProctoringSession).where(
                ProctoringSession.attempt_id == attempt.attempt_id
            )
        ).scalar_one_or_none()

        if session is not None and session.id != expected_session_id:
            raise ValueError(
                "Refusing to replace a non-demo proctoring session for "
                f"attempt {attempt.attempt_id}."
            )

        if session is None:
            session = ProctoringSession(
                id=expected_session_id,
                student_id=attempt.student_id,
                exam_id=attempt.exam_id,
                attempt_id=attempt.attempt_id,
                created_at=created_at,
                updated_at=created_at,
                closed=True,
            )
            db.add(session)
            db.flush()
        elif (
            session.student_id != attempt.student_id
            or session.exam_id != attempt.exam_id
        ):
            raise ValueError(
                f"Demo session data does not match attempt {attempt.attempt_id}."
            )

        for event in list(session.events):
            if event.event_data.get("is_demo_seed") is True:
                db.delete(event)
        for result in list(session.analysis_results):
            if result.result_data.get("is_demo_seed") is True:
                db.delete(result)

        for frame_index in range(profile["analysis_frames"]):
            result_data = {
                "status": "DEMO_ANALYZED",
                "message": "Synthetic demo record; no webcam frame was captured.",
                "is_demo_seed": True,
                "warning": "Synthetic data only; not an actual student analysis.",
            }
            db.add(
                AnalysisResult(
                    session_id=session.id,
                    status="DEMO_ANALYZED",
                    result_data=result_data,
                    analyzed_at=created_at,
                )
            )

        for event_type, event_details in profile["events"]:
            db.add(
                ProctoringEvent(
                    session_id=session.id,
                    event_type=event_type,
                    event_data={
                        **event_details,
                        "is_demo_seed": True,
                        "warning": "Synthetic demo event; not a real detection.",
                    },
                    created_at=created_at,
                )
            )

        session.closed = True
        session.updated_at = created_at
        session_ids[attempt.attempt_id] = session.id

    db.flush()
    return session_ids
