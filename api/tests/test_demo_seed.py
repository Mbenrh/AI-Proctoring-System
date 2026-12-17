import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from api.database.base import Base
from api.database.models import (
    AnalysisResult,
    ProctoringEvent,
    ProctoringSession,
)
from api.demo_seed import DemoAttempt, seed_demo_proctoring_data


@pytest.fixture
def db_session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def demo_attempts():
    return [
        DemoAttempt("1", "101", "201", "student_1"),
        DemoAttempt("2", "102", "201", "student_2"),
        DemoAttempt("3", "103", "201", "student_3"),
    ]


def test_demo_proctoring_seed_is_repeatable_and_keeps_profiles(db_session):
    session_ids = seed_demo_proctoring_data(db_session, demo_attempts())
    db_session.commit()
    seed_demo_proctoring_data(db_session, demo_attempts())
    db_session.commit()

    sessions = list(db_session.execute(select(ProctoringSession)).scalars())
    events = list(db_session.execute(select(ProctoringEvent)).scalars())
    analyses = list(db_session.execute(select(AnalysisResult)).scalars())

    assert len(sessions) == 3
    assert len(events) == 5
    assert len(analyses) == 11
    assert all(session.closed for session in sessions)
    assert all(event.event_data["is_demo_seed"] for event in events)
    assert all(result.result_data["is_demo_seed"] for result in analyses)

    first_events = [
        event for event in events
        if event.session_id == session_ids["1"]
    ]
    assert sum(event.event_type == "ATTENTION_SHIFT" for event in first_events) == 2
    assert sum(event.event_type == "FACE_NOT_FOUND" for event in first_events) == 1
    assert sum(event.event_type == "MULTIPLE_FACES" for event in first_events) == 1
    assert sum(event.session_id == session_ids["3"] for event in events) == 0


def test_demo_seed_refuses_to_replace_a_non_demo_session(db_session):
    db_session.add(
        ProctoringSession(
            id="existing-session",
            student_id="101",
            exam_id="201",
            attempt_id="1",
            closed=False,
        )
    )
    db_session.commit()

    with pytest.raises(ValueError, match="non-demo proctoring session"):
        seed_demo_proctoring_data(db_session, demo_attempts())
