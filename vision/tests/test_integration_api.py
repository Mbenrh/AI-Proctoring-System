
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from api.main import app
from api.services.proctoring_engine import engine
from api.database.session import SessionLocal
from api.database.models import ProctoringSession
from api.repositories.analysis_repository import add_analysis_result


@pytest.fixture
def api_client(monkeypatch):
    assert SessionLocal is not None, "Database is not configured"

    monkeypatch.setenv("PROCTORING_API_KEY", "test-secret-key")
    monkeypatch.setattr(engine, "initialized", True)

    created_session_ids = []

    client = TestClient(app)

    yield client, created_session_ids

    db = SessionLocal()

    try:
        for session_id in created_session_ids:
            db.execute(
                delete(ProctoringSession).where(
                    ProctoringSession.id == session_id
                )
            )

        db.commit()
    finally:
        db.close()


def get_headers():
    return {"X-API-Key": "test-secret-key"}


def create_test_session(client, created_session_ids):
    response = client.post(
        "/integration/v1/sessions",
        headers=get_headers(),
        json={
            "student_id": "test-student",
            "exam_id": "test-exam",
        },
    )

    assert response.status_code == 200

    session_id = response.json()["session_id"]
    created_session_ids.append(session_id)

    return session_id


def test_create_session_persists_in_database(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.get(
        f"/integration/v1/sessions/{session_id}",
        headers=get_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == session_id
    assert data["student_id"] == "test-student"
    assert data["exam_id"] == "test-exam"
    assert data["closed"] is False
    assert data["latest_result"] is None


def test_source_status_camera_ready(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.post(
        f"/integration/v1/sessions/{session_id}/source-status",
        headers=get_headers(),
        json={
            "status": "CAMERA_READY",
            "message": "Camera initialized",
        },
    )

    assert response.status_code == 200
    assert response.json()["source_status"]["status"] == "CAMERA_READY"

    session = client.get(
        f"/integration/v1/sessions/{session_id}",
        headers=get_headers(),
    )

    assert session.status_code == 200
    assert session.json()["source_status"]["status"] == "CAMERA_READY"


def test_source_status_rejects_invalid_status(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.post(
        f"/integration/v1/sessions/{session_id}/source-status",
        headers=get_headers(),
        json={"status": "HACKING"},
    )

    assert response.status_code == 422


def test_source_status_rejects_missing_session(api_client):
    client, _ = api_client

    response = client.post(
        "/integration/v1/sessions/nonexistent-session/source-status",
        headers=get_headers(),
        json={"status": "CAMERA_READY"},
    )

    assert response.status_code == 404


def test_source_status_requires_api_key(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.post(
        f"/integration/v1/sessions/{session_id}/source-status",
        json={"status": "CAMERA_READY"},
    )

    assert response.status_code == 401


def test_reset_preserves_analysis_history(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    db = SessionLocal()

    try:
        add_analysis_result(
            db,
            session_id,
            {
                "session_id": session_id,
                "status": "REVIEW_REQUIRED",
                "message": "Test analysis",
                "timestamp_ms": 1796125000000,
                "events": [],
            },
        )
        db.commit()
    finally:
        db.close()

    reset_response = client.post(
        f"/integration/v1/sessions/{session_id}/reset",
        headers=get_headers(),
    )

    assert reset_response.status_code == 200
    assert reset_response.json()["status"] == "reset"

    session_response = client.get(
        f"/integration/v1/sessions/{session_id}",
        headers=get_headers(),
    )

    assert session_response.status_code == 200
    assert session_response.json()["latest_result"] is None

    db = SessionLocal()

    try:
        from api.repositories.analysis_repository import (
            get_analysis_history,
        )

        history = get_analysis_history(db, session_id)

        assert len(history) == 1
        assert history[0].status == "REVIEW_REQUIRED"
    finally:
        db.close()


def test_close_session(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.post(
        f"/integration/v1/sessions/{session_id}/close",
        headers=get_headers(),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "closed"

    get_response = client.get(
        f"/integration/v1/sessions/{session_id}",
        headers=get_headers(),
    )

    assert get_response.status_code == 200
    assert get_response.json()["closed"] is True


def test_duplicate_attempt_creation_returns_existing_session(api_client):
    client, created_ids = api_client

    payload = {
        "student_id": "attempt-student",
        "exam_id": "attempt-exam",
        "attempt_id": "attempt-123",
    }

    first = client.post(
        "/integration/v1/sessions",
        headers=get_headers(),
        json=payload,
    )
    assert first.status_code == 200
    created_ids.append(first.json()["session_id"])

    second = client.post(
        "/integration/v1/sessions",
        headers=get_headers(),
        json=payload,
    )

    assert second.status_code == 200
    assert second.json()["session_id"] == first.json()["session_id"]


def test_closed_session_rejects_writes(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    close_response = client.post(
        f"/integration/v1/sessions/{session_id}/close",
        headers=get_headers(),
    )
    assert close_response.status_code == 200

    source_response = client.post(
        f"/integration/v1/sessions/{session_id}/source-status",
        headers=get_headers(),
        json={"status": "CAMERA_READY"},
    )
    assert source_response.status_code == 404

    close_again = client.post(
        f"/integration/v1/sessions/{session_id}/close",
        headers=get_headers(),
    )
    assert close_again.status_code == 200
    assert close_again.json()["status"] == "closed"


def test_history_pagination_parameters(api_client):
    client, created_ids = api_client

    session_id = create_test_session(client, created_ids)

    response = client.get(
        f"/integration/v1/sessions/{session_id}/history",
        headers=get_headers(),
        params={"limit": 5, "offset": 0},
    )

    assert response.status_code == 200
    assert response.json()["limit"] == 5
    assert response.json()["offset"] == 0
