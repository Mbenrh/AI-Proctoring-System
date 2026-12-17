# FastAPI Proctoring API Reference

## Base URL

The FastAPI service is configured separately from Django. Local development commonly uses:

```text
http://127.0.0.1:8001
```

The public integration API is:

```text
/integration/v1
```

Production deployments must use HTTPS and restrict access to trusted Django service hosts.

## Authentication

Every `/integration/v1/*` request requires the server-side header:

```http
X-API-Key: <PROCTORING_API_KEY>
```

`PROCTORING_API_KEY` must be configured only in the FastAPI and Django server environments. Never place it in React or browser code.

| Status | Meaning |
|---|---|
| `401` | Missing or invalid API key |
| `503` | API key or vision engine/database is not configured |
| `429` | Request rate limit exceeded |

The standalone `/api/v1/analyze/frame` and `/api/v1/sessions/{session_id}/reset` endpoints also require `X-API-Key`. The standalone WebSocket accepts `x_api_key` as a query parameter only for compatibility, but production clients should restrict public exposure.

## Session lifecycle

```text
CREATED -> ACTIVE -> CLOSED
```

- Session creation associates a student, exam, and optional attempt.
- Reusing the same `attempt_id` returns the existing session.
- Closed sessions are readable.
- Frame, reset, and source-status operations reject closed sessions.
- Closing an already closed session is idempotent.

## Health

### `GET /integration/v1/health`

Headers:

```http
X-API-Key: <PROCTORING_API_KEY>
```

Example response:

```json
{
  "status": "ok",
  "service": "AI Proctoring Engine",
  "timestamp_ms": 1765910000000
}
```

## Create or reuse a session

### `POST /integration/v1/sessions`

Request:

```json
{
  "student_id": "student-42",
  "exam_id": "quiz-10",
  "attempt_id": "attempt-123"
}
```

`attempt_id` is optional for backward compatibility but is recommended for Django integration. `student_id` and `exam_id` are external correlation identifiers.

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "student_id": "student-42",
  "exam_id": "quiz-10",
  "attempt_id": "attempt-123",
  "created_at_ms": 1765910000000,
  "updated_at_ms": 1765910000000,
  "closed": false,
  "latest_result": null
}
```

Behavior:

- `200` for creation or reuse
- `409` if the attempt is already associated with different student/exam values
- `503` if the vision engine is unavailable
- `500` if persistence fails

## Read a session

### `GET /integration/v1/sessions/{session_id}`

Active and closed sessions are readable.

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "student_id": "student-42",
  "exam_id": "quiz-10",
  "attempt_id": "attempt-123",
  "created_at_ms": 1765910000000,
  "updated_at_ms": 1765910060000,
  "closed": false,
  "latest_result": {
    "status": "NORMAL",
    "message": "No significant deviation detected",
    "face_count": 1
  },
  "source_status": {
    "status": "CAMERA_READY",
    "message": "Camera initialized",
    "updated_at_ms": 1765910001000
  }
}
```

## Update source status

### `POST /integration/v1/sessions/{session_id}/source-status`

Request:

```json
{
  "status": "CAMERA_READY",
  "message": "Camera initialized"
}
```

Allowed statuses:

- `CAMERA_READY`
- `CAMERA_ERROR`
- `FRAME_RECEIVED`
- `STREAM_DISCONNECTED`

Messages are limited to 500 characters.

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "source_status": {
    "status": "CAMERA_READY",
    "message": "Camera initialized",
    "updated_at_ms": 1765910001000
  }
}
```

Closed, missing, or invalid sessions return a `404` for an active-session write.

## Analyze an image frame

### `POST /integration/v1/sessions/{session_id}/analyze`

Multipart form data:

- `file`: JPEG, PNG, or WEBP
- Maximum size: 8 MB

Example:

```http
POST /integration/v1/sessions/b9a01f84-6aae-40c5-ad1e-1431dbc1030c/analyze
X-API-Key: <PROCTORING_API_KEY>
Content-Type: multipart/form-data
```

Example response:

```json
{
  "status": "NORMAL",
  "message": "No significant deviation detected",
  "face_count": 1,
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "student_id": "student-42",
  "exam_id": "quiz-10",
  "analyzed_at_ms": 1765910001000,
  "warning": "Decision-support output only. These results do not prove cheating.",
  "events": []
}
```

Status codes:

- `400` for empty or invalid image data
- `413` for frames larger than 8 MB
- `415` for unsupported content types
- `404` for missing or closed sessions
- `503` if the vision engine is unavailable
- `500` if frame analysis or persistence fails

Analysis and event inserts are committed together in one database transaction.

## Read analysis history

### `GET /integration/v1/sessions/{session_id}/history?limit=100&offset=0`

Query parameters:

- `limit`: integer from 1 to 1000, default `100`
- `offset`: non-negative integer, default `0`

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "total": 1,
  "limit": 100,
  "offset": 0,
  "history": [
    {
      "analysis_id": 12,
      "status": "NORMAL",
      "analyzed_at_ms": 1765910001000,
      "result": {
        "face_count": 1,
        "status": "NORMAL"
      }
    }
  ]
}
```

## Read event history

### `GET /integration/v1/sessions/{session_id}/events?limit=100&offset=0`

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "total": 1,
  "limit": 100,
  "offset": 0,
  "events": [
    {
      "event_id": 7,
      "event_type": "FACE_NOT_DETECTED",
      "created_at_ms": 1765910005000,
      "data": {
        "message": "No face was visible in the frame"
      }
    }
  ]
}
```

## Reset a session

### `POST /integration/v1/sessions/{session_id}/reset`

This resets vision tracker state while preserving persisted analysis history. The reset timestamp filters the latest result returned for the session.

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "status": "reset"
}
```

Reset is write-only for active sessions.

## Close a session

### `POST /integration/v1/sessions/{session_id}/close`

Example response:

```json
{
  "session_id": "b9a01f84-6aae-40c5-ad1e-1431dbc1030c",
  "status": "closed"
}
```

Behavior:

- `200` for a successful close
- `200` for an idempotent repeat close
- `404` for an unknown session
- `500` if the database close transaction fails

After closure, the vision tracker state is cleared and all session writes are rejected.

## Standalone frame endpoint

### `POST /api/v1/analyze/frame`

This endpoint is preserved for development and standalone monitoring. It requires `X-API-Key` and is not the preferred Django integration endpoint.

## Standalone WebSocket

### `WebSocket /api/v1/analyze/stream?session_id=<id>&x_api_key=<key>`

The WebSocket accepts binary JPEG/PNG/WEBP frames and returns JSON analysis responses.

Production deployments should prefer the authenticated Django proxy or a separately approved short-lived WebSocket credential.

## Consistent error format

FastAPI validation and application errors use the standard FastAPI detail format:

```json
{
  "detail": "Human-readable error"
}
```

Validation errors may use FastAPI's standard array detail format.

## Security and privacy

- Vision outputs are probabilistic decision support, not proof of misconduct.
- Human review is required for consequential academic decisions.
- Raw frame bytes are not stored by the integration API.
- Persist only result JSON and event metadata needed for review.
- Configure retention and deletion policies outside the session database.
- Restrict report endpoints and session access to Django-authorized instructor/admin roles.
