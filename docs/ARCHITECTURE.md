# Integration Architecture

## 1. Design summary

The system remains two logically independent applications:

- Django owns academic identity, enrollment, quiz/exam configuration, attempts, answers, grades, and instructor authorization.
- FastAPI owns proctoring sessions, webcam frame analysis, vision observations, events, analysis history, and proctoring reports.

The Django backend is the integration authority. React does not contain the FastAPI API key or manage a permanent proctoring identity.

The browser sends webcam frames to Django. Django validates the existing JWT and attempt ownership, forwards the frames server-to-server to FastAPI, and returns a neutral analysis response to the browser.

This is the recommended initial design because it preserves the existing JWT system and avoids exposing a second credential to browser code.

## 2. Component diagram

```text
+------------------------------+
| Student / Instructor Browser |
| React E-learning Frontend    |
+---------------+--------------+
                |
                | Existing Django JWT
                v
+------------------------------+
| Django E-learning Backend    |
| Accounts / Roles / Quizzes   |
| QuizAttempt integration      |
| Server-side FastAPI client   |
+---------------+--------------+
                |
                | PROCTORING_API_KEY over private/TLS network
                v
+------------------------------+
| FastAPI Proctoring API       |
| Session and report lifecycle |
+---------------+--------------+
                |
                v
+------------------------------+
| Vision Engine                |
| Face / pose / gaze / events  |
+---------------+--------------+
                |
                v
+------------------------------+
| FastAPI SQLAlchemy Database  |
| Sessions / analyses / events |
+------------------------------+
```

The Django and FastAPI databases remain independent.

The separate Django face-profile prototype remains a separate optional component until it is explicitly approved for integration. It is not used for ordinary exam startup in this architecture.

## 3. Communication flow

### 3.1 Examination start

1. The student authenticates to Django with the existing JWT flow.
2. Django validates:
   - the student role;
   - course enrollment;
   - quiz availability;
   - attempt ownership and eligibility;
   - proctoring configuration.
3. Django creates or reuses the existing `QuizAttempt`.
4. If proctoring is enabled, Django requests `POST /integration/v1/sessions` from FastAPI.
5. Django supplies:
   - the Django attempt identifier;
   - the Django student identifier;
   - the Django quiz/exam identifier.
6. FastAPI creates or returns an idempotently associated session.
7. Django stores the FastAPI session identifier on the attempt.
8. Django records the session start timestamp and status.
9. The browser requests webcam permission and starts frame capture only after Django confirms the session.

No exam timer begins until the selected mandatory/optional proctoring policy has been applied.

### 3.2 Frame transmission

```text
Browser webcam
    |
    | existing JWT; JPEG/WEBP multipart frame
    v
Django integration endpoint
    |
    | server API key; session ID; student/attempt validation
    v
FastAPI /integration/v1/sessions/{session_id}/analyze
    |
    v
Vision engine
    |
    v
Persist analysis and events
    |
    v
Neutral result returned to Django and browser
```

Initial implementation should use HTTP multipart uploads rather than WebSocket streaming. The existing FastAPI integration endpoint already supports multipart frame analysis.

Recommended operational defaults:

- 640x480 webcam capture;
- JPEG compression between 0.6 and 0.8 quality;
- one frame per second as an initial bounded interval;
- 8 MB maximum frame size;
- async/non-blocking browser uploads;
- busy/in-flight guards to prevent a frame queue;
- 5-second or shorter HTTP timeout depending on deployment.

The exact interval should remain configurable and should not exceed the actual backend processing capacity.

Full-resolution frames and continuous raw recording are not required. Raw frames should not be persisted.

### 3.3 Student feedback

Django maps FastAPI result statuses to neutral, instructional text.

Examples:

- `NO_FACE`: "Your face is not clearly visible. Adjust your position."
- `DISTRACTED`: "Please remain focused on the examination."
- `REVIEW_REQUIRED`: "The proctoring system requires a human review."
- `SOURCE_DISCONNECTED`: "Your camera connection was interrupted."

The UI must not display "You are cheating" or produce an automatic guilt determination.

### 3.4 Submission and closure

1. Django validates and atomically persists the normal quiz submission.
2. Django marks or schedules the linked proctoring session for closure.
3. Django calls `POST /integration/v1/sessions/{session_id}/close`.
4. Django records the local close timestamp.
5. Django stops instructing the browser to send frames.
6. The browser stops all webcam tracks.

Submission data must never be blocked or lost if FastAPI is unavailable. If proctoring is optional and the service is unavailable, Django follows the configured fallback.

For mandatory proctoring, Django must clearly block or defer examination start according to the approved failure policy instead of silently permitting the student.

### 3.5 Timer expiration and interruption

Django remains responsible for timer expiration and final attempt state.

Django should:

- submit or finalize the attempt using its existing logic;
- stop frame uploads;
- close the proctoring session through an idempotent retry;
- record a connection or service interruption if a close request fails.

Browser closure and network loss may not produce an exam submission by themselves. Django must retain the existing submission behavior and can only mark an interrupted session after server-side confirmation.

## 4. Authentication flow

### 4.1 User authentication

The existing Django SimpleJWT access token authenticates browser requests.

Django endpoints for proctoring operations must require:

- an authenticated JWT;
- `ETUDIANT` for starting/frame operations;
- `ENSEIGNANT` or `ADMIN` for report operations;
- attempt or quiz ownership matching the authenticated identity.

JWT access/refresh storage in `localStorage` is an existing design decision. This architecture does not add FastAPI credentials to it.

### 4.2 Server-to-server authentication

FastAPI integration routes continue to use `PROCTORING_API_KEY` in the first integration stage.

Requirements:

- the key is read only from Django/FastAPI server environments;
- the key is never returned to React or JavaScript;
- HTTP traffic is TLS-protected in deployment;
- the FastAPI integration network is restricted to Django;
- key rotation does not require browser changes;
- a missing or invalid key fails closed.

The API-key-only design does not by itself authenticate a Django student. Django must validate JWT and ownership before using the key.

Future hardening may add:

- service identity or mutual TLS;
- short-lived signed service requests;
- request correlation IDs;
- a dedicated key for Django rather than a shared installation key.

These are not required for the initial integration but should be considered before public deployment.

### 4.3 Browser authorization

The browser must not receive a FastAPI API key or a permanent session credential.

Django issues no second permanent token for frame uploads. The browser's existing Django JWT is accepted by Django for each frame request.

The Django integration endpoint must confirm that:

- the JWT student owns the attempt;
- the attempt is active;
- the attempt's proctoring session is active;
- the session is not closed;
- the quiz allows or requires proctoring.

If a short-lived frame transport credential is later required for WebSocket or direct-browser streaming, it must be Django-issued, bound to the session and attempt, expire quickly, and be used only for the corresponding session.

## 5. Session lifecycle

The FastAPI implementation remains centered on:

```text
CREATED -> ACTIVE -> CLOSED
```

An existing FastAPI session is not automatically re-created for a replayed Django start request.

Django stores a link to the session and enforces one active session per active attempt by idempotency.

The session lifecycle rules are:

- FastAPI creates the session as active.
- The session can accept frame and source-status updates while active.
- Reset is valid only while active.
- Close is valid once and subsequent close calls should be idempotent.
- Closed sessions are readable but reject analysis, reset, source status, and other writes.
- Duplicate creation for the same attempt is rejected or returns the existing session according to an explicit idempotency key.

Django and FastAPI should use an attempt-level external identifier when creating sessions. The architecture does not create a foreign-key relationship across databases.

Suggested Django fields:

- `proctoring_session_id`
- `proctoring_status`
- `proctoring_started_at`
- `proctoring_closed_at`

The exact field/type choices require implementation review and migration testing.

## 6. Database ownership

### 6.1 Django owns

- users and roles;
- courses and enrollment;
- quizzes/exams;
- questions and choices;
- quiz attempts;
- answers and scores;
- submission time;
- attempt state;
- proctoring configuration;
- session identifier linking;
- human review outcome for academic purposes.

### 6.2 FastAPI owns

- proctoring session records;
- analysis records;
- event records;
- source-status records;
- reset state;
- frame-derived observations;
- vision reports.

FastAPI stores external `student_id` and `exam_id`/attempt identifiers only as correlation values. It does not become authoritative for those entities.

The Django database must not store raw webcam frames or raw AI analysis payloads. Django may store summarized report metadata and human-review disposition.

## 7. Data flow and retention

Initial frame data is transient:

1. Browser captures the frame.
2. Django forwards it to FastAPI.
3. FastAPI decodes and analyzes it.
4. FastAPI may persist summarized result JSON and events.
5. Django receives the sanitized status.

Raw frame bytes are not written to the Django database or application logs.

Retention policies must be configurable and documented before deployment:

- source status history;
- analysis history;
- event history;
- report availability;
- session deletion;
- deletion on request or legal hold.

No facial image or embedding storage is introduced by the E-learning integration.

## 8. Error-handling strategy

### 8.1 FastAPI unavailable at examination start

If proctoring is mandatory:

- Django does not silently start the exam;
- Django returns a clear service-unavailable state;
- Django allows a safe retry.

If proctoring is optional:

- Django can continue the existing examination workflow only when the configured policy explicitly permits it;
- Django records that proctoring was unavailable;
- no exam timer or submission is lost.

### 8.2 FastAPI unavailable during examination

Django:

- stops retries from overwhelming the service;
- returns neutral connection warnings;
- keeps the exam submission workflow available;
- records source/connection status;
- attempts session closure after submission.

Vision detection failure is not an academic cheating result.

### 8.3 Webcam denied or disconnected

Django:

- presents clear permission instructions;
- applies the configured mandatory/optional policy;
- records a source-status indicator where supported;
- keeps raw video local to the browser;
- stops webcam tracks on submission or cancellation.

No single detection or camera interruption should automatically terminate an examination.

### 8.4 Submission with close failure

Django submission remains the primary transaction.

The close operation is retried safely and may be queued for asynchronous reconciliation. The submission response must not claim that the proctoring session closed unless FastAPI confirms closure.

The Django attempt can retain:

- `proctoring_status=close_pending`;
- a close timestamp only after successful closure;
- an interruption/reconciliation status if retries fail.

### 8.5 Invalid or unauthorized requests

Django and FastAPI use consistent HTTP errors:

- `400` for invalid input;
- `401` for missing/invalid authentication;
- `403` for valid but unauthorized ownership/role;
- `404` for missing session or attempt;
- `409` for duplicate active state conflicts;
- `413` for oversized frames;
- `429` for rate limits;
- `503` for unavailable engine/database.

Responses must avoid logging credentials, raw image bytes, or sensitive payloads.

## 9. Security boundaries

### 9.1 Browser boundary

- no FastAPI API key;
- no permanent biometric token;
- existing JWT attached to Django requests;
- no raw frame upload to FastAPI without Django authorization;
- no frame capture outside an active attempt;
- all webcam tracks stopped at the examination end.

### 9.2 Django boundary

- owns JWT authentication and role checks;
- owns attempt ownership checks;
- owns server API key;
- owns external identity mapping;
- is responsible for safe academic submission behavior;
- does not automatically turn AI events into academic misconduct decisions.

### 9.3 FastAPI boundary

- accepts server API-key-authenticated integration calls;
- validates active/closed session state;
- validates frame size and format;
- does not receive Django passwords or JWTs;
- does not control quiz state, timers, answers, or grades;
- returns probabilistic/observed indicators only.

### 9.4 Network boundary

Recommended deployment boundaries:

- browser to Django over HTTPS;
- Django to FastAPI over HTTPS or private network TLS;
- FastAPI restricted to trusted Django service hosts;
- separate CORS configuration;
- no public exposure of database ports;
- no public unauthenticated FastAPI frame endpoints;
- service health endpoints protected or separately network restricted.

## 10. Deployment trade-offs

### Browser -> Django -> FastAPI

Advantages:

- Django can enforce JWT and attempt ownership;
- FastAPI API key stays server-side;
- session state remains tied to Django;
- no WebSocket authentication changes are required initially;
- implementation reuses existing HTTP infrastructure.

Disadvantages:

- Django becomes an extra frame proxy;
- browser-to-FastAPI latency includes Django forwarding;
- Django must handle upload/retry load;
- HTTP frame delivery is less efficient than WebSocket streaming.

This trade-off is accepted for the initial integration because security and ownership correctness are more important than maximum streaming efficiency.

### Direct browser -> FastAPI

Advantages:

- lower latency;
- fewer service hops.

Disadvantages:

- requires short-lived signed/session-scoped browser credentials;
- requires WebSocket or HTTP authentication;
- increases public attack surface;
- makes browser key/session handling harder to audit.

Direct browser streaming should not be added until a short-lived transport credential and ownership model are approved.

## 11. Acceptance criteria for architecture

Phase 2 is complete when:

- Django is confirmed as academic authority;
- FastAPI is confirmed as analysis authority;
- browser-to-Django frame transport is selected;
- server-to-server authentication is documented;
- session states and ownership rules are documented;
- closure and failure behavior are documented;
- database boundaries are explicit;
- no permanent secret is browser-accessible;
- AI outputs are identified as decision support for human review.
