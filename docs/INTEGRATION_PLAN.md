# Integration Plan

## 1. Goals

Preserve the Django E-learning application as the academic authority and FastAPI as the independent vision/proctoring service.

The integration will:

- bind a proctoring session to a Django quiz attempt
- require authenticated Django server-to-server session creation
- support the existing strict-mode quiz workflow
- persist vision indicators in FastAPI
- expose reports to Django instructors/admins
- keep final academic decisions under human review
- avoid duplicating users, quizzes, answers, attempts, or grades

## 2. Proposed data model additions in Django

Add an integration model or fields only if needed after implementation review.

Proposed minimum fields:

- Django `QuizAttempt.proctoring_session_id`
- Django `QuizAttempt.proctoring_status`
- Django `QuizAttempt.proctoring_started_at`
- Django `QuizAttempt.proctoring_closed_at`

Do not add face embeddings or raw webcam frame fields to Django quiz models. Keep those in FastAPI or dedicated biometric storage with explicit consent.

The session's external fields should store Django attempt ID and student ID, and FastAPI responses should remain read-only from the Django UI.

## 3. Proposed API contract

The architecture is defined in `docs/ARCHITECTURE.md`.

Browser frames use the E-learning Django backend as a same-origin proxy. Django validates the existing JWT and attempt ownership, then forwards to FastAPI with the server-side `PROCTORING_API_KEY`.

### Session creation

`POST /integration/v1/sessions` is the existing FastAPI entry point. Django should send:

- attempt ID
- authenticated Django student ID
- quiz ID
- a short-lived integration correlation/request token if approved

FastAPI should validate the API key and reject mismatched or duplicate attempts according to a documented idempotency rule.

### Frame analysis

For the initial implementation, Django will provide an authenticated same-origin endpoint that accepts compressed webcam frames from the browser and forwards them to FastAPI with the server-side API key. The browser must not receive `PROCTORING_API_KEY`.

Direct FastAPI browser streaming remains optional for a later phase and requires a separate short-lived, session-scoped credential design.

### Session close

`POST /integration/v1/sessions/{session_id}/close` should be called from Django after quiz submission or interruption.

Close operations must be idempotent and retried safely.

### Report read

Reuse:

- `GET /integration/v1/sessions/{session_id}`
- `GET /integration/v1/sessions/{session_id}/history`
- `GET /integration/v1/sessions/{session_id}/events`

Django should authorize teacher/admin access against the attempt and quiz before returning the report.

## 4. Implementation phases

### Phase 1 — Project audit

Status: complete.

Acceptance criteria:

- architecture is documented
- existing endpoints are identified
- database relationships are identified
- integration gaps and security risks are listed

### Phase 2 — Integration contract and security design

Dependencies: audit complete.

Work:

- define exact JSON payloads
- define short-lived session authorization
- define idempotency and retry behavior
- define Django/FastAPI error mapping
- remove or isolate standalone unauthenticated endpoints
- define frame, event, and report retention
- define consent and privacy text

Acceptance criteria:

- contract reviewed by both application owners
- no server secrets are browser-accessible
- ownership and role rules are defined
- human-review boundaries are explicit

### Phase 3A — Harden the FastAPI API

Status: implementation complete; database-dependent production validation remains blocked if the configured PostgreSQL service is unavailable.

Completed work:

- attempt identifier support
- active-session reuse for repeated attempt start requests
- idempotent session close
- closed-session read access
- closed-session write rejection
- transaction-owned session/source/reset/close operations
- analysis and event persistence in one database transaction
- history and event pagination
- environment-configurable CORS origins
- API-key protection for standalone frame/reset operations
- basic in-memory API-key rate limiting
- UTC Python defaults for database-portable timestamps

Primary reference: `docs/API_REFERENCE.md`.

Dependencies: Phase 2 architecture complete.

### Phase 3B — Django integration service

Dependencies: contract approved.

Work:

- add a small Django service/client for FastAPI
- read FastAPI configuration from environment variables
- add attempt/session fields or model
- add idempotent start/close/report operations
- map Django attempt and quiz ownership to FastAPI IDs
- add focused Django tests

Acceptance criteria:

- starting an attempt starts exactly one proctoring session
- replayed start requests do not create duplicate sessions
- close is idempotent
- service outage handling is explicit and safe
- submission is not lost or silently marked complete

### Phase 4 — Authenticated webcam transport

Status: backend workflow and Django frame proxy implemented; live end-to-end FastAPI transport remains to be tested when services are running.

Dependencies: integration contract and Django session binding.

Work:

- add short-lived browser authorization
- integrate webcam permission and frame capture into the Django quiz player
- send frames to the selected transport
- report source status
- enforce frame size and rate limits
- preserve existing normal quiz behavior

Acceptance criteria:

- no `PROCTORING_API_KEY` appears in browser code
- only the owning student can connect/send frames
- source loss is reported
- webcam failure produces clear non-academic warnings
- normal submission closes the proctoring session

### Phase 5 — Reports and human review

Status: report endpoints and instructor UI implemented; live FastAPI report retrieval will be validated once the services are running.

Dependencies: session persistence and transport.

Work:

- add Django session report view
- show event timeline and decision-support indicators
- add teacher/admin review status and disposition
- include disclaimers that AI output is not guilt
- do not expose raw frames unless explicitly approved and retained

Acceptance criteria:

- only authorized quiz teachers/admins can view reports
- report contains attempt identity and timestamps
- human review status is independently persisted
- no AI status changes academic scores automatically

### Phase 6 — Privacy, ethics and data protection

Status: privacy and ethics documentation, consent UX, optional/mandatory consent policy, and retention configuration are implemented.

Work:

- explain webcam usage before an examination
- obtain explicit student consent
- collect only necessary analysis indicators
- avoid raw webcam recording
- document retention and deletion requirements
- restrict report access
- communicate probabilistic AI limitations
- preserve human review for consequential decisions

Acceptance criteria:

- mandatory proctoring cannot begin without consent
- optional proctoring offers a continue-without-surveillance choice
- camera capture begins only after consent
- privacy documentation identifies data ownership and limitations
- no final misconduct decision is automated

### Phase 6 — Replace or isolate browser-only strict signals

Dependencies: authenticated proctoring transport.

Work:

- align strict-mode tab/fullscreen behavior with proctoring reporting
- stop automatic consequential closure unless explicitly approved
- preserve existing notification behavior as evidence for review
- add tests for copy, hidden-tab, and fullscreen exit events

Acceptance criteria:

- strict-mode reports are recorded rather than treated as automatic guilt
- existing non-proctoring behavior remains as fallback where configured
- teacher/admin human review remains available

### Phase 7 — Frontend integration and UX

Status: implemented and validated through automated tests and the React production build.

Completed:

- teacher proctoring configuration in the existing quiz form;
- disabled-by-default quiz proctoring;
- additional required-proctoring control shown only when enabled;
- backend normalization and database constraint for configuration;
- existing LMS navigation and dashboards preserved;
- consent and webcam UX for enabled quizzes;
- ordinary quiz and LMS workflows remain independent of webcam capture;
- report access integrated into existing quiz results;
- saved human-review outcome and note UI preserved.

Validation:

- targeted Django quiz suite: 33 passed;
- full Django LMS suite: 126 passed;
- React production build passed;
- live report verification passed in earlier focused integration testing.

### Phase 7 — Deployment and operational validation

Dependencies: end-to-end integration complete.

Work:

- environment configuration
- TLS and network restrictions
- secret rotation procedure
- database migration validation
- retention and deletion policy
- monitoring and alerting
- backup/restore for each database
- load tests for concurrent webcam sessions

Acceptance criteria:

- both applications start from documented environment variables
- secrets are absent from source and browser bundles
- service health and inter-service failures are observable
- migrations run without destructive data loss

## 5. Acceptance criteria for the integrated system

The final system is accepted when:

1. A Django-authenticated student starts an eligible quiz attempt.
2. Django creates one associated FastAPI proctoring session.
3. Webcam permission is requested and source status is visible.
4. Frames are processed and persisted under the session.
5. Relevant warnings are shown as decision-support indicators.
6. The student submits the exam normally.
7. Django closes the academic attempt and FastAPI session.
8. An authorized instructor/admin can review the report.
9. AI indicators do not automatically alter grades or declare guilt.
10. Replayed, interrupted, and failed-close flows do not duplicate or lose attempt state.
11. Existing Django and FastAPI features remain covered by relevant tests.

## 6. Testing plan

### FastAPI tests

- session create/read/close lifecycle
- API-key success/failure
- ownership mismatch
- duplicate and idempotent close
- frame persistence and event persistence
- active-session restrictions
- WebSocket/source authorization

### Django tests

- eligible student can start attempt and session
- another student's attempt cannot create or close a session
- submit closes the linked session
- close is retried safely
- teacher/admin can read reports
- student cannot read another student's report
- strict-mode incident is recorded as review evidence

### End-to-end tests

- login through Django
- list and start an exam
- grant webcam
- create session
- submit a few frames
- submit exam
- verify session closed
- verify report and human-review UI
