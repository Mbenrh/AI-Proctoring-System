# Privacy, Ethics and Data Protection

## Purpose

AI proctoring is used only to provide decision-support indicators during an authorized examination. It must not declare misconduct or alter an academic grade automatically.

The academic authority remains the E-learning platform. The FastAPI vision service provides observations, events, and reports for human review.

## Webcam consent

Before webcam capture:

- the student is told that webcam monitoring will be used;
- the student sees a camera preview;
- the student explicitly consents to enabling monitoring;
- mandatory or optional proctoring is explained;
- denial or camera failure follows the examination policy rather than silent academic grading.

The existing React exam player requests webcam access only after the student enables consent.

## Data minimization

The system is designed to avoid:

- continuous raw-video storage;
- sending frames outside an active attempt;
- permanent API secrets in browser code;
- storing Django passwords or JWTs in FastAPI;
- storing facial embeddings in Django quiz records.

Raw frame bytes are transient browser/Django/FastAPI input. Django stores only attempt/session metadata and human-review data. FastAPI stores analysis summaries and event metadata according to its database retention policy.

## Raw media and biometric data

No raw webcam recording or facial embedding is required for the standard examination integration.

The separate face-profile prototype must not be enabled for an examination unless separate consent, encryption, retention, access, deletion, and security controls are approved.

## Retention

Administrators must configure an explicit retention period for:

- proctoring sessions;
- analysis results;
- event history;
- human-review notes;
- source-status history;
- pending close-reconciliation records.

No legal or institutional retention period is assumed by this implementation.

Suggested configuration:

```text
PROCTORING_RETENTION_DAYS=<approved number of days>
```

Data must be deleted or anonymized when its retention period expires unless a lawful hold applies.

## Access control

- Students may submit their own answers and run their own webcam.
- Students must not retrieve other students' proctoring reports.
- A teacher may retrieve reports only for quizzes they own.
- Administrators may retrieve authorized reports.
- Human-review outcome and note changes are recorded with reviewer identity and timestamp.

## AI limitations

Vision indicators are probabilistic and affected by:

- lighting;
- camera quality;
- face count;
- head-pose model error;
- gaze-estimation uncertainty;
- calibration quality;
- network interruptions;
- occlusion;
- accessibility and disability contexts.

An observed head movement or gaze deviation must not be presented as proof of misconduct.

The report UI distinguishes:

- observed event;
- AI interpretation;
- connection limitations;
- human review outcome.

## Human review

Consequential academic decisions require authorized human review.

The report workflow:

- does not change exam scores;
- does not automatically classify an attempt as fraudulent;
- records an independent review outcome;
- records reviewer identity and timestamp;
- preserves the original AI evidence for context.

## Security

- Use HTTPS in deployment.
- Keep `PROCTORING_API_KEY` in server environment variables or a secrets manager.
- Do not store API keys in React environment variables or browser storage.
- Restrict FastAPI network access to the Django service.
- Apply frame size limits and rate limits.
- Do not log raw images or credentials.
- Restrict database ports to trusted networks.
- Rotate secrets without exposing them to browser users.

## Failure handling

If proctoring is unavailable:

- mandatory proctoring may block start or require retry;
- optional proctoring may continue only under an explicit examination policy;
- exam submission remains independent of proctoring closure;
- close failures are recorded and retried;
- no success or guilt conclusion is fabricated.

## Student rights

The institution should provide:

- advance notice of monitoring;
- purpose and duration of collection;
- retention period;
- authorized reviewer roles;
- appeal or review process;
- deletion or correction process where applicable;
- accessibility alternatives.

Implementation of those institutional policies requires legal and policy approval for the deployment jurisdiction.
