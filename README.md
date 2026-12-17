# AI Proctoring System

This project contains the FastAPI integration service, computer-vision pipeline, and standalone React dashboard. The E-Learning LMS is maintained separately.

## Components

- `api/`: FastAPI application, SQLAlchemy persistence, and integration routes.
- `vision/`: face, head-pose, gaze, event, and behavior-analysis pipeline.
- `frontend/`: standalone React/Vite webcam dashboard.
- `alembic/`: database migrations.
- `docker-compose.db.yml`: optional local PostgreSQL service.

The Django face-profile prototype under `backend/` and GazeMap research under `external/GazeMap/` are private research components and are not part of this public-release candidate.

## Environment

Copy `.env.example` to `.env` and replace every placeholder:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | SQLAlchemy PostgreSQL or SQLite database URL |
| `PROCTORING_API_KEY` | Server-to-server Django/FastAPI secret |
| `POSTGRES_DB` | Docker PostgreSQL database name |
| `POSTGRES_USER` | Docker PostgreSQL username |
| `POSTGRES_PASSWORD` | Docker PostgreSQL password |
| `YUNET_MODEL_PATH` | Local YuNet model path |
| `PROCTORING_CORS_ORIGINS` | Comma-separated dashboard origins |

Never commit `.env`, database files, API keys, private face data, model weights, or dataset exports.

## One-command setup

```powershell
.\setup.ps1
.\start.ps1
```

The setup script creates a local virtual environment and `.env` only when those
paths do not exist. It does not overwrite an existing environment file or
database. It creates a fresh SQLite database, downloads and verifies the
approved YuNet model, installs the dashboard dependencies, and applies Alembic
migrations.

Optional GazeMap and trained head-pose assets are not downloaded or required.

## PostgreSQL setup

```powershell
Copy-Item .env.example .env
docker compose -f docker-compose.db.yml up -d
$env:DATABASE_URL="postgresql+psycopg://REPLACE_USER:REPLACE_PASSWORD@127.0.0.1:55433/REPLACE_DATABASE"
alembic upgrade head
```

The database URL values must match `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`.

SQLite is appropriate only for isolated local development:

```powershell
$env:DATABASE_URL="sqlite:///./openproctor.db"
alembic upgrade head
alembic current
```

## FastAPI setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-api.txt
python -m pip install -r vision\requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8001
```

The `YUNET_MODEL_PATH` model and vision dependencies must be available locally. Restricted datasets and weights are not included in this project release:

- 300W-LP
- AFLW2000-3D
- GazeMap trained weights
- known-face collections
- private calibration/checkpoint files

## Standalone dashboard

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev -- --host 127.0.0.1
```

Build with `npm run build`.

## API

- `GET /health`
- `GET /integration/v1/health`
- `POST /integration/v1/sessions`
- `GET /integration/v1/sessions/{session_id}`
- `GET /integration/v1/sessions/{session_id}/history`
- `GET /integration/v1/sessions/{session_id}/events`
- `POST /integration/v1/sessions/{session_id}/analyze`
- `POST /integration/v1/sessions/{session_id}/close`

Integration routes require `PROCTORING_API_KEY`. Django owns LMS authentication and attempt authorization; FastAPI owns only vision sessions and analysis records.

## Tests

```powershell
python -m pytest
alembic upgrade head
alembic current
```

Frontend:

```powershell
cd frontend
npm run build
```

## Privacy and licensing

AI observations are decision-support indicators, not proof of misconduct. Raw frames must not be persisted. Third-party datasets and model weights require independent provenance and license verification before redistribution.

This repository uses the MIT License for original code. Third-party licenses
and attribution requirements are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
