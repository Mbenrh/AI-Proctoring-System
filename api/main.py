
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    Depends,
)
from fastapi.middleware.cors import CORSMiddleware

from api import config
from api.services.proctoring_engine import engine
from api.integration import router as integration_router, require_api_key


logger = logging.getLogger("ai_proctoring.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[API] Initializing AI Proctoring Engine...")
    try:
        engine.initialize()
    except FileNotFoundError as exc:
        print(f"[API] Engine not ready: {exc}")
    except RuntimeError as exc:
        print(f"[API] Engine not ready: {exc}")
    else:
        print("[API] Engine initialized successfully.")

    yield

    print("[API] Shutting down...")
    engine.close()


app = FastAPI(
    title=config.API_TITLE,
    description="AI Proctoring Engine API",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(integration_router)

# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "PROCTORING_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:5174,http://127.0.0.1:5174",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# ROOT AND HEALTH
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "message": "AI Proctoring Engine is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok" if engine.initialized else "not_initialized",
        "service": config.API_TITLE,
    }


@app.get("/ready")
async def readiness():
    missing_models = []
    if not config.YUNET_MODEL_PATH.exists():
        missing_models.append(str(config.YUNET_MODEL_PATH))

    if missing_models:
        return {
            "status": "not_ready",
            "missing_models": missing_models,
            "mandatory": True,
        }

    if not engine.initialized:
        return {
            "status": "not_ready",
            "missing_models": [],
            "mandatory": False,
        }

    return {
        "status": "ready",
        "missing_models": [],
        "mandatory": False,
    }


# --------------------------------------------------
# FRAME ANALYSIS
# --------------------------------------------------

@app.post("/api/v1/analyze/frame")
async def analyze_frame(
    file: UploadFile = File(...),
    session_id: str = Query(
        default="default",
        min_length=1,
        max_length=128,
    ),
    _: bool = Depends(require_api_key),
):
    allowed_types = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Upload JPEG, PNG, or WEBP.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(image_bytes) > 8 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Uploaded image exceeds 8 MB.",
        )

    try:
        result = await asyncio.to_thread(
            engine.analyze_bytes,
            image_bytes,
            session_id,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Frame analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Frame analysis failed.",
        ) from exc


# --------------------------------------------------
# SESSION RESET
# --------------------------------------------------

@app.post("/api/v1/sessions/{session_id}/reset")
async def reset_session(
    session_id: str,
    _: bool = Depends(require_api_key),
):

    engine.reset_session(session_id)

    return {
        "session_id": session_id,
        "status": "reset",
    }


# --------------------------------------------------
# WEBSOCKET STREAM
# --------------------------------------------------

@app.websocket("/api/v1/analyze/stream")
async def analyze_stream(
    websocket: WebSocket,
    session_id: str = Query(default="default"),
    x_api_key: str | None = Query(default=None, alias="x_api_key"),
):
    try:
        require_api_key(x_api_key)
    except HTTPException as exc:
        await websocket.close(code=1008, reason=exc.detail)
        return

    await websocket.accept()

    try:
        while True:

            image_bytes = await websocket.receive_bytes()

            try:
                result = await asyncio.to_thread(
                    engine.analyze_bytes,
                    image_bytes,
                    session_id,
                )

                await websocket.send_text(
                    json.dumps(result)
                )

            except Exception as exc:

                print(f"[API] WebSocket analysis error: {exc}")

                await websocket.send_text(
                    json.dumps({
                        "status": "ERROR",
                        "message": str(exc),
                    })
                )

    except WebSocketDisconnect:
        print(
            f"[API] Stream disconnected: {session_id}"
        )
