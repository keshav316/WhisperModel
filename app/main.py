"""FastAPI application for Whisper v6-ultra-pro transcription and pyannote diarization."""

from __future__ import annotations

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, settings
from app.pipeline import transcription_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload Whisper v6-ultra-pro, Silero VAD, and pyannote on startup."""
    try:
        transcription_service.load()
    except Exception as exc:
        logger.exception("Model preload failed on startup: %s", exc)
    yield


app = FastAPI(
    title="Whisper v6-ultra-pro Transcription API",
    description=(
        "Speech-to-text API powered by fine-tuned Whisper-tiny LoRA "
        "(v6-ultra-pro) and Silero VAD chunking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    """Serve the interactive transcription testing UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(str(index_path), headers={"Cache-Control": "no-store"})


@app.get("/api/v1/health")
async def health() -> dict:
    """Health and readiness check."""
    return {
        "status": "ok",
        "model": "v6-ultra-pro",
        "models_loaded": transcription_service.is_loaded,
    }


@app.post("/api/v1/transcribe")
async def transcribe_audio(
    file: UploadFile = File(..., description="Audio file to transcribe (m4a, wav, mp3, ogg, flac, webm)"),
) -> dict:
    """Transcribe an uploaded audio file with paragraph text and word-level timestamps."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No audio filename provided.",
        )

    suffix = Path(file.filename).suffix or ".audio"
    max_bytes = settings.max_upload_mb * 1024 * 1024 if settings.max_upload_mb > 0 else 0

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / f"upload{suffix}"
        total_bytes = 0
        with open(input_path, "wb") as out_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if max_bytes and total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds {settings.max_upload_mb} MB limit.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty.",
            )

        try:
            result = transcription_service.transcribe_file(input_path=input_path)
            result["filename"] = file.filename
            return result
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        except Exception as exc:
            logger.exception("Transcription error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Transcription failed: {exc}",
            )
