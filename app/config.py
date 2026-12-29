"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the transcription service."""

    default_model: str = "whisper-tiny-hindi-lora-v6-ultra-pro"
    base_model_id: str = "collabora/whisper-tiny-hindi"
    ct2_model_dir: Path = Path(
        os.getenv("CT2_MODEL_DIR", str(BASE_DIR / "models" / "v6-ct2-int8"))
    )
    sample_rate: int = 16000
    vad_threshold: float = float(os.getenv("VAD_THRESHOLD", "0.35"))
    min_silence_ms: int = int(os.getenv("MIN_SILENCE_MS", "300"))
    speech_pad_ms: int = int(os.getenv("SPEECH_PAD_MS", "200"))
    num_beams: int = int(os.getenv("NUM_BEAMS", "1"))
    cpu_threads: int = int(os.getenv("CPU_THREADS", "1"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "0"))


settings = Settings()
