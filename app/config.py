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

    hf_token: str = os.getenv("HF_TOKEN", "").strip()
    model_dir: Path = Path(
        os.getenv(
            "MODEL_DIR",
            str(BASE_DIR / "models" / "whisper-tiny-hindi-lora-v6-ultra-pro"),
        )
    )
    sample_rate: int = 16000
    max_chunk_s: float = float(os.getenv("MAX_CHUNK_S", "12.0"))
    merge_gap_s: float = float(os.getenv("MERGE_GAP_S", "0.6"))
    vad_threshold: float = float(os.getenv("VAD_THRESHOLD", "0.35"))
    min_silence_ms: int = int(os.getenv("MIN_SILENCE_MS", "300"))
    speech_pad_ms: int = int(os.getenv("SPEECH_PAD_MS", "200"))
    num_beams: int = int(os.getenv("NUM_BEAMS", "5"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "0"))


settings = Settings()
