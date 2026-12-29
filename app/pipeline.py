"""Memory-conscious v6 transcription using an int8 CTranslate2 model."""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from app.config import settings

logger = logging.getLogger(__name__)


def clean_transcript(text: str) -> str:
    """Remove literal angle-bracket tags and normalize whitespace."""
    text = re.sub(r"<[^<>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def format_srt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT subtitles."""
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments: list[dict[str, Any]]) -> str:
    """Build an SRT string from transcribed segments."""
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = seg["text"].strip()
        if text:
            lines.append(
                f"{idx}\n{format_srt_time(seg['start'])} --> "
                f"{format_srt_time(seg['end'])}\n{text}\n"
            )
    return "\n".join(lines)


@dataclass
class LoadedModel:
    """Loaded v6 CTranslate2 model."""

    name: str
    whisper_model: WhisperModel
    base_model_id: str
    device: str = "cpu"


class TranscriptionService:
    """Load one quantized model and process one audio file at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._model: LoadedModel | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def list_available_models(self) -> list[dict[str, Any]]:
        ready = settings.ct2_model_dir.is_dir()
        return ([{
            "id": settings.default_model,
            "label": "v6-ultra-pro (int8)",
            "is_default": True,
            "loaded": self.is_loaded,
        }] if ready else [])

    def load(self, model_name: str | None = None) -> LoadedModel:
        """Load the build-time converted v6 model once."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            if not settings.ct2_model_dir.is_dir():
                raise FileNotFoundError(
                    f"Converted v6 model not found at {settings.ct2_model_dir}. "
                    "Build it with scripts/convert_model.py or use the Docker image."
                )

            logger.info("Loading v6 model from %s using CPU int8.", settings.ct2_model_dir)
            model = WhisperModel(
                str(settings.ct2_model_dir),
                device="cpu",
                compute_type="int8",
                cpu_threads=settings.cpu_threads,
                num_workers=1,
            )
            self._model = LoadedModel(
                name=settings.default_model,
                whisper_model=model,
                base_model_id=settings.base_model_id,
            )
            logger.info("Quantized v6 model initialized.")
            return self._model

    def _preprocess_audio(self, input_path: Path, wav_path: Path) -> None:
        """Normalize to mono 16 kHz on disk, avoiding a full in-memory waveform."""
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(input_path),
            "-af", "highpass=f=80,loudnorm=I=-20:TP=-2",
            "-ac", "1", "-ar", str(settings.sample_rate),
            "-f", "wav", str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError(f"Could not decode audio: {proc.stderr.strip()[:500]}")

    def transcribe_file(
        self,
        input_path: Path,
        model_name: str | None = None,
        confidence_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Transcribe a file with bounded concurrency and disk-backed preprocessing."""
        with self._inference_lock:
            return self._transcribe_file_locked(input_path, confidence_threshold)

    def _transcribe_file_locked(
        self, input_path: Path, confidence_threshold: float
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        loaded = self.load()

        with tempfile.TemporaryDirectory(prefix="transcribe-") as tmpdir:
            wav_path = Path(tmpdir) / "audio16k.wav"
            self._preprocess_audio(input_path, wav_path)
            segment_iter, info = loaded.whisper_model.transcribe(
                str(wav_path),
                language="hi",
                task="transcribe",
                beam_size=settings.num_beams,
                best_of=1,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={
                    "threshold": settings.vad_threshold,
                    "min_silence_duration_ms": settings.min_silence_ms,
                    "speech_pad_ms": settings.speech_pad_ms,
                },
                no_repeat_ngram_size=4,
                condition_on_previous_text=False,
            )

            segments: list[dict[str, Any]] = []
            words: list[dict[str, Any]] = []
            for segment in segment_iter:
                segment_words: list[str] = []
                for item in segment.words or []:
                    word = clean_transcript(item.word)
                    if not word:
                        continue
                    confidence = max(0.0, min(1.0, float(item.probability)))
                    passed = confidence >= confidence_threshold
                    words.append({
                        "id": len(words),
                        "word": word,
                        "start": round(float(item.start), 3),
                        "end": round(float(item.end), 3),
                        "confidence": round(confidence, 3),
                        "passed": passed,
                    })
                    if passed:
                        segment_words.append(word)

                filtered_text = " ".join(segment_words).strip()
                if filtered_text:
                    segments.append({
                        "id": len(segments),
                        "start": round(float(segment.start), 3),
                        "end": round(float(segment.end), 3),
                        "text": filtered_text,
                    })

        full_text = " ".join(w["word"] for w in words if w["passed"])
        return {
            "model": loaded.name,
            "base_model": loaded.base_model_id,
            "confidence_threshold": confidence_threshold,
            "audio_duration_s": round(float(info.duration), 3),
            "processing_time_s": round(time.perf_counter() - t0, 3),
            "segments": segments,
            "words": words,
            "full_text": full_text,
            "srt": build_srt(segments),
        }


transcription_service = TranscriptionService()
