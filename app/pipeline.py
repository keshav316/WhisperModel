"""Audio preprocessing, Silero VAD chunking, and v6-ultra-pro transcription."""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from silero_vad import get_speech_timestamps, load_silero_vad
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from app.config import settings

logger = logging.getLogger(__name__)


def clean_transcript(text: str) -> str:
    """Remove literal angle-bracket tags (e.g. <hi>) and normalize whitespace."""
    text = re.sub(r"<[^<>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_segments(
    segs: list[tuple[float, float]], max_len: float, max_gap: float
) -> list[tuple[float, float]]:
    """Join adjacent speech segments while keeping chunks within max_len."""
    out: list[list[float]] = []
    for start, end in segs:
        if out and start - out[-1][1] <= max_gap and end - out[-1][0] <= max_len:
            out[-1][1] = end
        else:
            out.append([start, end])
    return [(s, e) for s, e in out]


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
    idx = 1
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        lines.append(
            f"{idx}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{text}\n"
        )
        idx += 1
    return "\n".join(lines)


def allocate_word_timings(
    text: str, start: float, end: float, start_word_id: int
) -> list[dict[str, Any]]:
    """Distribute word timestamps proportionally by character length within [start, end]."""
    tokens = text.split()
    if not tokens:
        return []
    duration = max(0.01, end - start)
    weights = [max(1, len(tok)) for tok in tokens]
    total_weight = sum(weights)

    words: list[dict[str, Any]] = []
    cursor = start
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        word_dur = duration * (w / total_weight)
        w_end = end if idx == len(tokens) - 1 else cursor + word_dur
        words.append(
            {
                "id": start_word_id + idx,
                "word": tok,
                "start": round(float(cursor), 3),
                "end": round(float(w_end), 3),
            }
        )
        cursor = w_end
    return words


@dataclass
class ModelBundle:
    """Loaded Whisper LoRA model, processor, and VAD model."""

    whisper_model: WhisperForConditionalGeneration
    processor: WhisperProcessor
    vad_model: Any
    device: str
    base_model_id: str


class TranscriptionService:
    """Thread-safe service managing model lifecycle and audio transcription."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bundle: ModelBundle | None = None

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def load(self) -> ModelBundle:
        """Load Whisper v6-ultra-pro and Silero VAD once."""
        if self._bundle is not None:
            return self._bundle

        with self._lock:
            if self._bundle is not None:
                return self._bundle

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("Loading models on device=%s", device)

            if settings.hf_token:
                os.environ["HF_TOKEN"] = settings.hf_token
                os.environ["HUGGINGFACE_HUB_TOKEN"] = settings.hf_token

            adapter_cfgs = glob.glob(
                str(settings.model_dir / "**" / "adapter_config.json"), recursive=True
            )
            if not adapter_cfgs:
                raise FileNotFoundError(
                    f"No adapter_config.json found under {settings.model_dir}"
                )
            adapter_cfg_path = Path(adapter_cfgs[0])
            adapter_dir = adapter_cfg_path.parent
            with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                base_id = json.load(f)["base_model_name_or_path"]

            logger.info("Loading base Whisper model: %s", base_id)
            token_arg = settings.hf_token or None
            base_model = WhisperForConditionalGeneration.from_pretrained(
                base_id, token=token_arg
            )
            whisper_model = PeftModel.from_pretrained(
                base_model, str(adapter_dir)
            ).merge_and_unload()
            whisper_model.generation_config.forced_decoder_ids = None
            whisper_model = whisper_model.to(device).eval()

            processor = WhisperProcessor.from_pretrained(base_id, token=token_arg)
            vad_model = load_silero_vad()

            self._bundle = ModelBundle(
                whisper_model=whisper_model,
                processor=processor,
                vad_model=vad_model,
                device=device,
                base_model_id=base_id,
            )
            logger.info("All models initialized successfully.")
            return self._bundle

    def _preprocess_audio(self, input_path: Path, wav_path: Path) -> np.ndarray:
        """Convert any audio file to normalized 16 kHz mono WAV via ffmpeg."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            "highpass=f=80,loudnorm=I=-20:TP=-2",
            "-ac",
            "1",
            "-ar",
            str(settings.sample_rate),
            str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed to decode audio: {proc.stderr.strip()[:500]}"
            )
        audio, _ = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        return audio

    def transcribe_file(self, input_path: Path) -> dict[str, Any]:
        """Preprocess, chunk with Silero VAD, and transcribe with v6-ultra-pro."""
        t0 = time.perf_counter()
        bundle = self.load()
        sr = settings.sample_rate

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "audio16k.wav"
            audio = self._preprocess_audio(input_path, wav_path)

        duration_s = float(len(audio) / sr)
        if duration_s <= 0.05:
            raise ValueError("Audio file is empty or too short to transcribe.")

        ts = get_speech_timestamps(
            torch.from_numpy(audio),
            bundle.vad_model,
            sampling_rate=sr,
            threshold=settings.vad_threshold,
            max_speech_duration_s=settings.max_chunk_s,
            min_silence_duration_ms=settings.min_silence_ms,
            speech_pad_ms=settings.speech_pad_ms,
        )
        chunks = merge_segments(
            [(t["start"] / sr, t["end"] / sr) for t in ts],
            settings.max_chunk_s,
            settings.merge_gap_s,
        )

        if not chunks:
            return {
                "model": "v6-ultra-pro",
                "base_model": bundle.base_model_id,
                "audio_duration_s": round(duration_s, 3),
                "processing_time_s": round(time.perf_counter() - t0, 3),
                "segments": [],
                "words": [],
                "full_text": "",
                "srt": "",
            }

        segments: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []

        for start, end in chunks:
            clip = audio[int(start * sr) : int(end * sr)]
            if len(clip) == 0:
                continue
            feats = bundle.processor.feature_extractor(
                clip, sampling_rate=sr, return_tensors="pt"
            ).input_features.to(bundle.device)

            with torch.no_grad():
                ids = bundle.whisper_model.generate(
                    input_features=feats,
                    language="hindi",
                    task="transcribe",
                    return_timestamps=False,
                    num_beams=settings.num_beams,
                    no_repeat_ngram_size=4,
                    max_new_tokens=200,
                )
            text = clean_transcript(
                bundle.processor.batch_decode(ids, skip_special_tokens=True)[0]
            )
            if not text:
                continue

            seg_words = allocate_word_timings(text, start, end, len(words))
            words.extend(seg_words)
            segments.append(
                {
                    "id": len(segments),
                    "start": round(float(start), 3),
                    "end": round(float(end), 3),
                    "text": text,
                }
            )

        full_text = " ".join(seg["text"] for seg in segments)
        srt_text = build_srt(segments)

        return {
            "model": "v6-ultra-pro",
            "base_model": bundle.base_model_id,
            "audio_duration_s": round(duration_s, 3),
            "processing_time_s": round(time.perf_counter() - t0, 3),
            "segments": segments,
            "words": words,
            "full_text": full_text,
            "srt": srt_text,
        }


transcription_service = TranscriptionService()
