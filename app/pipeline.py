"""Audio preprocessing, Silero VAD chunking, v6-ultra-pro transcription, and word confidence."""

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


def extract_words_with_confidence(
    tokenizer: Any,
    token_ids: list[int],
    log_probs: list[float],
) -> tuple[str, list[tuple[str, float]]]:
    """Decode generated tokens safely (UTF-8 aware) and compute per-word confidence."""
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    valid_ids: list[int] = []
    valid_lps: list[float] = []

    for tid, lp in zip(token_ids, log_probs):
        if tid in special_ids or not np.isfinite(lp):
            continue
        valid_ids.append(int(tid))
        valid_lps.append(float(lp))

    if not valid_ids:
        return "", []

    full_text = clean_transcript(tokenizer.decode(valid_ids, skip_special_tokens=True))
    words = full_text.split()
    if not words:
        return "", []

    # Map each generated token to a word index using incremental UTF-8-safe decoding.
    word_lps: list[list[float]] = [[] for _ in words]
    prev_word_count = 0
    for k in range(1, len(valid_ids) + 1):
        prefix = tokenizer.decode(valid_ids[:k], skip_special_tokens=True)
        if "\ufffd" in prefix:
            # Partial multi-byte UTF-8 sequence; attribute to the upcoming/current word.
            target_idx = min(prev_word_count, len(words) - 1)
            word_lps[target_idx].append(valid_lps[k - 1])
            continue
        cleaned_prefix = clean_transcript(prefix)
        curr_words = cleaned_prefix.split() if cleaned_prefix else []
        if not curr_words:
            continue
        target_idx = min(max(0, len(curr_words) - 1), len(words) - 1)
        word_lps[target_idx].append(valid_lps[k - 1])
        prev_word_count = len(curr_words)

    results: list[tuple[str, float]] = []
    fallback_lp = float(np.mean(valid_lps))
    for w, lps in zip(words, word_lps):
        mean_lp = float(np.mean(lps)) if lps else fallback_lp
        conf = float(np.clip(np.exp(mean_lp), 0.0, 1.0))
        results.append((w, round(conf, 3)))

    return full_text, results


def allocate_word_timings(
    word_confs: list[tuple[str, float]],
    start: float,
    end: float,
    start_word_id: int,
    confidence_threshold: float,
) -> list[dict[str, Any]]:
    """Distribute word timestamps proportionally by character length within [start, end]."""
    if not word_confs:
        return []
    duration = max(0.01, end - start)
    weights = [max(1, len(w)) for w, _ in word_confs]
    total_weight = sum(weights)

    words: list[dict[str, Any]] = []
    cursor = start
    for idx, ((word, conf), w) in enumerate(zip(word_confs, weights)):
        word_dur = duration * (w / total_weight)
        w_end = end if idx == len(word_confs) - 1 else cursor + word_dur
        words.append(
            {
                "id": start_word_id + idx,
                "word": word,
                "start": round(float(cursor), 3),
                "end": round(float(w_end), 3),
                "confidence": conf,
                "passed": conf >= confidence_threshold,
            }
        )
        cursor = w_end
    return words


@dataclass
class LoadedModel:
    """Loaded Whisper LoRA model and its base processor."""

    name: str
    whisper_model: WhisperForConditionalGeneration
    processor: WhisperProcessor
    base_model_id: str
    adapter_dir: Path
    device: str


class TranscriptionService:
    """Thread-safe service managing multiple Whisper LoRA models and Silero VAD."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._vad_model: Any | None = None
        self._models: dict[str, LoadedModel] = {}

    @property
    def is_loaded(self) -> bool:
        return len(self._models) > 0

    def list_available_models(self) -> list[dict[str, Any]]:
        """Expose only the configured v6-ultra-pro adapter."""
        entry = settings.models_dir / settings.default_model
        if not entry.is_dir():
            return []
        cfgs = glob.glob(str(entry / "**" / "adapter_config.json"), recursive=True)
        if not cfgs:
            return []
        return [{
            "id": settings.default_model,
            "label": "v6-ultra-pro",
            "is_default": True,
            "loaded": settings.default_model in self._models,
        }]

    def _ensure_vad(self) -> Any:
        if self._vad_model is None:
            # ONNX keeps VAD loading independent of TorchScript APIs removed
            # from newer PyTorch releases. Whisper itself still uses PyTorch.
            self._vad_model = load_silero_vad(onnx=True)
        return self._vad_model

    def load(self, model_name: str | None = None) -> LoadedModel:
        """Load the fixed v6-ultra-pro Whisper adapter and Silero VAD."""
        # Ignore model IDs from clients so all transcription paths use v6.
        target = settings.default_model
        if target in self._models:
            return self._models[target]

        with self._lock:
            if target in self._models:
                return self._models[target]

            model_path = settings.models_dir / target
            if not model_path.exists():
                available = [m["id"] for m in self.list_available_models()]
                raise ValueError(
                    f"Unknown model '{target}'. Available models: {available}"
                )

            adapter_cfgs = glob.glob(
                str(model_path / "**" / "adapter_config.json"), recursive=True
            )
            if not adapter_cfgs:
                raise FileNotFoundError(
                    f"No adapter_config.json found under {model_path}"
                )
            adapter_cfg_path = Path(adapter_cfgs[0])
            adapter_dir = adapter_cfg_path.parent
            with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                base_id = json.load(f)["base_model_name_or_path"]

            if settings.hf_token:
                os.environ["HF_TOKEN"] = settings.hf_token
                os.environ["HUGGINGFACE_HUB_TOKEN"] = settings.hf_token

            logger.info(
                "Loading model '%s' (base=%s) on device=%s",
                target,
                base_id,
                self._device,
            )
            token_arg = settings.hf_token or None
            whisper_model = self._load_weights(base_id, adapter_dir, self._device, token_arg)

            processor = WhisperProcessor.from_pretrained(base_id, token=token_arg)
            self._ensure_vad()

            loaded = LoadedModel(
                name=target,
                whisper_model=whisper_model,
                processor=processor,
                base_model_id=base_id,
                adapter_dir=adapter_dir,
                device=self._device,
            )
            self._models[target] = loaded
            logger.info("Model '%s' initialized successfully.", target)
            return loaded

    @staticmethod
    def _load_weights(base_id: str, adapter_dir: Path, device: str, token: str | None):
        """Load a fresh base model and merge its adapter on the requested device."""
        base_model = WhisperForConditionalGeneration.from_pretrained(
            base_id, token=token, low_cpu_mem_usage=True
        )
        whisper_model = PeftModel.from_pretrained(
            base_model, str(adapter_dir), low_cpu_mem_usage=True
        ).merge_and_unload()
        whisper_model.generation_config.forced_decoder_ids = None
        return whisper_model.to(device).eval()

    def _transcribe_chunk(
        self,
        loaded: LoadedModel,
        clip: np.ndarray,
        sr: int,
    ):
        """Run Whisper inference, retrying on CPU after a CUDA kernel failure."""
        feats = loaded.processor.feature_extractor(
            clip, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(loaded.device)
        with torch.inference_mode():
            ids = loaded.whisper_model.generate(
                input_features=feats,
                language="hindi",
                task="transcribe",
                return_timestamps=False,
                num_beams=settings.num_beams,
                no_repeat_ngram_size=4,
                max_new_tokens=200,
            )
            if ids.shape[1] > 1:
                logits = loaded.whisper_model(
                    input_features=feats,
                    decoder_input_ids=ids[:, :-1],
                ).logits
                token_lps = (
                    torch.log_softmax(logits, dim=-1)
                    .gather(-1, ids[:, 1:].unsqueeze(-1))
                    .squeeze(-1)[0]
                    .cpu()
                    .tolist()
                )
                gen_ids = ids[0, 1:].cpu().tolist()
            else:
                gen_ids, token_lps = [], []
        return gen_ids, token_lps

    def _recover_cuda_model(self, loaded: LoadedModel) -> LoadedModel:
        """Replace a failed CUDA model with a freshly loaded CPU copy."""
        logger.exception("CUDA inference failed for model '%s'; retrying this chunk on CPU.", loaded.name)
        token = settings.hf_token or None
        cpu_model = self._load_weights(loaded.base_model_id, loaded.adapter_dir, "cpu", token)
        recovered = LoadedModel(
            name=loaded.name,
            whisper_model=cpu_model,
            processor=loaded.processor,
            base_model_id=loaded.base_model_id,
            adapter_dir=loaded.adapter_dir,
            device="cpu",
        )
        self._models[loaded.name] = recovered
        return recovered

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

    def transcribe_file(
        self,
        input_path: Path,
        model_name: str | None = None,
        confidence_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Serialize model inference to keep concurrent requests within memory limits."""
        with self._inference_lock:
            return self._transcribe_file_locked(
                input_path, model_name, confidence_threshold
            )

    def _transcribe_file_locked(
        self,
        input_path: Path,
        model_name: str | None,
        confidence_threshold: float,
    ) -> dict[str, Any]:
        """Preprocess, chunk with Silero VAD, and transcribe with word-level confidence."""
        t0 = time.perf_counter()
        loaded = self.load(model_name)
        vad_model = self._ensure_vad()
        sr = settings.sample_rate

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "audio16k.wav"
            audio = self._preprocess_audio(input_path, wav_path)

        duration_s = float(len(audio) / sr)
        if duration_s <= 0.05:
            raise ValueError("Audio file is empty or too short to transcribe.")

        ts = get_speech_timestamps(
            torch.from_numpy(audio),
            vad_model,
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
        logger.info(
            "Transcribing %.2f seconds of audio in %d chunks on %s.",
            duration_s,
            len(chunks),
            loaded.device,
        )

        if not chunks:
            return {
                "model": loaded.name,
                "base_model": loaded.base_model_id,
                "confidence_threshold": confidence_threshold,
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
            logger.info("Transcribing audio chunk %.2f–%.2f seconds.", start, end)
            clip = audio[int(start * sr) : int(end * sr)]
            if len(clip) == 0:
                continue
            try:
                gen_ids, token_lps = self._transcribe_chunk(loaded, clip, sr)
            except RuntimeError as exc:
                if loaded.device != "cuda" or "cuda" not in str(exc).lower():
                    raise
                loaded = self._recover_cuda_model(loaded)
                gen_ids, token_lps = self._transcribe_chunk(loaded, clip, sr)

            raw_text, word_confs = extract_words_with_confidence(
                loaded.processor.tokenizer, gen_ids, token_lps
            )
            if not raw_text or not word_confs:
                continue

            seg_words = allocate_word_timings(
                word_confs, start, end, len(words), confidence_threshold
            )
            words.extend(seg_words)

            filtered_text = " ".join(w["word"] for w in seg_words if w["passed"])
            if filtered_text:
                segments.append(
                    {
                        "id": len(segments),
                        "start": round(float(start), 3),
                        "end": round(float(end), 3),
                        "text": filtered_text,
                    }
                )

        full_text = " ".join(w["word"] for w in words if w["passed"])
        srt_text = build_srt(segments)

        return {
            "model": loaded.name,
            "base_model": loaded.base_model_id,
            "confidence_threshold": confidence_threshold,
            "audio_duration_s": round(duration_s, 3),
            "processing_time_s": round(time.perf_counter() - t0, 3),
            "segments": segments,
            "words": words,
            "full_text": full_text,
            "srt": srt_text,
        }


transcription_service = TranscriptionService()
