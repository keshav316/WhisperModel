# Whisper v6-ultra-pro Transcription Service

FastAPI service and interactive web UI for transcribing Hinglish / Hindi audio using the fine-tuned **`v6-ultra-pro`** Whisper-tiny LoRA model (`collabora/whisper-tiny-hindi`) and **Silero VAD** speech chunking.

## Features

- **Exact `v6-ultra-pro` pipeline** from `transcribe_SampleAudio.ipynb`:
  - `ffmpeg` preprocessing (`highpass=f=80,loudnorm=I=-20:TP=-2`, 16 kHz mono)
  - Silero VAD chunking (`max_chunk_s=12.0`, `merge_gap_s=0.6`, `vad_threshold=0.35`)
  - Beam search decoding (`num_beams=5`, `no_repeat_ngram_size=4`, `language="hindi"`) and `<tag>` cleanup
- **Interactive Word-Synced UI**:
  - Upload any audio file (`.m4a`, `.wav`, `.mp3`, `.ogg`, `.flac`, `.webm`)
  - Play / Pause controls, timeline scrubbing, and playback speed (`0.75x` – `1.5x`)
  - Paragraph transcript with real-time word-by-word highlighting synced to audio playback & click-to-seek
  - Export as `.txt`, `.srt`, or `.json`

## Quick Start

1. Ensure `.env` contains `HF_TOKEN`.
2. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. Open `http://localhost:8000` in your browser and upload an audio file.

## API Usage

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "file=@sample.m4a"
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.
