# Whisper v6-ultra-pro Transcription Service

FastAPI service and interactive web UI for transcribing Hinglish / Hindi audio using the fine-tuned **`v6-ultra-pro`** Whisper-tiny LoRA model (`collabora/whisper-tiny-hindi`) and **Silero VAD** speech chunking.

## Features

- **`v6-ultra-pro` pipeline**:
  - `ffmpeg` preprocessing (`highpass=f=80,loudnorm=I=-20:TP=-2`, 16 kHz mono)
  - Silero VAD chunking through ONNX Runtime (`max_chunk_s=12.0`, `merge_gap_s=0.6`, `vad_threshold=0.35`)
  - Beam search decoding (`num_beams=5`, `no_repeat_ngram_size=4`, `language="hindi"`) and `<tag>` cleanup
- **Interactive Word-Synced UI**:
  - Upload any audio file (`.m4a`, `.wav`, `.mp3`, `.ogg`, `.flac`, `.webm`)
  - Play / Pause controls, timeline scrubbing, and playback speed (`0.75x` – `1.5x`)
  - Paragraph transcript with real-time word-by-word highlighting synced to audio playback & click-to-seek
  - Export as `.txt`, `.srt`, or `.json`

## Quick Start

1. Optionally copy `.env.example` to `.env`. `HF_TOKEN` is optional because the configured Hugging Face base model is public.
2. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. Open `http://localhost:8000` in your browser and upload an audio file.
   Confidence filtering defaults to 50%; adjust the slider to change the minimum word confidence.

## API Usage

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "file=@sample.m4a"
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

## Deploy on Render

This repository includes a Dockerfile and `render.yaml` Blueprint. In Render, create a new **Blueprint** from the repository and deploy the `transcribe-finetuned-model` web service. The container installs `ffmpeg` and CPU-only PyTorch, serves on Render's `PORT`, and includes only the active v6 adapter. The Blueprint uses the Singapore region and the `1c-2g` compute plan; the free 512 MB plan is too small for loading PyTorch and Whisper reliably. Render uses greedy decoding (`NUM_BEAMS=1`) to reduce CPU memory use; local runs keep the default beam width of 5.

`HF_TOKEN` does not need to be added to Render for this model: the local v6 adapter is in the repository and its base model, `collabora/whisper-tiny-hindi`, is public. The app still accepts `HF_TOKEN` if Hugging Face access is needed later. The first startup downloads the base model from Hugging Face, so it needs outbound network access and can take longer than later requests.
