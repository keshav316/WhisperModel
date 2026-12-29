# Whisper v6-ultra-pro Transcription Service

FastAPI service and browser UI for Hindi/Hinglish transcription using the existing **v6-ultra-pro** Whisper-tiny LoRA adapter.

## Runtime footprint

The web-service image runs the merged v6 model through CTranslate2 with int8 weights and one CPU worker. PyTorch, Transformers, and PEFT are used only in the Docker build stage to merge the adapter and convert the weights; they are not installed in the serving image. Audio normalization writes a temporary WAV to disk, and faster-whisper processes it without loading the entire waveform into a NumPy array. Word timestamps and confidence filtering remain available.

This reduces runtime memory substantially, but actual peak RAM depends on the host and audio. The 300 MB target must be checked on the deployed instance; it cannot be guaranteed from model file size alone.

## Local run

Create the quantized model once. This downloads the public base model and merges the local v6 adapter:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-build.txt -r requirements.txt
python scripts/convert_model.py --adapter-dir models/whisper-tiny-hindi-lora-v6-ultra-pro --output-dir models/v6-ct2-int8
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. The confidence threshold defaults to 50%.

## API

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" -F "file=@sample.m4a"
```

Interactive API docs are available at `/docs`.

## Render deployment

Deploy this repository as a Blueprint. The final Docker image contains only the app, runtime dependencies, and converted v6 int8 model. Its build stage temporarily installs PyTorch/PEFT to merge and convert the adapter, so the build needs outbound access to Hugging Face for the public base model. The serving stage is configured for one worker and one CPU thread; `render.yaml` selects Render's free instance. The app uses the v6 adapter in this repository, so `HF_TOKEN` is optional.
