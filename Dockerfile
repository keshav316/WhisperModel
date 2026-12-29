FROM python:3.11-slim-bookworm AS model-builder

ENV PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /build
COPY requirements-build.txt ./requirements-build.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-build.txt

COPY scripts/convert_model.py ./scripts/convert_model.py
COPY models/whisper-tiny-hindi-lora-v6-ultra-pro ./adapter
RUN python scripts/convert_model.py \
    --adapter-dir /build/adapter \
    --output-dir /opt/v6-ct2-int8

FROM python:3.11-slim-bookworm AS app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    CT2_MODEL_DIR=/app/models/v6-ct2-int8 \
    NUM_BEAMS=1 \
    CPU_THREADS=1

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY --from=model-builder /opt/v6-ct2-int8 ./models/v6-ct2-int8

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
