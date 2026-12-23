FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    HF_HOME=/tmp/hf \
    XDG_CACHE_HOME=/tmp/cache \
    FW_MODEL=base \
    OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir faster-whisper

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user && mkdir -p /app /tmp/hf /tmp/cache && chown -R user:user /app /tmp/hf /tmp/cache
USER user
WORKDIR /app
COPY --chown=user:user server.py /app/server.py

EXPOSE 7860
CMD ["python", "/app/server.py"]
