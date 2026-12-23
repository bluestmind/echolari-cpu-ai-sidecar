#!/usr/bin/env sh
set -eu

MODELS_DIR="${MODELS_DIR:-/data/models}"
ASR_MODEL="${ASR_MODEL:-$MODELS_DIR/ggml-base-q8_0.bin}"
WHISPER_MODEL_URL="${WHISPER_MODEL_URL:-https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q8_0.bin}"

# Pick writable model dir (prefer persistent /data/models, fall back to /tmp/models)
if ! mkdir -p "$MODELS_DIR" 2>/dev/null || [ ! -w "$MODELS_DIR" ]; then
  MODELS_DIR="/tmp/models"
  mkdir -p "$MODELS_DIR"
  ASR_MODEL="$MODELS_DIR/$(basename "$ASR_MODEL")"
  export ASR_MODEL
fi

# Download quantized Q8_0 model in background if absent so HTTP /health comes up immediately
if [ "${USE_WHISPER_CPP:-1}" = "1" ] && [ ! -s "$ASR_MODEL" ]; then
  echo "[entrypoint] Downloading quantized model to $ASR_MODEL in background..."
  (
    tmp="${ASR_MODEL}.part"
    if curl -fsSL -L "$WHISPER_MODEL_URL" -o "$tmp" && [ -s "$tmp" ]; then
      mv "$tmp" "$ASR_MODEL"
      echo "[entrypoint] Quantized model ready: $ASR_MODEL"
    else
      rm -f "$tmp"
      echo "[entrypoint] Model download failed; server will fall back to faster-whisper-cpu."
    fi
  ) &
fi

exec python /app/server.py
