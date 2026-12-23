# Stage 1: Build native x86_64 AVX-512 VNNI whisper.cpp (whisper-cli)
FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git . \
 && cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DWHISPER_BUILD_TESTS=OFF \
      -DWHISPER_BUILD_EXAMPLES=ON \
      -DWHISPER_BUILD_SERVER=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_AVX=ON \
      -DGGML_AVX2=ON \
      -DGGML_FMA=ON \
      -DGGML_F16C=ON \
      -DGGML_AVX512=ON \
      -DGGML_AVX512_VBMI=ON \
      -DGGML_AVX512_VNNI=ON \
      -DCMAKE_INSTALL_PREFIX=/out \
 && cmake --build build --target whisper-cli -j"$(nproc)" \
 && install -Dm755 build/bin/whisper-cli /usr/local/bin/whisper-cli \
 && strip /usr/local/bin/whisper-cli

# Stage 2: All-in-one lean non-root CPU AI runtime (4 GiB RAM friendly, zero PyTorch)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    HF_HOME=/data/hf \
    XDG_CACHE_HOME=/data/cache \
    FASTEMBED_CACHE_PATH=/data/fastembed \
    U2NET_HOME=/data/u2net \
    MODELS_DIR=/data/models \
    ASR_MODEL=/data/models/ggml-base-q8_0.bin \
    WHISPER_MODEL_URL=https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q8_0.bin \
    FW_MODEL=base \
    EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    REMBG_MODEL=u2netp \
    OMP_NUM_THREADS=2 \
    USE_WHISPER_CPP=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg ca-certificates curl libgomp1 \
      tesseract-ocr tesseract-ocr-eng tesseract-ocr-ita tesseract-ocr-fas \
    && rm -rf /var/lib/apt/lists/*

# Lightweight CPU-only ONNX packages (no PyTorch/CUDA bloat!)
RUN pip install --no-cache-dir \
      faster-whisper \
      pillow \
      fastembed \
      "rembg[cpu]"

COPY --from=builder /usr/local/bin/whisper-cli /usr/local/bin/whisper-cli

# Non-root UID 1000 (required by Altare)
RUN useradd -m -u 1000 user \
 && mkdir -p /app /data/models /data/hf /data/cache /data/fastembed /data/u2net /tmp/hf /tmp/cache \
 && chown -R user:user /app /data /tmp/hf /tmp/cache

USER user
WORKDIR /app
COPY --chown=user:user server.py /app/server.py
COPY --chown=user:user --chmod=755 entrypoint.sh /app/entrypoint.sh

EXPOSE 7860
CMD ["/app/entrypoint.sh"]
