---
title: Echolari CPU AI Sidecar v2.0
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: All-in-one zero-GPU CPU AI API (ASR, subtitles, VAD/denoise, OCR, embeddings, BG removal)
---

# Echolari Zero-GPU All-in-One CPU AI Sidecar (v2.0)

Runs **6 lightweight CPU-only AI services** inside one **4 GiB RAM** container (zero PyTorch, zero CUDA, zero GPU cost, lazy-loaded ONNX/C++ engines):

| Endpoint | Method | Purpose | Engine |
|---|---|---|---|
| `/` / `/health` | `GET` | Readiness & live capabilities | Built-in |
| `/v1/capabilities` | `GET` | Detailed engine & config info (Bearer auth) | Built-in |
| `/v1/score-pronunciation` | `POST` | Italian/English word diff, WER, 0–100 score | Built-in |
| `/v1/transcribe` | `POST` | ASR + word timestamps (+ optional inline score) | `whisper.cpp` `AVX-512 VNNI` `Q8_0` → `faster-whisper` INT8 |
| `/v1/align` | `POST` | Word-level timestamps for shadowing/karaoke | `whisper.cpp` / `faster-whisper` |
| `/v1/subtitles` | `POST` | Generates synced **SRT + VTT + word JSON** | `whisper.cpp` / `faster-whisper` |
| `/v1/clean-audio` | `POST` | Noise reduction + silence trimming (returns WAV) | `ffmpeg` (`afftdn` + `silenceremove`) |
| `/v1/ocr` | `POST` | Italian / English / Persian OCR (`lang`: `ita+eng`, `fas`) | `tesseract-ocr` |
| `/v1/embed` | `POST` | Multilingual text embeddings | `fastembed` (ONNX CPU INT8) |
| `/v1/search` | `POST` | Semantic ranking of candidate words/lessons | `fastembed` + cosine similarity |
| `/v1/remove-bg` | `POST` | Subject cutout PNG (`u2netp` lazy-loaded) | `rembg[cpu]` (ONNX CPU) |

## Deploy (Altare Always Free — \$0/month, Amsterdam, `avx512_vnni`)
```powershell
Set-Location "E:\projects\CiaoMaster\services\cpu-ai-sidecar"
git add Dockerfile entrypoint.sh server.py README.md
git commit -m "feat: upgrade CPU AI sidecar to v2.0 (AVX-512 VNNI ASR, subtitles, denoise, OCR, embeddings, BG removal)"
git push
```
GitHub Actions builds `ghcr.io/bluestmind/echolari-cpu-ai-sidecar:latest`, and Altare auto-redeploys it with persistent `/data` storage (`HF_HOME`, `MODELS_DIR`, `FASTEMBED_CACHE_PATH`, `U2NET_HOME`).
