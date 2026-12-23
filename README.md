---
title: Echolari CPU AI Sidecar
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Zero-GPU CPU ASR, word alignment & pronunciation scoring API
---

# Echolari Zero-GPU CPU AI Sidecar

Runs speech transcription (`faster-whisper` INT8 CPU), forced/word timestamps, and deterministic Italian/English pronunciation scoring on **\$0 CPU-only hardware** — keeping Echolari's Cloudflare Workers fast and your GPU free.

## Endpoints
- `GET /health` — Non-sensitive readiness probe (`arch`, `simd`, `asr_available`, `asr_engine`)
- `POST /v1/score-pronunciation` — Bearer auth; word-level Levenshtein diff, WER, and 0–100 score
- `POST /v1/transcribe` — Bearer auth; accepts JSON `{ audioBase64, language, mimeType, targetText? }`
- `POST /v1/align` — Bearer auth; word-level timestamps for shadowing/karaoke lessons

## Engine Auto-Detection
1. **Native static binary** (`ASR_BIN` + `ASR_MODEL` + optional `ASR_TOKENIZER`) — e.g. Rust + GAS SIMD (`aarch64` NEON or `x86_64` AVX-512 VNNI)
2. **`whisper-cli`** (`whisper.cpp` on `PATH` + `ASR_MODEL`)
3. **`faster-whisper` (CPU INT8)** — installed automatically by `Dockerfile` and `oracle-arm64-setup.sh`

## Environment Variables (Set as Space Secrets)
- `SIDECAR_API_KEY` — **Required in production!** Bearer secret matching `CPU_AI_SIDECAR_KEY` in Echolari's Cloudflare Worker.
- `FW_MODEL` — Optional (`tiny` / `base` / `small`, default `base`).
- `OMP_NUM_THREADS` — Optional (default `2` for HF CPU Basic).

## Deploy Options (All \$0)

### 1. Hugging Face Spaces (Free CPU Basic Docker, 2 vCPU / 16 GB RAM)
```powershell
hf auth login
hf upload <your-hf-username>/echolari-cpu-ai-sidecar F:\projects\CiaoMaster\services\cpu-ai-sidecar --repo-type space --include "Dockerfile" --include "server.py" --include "README.md"
```
Then set `SIDECAR_API_KEY` in **Space Settings → Variables and secrets**. Your public endpoint will be:
`https://<your-hf-username>-echolari-cpu-ai-sidecar.hf.space`

### 2. Oracle Cloud Always Free ARM64 (`VM.Standard.A1.Flex`, Ubuntu 24.04 aarch64)
```bash
scp -i D:\Downloads\ssh-key-2026-12-21.key -r services/cpu-ai-sidecar ubuntu@<VM_PUBLIC_IP>:~/cpu-ai-sidecar
ssh -i D:\Downloads\ssh-key-2026-12-21.key ubuntu@<VM_PUBLIC_IP> "cd ~/cpu-ai-sidecar && chmod +x deploy/oracle-arm64-setup.sh && ./deploy/oracle-arm64-setup.sh"
```

### 3. Local PC (AMD Ryzen 5 9600X)
```powershell
$env:SIDECAR_API_KEY = "<secret>"
$env:HOST = "127.0.0.1"
$env:PORT = "8090"
python services/cpu-ai-sidecar/server.py
cloudflared tunnel --url http://127.0.0.1:8090
```

## Wire into Echolari (`apps/api`)
Set these on the Cloudflare Worker (never commit secrets):
- `CPU_AI_SIDECAR_URL` = `https://<your-space-or-tunnel-url>`
- `CPU_AI_SIDECAR_KEY` = matching `SIDECAR_API_KEY` (via `wrangler secret put CPU_AI_SIDECAR_KEY`)
- Optional fallback binding: Cloudflare Workers AI (`AI`) — automatically used if the sidecar is unreachable.
