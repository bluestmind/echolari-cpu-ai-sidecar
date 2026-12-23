"""
Echolari Zero-GPU CPU AI Sidecar
Runs on:
  - Oracle Cloud Always Free ARM64 (VM.Standard.A1.Flex, aarch64 NEON)
  - Hugging Face Spaces (Free CPU Basic Docker, 2 vCPU / 16 GB RAM)
  - Local PC (AMD Ryzen 5 9600X, x86_64 AVX-512 VNNI)

Exposes authenticated JSON APIs for Cloudflare Workers (apps/api):
  GET  /health
  POST /v1/transcribe
  POST /v1/align
  POST /v1/score-pronunciation
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

START_TIME = time.time()
SIDECAR_API_KEY = os.environ.get("SIDECAR_API_KEY", "").strip()
ASR_BIN = os.environ.get("ASR_BIN", "").strip()
ASR_MODEL = os.environ.get("ASR_MODEL", "").strip()
ASR_TOKENIZER = os.environ.get("ASR_TOKENIZER", "").strip()
MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_BYTES", str(12 * 1024 * 1024)))
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8090"))


def detect_simd() -> str:
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "neon"
    try:
        if os.path.exists("/proc/cpuinfo"):
            txt = open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore").read().lower()
            if "avx512_vnni" in txt:
                return "avx512_vnni"
            if "avx512f" in txt:
                return "avx512f"
            if "avx2" in txt:
                return "avx2"
    except Exception:
        pass
    return machine or "generic"


def detect_engine() -> dict[str, Any]:
    if ASR_BIN and os.path.exists(ASR_BIN) and ASR_MODEL and os.path.exists(ASR_MODEL):
        return {"available": True, "engine": "native-static-bin", "bin": os.path.basename(ASR_BIN)}
    if shutil.which("whisper-cli") and ASR_MODEL and os.path.exists(ASR_MODEL):
        return {"available": True, "engine": "whisper-cli", "bin": "whisper-cli"}
    try:
        import faster_whisper  # noqa: F401
        return {"available": True, "engine": "faster-whisper-cpu"}
    except Exception:
        pass
    return {"available": False, "engine": "none"}


def normalize_words(text: str) -> list[str]:
    if not text:
        return []
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u200c", " ")
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return [w for w in text.split() if w]


def score_pronunciation(target_text: str, spoken_text: str) -> dict[str, Any]:
    target = normalize_words(target_text)
    spoken = normalize_words(spoken_text)
    if not target:
        return {
            "score": 100 if not spoken else 0,
            "wer": 0.0 if not spoken else 1.0,
            "targetCount": 0,
            "spokenCount": len(spoken),
            "matched": 0,
            "missing": [],
            "extra": spoken,
            "substitutions": [],
            "wordResults": [],
        }

    n, m = len(target), len(spoken)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if target[i - 1] == spoken[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    i, j = n, m
    word_results: list[dict[str, str]] = []
    missing: list[str] = []
    extra: list[str] = []
    substitutions: list[dict[str, str]] = []
    matched = 0

    while i > 0 or j > 0:
        if i > 0 and j > 0 and target[i - 1] == spoken[j - 1]:
            word_results.append({"target": target[i - 1], "spoken": spoken[j - 1], "status": "ok"})
            matched += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            word_results.append({"target": target[i - 1], "spoken": spoken[j - 1], "status": "sub"})
            substitutions.append({"expected": target[i - 1], "actual": spoken[j - 1]})
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            word_results.append({"target": target[i - 1], "spoken": "", "status": "missing"})
            missing.append(target[i - 1])
            i -= 1
        else:
            extra.append(spoken[j - 1])
            j -= 1

    word_results.reverse()
    missing.reverse()
    extra.reverse()
    substitutions.reverse()
    wer = round(dp[n][m] / max(n, 1), 4)
    score = max(0, min(100, round((1.0 - min(wer, 1.0)) * 100)))
    return {
        "score": score,
        "wer": wer,
        "targetCount": n,
        "spokenCount": m,
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "substitutions": substitutions,
        "wordResults": word_results,
    }


def _check_auth(handler: BaseHTTPRequestHandler) -> bool:
    if not SIDECAR_API_KEY:
        return True
    auth = handler.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return False
    token = auth[7:].strip()
    return hmac.compare_digest(token, SIDECAR_API_KEY)


def _run_native_asr(audio_path: str, language: str, align_text: str = "") -> dict[str, Any]:
    t0 = time.perf_counter()
    info = detect_engine()
    if not info["available"]:
        raise RuntimeError("engine_not_installed")

    if info["engine"] == "native-static-bin":
        cmd = [ASR_BIN, "--model", ASR_MODEL, "--audio", audio_path, "--language", language or "it"]
        if ASR_TOKENIZER:
            cmd.extend(["--tokenizer", ASR_TOKENIZER])
        if align_text:
            cmd.extend(["--align-text", align_text, "--timing", "10"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            raise RuntimeError(f"native_asr_failed:{proc.stderr.strip()[:240]}")
        try:
            payload = json.loads(proc.stdout)
        except Exception:
            payload = {"text": proc.stdout.strip(), "words": []}
        payload["elapsed_ms"] = elapsed_ms
        payload["engine"] = "native-static-bin"
        return payload

    if info["engine"] == "whisper-cli":
        threads = max(1, int(os.environ.get("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 4)))))
        wav_path = audio_path
        tmp_wav = None
        if not audio_path.lower().endswith(".wav"):
            tmp_wav = audio_path + ".16k.wav"
            ff = subprocess.run(
                ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", tmp_wav],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if ff.returncode == 0 and os.path.exists(tmp_wav):
                wav_path = tmp_wav
        elif shutil.which("ffmpeg"):
            # Ensure 16kHz mono PCM for whisper.cpp
            tmp_wav = audio_path + ".16k.wav"
            ff = subprocess.run(
                ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", tmp_wav],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if ff.returncode == 0 and os.path.exists(tmp_wav):
                wav_path = tmp_wav

        out_prefix = wav_path + ".out"
        cmd = [
            info["bin"], "-m", ASR_MODEL, "-f", wav_path,
            "-l", language or "auto", "-t", str(threads),
            "-ml", "1", "-oj", "-of", out_prefix,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode != 0:
                raise RuntimeError(f"whisper_cli_failed:{proc.stderr.strip()[:240]}")
            json_path = out_prefix + ".json"
            text_parts: list[str] = []
            words: list[dict[str, Any]] = []
            if os.path.exists(json_path):
                data = json.load(open(json_path, "r", encoding="utf-8"))
                for seg in data.get("transcription", []):
                    tok = str(seg.get("text", "")).strip()
                    if not tok:
                        continue
                    text_parts.append(tok)
                    offs = seg.get("offsets") or {}
                    words.append({
                        "word": tok,
                        "start_ms": int(offs.get("from", 0)),
                        "end_ms": int(offs.get("to", 0)),
                    })
                try:
                    os.unlink(json_path)
                except OSError:
                    pass
            return {
                "text": " ".join(text_parts).strip(),
                "language": language or "auto",
                "words": words,
                "elapsed_ms": elapsed_ms,
                "engine": "whisper-cli-avx512-vnni" if detect_simd() == "avx512_vnni" else "whisper-cli",
                "model": os.path.basename(ASR_MODEL),
            }
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except OSError:
                    pass

    # faster-whisper CPU fallback
    from faster_whisper import WhisperModel
    model_name = os.environ.get("FW_MODEL", "base")
    model = _get_fw_model(model_name)
    segments, meta = model.transcribe(audio_path, language=language or None, word_timestamps=True)
    words = []
    parts = []
    for seg in segments:
        parts.append(seg.text.strip())
        for w in seg.words or []:
            words.append({"word": w.word.strip(), "start_ms": round(w.start * 1000), "end_ms": round(w.end * 1000)})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "text": " ".join(parts).strip(),
        "language": getattr(meta, "language", language or "auto"),
        "duration_s": round(float(getattr(meta, "duration", 0.0) or 0.0), 3),
        "words": words,
        "elapsed_ms": elapsed_ms,
        "engine": "faster-whisper-cpu",
    }


_FW_CACHE: dict[str, Any] = {}


def _get_fw_model(name: str) -> Any:
    if name not in _FW_CACHE:
        from faster_whisper import WhisperModel
        threads = max(1, int(os.environ.get("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 4)))))
        _FW_CACHE[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads)
    return _FW_CACHE[name]


class Handler(BaseHTTPRequestHandler):
    server_version = "EcholariCpuAiSidecar/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[sidecar] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > MAX_AUDIO_BYTES * 2:
            raise ValueError("invalid_content_length")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] in ("/", "/health"):
            eng = detect_engine()
            self._send_json(200, {
                "ok": True,
                "service": "echolari-cpu-ai-sidecar",
                "arch": platform.machine(),
                "simd": detect_simd(),
                "cpu_count": os.cpu_count(),
                "auth_required": bool(SIDECAR_API_KEY),
                "asr_available": eng["available"],
                "asr_engine": eng["engine"],
                "uptime_s": round(time.time() - START_TIME, 1),
            })
            return
        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if not _check_auth(self):
            self._send_json(401, {"ok": False, "error": "unauthorized"})
            return

        if path == "/v1/score-pronunciation":
            try:
                body = self._read_json()
                result = score_pronunciation(str(body.get("targetText", "")), str(body.get("spokenText", "")))
                self._send_json(200, {"ok": True, **result})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path in ("/v1/transcribe", "/v1/align"):
            try:
                body = self._read_json()
                b64 = str(body.get("audioBase64", "")).strip()
                if not b64:
                    self._send_json(400, {"ok": False, "error": "missing_audio_base64"})
                    return
                audio_bytes = base64.b64decode(b64)
                if len(audio_bytes) > MAX_AUDIO_BYTES:
                    self._send_json(413, {"ok": False, "error": "audio_too_large"})
                    return
                language = str(body.get("language", "it")).strip()[:12]
                target_text = str(body.get("targetText", "")).strip()
                suffix = ".wav" if "wav" in str(body.get("mimeType", "")).lower() else ".ogg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                try:
                    res = _run_native_asr(tmp_path, language, align_text=target_text if path == "/v1/align" else "")
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                if target_text and path == "/v1/transcribe":
                    res["pronunciation"] = score_pronunciation(target_text, res.get("text", ""))
                self._send_json(200, {"ok": True, **res})
            except RuntimeError as exc:
                code = 503 if str(exc) == "engine_not_installed" else 500
                self._send_json(code, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


if __name__ == "__main__":
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Echolari CPU AI Sidecar listening on http://{HOST}:{PORT} (arch={platform.machine()}, simd={detect_simd()})", flush=True)
    httpd.serve_forever()
