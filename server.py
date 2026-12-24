"""
Echolari Zero-GPU All-in-One CPU AI Sidecar (AVX-512 VNNI / NEON ready)
Endpoints:
  GET  / , /health             - Readiness probe
  GET  /v1/capabilities        - Live engine & RAM/disk summary (Bearer auth)
  POST /v1/score-pronunciation - Deterministic Italian/English word-level pronunciation scoring
  POST /v1/transcribe          - ASR (whisper.cpp AVX-512 VNNI Q8_0 -> faster-whisper INT8 fallback)
  POST /v1/align               - Word-level timestamps for shadowing & karaoke
  POST /v1/subtitles           - Generates SRT + VTT + word JSON from audio
  POST /v1/clean-audio         - Noise reduction & silence trimming via ffmpeg (returns WAV base64)
  POST /v1/ocr                 - Italian/English/Persian OCR via Tesseract
  POST /v1/embed               - Multilingual ONNX CPU embeddings (fastembed)
  POST /v1/search              - Semantic ranking of candidate texts against a query
  POST /v1/remove-bg           - Subject cutout PNG via rembg (lazy-loaded u2netp ONNX CPU)
"""
from __future__ import annotations

import base64
import hmac
import io
import json
import math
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
ASR_MODEL = os.environ.get("ASR_MODEL", "/data/models/ggml-base-q8_0.bin").strip()
ASR_TOKENIZER = os.environ.get("ASR_TOKENIZER", "").strip()
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").strip()
REMBG_MODEL = os.environ.get("REMBG_MODEL", "u2netp").strip()
MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_BYTES", str(12 * 1024 * 1024)))
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "7860"))

_FW_CACHE: dict[str, Any] = {}
_EMBED_CACHE: dict[str, Any] = {}
_REMBG_SESSION: dict[str, Any] = {}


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


def detect_capabilities() -> dict[str, bool]:
    has_ff = bool(shutil.which("ffmpeg"))
    has_tess = bool(shutil.which("tesseract"))
    try:
        import fastembed  # noqa: F401
        has_embed = True
    except Exception:
        has_embed = False
    try:
        import rembg  # noqa: F401
        has_rembg = True
    except Exception:
        has_rembg = False
    eng = detect_engine()
    return {
        "asr": bool(eng["available"]),
        "subtitles": bool(eng["available"]),
        "clean_audio": has_ff,
        "ocr": has_tess,
        "embeddings": has_embed,
        "remove_bg": has_rembg,
        "pronunciation_score": True,
    }


def _threads() -> int:
    return max(1, int(os.environ.get("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 4)))))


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
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    i, j, matched = n, m, 0
    word_results: list[dict[str, str]] = []
    missing: list[str] = []
    extra: list[str] = []
    substitutions: list[dict[str, str]] = []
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


def _fmt_ts(ms: int, vtt: bool = False) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{milli:03d}"


def words_to_subtitles(words: list[dict[str, Any]], full_text: str = "", chunk_size: int = 7) -> dict[str, str]:
    cues: list[tuple[int, int, str]] = []
    if words:
        for i in range(0, len(words), chunk_size):
            grp = words[i : i + chunk_size]
            st = int(grp[0].get("start_ms", 0))
            en = int(grp[-1].get("end_ms", st + 1500))
            txt = " ".join(str(w.get("word", "")).strip() for w in grp).strip()
            if txt:
                cues.append((st, max(en, st + 300), txt))
    elif full_text.strip():
        cues.append((0, 3000, full_text.strip()))

    srt_lines = [f"{idx}\n{_fmt_ts(st)} --> {_fmt_ts(en)}\n{txt}\n" for idx, (st, en, txt) in enumerate(cues, 1)]
    vtt_lines = ["WEBVTT\n"] + [f"{_fmt_ts(st, True)} --> {_fmt_ts(en, True)}\n{txt}\n" for st, en, txt in cues]
    return {"srt": "\n".join(srt_lines).strip(), "vtt": "\n".join(vtt_lines).strip()}


def _check_auth(handler: BaseHTTPRequestHandler) -> bool:
    if not SIDECAR_API_KEY:
        return True
    auth = handler.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return False
    return hmac.compare_digest(auth[7:].strip(), SIDECAR_API_KEY)


def _get_fw_model(name: str) -> Any:
    if name not in _FW_CACHE:
        from faster_whisper import WhisperModel
        _FW_CACHE[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=_threads())
    return _FW_CACHE[name]


def _get_embed_model(name: str) -> Any:
    if name not in _EMBED_CACHE:
        from fastembed import TextEmbedding
        _EMBED_CACHE[name] = TextEmbedding(model_name=name, threads=_threads())
    return _EMBED_CACHE[name]


def _get_rembg_session(name: str) -> Any:
    if name not in _REMBG_SESSION:
        from rembg import new_session
        _REMBG_SESSION[name] = new_session(name)
    return _REMBG_SESSION[name]


def _clean_audio_file(audio_path: str, trim_silence: bool = True) -> dict[str, Any]:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg_not_installed")
    t0 = time.perf_counter()
    out_wav = audio_path + ".clean.wav"
    af_parts = ["highpass=f=80", "lowpass=f=7600", "afftdn=nf=-25"]
    if trim_silence:
        af_parts.append("silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_duration=0.4:stop_threshold=-40dB")
    cmd = ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", "-af", ",".join(af_parts), "-c:a", "pcm_s16le", out_wav]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
        if proc.returncode != 0 or not os.path.exists(out_wav):
            raise RuntimeError(f"clean_audio_failed:{proc.stderr.strip()[:240]}")
        raw = open(out_wav, "rb").read()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "audioBase64": base64.b64encode(raw).decode("ascii"),
            "mimeType": "audio/wav",
            "bytes": len(raw),
            "elapsed_ms": elapsed_ms,
        }
    finally:
        if os.path.exists(out_wav):
            try:
                os.unlink(out_wav)
            except OSError:
                pass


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
        wav_path = audio_path
        tmp_wav = None
        if shutil.which("ffmpeg"):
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
            "-l", language or "auto", "-t", str(_threads()),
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
                    raw_tok = str(seg.get("text", ""))
                    tok = raw_tok.strip()
                    if not tok:
                        continue
                    offs = seg.get("offsets") or {}
                    st_ms = int(offs.get("from", 0))
                    en_ms = int(offs.get("to", 0))
                    # In whisper.cpp (-ml 1), subword continuations lack a leading space.
                    starts_new_word = raw_tok.startswith(" ") or not words
                    is_punct = all(not ch.isalnum() for ch in tok)
                    if words and (is_punct or (not starts_new_word and not tok.startswith("["))):
                        words[-1]["word"] += tok
                        words[-1]["end_ms"] = max(words[-1]["end_ms"], en_ms)
                    else:
                        words.append({"word": tok, "start_ms": st_ms, "end_ms": en_ms})
                text_parts = [w["word"] for w in words]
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


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


class Handler(BaseHTTPRequestHandler):
    server_version = "EcholariCpuAiSidecar/2.0"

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
        if length <= 0 or length > max(MAX_AUDIO_BYTES, MAX_IMAGE_BYTES) * 2:
            raise ValueError("invalid_content_length")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/health"):
            eng = detect_engine()
            self._send_json(200, {
                "ok": True,
                "service": "echolari-cpu-ai-sidecar",
                "version": "2.0",
                "arch": platform.machine(),
                "simd": detect_simd(),
                "cpu_count": os.cpu_count(),
                "auth_required": bool(SIDECAR_API_KEY),
                "asr_available": eng["available"],
                "asr_engine": eng["engine"],
                "capabilities": detect_capabilities(),
                "uptime_s": round(time.time() - START_TIME, 1),
            })
            return
        if path == "/v1/capabilities":
            if not _check_auth(self):
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return
            self._send_json(200, {
                "ok": True,
                "arch": platform.machine(),
                "simd": detect_simd(),
                "threads": _threads(),
                "asr_engine": detect_engine()["engine"],
                "embed_model": EMBED_MODEL,
                "rembg_model": REMBG_MODEL,
                "capabilities": detect_capabilities(),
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
                self._send_json(200, {"ok": True, **score_pronunciation(str(body.get("targetText", "")), str(body.get("spokenText", "")))})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path in ("/v1/transcribe", "/v1/align", "/v1/subtitles", "/v1/clean-audio"):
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
                suffix = ".wav" if "wav" in str(body.get("mimeType", "")).lower() else ".ogg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                try:
                    if path == "/v1/clean-audio":
                        res = _clean_audio_file(tmp_path, trim_silence=bool(body.get("trimSilence", True)))
                        self._send_json(200, {"ok": True, **res})
                        return
                    language = str(body.get("language", "it")).strip()[:12]
                    target_text = str(body.get("targetText", "")).strip()
                    res = _run_native_asr(tmp_path, language, align_text=target_text if path == "/v1/align" else "")
                    if target_text and path == "/v1/transcribe":
                        res["pronunciation"] = score_pronunciation(target_text, res.get("text", ""))
                    if path == "/v1/subtitles":
                        chunk_size = max(1, min(int(body.get("wordsPerCue", 7)), 20))
                        res["subtitles"] = words_to_subtitles(res.get("words", []), res.get("text", ""), chunk_size)
                    self._send_json(200, {"ok": True, **res})
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except RuntimeError as exc:
                code = 503 if "not_installed" in str(exc) else 500
                self._send_json(code, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/v1/ocr":
            if not shutil.which("tesseract"):
                self._send_json(503, {"ok": False, "error": "tesseract_not_installed"})
                return
            try:
                body = self._read_json()
                b64 = str(body.get("imageBase64", "")).strip()
                if not b64:
                    self._send_json(400, {"ok": False, "error": "missing_image_base64"})
                    return
                img_bytes = base64.b64decode(b64)
                if len(img_bytes) > MAX_IMAGE_BYTES:
                    self._send_json(413, {"ok": False, "error": "image_too_large"})
                    return
                lang = re.sub(r"[^a-zA-Z+_]", "", str(body.get("lang", "ita+eng"))) or "ita+eng"
                t0 = time.perf_counter()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    tmp.write(img_bytes)
                    tmp_path = tmp.name
                try:
                    proc = subprocess.run(
                        ["tesseract", tmp_path, "stdout", "-l", lang],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    if proc.returncode != 0:
                        self._send_json(500, {"ok": False, "error": proc.stderr.strip()[:240]})
                        return
                    text = proc.stdout.strip()
                    self._send_json(200, {
                        "ok": True,
                        "lang": lang,
                        "text": text,
                        "words": normalize_words(text),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path in ("/v1/embed", "/v1/search"):
            try:
                body = self._read_json()
                model = _get_embed_model(str(body.get("model", EMBED_MODEL)))
                t0 = time.perf_counter()
                if path == "/v1/embed":
                    texts = body.get("texts") or []
                    if not isinstance(texts, list) or not texts:
                        self._send_json(400, {"ok": False, "error": "texts_must_be_non_empty_list"})
                        return
                    vecs = [v.tolist() for v in model.embed([str(t) for t in texts[:64]])]
                    self._send_json(200, {
                        "ok": True,
                        "model": EMBED_MODEL,
                        "dim": len(vecs[0]) if vecs else 0,
                        "embeddings": vecs,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    })
                    return
                query = str(body.get("query", "")).strip()
                candidates = body.get("candidates") or []
                top_k = max(1, min(int(body.get("topK", 5)), 50))
                if not query or not isinstance(candidates, list) or not candidates:
                    self._send_json(400, {"ok": False, "error": "query_and_candidates_required"})
                    return
                c_strs = [str(c) for c in candidates[:200]]
                all_vecs = [v.tolist() for v in model.embed([query] + c_strs)]
                qv, cvs = all_vecs[0], all_vecs[1:]
                ranked = sorted(
                    [{"index": idx, "text": c_strs[idx], "score": round(_cosine(qv, cv), 4)} for idx, cv in enumerate(cvs)],
                    key=lambda x: x["score"],
                    reverse=True,
                )[:top_k]
                self._send_json(200, {
                    "ok": True,
                    "query": query,
                    "results": ranked,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
            except ImportError:
                self._send_json(503, {"ok": False, "error": "fastembed_not_installed"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/v1/remove-bg":
            try:
                body = self._read_json()
                b64 = str(body.get("imageBase64", "")).strip()
                if not b64:
                    self._send_json(400, {"ok": False, "error": "missing_image_base64"})
                    return
                img_bytes = base64.b64decode(b64)
                if len(img_bytes) > MAX_IMAGE_BYTES:
                    self._send_json(413, {"ok": False, "error": "image_too_large"})
                    return
                from rembg import remove
                t0 = time.perf_counter()
                session = _get_rembg_session(REMBG_MODEL)
                out_bytes = remove(img_bytes, session=session)
                self._send_json(200, {
                    "ok": True,
                    "model": REMBG_MODEL,
                    "mimeType": "image/png",
                    "imageBase64": base64.b64encode(out_bytes).decode("ascii"),
                    "bytes": len(out_bytes),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
            except ImportError:
                self._send_json(503, {"ok": False, "error": "rembg_not_installed"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


if __name__ == "__main__":
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Echolari CPU AI Sidecar v2.0 listening on http://{HOST}:{PORT} (arch={platform.machine()}, simd={detect_simd()})", flush=True)
    httpd.serve_forever()
