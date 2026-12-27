"""Host-side frozen GPU Whisper large-v3 server and SHA-256 pre-transcription cache."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/whisper-large-v3"
DEFAULT_OPENAI_WHISPER_NAME = "large-v3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TranscriptCache:
    """Atomic on-disk JSON cache keyed by lowercase hex SHA-256."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _entry_path(self, sha256: str) -> Path:
        clean = sha256.strip().lower()
        if len(clean) != 64 or any(c not in "0123456789abcdef" for c in clean):
            raise ValueError(f"invalid sha256: {sha256!r}")
        return self.cache_dir / f"{clean[:2]}" / f"{clean}.json"

    def get(self, sha256: str) -> dict[str, Any] | None:
        path = self._entry_path(sha256)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, sha256: str, payload: dict[str, Any]) -> None:
        path = self._entry_path(sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp.")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)


def _has_audio_stream(path: Path) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(proc.stdout.strip())


def _extract_wav_16k(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(dst)],
        check=True,
        capture_output=True,
    )


class WhisperEngine:
    """Frozen GPU Whisper transcriber supporting openai-whisper or transformers backends."""

    def __init__(self, model_name: str = DEFAULT_OPENAI_WHISPER_NAME, device: str = "cuda:0", backend: str = "auto") -> None:
        self.model_name = model_name
        self.device = device
        self._gpu_lock = threading.Lock()
        self.backend, self._runner = self._load_backend(backend)

    def _load_backend(self, backend: str):
        if backend in ("auto", "openai-whisper"):
            try:
                import torch
                import whisper

                name = DEFAULT_OPENAI_WHISPER_NAME if self.model_name == DEFAULT_MODEL else self.model_name
                model = whisper.load_model(name, device=self.device)
                model.eval()
                for param in model.parameters():
                    param.requires_grad_(False)
                return "openai-whisper", (model, torch)
            except ImportError:
                if backend == "openai-whisper":
                    raise
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        hf_id = DEFAULT_MODEL if self.model_name == DEFAULT_OPENAI_WHISPER_NAME else self.model_name
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, torch_dtype=dtype, low_cpu_mem_usage=True)
        model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        processor = AutoProcessor.from_pretrained(hf_id)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=30,
            batch_size=8,
            torch_dtype=dtype,
            device=self.device,
        )
        return "transformers", (pipe, torch)

    def transcribe_path(self, path: Path) -> dict[str, Any]:
        if not _has_audio_stream(path):
            return {"language": "none", "segments": []}
        with tempfile.TemporaryDirectory(prefix="whisper_wav_") as tmp:
            wav = Path(tmp) / "audio.wav"
            _extract_wav_16k(path, wav)
            with self._gpu_lock:
                if self.backend == "openai-whisper":
                    model, torch = self._runner
                    with torch.inference_mode():
                        out = model.transcribe(
                            str(wav),
                            fp16=self.device.startswith("cuda"),
                            language=None,
                            task="transcribe",
                            word_timestamps=True,
                            verbose=False,
                        )
                    if self.device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    lang = str(out.get("language") or "")
                    segs = [
                        {
                            "start": round(float(s["start"]), 2),
                            "end": round(float(s["end"]), 2),
                            "text": str(s.get("text", "")).strip(),
                            "language": lang,
                            "words": [
                                {
                                    "start": round(float(w["start"]), 2),
                                    "end": round(float(w["end"]), 2),
                                    "word": str(w.get("word", "")).strip(),
                                }
                                for w in (s.get("words") or [])
                                if str(w.get("word", "")).strip()
                            ],
                        }
                        for s in (out.get("segments") or [])
                        if str(s.get("text", "")).strip()
                    ]
                    return {"language": lang, "segments": segs}

                pipe, torch = self._runner
                with torch.inference_mode():
                    out = pipe(str(wav), return_timestamps=True, generate_kwargs={"task": "transcribe"})
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                segs = []
                for chunk in out.get("chunks") or []:
                    ts = chunk.get("timestamp") or (0.0, 0.0)
                    start = float(ts[0] or 0.0)
                    end = float(ts[1] if ts[1] is not None else start)
                    text = str(chunk.get("text", "")).strip()
                    if text:
                        segs.append({"start": round(start, 2), "end": round(end, 2), "text": text, "language": ""})
                return {"language": "", "segments": segs}


def make_handler(cache: TranscriptCache, engine: WhisperEngine | None):
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "backend": engine.backend if engine else "cache-only"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/transcribe":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            mode = req.get("mode", "transcribe")
            sha = req.get("sha256", "")
            if mode == "check":
                try:
                    entry = cache.get(sha)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                if entry is None:
                    self._send_json(200, {"hit": False})
                else:
                    self._send_json(200, {"hit": True, **entry})
                return

            if mode != "transcribe":
                self._send_json(400, {"error": f"unknown mode: {mode!r}"})
                return

            if sha:
                try:
                    entry = cache.get(sha)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                if entry is not None:
                    self._send_json(200, {"hit": True, **entry})
                    return

            if engine is None:
                self._send_json(503, {"error": "whisper engine unavailable"})
                return

            audio_b64 = req.get("audio_b64")
            if not isinstance(audio_b64, str) or not audio_b64:
                self._send_json(400, {"error": "audio_b64 is required"})
                return
            try:
                audio_bytes = base64.b64decode(audio_b64)
            except Exception as exc:
                self._send_json(400, {"error": f"invalid base64: {exc}"})
                return

            actual_sha = hashlib.sha256(audio_bytes).hexdigest()
            cached = cache.get(actual_sha)
            if cached is not None:
                self._send_json(200, {"hit": True, **cached})
                return

            suffix = Path(str(req.get("filename") or "clip.mp3")).suffix or ".mp3"
            with tempfile.TemporaryDirectory(prefix="whisper_req_") as tmp:
                media = Path(tmp) / f"input{suffix}"
                media.write_bytes(audio_bytes)
                try:
                    result = engine.transcribe_path(media)
                except Exception as exc:
                    logger.exception("Whisper transcription failed")
                    self._send_json(500, {"error": f"transcription failed: {type(exc).__name__}: {exc}"})
                    return

            cache.put(actual_sha, result)
            if sha and sha.lower() != actual_sha:
                try:
                    cache.put(sha, result)
                except ValueError:
                    pass
            self._send_json(200, {"hit": False, **result})

    return _Handler


def transcribe_local_file(whisper_url: str, path: Path, *, timeout: float = 600.0) -> dict[str, Any]:
    """Host helper used by the Repurpose verifier to reuse the same frozen GPU Whisper server."""
    url = f"{whisper_url.rstrip('/')}/v1/transcribe"
    file_sha = sha256_file(path)

    def _post(body: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    checked = _post({"mode": "check", "sha256": file_sha})
    if checked.get("hit"):
        return checked
    if not _has_audio_stream(path):
        return {"hit": False, "language": "none", "segments": []}
    with tempfile.TemporaryDirectory(prefix="host_transcribe_") as tmp:
        mp3 = Path(tmp) / "audio.mp3"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", str(mp3)],
            capture_output=True,
            check=False,
        )
        audio_path = mp3 if proc.returncode == 0 and mp3.is_file() else Path(tmp) / "audio.wav"
        if audio_path != mp3:
            _extract_wav_16k(path, audio_path)
        audio_bytes = audio_path.read_bytes()
        return _post(
            {
                "mode": "transcribe",
                "sha256": file_sha,
                "filename": audio_path.name,
                "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
            }
        )


def lookup_cached_sha(whisper_url: str, sha256: str, *, timeout: float = 30.0) -> dict[str, Any] | None:
    url = f"{whisper_url.rstrip('/')}/v1/transcribe"
    raw = json.dumps({"mode": "check", "sha256": sha256}).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if data.get("hit") else None


def pretranscribe_files(files: list[Path], cache_dir: Path, model_name: str, device: str, backend: str) -> dict[str, int]:
    cache = TranscriptCache(cache_dir)
    todo: list[tuple[Path, str]] = []
    hits = 0
    for path in files:
        sha = sha256_file(path)
        if cache.get(sha) is not None:
            hits += 1
        else:
            todo.append((path, sha))
    if not todo:
        return {"total": len(files), "cached": hits, "transcribed": 0}
    engine = WhisperEngine(model_name=model_name, device=device, backend=backend)
    done = 0
    for idx, (path, sha) in enumerate(todo, 1):
        t0 = time.monotonic()
        res = engine.transcribe_path(path)
        cache.put(sha, res)
        done += 1
        print(f"[{idx}/{len(todo)}] {path.name} ({res['language'] or 'none'}, {len(res['segments'])} segs, {time.monotonic() - t0:.1f}s)", flush=True)
    return {"total": len(files), "cached": hits, "transcribed": done}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("serve", help="Run the HTTP Whisper transcription server.")
    srv.add_argument("--host", default="10.220.71.10")
    srv.add_argument("--port", type=int, default=26400)
    srv.add_argument("--cache-dir", type=Path, required=True)
    srv.add_argument("--model", default=DEFAULT_OPENAI_WHISPER_NAME)
    srv.add_argument("--device", default="cuda:0")
    srv.add_argument("--backend", choices=("auto", "openai-whisper", "transformers"), default="auto")

    pre = sub.add_parser("pretranscribe", help="Pre-transcribe media files into the SHA-256 cache.")
    pre.add_argument("--cache-dir", type=Path, required=True)
    pre.add_argument("--model", default=DEFAULT_OPENAI_WHISPER_NAME)
    pre.add_argument("--device", default="cuda:0")
    pre.add_argument("--backend", choices=("auto", "openai-whisper", "transformers"), default="auto")
    pre.add_argument("--file-list", type=Path, required=True, help="Text file with one media path per line.")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "pretranscribe":
        files = [Path(line.strip()) for line in args.file_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats = pretranscribe_files(files, args.cache_dir, args.model, args.device, args.backend)
        print(json.dumps(stats), flush=True)
        return 0

    cache = TranscriptCache(args.cache_dir)
    engine = WhisperEngine(model_name=args.model, device=args.device, backend=args.backend)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cache, engine))
    logger.info("Whisper server (%s, %s on %s) listening on %s:%d", engine.backend, args.model, args.device, args.host, args.port)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
