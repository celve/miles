#!/usr/bin/env python3
"""In-sandbox speech-to-text CLI backed by the host Whisper service over the offline stdio bridge."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

BRIDGE_URL = os.environ.get("VBENCH_BRIDGE_URL", "http://127.0.0.1:18080").rstrip("/")
MAX_AUDIO_BYTES = 30 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _post_json(payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BRIDGE_URL}/v1/transcribe",
        data=data,
        headers={"Content-Type": "application/json", "Content-Length": str(len(data))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _has_audio_stream(path: Path) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(proc.stdout.strip())


def _extract_compact_audio(src: Path, dest_dir: Path) -> Path:
    mp3 = dest_dir / "audio.mp3"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", str(mp3)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and mp3.is_file() and mp3.stat().st_size > 0:
        return mp3
    wav = dest_dir / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
        capture_output=True,
        text=True,
    )
    return wav


def _print_result(result: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    lang = result.get("language") or "unknown"
    segments = result.get("segments") or []
    print(f"# language: {lang}")
    if not segments:
        print("(no speech detected)")
        return
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        text = str(seg.get("text", "")).strip()
        if text:
            print(f"[{start:.1f}-{end:.1f}] {text}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe speech in an audio or video file with timestamps.")
    parser.add_argument("file", type=Path, help="Path to the media file to transcribe.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of timestamped lines.")
    args = parser.parse_args(argv)

    path = args.file
    if not path.is_file():
        print(f"transcribe: file not found: {path}", file=sys.stderr)
        return 1

    file_sha = _sha256_file(path)
    try:
        cached = _post_json({"mode": "check", "sha256": file_sha}, timeout=60)
    except urllib.error.HTTPError as exc:
        print(f"transcribe: bridge error {exc.code}: {exc.read().decode(errors='replace')[:300]}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"transcribe: bridge unavailable: {exc}", file=sys.stderr)
        return 1

    if cached.get("hit"):
        _print_result(cached, args.as_json)
        return 0

    if not _has_audio_stream(path):
        _print_result({"language": "none", "segments": [], "cached": False}, args.as_json)
        return 0

    with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp:
        try:
            audio_path = _extract_compact_audio(path, Path(tmp))
        except Exception as exc:
            print(f"transcribe: failed to extract audio from {path}: {exc}", file=sys.stderr)
            return 1
        audio_bytes = audio_path.read_bytes()
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            print(f"transcribe: extracted audio exceeds {MAX_AUDIO_BYTES} bytes", file=sys.stderr)
            return 1
        audio_sha = hashlib.sha256(audio_bytes).hexdigest()
        try:
            cached_audio = _post_json({"mode": "check", "sha256": audio_sha}, timeout=60)
            if cached_audio.get("hit"):
                _print_result(cached_audio, args.as_json)
                return 0
            result = _post_json(
                {
                    "mode": "transcribe",
                    "sha256": audio_sha,
                    "filename": audio_path.name,
                    "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
                },
                timeout=600,
            )
        except urllib.error.HTTPError as exc:
            print(f"transcribe: server error {exc.code}: {exc.read().decode(errors='replace')[:300]}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"transcribe: request failed: {exc}", file=sys.stderr)
            return 1

    _print_result(result, args.as_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
