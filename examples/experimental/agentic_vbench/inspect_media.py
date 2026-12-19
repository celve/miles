"""Render timestamped video frame grids, audio spectrograms, and bounded images inside the sandbox."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _probe_media(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"path": str(path), "probe_error": proc.stderr.strip()[-400:]}
    raw = json.loads(proc.stdout or "{}")
    fmt = raw.get("format") or {}
    streams = raw.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = _parse_float(fmt.get("duration")) or _parse_float((vstream or {}).get("duration")) or 0.0
    fps = _parse_fps((vstream or {}).get("avg_frame_rate") or (vstream or {}).get("r_frame_rate"))
    return {
        "path": str(path),
        "name": path.name,
        "duration_sec": round(duration, 3),
        "width": int(vstream["width"]) if vstream and vstream.get("width") else None,
        "height": int(vstream["height"]) if vstream and vstream.get("height") else None,
        "fps": round(fps, 3) if fps else None,
        "video_codec": (vstream or {}).get("codec_name"),
        "has_audio": astream is not None,
        "audio_sample_rate": int(astream["sample_rate"]) if astream and astream.get("sample_rate") else None,
        "audio_channels": int(astream["channels"]) if astream and astream.get("channels") else None,
    }


def _parse_float(value: Any) -> float | None:
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _parse_fps(raw: Any) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    if "/" in raw:
        num, _, den = raw.partition("/")
        n, d = _parse_float(num), _parse_float(den)
        return (n / d) if n and d and d > 0 else None
    return _parse_float(raw)


def _format_ts(sec: float) -> str:
    sec = max(0.0, sec)
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _sample_timestamps(duration: float, start_sec: float, end_sec: float | None, num_frames: int) -> list[float]:
    t0 = max(0.0, min(start_sec, max(0.0, duration - 0.01)))
    t1 = duration if end_sec is None or end_sec < 0 else min(end_sec, duration)
    if t1 <= t0:
        t1 = max(duration, t0)
    if num_frames <= 1 or t1 <= t0:
        return [round(0.5 * (t0 + t1), 3)]
    # Inset endpoints slightly so codecs without exact final-frame seek still decode a real frame.
    margin = min(0.05, 0.05 * (t1 - t0))
    lo, hi = t0 + margin, max(t0 + margin, t1 - margin)
    step = (hi - lo) / (num_frames - 1) if num_frames > 1 else 0.0
    return [round(lo + i * step, 3) for i in range(num_frames)]


def _extract_frame(path: Path, timestamp_sec: float) -> Image.Image | None:
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_sec * 1000.0))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0:
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        cap.release()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, timestamp_sec):.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                tmp.name,
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and Path(tmp.name).stat().st_size > 0:
            return Image.open(tmp.name).convert("RGB")
    return None


def _make_tile(img: Image.Image | None, label: str, tile_width: int, tile_height: int) -> Image.Image:
    header_h = 22
    canvas = Image.new("RGB", (tile_width, tile_height + header_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (tile_width, header_h)], fill=(28, 32, 42))
    draw.text((6, 5), label[: max(12, tile_width // 7)], fill=(240, 244, 255))
    if img is None:
        draw.text((12, header_h + 16), "[frame decode failed]", fill=(255, 110, 110))
        return canvas
    scale = min(tile_width / max(1, img.width), tile_height / max(1, img.height))
    nw, nh = max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (tile_width - nw) // 2
    oy = header_h + (tile_height - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def _compose_grid(tiles: list[Image.Image], cols: int, out_path: Path) -> tuple[int, int]:
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    tw, th = tiles[0].size
    pad = 4
    grid = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (10, 10, 12))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        grid.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path, format="JPEG", quality=85, optimize=True)
    return grid.size


def cmd_grid(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(json.dumps({"error": f"missing video file(s): {missing}"}))
        return 1

    probes = [_probe_media(p) for p in paths]
    tiles: list[Image.Image] = []
    tile_w = max(160, min(args.tile_width, 640))
    first_w = next((p["width"] for p in probes if p.get("width")), 16)
    first_h = next((p["height"] for p in probes if p.get("height")), 9)
    tile_h = max(100, min(int(round(tile_w * first_h / max(1, first_w))), tile_w))
    sampled_records: list[dict[str, Any]] = []

    if len(paths) == 1:
        p, info = paths[0], probes[0]
        n = max(1, min(args.num_frames, 12))
        stamps = _sample_timestamps(info.get("duration_sec") or 0.0, args.start, args.end, n)
        for idx, ts in enumerate(stamps):
            img = _extract_frame(p, ts)
            label = f"{p.name} #{idx + 1} @ {_format_ts(ts)}"
            tiles.append(_make_tile(img, label, tile_w, tile_h))
            sampled_records.append({"file": p.name, "timestamp_sec": ts, "decoded": img is not None})
        cols = args.cols or min(3, n)
    else:
        max_clips = min(len(paths), 12)
        frames_per_clip = max(1, min(args.frames_per_clip, 2))
        for p, info in zip(paths[:max_clips], probes[:max_clips], strict=True):
            dur = info.get("duration_sec") or 0.0
            if frames_per_clip == 1:
                stamps = [round(dur * 0.5, 3)]
            else:
                stamps = [round(dur * 0.25, 3), round(dur * 0.75, 3)]
            for ts in stamps:
                img = _extract_frame(p, ts)
                label = f"{p.name} @ {_format_ts(ts)} / {dur:.1f}s"
                tiles.append(_make_tile(img, label, tile_w, tile_h))
                sampled_records.append({"file": p.name, "timestamp_sec": ts, "decoded": img is not None})
        cols = args.cols or min(4, len(tiles))

    gw, gh = _compose_grid(tiles, cols, Path(args.out))
    print(
        json.dumps(
            {
                "status": "ok",
                "output_image": args.out,
                "grid_size": [gw, gh],
                "num_tiles": len(tiles),
                "clips": probes,
                "sampled": sampled_records,
            }
        )
    )
    return 0


def _load_mono_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data, int(sr)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000", tmp.name],
            check=True,
            capture_output=True,
        )
        data, sr = sf.read(str(tmp.name), dtype="float32", always_2d=False)
        return data, int(sr)


def cmd_audio(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    path = Path(args.path)
    if not path.is_file():
        print(json.dumps({"error": f"missing audio/video file: {path}"}))
        return 1
    try:
        y, sr = _load_mono_audio(path)
    except Exception as exc:
        print(json.dumps({"error": f"failed to decode audio from {path}: {exc}"}))
        return 1

    total_dur = len(y) / max(1, sr)
    t0 = max(0.0, min(args.start, total_dur))
    t1 = total_dur if args.end is None or args.end < 0 else min(args.end, total_dur)
    if t1 <= t0:
        t0, t1 = 0.0, total_dur
    s0, s1 = int(round(t0 * sr)), max(int(round(t0 * sr)) + 1, int(round(t1 * sr)))
    seg = y[s0:s1]

    # Compute 1-second acoustic summaries so the policy sees exact timestamps for defects.
    per_sec = []
    win = max(1, sr)
    for idx in range(0, len(seg), win):
        chunk = seg[idx : idx + win]
        if len(chunk) < max(32, sr // 20):
            continue
        rms = float(np.sqrt(np.mean(chunk**2) + 1e-12))
        peak = float(np.max(np.abs(chunk)))
        clip_pct = float(np.mean(np.abs(chunk) >= 0.99) * 100.0)
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sr)
        power = spec**2 + 1e-12
        centroid = float(np.sum(freqs * power) / np.sum(power))
        hf_ratio = float(np.sum(power[freqs >= 4000.0]) / np.sum(power)) if freqs[-1] >= 4000.0 else 0.0
        sec_start = round(t0 + idx / sr, 2)
        sec_end = round(t0 + (idx + len(chunk)) / sr, 2)
        per_sec.append(
            {
                "t": [sec_start, sec_end],
                "rms_dbfs": round(20.0 * math.log10(rms), 1),
                "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-6)), 1),
                "clipped_pct": round(clip_pct, 2),
                "centroid_hz": round(centroid, 0),
                "hf_gt4k_ratio": round(hf_ratio, 4),
            }
        )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, dpi=110)
    times = np.linspace(t0, t0 + len(seg) / sr, num=len(seg))
    stride = max(1, len(seg) // 4000)
    ax1.plot(times[::stride], seg[::stride], linewidth=0.6, color="#2563eb")
    ax1.axhline(0.99, color="#ef4444", linestyle="--", linewidth=0.6, alpha=0.6)
    ax1.axhline(-0.99, color="#ef4444", linestyle="--", linewidth=0.6, alpha=0.6)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"{path.name} ({t0:.2f}s - {t1:.2f}s, sr={sr} Hz, dur={total_dur:.2f}s)")
    ax1.grid(True, alpha=0.25)

    nperseg = min(1024, max(64, len(seg)))
    f, t_spec, sxx = signal.spectrogram(seg, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    sxx_db = 10.0 * np.log10(sxx + 1e-12)
    vmax = float(np.percentile(sxx_db, 99))
    vmin = vmax - 80.0
    ax2.pcolormesh(t_spec + t0, f / 1000.0, sxx_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax2.set_ylim(0, min(sr / 2000.0, 12.0))
    ax2.set_ylabel("Freq (kHz)")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="jpeg", pil_kwargs={"quality": 85})
    plt.close(fig)

    img = Image.open(out_path)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_image": str(out_path),
                "image_size": list(img.size),
                "path": str(path),
                "sample_rate": sr,
                "total_duration_sec": round(total_dur, 3),
                "window_sec": [round(t0, 3), round(t1, 3)],
                "per_second_stats": per_sec[:40],
            }
        )
    )
    return 0


def cmd_image(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        print(json.dumps({"error": f"missing image file: {path}"}))
        return 1
    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    max_w = max(128, min(args.max_width, 1600))
    if orig_w > max_w:
        nh = max(1, int(round(orig_h * (max_w / orig_w))))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=85, optimize=True)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_image": str(out_path),
                "orig_size": [orig_w, orig_h],
                "size": list(img.size),
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect video/audio/image files and render JPEG observations.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_grid = sub.add_parser("grid")
    p_grid.add_argument("--paths", nargs="+", required=True)
    p_grid.add_argument("--out", required=True)
    p_grid.add_argument("--start", type=float, default=0.0)
    p_grid.add_argument("--end", type=float, default=-1.0)
    p_grid.add_argument("--num-frames", type=int, default=6)
    p_grid.add_argument("--frames-per-clip", type=int, default=1)
    p_grid.add_argument("--cols", type=int, default=0)
    p_grid.add_argument("--tile-width", type=int, default=448)

    p_audio = sub.add_parser("audio")
    p_audio.add_argument("--path", required=True)
    p_audio.add_argument("--out", required=True)
    p_audio.add_argument("--start", type=float, default=0.0)
    p_audio.add_argument("--end", type=float, default=-1.0)

    p_img = sub.add_parser("image")
    p_img.add_argument("--path", required=True)
    p_img.add_argument("--out", required=True)
    p_img.add_argument("--max-width", type=int, default=1024)

    args = parser.parse_args(argv)
    if args.cmd == "grid":
        return cmd_grid(args)
    if args.cmd == "audio":
        return cmd_audio(args)
    return cmd_image(args)


if __name__ == "__main__":
    sys.exit(main())
