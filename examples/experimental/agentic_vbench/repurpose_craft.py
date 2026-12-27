"""Programmatic source alignment, anti-shortcut gates, and acoustic craft audit for Repurpose edits."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

INDEX_VERSION = 2
_AUDIO_SR = 8000
_MEL_BANDS = 24
_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
        "not", "but", "you", "your", "they", "their", "them", "his", "her", "she", "its",
        "our", "out", "all", "can", "will", "just", "into", "about", "what", "when", "where",
        "who", "how", "why", "then", "than", "there", "here", "one", "two", "more", "some",
        "very", "like", "been", "had", "has", "did", "does", "would", "could", "should",
    }
)


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def probe_media_info(path: Path | str) -> dict[str, Any]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    streams = info.get("streams") or []
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    astreams = [s for s in streams if s.get("codec_type") == "audio"]
    w = int(vstreams[0].get("width") or 0) if vstreams else 0
    h = int(vstreams[0].get("height") or 0) if vstreams else 0
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return {"width": w, "height": h, "duration": dur, "has_audio": bool(astreams), "has_video": bool(vstreams)}


def _mel_filterbank(sr: int = _AUDIO_SR, n_fft: int = 1024, n_mels: int = _MEL_BANDS) -> np.ndarray:
    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(60.0), hz_to_mel(min(3800.0, sr / 2.0 - 50.0)), n_mels + 2)
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts], dtype=np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - lo) / max(1e-6, mid - lo)
        dn = (hi - freqs) / max(1e-6, hi - mid)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    return fb


_MEL_FB = _mel_filterbank()


def _decode_audio_mono(path: Path | str, sr: int = _AUDIO_SR) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def _audio_features_from_pcm(y: np.ndarray, sr: int = _AUDIO_SR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 10 Hz RMS dBFS, 10 Hz peak amplitude, and 2 Hz unit-normalized 24-band log-mel fingerprints."""
    hop10 = sr // 10
    n10 = len(y) // hop10
    if n10 == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros((0, _MEL_BANDS), dtype=np.float32)
    chunks10 = y[: n10 * hop10].reshape(n10, hop10)
    rms10 = np.sqrt(np.mean(chunks10 * chunks10, axis=1) + 1e-12)
    rms_db10 = (20.0 * np.log10(rms10 + 1e-9)).astype(np.float32)
    peak10 = np.max(np.abs(chunks10), axis=1).astype(np.float32)

    # 2 Hz (0.5 s hop) using 0.5 s blocks broken into 1024-sample STFT frames.
    hop2 = sr // 2
    n2 = len(y) // hop2
    fp = np.zeros((n2, _MEL_BANDS), dtype=np.float32)
    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float32)
    for idx in range(n2):
        seg = y[idx * hop2 : idx * hop2 + hop2]
        seg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if 20.0 * math.log10(seg_rms + 1e-9) < -48.0:
            continue
        # Average power across 6 overlapping 1024-sample frames inside the 0.5 s slice.
        starts = np.linspace(0, max(0, len(seg) - n_fft), 6, dtype=int)
        frames = np.stack([seg[s : s + n_fft] * win for s in starts], axis=0)
        power = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0)
        mel = np.log1p(_MEL_FB @ power)
        mel = mel - float(np.mean(mel))
        norm = float(np.linalg.norm(mel))
        if norm > 1e-6:
            fp[idx] = mel / norm
    return rms_db10, peak10, fp


def _decode_rgb_frames(path: Path | str, fps: float, w: int = 64, h: int = 36) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "4", "-i", str(path),
        "-vf", f"fps={fps},scale={w}:{h}:flags=fast_bilinear,format=rgb24",
        "-f", "rawvideo", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w, 3).copy()


def _active_crop_box(frames: np.ndarray) -> tuple[int, int, int, int]:
    """Detect persistent letterbox/pillarbox dark margins so 4:3/wide frames match cleanly."""
    if len(frames) == 0:
        return 0, 0, 0, 0
    _, h, w, _ = frames.shape
    idx = np.linspace(0, len(frames) - 1, min(30, len(frames)), dtype=int)
    p90 = np.percentile(frames[idx].max(axis=3), 90, axis=0)
    rows = np.where(p90.max(axis=1) > 14)[0]
    cols = np.where(p90.max(axis=0) > 14)[0]
    y0, y1 = (int(rows[0]), int(rows[-1]) + 1) if len(rows) >= h // 2 else (0, h)
    x0, x1 = (int(cols[0]), int(cols[-1]) + 1) if len(cols) >= w // 2 else (0, w)
    # Exclude bottom 20% of active frame height so burned-in captions never distort alignment.
    y1_nocap = y0 + max(8, int(round((y1 - y0) * 0.80)))
    return y0, y1_nocap, x0, x1


def _grid_descriptor(frames: np.ndarray, out_h: int = 6, out_w: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Build brightness-invariant ZNCC spatial + color descriptors (147 dims) and per-frame mean brightness."""
    n = len(frames)
    dim = out_h * out_w * 3 + 3
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32), np.zeros(0, dtype=np.float32)
    _, h, w, _ = frames.shape
    ys = np.linspace(0, h, out_h + 1, dtype=int)
    xs = np.linspace(0, w, out_w + 1, dtype=int)
    grid = np.zeros((n, out_h, out_w, 3), dtype=np.float32)
    for r in range(out_h):
        r0, r1 = ys[r], max(ys[r] + 1, ys[r + 1])
        for c in range(out_w):
            c0, c1 = xs[c], max(xs[c] + 1, xs[c + 1])
            grid[:, r, c, :] = frames[:, r0:r1, c0:c1, :].mean(axis=(1, 2))
    bright = grid.mean(axis=(1, 2, 3))
    flat = grid.reshape(n, -1) / 255.0
    spatial = flat - flat.mean(axis=1, keepdims=True)
    snorm = np.linalg.norm(spatial, axis=1, keepdims=True)
    spatial_unit = np.where(snorm > 1e-4, spatial / np.maximum(snorm, 1e-4), 0.0)
    rgb_mean = (grid.mean(axis=(1, 2)) / 255.0) - 0.5
    cnorm = np.linalg.norm(rgb_mean, axis=1, keepdims=True)
    color_unit = np.where(cnorm > 1e-4, rgb_mean / np.maximum(cnorm, 1e-4), 0.0)
    has_spatial = snorm > 0.05
    # Weight spatial ZNCC 0.90 (81% of dot) + global tint 0.436 (19%) so dark frames never collapse together.
    vec = np.concatenate(
        [
            np.where(has_spatial, 0.90 * spatial_unit, 0.0),
            np.where(has_spatial, 0.43589 * color_unit, color_unit),
        ],
        axis=1,
    )
    blank = (bright[:, None] < 8.0) & (~has_spatial)
    vec = np.where(blank, 0.0, vec)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    vec = np.where(norms > 1e-6, vec / np.maximum(norms, 1e-6), 0.0)
    return vec.astype(np.float32), bright.astype(np.float32)


def _cosine_scene_cuts(vis_full: np.ndarray, fps: float = 1.0) -> np.ndarray:
    if len(vis_full) < 3:
        return np.zeros(0, dtype=np.float32)
    vf = vis_full.astype(np.float32)
    cos_diff = 1.0 - np.sum(vf[1:] * vf[:-1], axis=1)
    med = float(np.median(cos_diff))
    mad = float(np.median(np.abs(cos_diff - med)))
    thresh = max(0.18, med + 3.5 * max(mad, 0.02))
    peaks = [i + 1 for i, d in enumerate(cos_diff) if d >= thresh and (i == 0 or d >= cos_diff[i - 1])]
    return np.array(peaks, dtype=np.float32) / float(fps)


def _detect_scene_cuts(frames: np.ndarray, fps: float) -> np.ndarray:
    if len(frames) < 3:
        return np.zeros(0, dtype=np.float32)
    f = frames.astype(np.float32) / 255.0
    diffs = np.mean(np.abs(f[1:] - f[:-1]), axis=(1, 2, 3))
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    thresh = max(0.16, med + 3.5 * max(mad, 0.015))
    peaks = [i + 1 for i, d in enumerate(diffs) if d >= thresh and (i == 0 or d >= diffs[i - 1])]
    return (np.array(peaks, dtype=np.float32) / float(fps))


def build_source_index(source_path: Path | str, cache_path: Path | None = None) -> dict[str, Any]:
    """Extract or load a compact aspect-invariant visual+audio index of a Repurpose source video."""
    if cache_path is not None and cache_path.is_file():
        data = np.load(cache_path)
        if int(data["version"]) == INDEX_VERSION:
            return {k: data[k] for k in data.files}

    info = probe_media_info(source_path)
    frames = _decode_rgb_frames(source_path, fps=1.0, w=64, h=36)
    y0, y1, x0, x1 = _active_crop_box(frames)
    active = frames[:, y0:y1, x0:x1, :] if len(frames) else frames
    vis_full, _ = _grid_descriptor(active, out_h=6, out_w=8)

    # Three horizontal 9:16-style windows (left/center/right) let vertical reframes match landscape sources.
    _, ah, aw, _ = active.shape if len(active) else (0, 1, 1, 3)
    crop_w = max(8, int(round(aw * 0.42)))
    starts = [0, max(0, (aw - crop_w) // 2), max(0, aw - crop_w)]
    crops = []
    for sx in starts:
        desc, _ = _grid_descriptor(active[:, :, sx : sx + crop_w, :], out_h=6, out_w=8)
        crops.append(desc)
    vis_crops = np.stack(crops, axis=0) if crops else np.zeros((3, 0, 147), dtype=np.float32)
    scene_cuts = np.unique(np.concatenate([_detect_scene_cuts(frames, fps=1.0), _cosine_scene_cuts(vis_full, fps=1.0)])).astype(
        np.float32
    )

    if info["has_audio"]:
        pcm = _decode_audio_mono(source_path, sr=_AUDIO_SR)
        rms_db10, _, aud_fp = _audio_features_from_pcm(pcm, sr=_AUDIO_SR)
    else:
        rms_db10 = np.zeros(0, dtype=np.float32)
        aud_fp = np.zeros((0, _MEL_BANDS), dtype=np.float32)

    out = {
        "version": np.int32(INDEX_VERSION),
        "duration": np.float32(info["duration"]),
        "width": np.int32(info["width"]),
        "height": np.int32(info["height"]),
        "has_audio": np.int8(1 if info["has_audio"] else 0),
        "vis_full": vis_full.astype(np.float16),
        "vis_crops": vis_crops.astype(np.float16),
        "scene_cuts": scene_cuts.astype(np.float32),
        "rms_db10": rms_db10.astype(np.float16),
        "aud_fp": aud_fp.astype(np.float16),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(cache_path)
    return out


def align_repurpose_to_source(repurpose_path: Path | str, source_index: dict[str, Any]) -> dict[str, Any]:
    """Recover the edit decision list (EDL) via vectorized 2 Hz Viterbi DP over visual+audio similarity."""
    rep_info = probe_media_info(repurpose_path)
    is_vertical = rep_info["height"] > rep_info["width"] > 0
    rep_frames = _decode_rgb_frames(repurpose_path, fps=2.0, w=64, h=36)
    y0, y1, x0, x1 = _active_crop_box(rep_frames)
    rep_active = rep_frames[:, y0:y1, x0:x1, :] if len(rep_frames) else rep_frames
    rep_vis, rep_bright = _grid_descriptor(rep_active, out_h=6, out_w=8)
    # Detect static dark/title-card frames by low RGB spatial variance.
    rep_std = rep_active.astype(np.float32).std(axis=(1, 2, 3)) if len(rep_active) else np.zeros(0, dtype=np.float32)

    if rep_info["has_audio"]:
        rep_pcm = _decode_audio_mono(repurpose_path, sr=_AUDIO_SR)
        rep_rms10, rep_peak10, rep_aud = _audio_features_from_pcm(rep_pcm, sr=_AUDIO_SR)
    else:
        rep_rms10 = np.zeros(0, dtype=np.float32)
        rep_peak10 = np.zeros(0, dtype=np.float32)
        rep_aud = np.zeros((0, _MEL_BANDS), dtype=np.float32)

    src_vis_1hz = source_index["vis_full"].astype(np.float32)
    src_crops_1hz = source_index["vis_crops"].astype(np.float32)
    src_aud_2hz = source_index["aud_fp"].astype(np.float32)
    n_rep = len(rep_vis)
    m_src = max(len(src_vis_1hz) * 2, len(src_aud_2hz))
    if n_rep == 0 or m_src == 0:
        return {
            "rep_info": rep_info,
            "edl": [],
            "step_src_t": [],
            "step_aud_sim": [],
            "rep_rms10": rep_rms10,
            "rep_peak10": rep_peak10,
            "rep_aud": rep_aud,
        }

    # Visual similarity matrix at 2 Hz by repeating 1 Hz source descriptors.
    if is_vertical and len(src_crops_1hz) == 3:
        v_sims = [rep_vis @ src_crops_1hz[c].T for c in range(3)]
        v_1hz = np.maximum(np.maximum(v_sims[0], v_sims[1]), v_sims[2])
    else:
        v_1hz = rep_vis @ src_vis_1hz.T
    v_2hz = np.repeat(v_1hz, 2, axis=1)
    if v_2hz.shape[1] < m_src:
        v_2hz = np.pad(v_2hz, ((0, 0), (0, m_src - v_2hz.shape[1])), mode="edge")
    v_2hz = v_2hz[:, :m_src]

    # Audio similarity matrix at 2 Hz (zeros where audio absent or silent).
    a_2hz = np.zeros((n_rep, m_src), dtype=np.float32)
    if len(rep_aud) > 0 and len(src_aud_2hz) > 0:
        nr = min(n_rep, len(rep_aud))
        ms = min(m_src, len(src_aud_2hz))
        a_2hz[:nr, :ms] = rep_aud[:nr] @ src_aud_2hz[:ms].T

    # Mask static title/end cards and blank frames so they land in NO_SOURCE instead of matching random dark shots.
    dark_frac = np.mean(rep_frames.max(axis=3) < 25, axis=(1, 2)) if len(rep_frames) else np.zeros(0, dtype=np.float32)
    mot = np.zeros(n_rep, dtype=np.float32)
    if n_rep >= 2:
        rf = rep_frames.astype(np.float32)
        d_prev = np.mean(np.abs(rf[1:] - rf[:-1]), axis=(1, 2, 3))
        mot[1:] = d_prev
        mot[0] = d_prev[0]
        if n_rep >= 3:
            mot[1:-1] = np.minimum(d_prev[:-1], d_prev[1:])
    rep_has_sig = np.zeros(n_rep, dtype=bool)
    if len(rep_aud) > 0:
        nr_sig = min(n_rep, len(rep_aud))
        rep_has_sig[:nr_sig] = np.linalg.norm(rep_aud[:nr_sig], axis=1) > 0.1
    out_dur_est = n_rep * 0.5
    t_steps = np.arange(n_rep, dtype=np.float32) * 0.5
    near_edge = (t_steps < 4.0) | (t_steps >= max(0.0, out_dur_est - 4.5))
    static_card = near_edge & (mot < 1.2) & ((dark_frac >= 0.72) | (~rep_has_sig))
    dark_card = ((rep_bright < 14.0) & (rep_std < 18.0)) | static_card
    v_pos = np.maximum(0.0, v_2hz)
    v_pos[dark_card] = 0.0
    a_pos = np.maximum(0.0, a_2hz)
    a_pos[static_card] = 0.0

    has_both_audio = bool(rep_info["has_audio"] and int(source_index["has_audio"]) and len(rep_aud) > 0 and len(src_aud_2hz) > 0)
    if has_both_audio:
        emit = np.where(rep_has_sig[:, None], 0.68 * v_pos + 0.32 * a_pos, v_pos)
    else:
        emit = v_pos
    emit[static_card] = 0.0

    # Append NO_SOURCE state as column m_src.
    no_src_score = 0.36
    dp = np.full(m_src + 1, -1e9, dtype=np.float32)
    back = np.zeros((n_rep, m_src + 1), dtype=np.int32)
    dp[:m_src] = emit[0]
    dp[m_src] = no_src_score

    jump_pen = 0.90
    drift_pen = 0.12
    for k in range(1, n_rep):
        best_idx = int(np.argmax(dp))
        best_val = float(dp[best_idx])

        # Default transition: cut/jump from best previous state.
        nxt = np.full(m_src + 1, best_val - jump_pen, dtype=np.float32)
        b = np.full(m_src + 1, best_idx, dtype=np.int32)

        # Continuous playback: m-1 -> m (free).
        cont = dp[: m_src - 1]
        better = cont > nxt[1:m_src]
        nxt[1:m_src] = np.where(better, cont, nxt[1:m_src])
        b[1:m_src] = np.where(better, np.arange(m_src - 1, dtype=np.int32), b[1:m_src])

        # Slight speed/rounding drift: m -> m and m-2 -> m.
        stay = dp[:m_src] - drift_pen
        better_s = stay > nxt[:m_src]
        nxt[:m_src] = np.where(better_s, stay, nxt[:m_src])
        b[:m_src] = np.where(better_s, np.arange(m_src, dtype=np.int32), b[:m_src])

        if m_src > 2:
            skip = dp[: m_src - 2] - drift_pen
            better_k = skip > nxt[2:m_src]
            nxt[2:m_src] = np.where(better_k, skip, nxt[2:m_src])
            b[2:m_src] = np.where(better_k, np.arange(m_src - 2, dtype=np.int32), b[2:m_src])

        # Staying in NO_SOURCE is free.
        if dp[m_src] > nxt[m_src]:
            nxt[m_src] = dp[m_src]
            b[m_src] = m_src

        nxt[:m_src] += emit[k]
        nxt[m_src] += no_src_score
        dp = nxt
        back[k] = b

    path = np.zeros(n_rep, dtype=np.int32)
    path[-1] = int(np.argmax(dp))
    for k in range(n_rep - 2, -1, -1):
        path[k] = back[k + 1, path[k + 1]]

    # Group contiguous runs into EDL clips.
    raw_clips: list[dict[str, Any]] = []
    cur_start: int | None = None
    for k in range(n_rep):
        m = int(path[k])
        if m == m_src:
            if cur_start is not None:
                raw_clips.append(_clip_dict(cur_start, k, path, v_2hz, a_2hz))
                cur_start = None
            continue
        if cur_start is None:
            cur_start = k
            continue
        prev_m = int(path[k - 1])
        if not (0 <= m - prev_m <= 2):
            raw_clips.append(_clip_dict(cur_start, k, path, v_2hz, a_2hz))
            cur_start = k
    if cur_start is not None:
        raw_clips.append(_clip_dict(cur_start, n_rep, path, v_2hz, a_2hz))

    # Merge tiny brief dips (< 1.5 s) that resume on the exact same source timeline.
    merged: list[dict[str, Any]] = []
    for clip in raw_clips:
        if clip["out_dur"] < 1.0:
            continue
        if merged:
            prev = merged[-1]
            dt_out = clip["out_start"] - prev["out_end"]
            dt_src = clip["src_start"] - prev["src_end"]
            if dt_out <= 1.5 and abs(dt_src - dt_out) <= 1.5:
                tot = prev["out_dur"] + clip["out_dur"]
                prev["vis_sim"] = round((prev["vis_sim"] * prev["out_dur"] + clip["vis_sim"] * clip["out_dur"]) / tot, 3)
                prev["aud_sim"] = round((prev["aud_sim"] * prev["out_dur"] + clip["aud_sim"] * clip["out_dur"]) / tot, 3)
                prev["out_end"] = clip["out_end"]
                prev["src_end"] = clip["src_end"]
                prev["out_dur"] = round(prev["out_end"] - prev["out_start"], 2)
                continue
        merged.append(clip)

    step_src_t = [None if int(path[k]) == m_src else round(int(path[k]) * 0.5, 2) for k in range(n_rep)]
    step_aud_sim = [0.0 if int(path[k]) == m_src else float(a_2hz[k, int(path[k])]) for k in range(n_rep)]
    return {
        "rep_info": rep_info,
        "edl": merged,
        "step_src_t": step_src_t,
        "step_aud_sim": step_aud_sim,
        "rep_rms10": rep_rms10,
        "rep_peak10": rep_peak10,
        "rep_aud": rep_aud,
    }


def _clip_dict(k0: int, k1: int, path: np.ndarray, v_2hz: np.ndarray, a_2hz: np.ndarray) -> dict[str, Any]:
    idxs = np.arange(k0, k1)
    ms = path[k0:k1]
    return {
        "out_start": round(k0 * 0.5, 2),
        "out_end": round(k1 * 0.5, 2),
        "out_dur": round((k1 - k0) * 0.5, 2),
        "src_start": round(int(ms[0]) * 0.5, 2),
        "src_end": round((int(ms[-1]) + 1) * 0.5, 2),
        "vis_sim": round(float(np.mean(v_2hz[idxs, ms])), 3),
        "aud_sim": round(float(np.mean(a_2hz[idxs, ms])), 3),
    }


def infer_narrator_expected(rubric: dict[str, Any]) -> bool:
    """Infer from rubric.json whether the brief expects a fresh narrator voiceover (36/36 verified)."""
    for it in rubric.get("items") or []:
        iid = str(it.get("id") or "").upper()
        crit = str(it.get("criterion") or "").lower()
        w = int(it.get("weight") or 0)
        if w > 0:
            if any(
                k in iid
                for k in (
                    "NARRATOR-PRESENT",
                    "NARRATOR-PERSISTS",
                    "NARRATOR-CONTINUOUS",
                    "NARRATOR-CONSISTENT",
                    "VO-PRESENT",
                    "VO-CRAFT",
                    "VOICE-MOOD",
                    "VO-ORIGINAL",
                )
            ):
                return True
            if iid in ("F-10", "S-01") and (
                "consistent narrator" in crit or "voice-over" in crit or "narration (voice-over)" in crit
            ):
                return True
        if w <= -15 and iid == "S-NO-NARRATOR" and "contains no non-source narrator" in crit:
            return True
    return False


def _tokenize(text: str) -> list[str]:
    out: list[str] = []
    for w in re.findall(r"[^\W_]+", text.lower()):
        if len(w) >= 3 or (len(w) >= 2 and any(ord(ch) > 127 for ch in w)):
            out.append(w)
    return out


def _word_matches_set(word: str, vocab: set[str]) -> bool:
    if word in vocab:
        return True
    if len(word) >= 5:
        pref = word[:4]
        for cand in vocab:
            if len(cand) >= 5 and cand.startswith(pref) and abs(len(cand) - len(word)) <= 2:
                return True
    return False


def _segment_env_corr(
    t0: float,
    t1: float,
    rep_rms10: np.ndarray,
    src_rms10: np.ndarray,
    step_src_t: list[float | None],
) -> float | None:
    if len(rep_rms10) == 0 or len(src_rms10) == 0:
        return None
    i0 = max(0, int(round(t0 * 10)))
    i1 = min(len(rep_rms10), int(round(t1 * 10)))
    r_vals: list[float] = []
    s_vals: list[float] = []
    for i in range(i0, i1):
        k = i // 5
        if k >= len(step_src_t) or step_src_t[k] is None:
            continue
        j = int(round((float(step_src_t[k]) + (i % 5) * 0.1) * 10))
        if 0 <= j < len(src_rms10):
            r_vals.append(float(rep_rms10[i]))
            s_vals.append(float(src_rms10[j]))
    if len(r_vals) < 10:
        return None
    ra = np.array(r_vals, dtype=np.float32)
    sa = np.array(s_vals, dtype=np.float32)
    if float(np.std(ra)) < 1.2 or float(np.std(sa)) < 1.2:
        return None
    return float(np.corrcoef(ra, sa)[0, 1])


def _classify_speech_segments(
    repurpose_segments: list[dict[str, Any]],
    source_segments: list[dict[str, Any]],
    step_src_t: list[float | None],
    step_aud_sim: list[float],
    rep_rms10: np.ndarray | None = None,
    src_rms10: np.ndarray | None = None,
) -> dict[str, Any]:
    r10 = rep_rms10 if rep_rms10 is not None else np.zeros(0, dtype=np.float32)
    s10 = src_rms10 if src_rms10 is not None else np.zeros(0, dtype=np.float32)

    tagged: list[dict[str, Any]] = []
    source_speech_sec = 0.0
    novel_speech_sec = 0.0
    total_content_words = 0
    novel_content_words = 0

    for seg in repurpose_segments:
        t0 = float(seg.get("start") or 0.0)
        t1 = float(seg.get("end") or t0)
        dur = max(0.0, t1 - t0)
        text = str(seg.get("text") or "").strip()
        words = _tokenize(text)
        cwords = [w for w in words if w not in _STOP_WORDS]

        k0 = max(0, int(t0 * 2))
        k1 = min(len(step_aud_sim), max(k0 + 1, int(math.ceil(t1 * 2))))
        aud_sim = float(np.mean(step_aud_sim[k0:k1])) if k1 > k0 else 0.0
        env_corr = _segment_env_corr(t0, t1, r10, s10, step_src_t)

        # Match only against union of per-step ±8 s local windows (never spanning across distant cuts).
        local_src_times = sorted(step_src_t[k] for k in range(k0, min(k1, len(step_src_t))) if step_src_t[k] is not None)
        local_vocab: set[str] = set()
        if local_src_times:
            windows: list[list[float]] = []
            for st in local_src_times:
                w0, w1 = st - 8.0, st + 8.0
                if windows and w0 <= windows[-1][1]:
                    windows[-1][1] = max(windows[-1][1], w1)
                else:
                    windows.append([w0, w1])
            for ss in source_segments:
                ss0, ss1 = float(ss.get("start") or 0.0), float(ss.get("end") or 0.0)
                if any(ss1 >= w0 and ss0 <= w1 for w0, w1 in windows):
                    local_vocab.update(_tokenize(str(ss.get("text") or "")))

        matched = sum(1 for w in cwords if _word_matches_set(w, local_vocab))
        n_cw = len(cwords)
        overlap = (matched / n_cw) if n_cw > 0 else (1.0 if aud_sim >= 0.55 else 0.0)
        total_content_words += n_cw

        pure_source_audio = (
            aud_sim >= 0.90
            or (aud_sim >= 0.84 and (env_corr is None or env_corr >= 0.45))
            or (env_corr is not None and env_corr >= 0.72 and aud_sim >= 0.60)
        )
        if overlap >= 0.45 or pure_source_audio:
            kind = "SOURCE"
            source_speech_sec += dur
        elif (
            n_cw >= 2
            and overlap < 0.30
            and (aud_sim < 0.82 or (env_corr is not None and env_corr < 0.45))
        ) or (n_cw >= 1 and overlap == 0.0 and aud_sim < 0.50):
            kind = "NOVEL/TTS"
            novel_speech_sec += dur
            novel_content_words += n_cw - matched
        elif n_cw < 2 or (aud_sim >= 0.70 and overlap >= 0.25):
            kind = "SOURCE"
            source_speech_sec += dur
        else:
            kind = "MIXED"
            source_speech_sec += 0.5 * dur
            novel_speech_sec += 0.5 * dur
            novel_content_words += max(0, (n_cw - matched) // 2)

        tagged.append(
            {
                "start": round(t0, 2),
                "end": round(t1, 2),
                "kind": kind,
                "aud_sim": round(aud_sim, 2),
                "env_corr": round(env_corr, 2) if env_corr is not None else None,
                "src_overlap": round(overlap, 2),
                "text": text,
            }
        )

    novel_word_frac = (novel_content_words / total_content_words) if total_content_words > 0 else 0.0
    return {
        "tagged_segments": tagged,
        "source_speech_sec": round(source_speech_sec, 2),
        "novel_speech_sec": round(novel_speech_sec, 2),
        "total_content_words": total_content_words,
        "novel_word_count": novel_content_words,
        "novel_word_frac": round(novel_word_frac, 3),
    }


def _has_rms_pause_dip(rms_db10: np.ndarray, t: float, win_s: float = 0.35) -> bool:
    if len(rms_db10) == 0:
        return False
    center = int(round(t * 10))
    lo = max(0, center - int(round(win_s * 10)))
    hi = min(len(rms_db10), center + int(round(win_s * 10)) + 1)
    ctx_lo = max(0, center - 20)
    ctx_hi = min(len(rms_db10), center + 21)
    if hi <= lo or ctx_hi <= ctx_lo:
        return False
    local_min = float(np.min(rms_db10[lo:hi]))
    ctx_med = float(np.median(rms_db10[ctx_lo:ctx_hi]))
    return local_min < -38.0 or (ctx_med - local_min) >= 9.0


def _check_speech_boundary(src_t: float, source_segments: list[dict[str, Any]], src_rms10: np.ndarray) -> str:
    """Return 'no_speech', 'clean_speech', or 'mid_sentence_chop' for a source cut timestamp."""
    covering = [
        s for s in source_segments
        if float(s.get("start") or 0.0) - 0.35 <= src_t <= float(s.get("end") or 0.0) + 0.35
    ]
    if not covering:
        return "no_speech"
    for seg in covering:
        s0, s1 = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
        if abs(src_t - s0) <= 0.45 or abs(src_t - s1) <= 0.45:
            return "clean_speech"
        words = seg.get("words") or []
        if words:
            for idx, w in enumerate(words):
                ws, we = float(w.get("start") or 0.0), float(w.get("end") or 0.0)
                if ws + 0.08 < src_t < we - 0.08:
                    return "mid_sentence_chop"
                if idx + 1 < len(words):
                    nxt_s = float(words[idx + 1].get("start") or we)
                    if we - 0.15 <= src_t <= nxt_s + 0.15:
                        wtxt = str(w.get("word") or "").strip()
                        if wtxt.endswith((".", "?", "!", ";", ":")) or (nxt_s - we) >= 0.22:
                            return "clean_speech"
                        return "clean_speech" if _has_rms_pause_dip(src_rms10, src_t) else "mid_sentence_chop"
        if s0 + 0.45 < src_t < s1 - 0.45:
            return "clean_speech" if _has_rms_pause_dip(src_rms10, src_t) else "mid_sentence_chop"
    return "clean_speech"


def _has_audio_cliff(rep_rms10: np.ndarray, rep_aud: np.ndarray, out_t: float) -> bool:
    if len(rep_rms10) < 6:
        return False
    c = int(round(out_t * 10))
    if c < 1 or c >= len(rep_rms10) - 1:
        return False
    pre = rep_rms10[max(0, c - 4) : c]
    post = rep_rms10[c + 1 : min(len(rep_rms10), c + 4)]
    seam = rep_rms10[max(0, c - 1) : min(len(rep_rms10), c + 2)]
    if len(pre) == 0 or len(post) == 0 or len(seam) == 0:
        return False
    r_pre, r_post = float(np.mean(pre)), float(np.mean(post))
    seam_min = float(np.min(seam))
    if seam_min < -38.0 or (r_pre < -34.0 and r_post < -34.0):
        return False
    if abs(r_pre - r_post) >= 10.0:
        return True
    k = int(round(out_t * 2))
    if 1 <= k < len(rep_aud):
        sim = float(np.dot(rep_aud[k - 1], rep_aud[k]))
        if sim < 0.35 and r_pre > -28.0 and r_post > -28.0:
            return True
    return False


def audit_repurpose_craft(
    repurpose_path: Path | str,
    source_path: Path | str,
    repurpose_segments: list[dict[str, Any]],
    source_segments: list[dict[str, Any]],
    rubric: dict[str, Any],
    *,
    source_index_path: Path | None = None,
) -> dict[str, Any]:
    """Compute source-aligned EDL, all four anti-shortcut/craft gates, and compact audit text for Kimi."""
    src_idx = build_source_index(source_path, cache_path=source_index_path)
    aligned = align_repurpose_to_source(repurpose_path, src_idx)
    rep_info = aligned["rep_info"]
    edl = aligned["edl"]
    rep_rms10 = aligned["rep_rms10"]
    rep_peak10 = aligned["rep_peak10"]
    rep_aud = aligned["rep_aud"]
    src_rms10 = src_idx["rms_db10"].astype(np.float32)
    src_scene_cuts = np.unique(
        np.concatenate(
            [src_idx["scene_cuts"].astype(np.float32), _cosine_scene_cuts(src_idx["vis_full"], fps=1.0)]
        )
    )
    src_dur = float(src_idx["duration"])
    out_dur = float(rep_info["duration"])
    content_dur = sum(c["out_dur"] for c in edl)
    narrator_expected = infer_narrator_expected(rubric)

    speech = _classify_speech_segments(
        repurpose_segments,
        source_segments,
        aligned["step_src_t"],
        aligned["step_aud_sim"],
        rep_rms10=rep_rms10,
        src_rms10=src_rms10,
    )
    flags: list[str] = []

    # --- Gate 1: Uniform-interval mechanical slicing & lazy single-span dump ---
    dump_mult = 1.0
    if src_dur >= 2.0 * max(1.0, out_dur) and edl and content_dur > 0:
        max_clip_frac = max(c["out_dur"] for c in edl) / content_dur
        if max_clip_frac >= 0.85:
            dump_mult = 0.40
            flags.append("lazy_single_span")
    else:
        max_clip_frac = (max(c["out_dur"] for c in edl) / content_dur) if (edl and content_dur > 0) else 0.0

    def _score_uniform_seq(seq: list[dict[str, Any]], *, robust: bool) -> tuple[float, float, float, float, float]:
        if len(seq) < 4:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        durs = np.array([c["out_dur"] for c in seq], dtype=np.float32)
        starts = np.array([c["src_start"] for c in seq], dtype=np.float32)
        l_cv = float(np.std(durs) / max(1e-6, np.mean(durs)))
        if robust and len(durs) >= 5:
            d_med = float(np.median(durs))
            d_mad = float(np.median(np.abs(durs - d_med)))
            l_cv = min(l_cv, 1.4826 * d_mad / max(1e-6, d_med))
        jumps = np.diff(starts)
        mono_frac = float(np.mean(jumps > 0)) if len(jumps) else 0.0
        span = float((max(c["src_end"] for c in seq) - min(c["src_start"] for c in seq)) / max(1.0, src_dur))
        if mono_frac < 0.85:
            return l_cv, 0.0, 0.0, span, 0.0
        pos_j = jumps[jumps > 0]
        s_cv = float(np.std(pos_j) / max(1e-6, np.mean(pos_j))) if len(pos_j) >= 2 else 0.0
        if robust and len(pos_j) >= 4:
            j_med = float(np.median(pos_j))
            j_mad = float(np.median(np.abs(pos_j - j_med)))
            s_cv = min(s_cv, 1.4826 * j_mad / max(1e-6, j_med))
        idx_arr = np.arange(len(starts), dtype=np.float32)
        r2 = 0.0
        if np.std(starts) > 1e-6:
            corr = float(np.corrcoef(idx_arr, starts)[0, 1])
            r2 = corr * corr
        if robust and (len(seq) < 5 or r2 < 0.990 or span < 0.65):
            return l_cv, s_cv, r2, span, 0.0
        u_len = _clamp((0.28 - l_cv) / 0.22)
        u_space = max(
            _clamp((0.35 - s_cv) / 0.28),
            _clamp((r2 - 0.985) / 0.014) * _clamp((0.45 - s_cv) / 0.35),
        )
        span_w = _clamp((span - 0.45) / 0.25)
        u = u_len * u_space * span_w
        if u_len >= 0.85 and len(seq) >= 6 and mono_frac >= 0.99 and span >= 0.65:
            u = max(u, 0.55 * u_len)
        return l_cv, s_cv, r2, span, u

    len_cv, spacing_cv, src_r2, src_span_frac, uniformity = _score_uniform_seq(edl, robust=False)
    if len(edl) >= 5 and content_dur > 0:
        # Longest strictly increasing source-start subsequence tolerates 1-2 noisy/title-card clips.
        n_c = len(edl)
        dp_len = [1] * n_c
        dp_prev = [-1] * n_c
        for i in range(n_c):
            for j in range(i):
                if edl[j]["src_start"] < edl[i]["src_start"] and dp_len[j] + 1 > dp_len[i]:
                    dp_len[i] = dp_len[j] + 1
                    dp_prev[i] = j
        end_i = max(range(n_c), key=lambda idx: dp_len[idx])
        lis: list[dict[str, Any]] = []
        while end_i != -1:
            lis.append(edl[end_i])
            end_i = dp_prev[end_i]
        lis.reverse()
        if len(lis) >= 5 and sum(c["out_dur"] for c in lis) >= 0.65 * content_dur:
            r_lcv, r_scv, r_r2, r_span, r_u = _score_uniform_seq(lis, robust=True)
            if r_u > uniformity:
                len_cv, spacing_cv, src_r2, src_span_frac, uniformity = r_lcv, r_scv, r_r2, r_span, r_u

    uniform_mult = 1.0 - 0.55 * uniformity
    if uniformity >= 0.35:
        flags.append("uniform_slicing")
    gate_uniform_slicing = round(min(dump_mult, uniform_mult), 4)

    # --- Gate 2: Cut-boundary alignment (mid-sentence chops, visual scene cuts, audio cliffs) ---
    splice_notes: list[dict[str, Any]] = []
    speech_boundaries = 0
    mid_speech_chops = 0
    total_boundaries = 0
    aligned_boundaries = 0
    audio_cliffs = 0
    n_splices = max(0, len(edl) - 1)
    for i in range(n_splices):
        left, right = edl[i], edl[i + 1]
        out_t = left["out_end"]
        cliff = _has_audio_cliff(rep_rms10, rep_aud, out_t)
        if cliff:
            audio_cliffs += 1
        pair_status = []
        for side, src_t, clip in (("exit", left["src_end"], left), ("entry", right["src_start"], right)):
            total_boundaries += 1
            src_aud_audible = (not narrator_expected) or (clip["aud_sim"] >= 0.35)
            sp_status = _check_speech_boundary(src_t, source_segments, src_rms10) if src_aud_audible else "no_speech"
            near_scene = bool(
                src_t <= 1.2
                or abs(src_dur - src_t) <= 1.2
                or (len(src_scene_cuts) > 0 and float(np.min(np.abs(src_scene_cuts - src_t))) <= 1.1)
            )
            if sp_status == "mid_sentence_chop":
                speech_boundaries += 1
                mid_speech_chops += 1
                pair_status.append(f"{side}=mid_sentence_chop")
            elif sp_status == "clean_speech":
                speech_boundaries += 1
                aligned_boundaries += 1
                pair_status.append(f"{side}=clean_speech")
            else:
                if near_scene or _has_rms_pause_dip(src_rms10, src_t):
                    aligned_boundaries += 1
                    pair_status.append(f"{side}=scene_or_pause")
                else:
                    pair_status.append(f"{side}=mid_shot")
        splice_notes.append({"out_t": out_t, "src_jump": f"{left['src_end']:.1f}->{right['src_start']:.1f}", "status": ",".join(pair_status), "audio_cliff": cliff})

    mid_speech_chop_rate = (mid_speech_chops / speech_boundaries) if speech_boundaries > 0 else 0.0
    boundary_align_rate = (aligned_boundaries / total_boundaries) if total_boundaries > 0 else 1.0
    audio_cliff_rate = (audio_cliffs / n_splices) if n_splices > 0 else 0.0

    src_cuts_per_min = len(src_scene_cuts) / max(src_dur / 60.0, 0.25)
    scene_richness = _clamp((src_cuts_per_min - 2.0) / 3.0)
    speech_pen = 0.45 * _clamp((mid_speech_chop_rate - 0.20) / 0.60) if speech_boundaries >= 2 else 0.0
    align_pen = 0.25 * scene_richness * _clamp((0.45 - boundary_align_rate) / 0.40) if total_boundaries >= 4 else 0.0
    cliff_pen = 0.15 * _clamp((audio_cliff_rate - 0.35) / 0.50) if n_splices >= 3 else 0.0
    gate_cut_boundaries = round(max(0.35, 1.0 - speech_pen - align_pen - cliff_pen), 4)
    if mid_speech_chop_rate >= 0.45 and speech_boundaries >= 2:
        flags.append("mid_sentence_chops")
    if scene_richness >= 0.40 and boundary_align_rate < 0.35 and total_boundaries >= 4:
        flags.append("unaligned_cuts")

    # --- Gate 3: Audio-policy compliance (unrequested TTS ban vs narrator coverage) ---
    body_aud_sims = [c["aud_sim"] for c in edl for _ in range(max(1, int(round(c["out_dur"]))))]
    mean_body_aud_sim = float(np.mean(body_aud_sims)) if body_aud_sims else 0.0
    gate_audio_policy = 1.0
    if not narrator_expected:
        if speech["novel_word_count"] >= 12 and (speech["novel_word_frac"] >= 0.25 or speech["novel_speech_sec"] >= 6.0):
            tts_pen = min(0.75, 0.35 + 0.40 * _clamp(speech["novel_word_frac"] / 0.50))
            gate_audio_policy *= 1.0 - tts_pen
            flags.append("unrequested_novel_vo")
        if int(src_idx["has_audio"]) and rep_info["has_audio"] and content_dur >= 10.0 and mean_body_aud_sim < 0.28:
            gate_audio_policy *= max(0.35, mean_body_aud_sim / 0.28)
            flags.append("source_audio_replaced")
    else:
        narr_frac = speech["novel_speech_sec"] / max(1.0, content_dur or out_dur)
        if out_dur >= 100.0 and narr_frac < 0.25:
            gate_audio_policy *= max(0.55, 0.55 + 0.45 * (narr_frac / 0.25))
            flags.append("insufficient_narrator_coverage")
        elif out_dur < 100.0 and speech["novel_speech_sec"] < 12.0:
            gate_audio_policy *= max(0.60, 0.60 + 0.40 * (speech["novel_speech_sec"] / 12.0))
            flags.append("insufficient_narrator_coverage")
    gate_audio_policy = round(max(0.20, gate_audio_policy), 4)

    # --- Gate 4: Acoustic & prosody floor ---
    gate_audio_craft = 1.0
    clip_frac = 0.0
    dropout_count = 0
    mean_rms_db = -99.0
    p10_db = -99.0
    p90_db = -99.0
    abrupt_end = False
    if not rep_info["has_audio"] or len(rep_rms10) == 0:
        gate_audio_craft = 0.30
        flags.append("missing_audio")
    else:
        active_rms10 = np.maximum(rep_rms10, -70.0)
        mean_rms_db = float(np.mean(active_rms10))
        p10_db = float(np.percentile(active_rms10, 10))
        p90_db = float(np.percentile(active_rms10, 90))
        clip_frac = float(np.mean(rep_peak10 >= 0.995))
        if clip_frac > 0.18:
            gate_audio_craft -= min(0.20, 0.20 * _clamp((clip_frac - 0.18) / 0.30))
            flags.append("audio_clipping")
        src_p90_db = float(np.percentile(np.maximum(src_rms10, -70.0), 90)) if len(src_rms10) else -18.0
        if p90_db < -48.0 or (p90_db < -38.0 and p90_db < src_p90_db - 14.0):
            gate_audio_craft -= 0.35
            flags.append("inaudible_audio")
        # Count introduced dead-air dropouts >= 1.5 s where the aligned source was audible (> -36 dBFS).
        step_src_t = aligned["step_src_t"]
        run_len = 0
        for idx in range(len(rep_rms10)):
            t_s = idx / 10.0
            is_intro_drop = False
            if 2.0 <= t_s <= max(2.0, out_dur - 4.0) and rep_rms10[idx] < -52.0:
                k = idx // 5
                st = step_src_t[k] if k < len(step_src_t) else None
                if st is None or len(src_rms10) == 0:
                    is_intro_drop = True
                else:
                    j = int(round((st + (idx % 5) * 0.1) * 10))
                    is_intro_drop = (0 <= j < len(src_rms10)) and (float(src_rms10[j]) > -36.0)
            if is_intro_drop:
                run_len += 1
            else:
                if run_len >= 15:
                    dropout_count += 1
                run_len = 0
        if run_len >= 15:
            dropout_count += 1
        if dropout_count >= 3:
            gate_audio_craft -= 0.15
            flags.append("audio_dropouts")
        if repurpose_segments:
            last_seg = repurpose_segments[-1]
            last_txt = str(last_seg.get("text") or "").strip()
            tail_rms = float(np.mean(rep_rms10[-2:])) if len(rep_rms10) >= 2 else -99.0
            if (out_dur - float(last_seg.get("end") or 0.0)) <= 0.15 and last_txt and not last_txt.endswith((".", "?", "!")) and tail_rms > -24.0:
                abrupt_end = True
                gate_audio_craft -= 0.10
                flags.append("abrupt_midword_end")
    gate_audio_craft = round(max(0.25, gate_audio_craft), 4)

    gate_multiplier = round(_clamp(gate_uniform_slicing * gate_cut_boundaries * gate_audio_policy * gate_audio_craft, 0.05, 1.0), 4)

    edl_lines = [
        f"  clip {i + 1}: out {c['out_start']:.1f}-{c['out_end']:.1f}s ({c['out_dur']:.1f}s) <- src {c['src_start']:.1f}-{c['src_end']:.1f}s (vis={c['vis_sim']:.2f}, aud={c['aud_sim']:.2f})"
        for i, c in enumerate(edl[:20])
    ]
    splice_lines = [
        f"  splice out={s['out_t']:.1f}s (src {s['src_jump']}): {s['status']}" + (" [AUDIO_CLIFF]" if s["audio_cliff"] else "")
        for s in splice_notes[:20]
    ]
    audit_text = (
        "# Programmatic Edit, Source-Alignment & Audio Craft Audit\n"
        f"- Source duration: {src_dur:.1f}s | Output duration: {out_dur:.1f}s | Matched clips: {len(edl)} (content body {content_dur:.1f}s)\n"
        f"- Uniform-slicing check: len_cv={len_cv:.2f}, spacing_cv={spacing_cv:.2f}, src_r2={src_r2:.3f}, span={src_span_frac:.2f}, uniformity={uniformity:.2f}, max_single_clip={max_clip_frac:.2f}\n"
        f"- Cut-boundary check: mid_sentence_chops={mid_speech_chops}/{speech_boundaries} ({100 * mid_speech_chop_rate:.0f}%), clean_aligned={aligned_boundaries}/{total_boundaries} ({100 * boundary_align_rate:.0f}%), audio_cliffs={audio_cliffs}/{n_splices}\n"
        f"- Audio-policy check: narrator_expected={narrator_expected} | source_speech={speech['source_speech_sec']:.1f}s | novel_tts_speech={speech['novel_speech_sec']:.1f}s ({speech['novel_word_count']} novel words, {100 * speech['novel_word_frac']:.0f}%) | mean_source_audio_corr={mean_body_aud_sim:.2f}\n"
        f"- Acoustic craft: rms_mean={mean_rms_db:.1f}dBFS (p10={p10_db:.1f}, p90={p90_db:.1f}, dyn={p90_db - p10_db:.1f}dB), clip_frac={clip_frac:.3f}, dropouts={dropout_count}, abrupt_end={abrupt_end}\n"
        f"- Active anti-shortcut flags: {flags or ['none']}\n"
        "- Recovered Edit Decision List (EDL):\n" + ("\n".join(edl_lines) if edl_lines else "  (no matched source clips)") + "\n"
        "- Internal Splice Boundaries:\n" + ("\n".join(splice_lines) if splice_lines else "  (no internal splices)")
    )

    return {
        "source_duration_s": round(src_dur, 2),
        "output_duration_s": round(out_dur, 2),
        "content_duration_s": round(content_dur, 2),
        "narrator_expected": narrator_expected,
        "edl": edl,
        "splices": splice_notes,
        "speech_summary": {k: v for k, v in speech.items() if k != "tagged_segments"},
        "tagged_segments": speech["tagged_segments"],
        "metrics": {
            "clip_count": len(edl),
            "max_clip_frac": round(max_clip_frac, 3),
            "len_cv": round(len_cv, 3),
            "spacing_cv": round(spacing_cv, 3),
            "src_r2": round(src_r2, 4),
            "src_span_frac": round(src_span_frac, 3),
            "uniformity": round(uniformity, 3),
            "speech_boundaries": speech_boundaries,
            "mid_speech_chops": mid_speech_chops,
            "mid_speech_chop_rate": round(mid_speech_chop_rate, 3),
            "boundary_align_rate": round(boundary_align_rate, 3),
            "audio_cliff_rate": round(audio_cliff_rate, 3),
            "mean_body_aud_sim": round(mean_body_aud_sim, 3),
            "rms_mean_db": round(mean_rms_db, 2),
            "dynamic_range_db": round(p90_db - p10_db, 2),
            "clip_frac": round(clip_frac, 4),
            "dropout_count": dropout_count,
            "abrupt_end": abrupt_end,
        },
        "gates": {
            "uniform_slicing": gate_uniform_slicing,
            "cut_boundaries": gate_cut_boundaries,
            "audio_policy": gate_audio_policy,
            "audio_craft": gate_audio_craft,
        },
        "gate_multiplier": gate_multiplier,
        "flags": flags,
        "audit_text": audit_text,
    }
