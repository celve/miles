#!/usr/bin/env python3
"""Run offline Repurpose Pillar 0 checks and build Kimi evidence sets inside a no-network verifier sandbox."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import repurpose_craft  # noqa: E402


def _probe_media(path: str) -> tuple[bool, float]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    has_audio = any(s.get("codec_type") == "audio" for s in (info.get("streams") or []))
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return has_audio, dur


def _load_sound_ffmpeg(path: str, sr: int = 16000, mono: bool = True):
    has_audio, _ = _probe_media(path)
    if not has_audio:
        return np.zeros(0, dtype=np.float32), sr
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1" if mono else "2", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32), sr


def _to_openai_blocks(blocks: list[dict]) -> list[dict]:
    out = []
    for block in blocks:
        if block.get("type") == "image":
            out.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{block['source']['data']}"}})
        else:
            out.append({"type": "text", "text": block["text"]})
    return out


def _sound_notes(judge, path: str) -> str:
    has_audio, _ = _probe_media(path)
    try:
        cuts = [round(t, 1) for t in judge.scene_cut_times(path)]
    except Exception:
        cuts = []
    if not has_audio:
        return (
            "# Audio stream\nMISSING (video-only MP4, no audio stream)\n"
            "# Loudness of each second, dBFS\n[]\n"
            "# Silent stretches of 0.4 s or more\nall (no audio stream)\n"
            "# Loudness of the last 2 s, each tenth\n[]\n"
            f"# Picture cuts, seconds\n{cuts}"
        )
    y, sr = _load_sound_ffmpeg(path, sr=16000, mono=True)
    if len(y) == 0:
        return (
            "# Audio stream\nEMPTY (0 decoded audio samples)\n"
            "# Loudness of each second, dBFS\n[]\n"
            "# Silent stretches of 0.4 s or more\nall\n"
            "# Loudness of the last 2 s, each tenth\n[]\n"
            f"# Picture cuts, seconds\n{cuts}"
        )
    level = 20 * np.log10(np.array([np.sqrt(np.mean(y[i : i + sr] ** 2)) for i in range(0, max(1, len(y) - sr // 2), sr)]) + 1e-9)
    fine = 20 * np.log10(np.array([np.sqrt(np.mean(y[i : i + 1600] ** 2)) for i in range(0, len(y), 1600)]) + 1e-9)
    quiet = fine < -50
    spans: list[str] = []
    start: int | None = None
    for idx, is_quiet in enumerate([*quiet, False]):
        if is_quiet and start is None:
            start = idx
        elif not is_quiet and start is not None:
            if idx - start >= 4:
                spans.append(f"{start / 10:.1f}-{idx / 10:.1f}")
            start = None
    return (
        f"# Loudness of each second, dBFS\n{[int(round(v)) for v in level]}\n"
        f"# Silent stretches of 0.4 s or more\n{spans or 'none'}\n"
        f"# Loudness of the last 2 s, each tenth\n{[int(round(v)) for v in fine[-20:]]}\n"
        f"# Picture cuts, seconds\n{cuts}"
    )


def main() -> int:
    repurpose_path = sys.argv[1]
    source_path = sys.argv[2]
    tests_dir = Path(sys.argv[3])
    out_path = Path(sys.argv[4])
    source_index_arg = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    if source_index_arg is None and (tests_dir / "source_index.npz").is_file():
        source_index_arg = tests_dir / "source_index.npz"

    stub = types.ModuleType("anthropic")
    stub.APIError = type("APIError", (Exception,), {})
    stub.Anthropic = object
    sys.modules["anthropic"] = stub

    os.environ["CUTBENCH_CONFIG"] = str(tests_dir / "config.yaml")
    os.environ["CUTBENCH_REPURPOSE_ONLY"] = "1"

    spec = importlib.util.spec_from_file_location("vbench_repurpose_judge", tests_dir / "judge.py")
    assert spec is not None and spec.loader is not None
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)

    repurpose_segments = json.loads((tests_dir / "repurpose_segments.json").read_text(encoding="utf-8"))
    source_segments = json.loads((tests_dir / "source_segments.json").read_text(encoding="utf-8"))

    rep_resolved = str(Path(repurpose_path).resolve())
    src_resolved = str(Path(source_path).resolve())

    def _whisper_from_host(path: str):
        resolved = str(Path(path).resolve())
        if resolved == src_resolved:
            return source_segments
        if resolved == rep_resolved:
            return repurpose_segments
        return repurpose_segments

    judge.whisper_segments = _whisper_from_host
    judge.librosa.load = _load_sound_ffmpeg
    orig_audio_features = judge.audio_features

    def _safe_audio_features(path: str, segments: list[dict]) -> dict:
        has_audio, dur = _probe_media(path)
        if not has_audio:
            return {
                "audio_present": False,
                "duration_s": round(dur, 2),
                "pitch_stdev_cents": 0.0,
                "loudness_db_mean": -99.0,
                "loudness_db_p10": -99.0,
                "loudness_db_p90": -99.0,
                "vo_loudness_db_mean": -99.0,
                "non_vo_gap_loudness_db_mean": -99.0,
                "onsets_head": [],
                "vo_total_duration_s": 0.0,
            }
        return orig_audio_features(path, segments)

    judge.audio_features = _safe_audio_features
    judge.RUBRIC, judge.TASK_CONTEXT = judge.load_rubric_and_context(tests_dir)

    p0 = judge.score_pillar_0(repurpose_path, source_path)
    p1 = judge.build_pillar_1_evidence(repurpose_path, source_path)
    p2 = judge.build_pillar_2_evidence(repurpose_path, repurpose_segments)
    p3 = judge.build_pillar_3_evidence(repurpose_path, repurpose_segments)

    craft_audit = repurpose_craft.audit_repurpose_craft(
        repurpose_path,
        source_path,
        repurpose_segments,
        source_segments,
        judge.RUBRIC,
        source_index_path=source_index_arg,
    )
    tagged_words = "\n".join(
        f"[{s['start']:.1f}-{s['end']:.1f}s] [{s['kind']}, src_aud={s['aud_sim']:.2f}] {s['text']}"
        for s in craft_audit["tagged_segments"]
    )
    audit_block = {
        "type": "text",
        "text": (
            "\n"
            + craft_audit["audit_text"]
            + "\n# Timed transcript with source-audio attribution\n"
            + (tagged_words or "(no speech found)")
        ),
    }
    p2 = [p2[0], audit_block, *p2[1:]]

    sound = [
        {
            "type": "text",
            "text": (
                f"# Timed transcript with source-audio attribution (Whisper + source alignment)\n"
                f"{tagged_words or '(no speech found)'}\n"
                f"{_sound_notes(judge, repurpose_path)}\n\n"
                f"{craft_audit['audit_text']}"
            ),
        }
    ] + p3[1:]

    payload = {
        "p0": p0,
        "craft_audit": craft_audit,
        "evidence": {
            "1": _to_openai_blocks(p1),
            "2": _to_openai_blocks(p2),
            "3": _to_openai_blocks(p3),
            "sound": _to_openai_blocks(sound),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "p0_total": p0["pillar_total"],
                "p0_max": p0["pillar_max"],
                "gate_multiplier": craft_audit["gate_multiplier"],
                "flags": craft_audit["flags"],
                "images": {k: sum(b["type"] == "image_url" for b in v) for k, v in payload["evidence"].items()},
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
