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


def _load_sound_ffmpeg(path: str, sr: int = 16000, mono: bool = True):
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
    y, sr = _load_sound_ffmpeg(path, sr=16000, mono=True)
    if len(y) == 0:
        return "# Loudness of each second, dBFS\n[]\n# Silent stretches of 0.4 s or more\nall\n# Loudness of the last 2 s, each tenth\n[]\n# Picture cuts, seconds\n[]"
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
    try:
        cuts = [round(t, 1) for t in judge.scene_cut_times(path)]
    except Exception:
        cuts = []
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
    judge.RUBRIC, judge.TASK_CONTEXT = judge.load_rubric_and_context(tests_dir)

    p0 = judge.score_pillar_0(repurpose_path, source_path)
    p1 = judge.build_pillar_1_evidence(repurpose_path, source_path)
    p2 = judge.build_pillar_2_evidence(repurpose_path, repurpose_segments)
    p3 = judge.build_pillar_3_evidence(repurpose_path, repurpose_segments)

    words = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text'].strip()}" for s in repurpose_segments)
    sound = [
        {
            "type": "text",
            "text": f"# Timed transcript (Whisper)\n{words or '(no speech found)'}\n{_sound_notes(judge, repurpose_path)}",
        }
    ] + p3[1:]

    payload = {
        "p0": p0,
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
                "images": {k: sum(b["type"] == "image_url" for b in v) for k, v in payload["evidence"].items()},
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
