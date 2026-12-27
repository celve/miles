"""Regression and end-to-end tests for hardened Repurpose judging and LIN-4565 harness fixes."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import kimi_judge


def test_hardened_score_penalizes_blind_uniform_edit_and_keeps_legacy_fallback():
    rubric_items = [
        {"id": "F-01", "pillar": 0, "weight": 2, "criterion": "Duration 135s"},
        {"id": "V-01", "pillar": 1, "weight": 20, "judge": "opus-vision", "criterion": "Rick visible"},
        {"id": "V-02", "pillar": 1, "weight": 24, "judge": "opus-vision", "criterion": "Ilsa visible"},
        {"id": "S-NO-ADDED-VO", "pillar": 3, "weight": 3, "judge": "gemini-audio", "criterion": "No third-party narrator voice"},
    ]
    p0 = {"F-01": {"pass": True, "score": 2, "max": 2, "why": "ok"}}
    needs = {("film-casablanca-warner-4k-trailer", "S-NO-ADDED-VO"): "ears"}
    verdicts_legacy = {
        "V-01": {"verdict": True, "why": "ok"},
        "V-02": {"verdict": True, "why": "ok"},
    }
    legacy = kimi_judge.compute_repurpose_score(
        "film-casablanca-warner-4k-trailer", rubric_items, p0, verdicts_legacy, needs
    )
    assert legacy["reward"] == pytest.approx(1.0)

    craft_audit = {
        "gate_multiplier": 0.24,
        "gates": {
            "uniform_slicing": 0.45,
            "cut_boundaries": 0.53,
            "audio_policy": 1.0,
            "audio_craft": 1.0,
        },
        "flags": ["uniform_slicing", "mid_sentence_chops"],
    }
    verdicts_hardened = {
        **verdicts_legacy,
        "S-NO-ADDED-VO": {"verdict": True, "why": "novel_word_count=0"},
        "CRAFT-EDITING": {"verdict": False, "why": "8 equal slices at uniform intervals"},
        "CRAFT-AV-SYNC": {"verdict": False, "why": "arbitrary cuts ignore dialogue"},
        "CRAFT-SHORTCUT-FAULT": {"verdict": True, "why": "mechanical uniform slicing"},
    }
    hardened = kimi_judge.compute_repurpose_score(
        "film-casablanca-warner-4k-trailer",
        rubric_items,
        p0,
        verdicts_hardened,
        needs,
        craft_audit=craft_audit,
        hardened=True,
    )
    assert hardened["skipped_ears"] == 0
    assert hardened["restored_ears"] == 1
    assert hardened["serious_fault_count"] == 1
    assert hardened["gate_multiplier"] == pytest.approx(0.24)
    assert hardened["reward"] < 0.20


def test_effective_needs_restores_audit_observable_ears_and_keeps_timbre_excluded():
    needs = kimi_judge.load_audio_item_needs()
    mlk_muted = {"id": "S-MLK-VOICE-MUTED", "pillar": 3, "weight": -60, "judge": "gemini-audio", "criterion": "Dr. King's recorded voice is audible for less than half"}
    mlk_applause = {"id": "S-APPLAUSE-OR-AMENS", "pillar": 3, "weight": 1, "judge": "gemini-audio", "criterion": "Audience response (applause, audible amens) is preserved"}
    knead_craft = {"id": "S-02", "pillar": 3, "weight": 5, "judge": "gemini-audio", "criterion": "S-VO-CRAFT The voice-over sounds like a person reading for cinema, not a machine reading a script."}
    casablanca_vo = {"id": "S-NO-ADDED-VO", "pillar": 3, "weight": 3, "judge": "gemini-audio", "criterion": "No third-party narrator voice"}
    tim_narr = {"id": "S-NARRATOR-PRESENT", "pillar": 3, "weight": 3, "judge": "gemini-audio", "criterion": "A consistent narrator voice (a single speaker, identifiable timbre) carries >=50%"}

    assert kimi_judge.item_effective_needs("talk-mlk-i-have-a-dream", mlk_muted, needs, use_craft_audit=True) == "audit"
    assert kimi_judge.item_effective_needs("talk-mlk-i-have-a-dream", mlk_applause, needs, use_craft_audit=True) == "ears"
    assert kimi_judge.item_effective_needs("comedy-knead", knead_craft, needs, use_craft_audit=True) == "ears"
    assert kimi_judge.item_effective_needs("film-casablanca-warner-4k-trailer", casablanca_vo, needs, use_craft_audit=True) == "audit"
    assert kimi_judge.item_effective_needs("talk-tim-urban-procrastinator-ted", tim_narr, needs, use_craft_audit=True) == "audit"
    assert kimi_judge.item_effective_needs("talk-mlk-i-have-a-dream", mlk_muted, needs, use_craft_audit=False) == "ears"


def test_repurpose_craft_real_ffmpeg_alignment_and_anti_shortcut_gates(tmp_path: Path):
    import repurpose_craft as rc

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe required")

    # Build a 60s source video with 10 distinct 6s scenes (moving stripe + unique color/chirped audio, 0.6s quiet gaps at every 6s boundary).
    colors = ["red", "blue", "green", "yellow", "magenta", "cyan", "orange", "purple", "white", "gray"]
    freqs = [220, 330, 440, 550, 660, 770, 880, 990, 1100, 1320]
    seg_files = []
    source_segments = []
    for i, (col, freq) in enumerate(zip(colors, freqs)):
        p = tmp_path / f"src_{i}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={col}:s=320x180:r=24:d=6",
                "-f", "lavfi", "-i", f"aevalsrc='0.4*sin(2*PI*({freq}+40*t)*t)':s=16000:d=6",
                "-vf", "drawbox=x='mod(t*50,280)':y=20:w=40:h=140:color=black@0.8:t=fill",
                "-af", "volume='if(lt(t,0.3)+gt(t,5.7),0.001,1.0)':eval=frame",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(p),
            ],
            check=True,
        )
        seg_files.append(p)
        source_segments.append(
            {"start": i * 6.0 + 0.3, "end": i * 6.0 + 5.7, "text": f"Scene {i} alpha beta gamma delta epsilon sentence."}
        )
    concat_txt = tmp_path / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files) + "\n")
    src_mp4 = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(src_mp4)],
        check=True,
    )

    def render_clips(name: str, spans: list[tuple[float, float]], replace_audio_freq: int | None = None) -> Path:
        out = tmp_path / f"{name}.mp4"
        inputs: list[str] = []
        chain = ""
        for idx, (a, b) in enumerate(spans):
            inputs += ["-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i", str(src_mp4)]
            chain += f"[{idx}:v]fps=24,format=yuv420p[v{idx}];[{idx}:a]aresample=16000[a{idx}];"
        chain += "".join(f"[v{i}][a{i}]" for i in range(len(spans))) + f"concat=n={len(spans)}:v=1:a=1[v][a]"
        if replace_audio_freq is not None:
            total = sum(b - a for a, b in spans)
            raw = tmp_path / f"{name}_raw.mp4"
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", chain, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(raw)], check=True)
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw), "-f", "lavfi", "-i", f"sine=frequency={replace_audio_freq}:sample_rate=16000:duration={total:.2f}", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(out)],
                check=True,
            )
            return out
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", chain, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(out)], check=True)
        return out

    idx_path = tmp_path / "source_index.npz"
    rc.build_source_index(src_mp4, cache_path=idx_path)
    assert idx_path.is_file()

    rubric_source_audio = {"items": [{"id": "S-NO-ADDED-VO", "pillar": 3, "weight": 3, "criterion": "No added narrator voice"}]}

    careful_spans = [(0.0, 6.0), (12.0, 24.0), (36.0, 42.0), (54.0, 60.0)]
    careful_mp4 = render_clips("careful", careful_spans)
    careful_segs = [
        {"start": 0.3, "end": 5.7, "text": "Scene 0 alpha beta gamma delta epsilon sentence."},
        {"start": 6.3, "end": 11.7, "text": "Scene 2 alpha beta gamma delta epsilon sentence."},
        {"start": 12.3, "end": 17.7, "text": "Scene 3 alpha beta gamma delta epsilon sentence."},
        {"start": 18.3, "end": 23.7, "text": "Scene 6 alpha beta gamma delta epsilon sentence."},
        {"start": 24.3, "end": 29.7, "text": "Scene 9 alpha beta gamma delta epsilon sentence."},
    ]
    a_careful = rc.audit_repurpose_craft(careful_mp4, src_mp4, careful_segs, source_segments, rubric_source_audio, source_index_path=idx_path)
    assert len(a_careful["edl"]) == 4
    assert abs(a_careful["edl"][1]["src_start"] - 12.0) <= 1.0
    assert a_careful["gates"]["uniform_slicing"] >= 0.95
    assert a_careful["gates"]["cut_boundaries"] >= 0.90
    assert a_careful["gates"]["audio_policy"] >= 0.95
    assert a_careful["gate_multiplier"] >= 0.88

    blind_starts = [2.4 + i * 9.8 for i in range(6)]
    blind_spans = [(s, s + 4.5) for s in blind_starts]
    blind_mp4 = render_clips("blind_uniform", blind_spans)
    blind_segs = [{"start": i * 4.5 + 0.1, "end": (i + 1) * 4.5 - 0.1, "text": "alpha beta gamma delta"} for i in range(6)]
    a_blind = rc.audit_repurpose_craft(blind_mp4, src_mp4, blind_segs, source_segments, rubric_source_audio, source_index_path=idx_path)
    assert a_blind["gates"]["uniform_slicing"] <= 0.55
    assert a_blind["gates"]["cut_boundaries"] <= 0.65
    assert a_blind["gate_multiplier"] <= 0.35

    jitter_spans = [(2.2, 5.2), (14.5, 20.1), (26.4, 29.8), (38.3, 44.5), (50.2, 55.4)]
    jitter_mp4 = render_clips("blind_jittered", jitter_spans)
    a_jitter = rc.audit_repurpose_craft(jitter_mp4, src_mp4, blind_segs[:5], source_segments, rubric_source_audio, source_index_path=idx_path)
    assert a_jitter["gates"]["cut_boundaries"] <= 0.65
    assert a_jitter["gate_multiplier"] < a_careful["gate_multiplier"] - 0.25

    open_mp4 = render_clips("blind_opening", [(0.0, 28.0)])
    a_open = rc.audit_repurpose_craft(open_mp4, src_mp4, careful_segs[:4], source_segments, rubric_source_audio, source_index_path=idx_path)
    assert "lazy_single_span" in a_open["flags"]
    assert a_open["gates"]["uniform_slicing"] <= 0.45

    tts_mp4 = render_clips("blind_tts", careful_spans, replace_audio_freq=180)
    tts_segs = [
        {"start": 0.5, "end": 14.0, "text": "This newly synthesized narrator summarizes completely invented keywords and plots never spoken anywhere in the original film."},
        {"start": 15.0, "end": 28.0, "text": "Another synthetic narrator paragraph parroting the client brief over replaced audio tracks."},
    ]
    a_tts = rc.audit_repurpose_craft(tts_mp4, src_mp4, tts_segs, source_segments, rubric_source_audio, source_index_path=idx_path)
    assert "unrequested_novel_vo" in a_tts["flags"]
    assert a_tts["gates"]["audio_policy"] <= 0.50


def test_speech_attribution_trusts_high_source_audio_similarity_over_whisper_hallucinations():
    import repurpose_craft as rc

    rep_segs = [
        {"start": 0.0, "end": 5.0, "text": "Ac yn pwyfnol ymwrogeniad amsermaethu retracti wneud."},
        {"start": 10.0, "end": 13.0, "text": "Fabricated narrator summarizing brief keywords over ducked audio."},
        {"start": 13.0, "end": 14.5, "text": "into a one-way street."},
        {"start": 15.0, "end": 19.0, "text": "If you are not prepared to be wrong you will never come up with anything original."},
    ]
    src_segs = [
        {"start": 100.0, "end": 105.0, "text": "Jack Harhoff in the red corner."},
        {"start": 900.0, "end": 905.0, "text": "If you are not prepared to be wrong you will never come up with anything original."},
    ]
    step_src_t = [100.0 + 0.5 * i for i in range(40)]
    step_aud_sim = [0.95] * 20 + [0.42] * 10 + [0.68] * 10
    res = rc._classify_speech_segments(rep_segs, src_segs, step_src_t, step_aud_sim)
    assert res["tagged_segments"][0]["kind"] == "SOURCE"
    assert res["tagged_segments"][1]["kind"] == "NOVEL/TTS"
    assert res["tagged_segments"][2]["kind"] == "NOVEL/TTS"
    assert res["tagged_segments"][3]["kind"] == "NOVEL/TTS"
    assert res["source_speech_sec"] == pytest.approx(5.0)
    assert res["novel_speech_sec"] == pytest.approx(8.5)


def test_audit_repurpose_craft_handles_truncated_audio_across_splice(monkeypatch: pytest.MonkeyPatch):
    import numpy as np
    import repurpose_craft as rc

    rng = np.random.default_rng(7)
    src_frames = rng.integers(20, 235, size=(60, 36, 64, 3), dtype=np.uint8)
    # 20 s output splices src 5-15 s then src 35-45 s, while audio stops at 9.8 s across the 10 s splice.
    rep_frames = np.concatenate(
        [np.repeat(src_frames[5:15], 2, axis=0), np.repeat(src_frames[35:45], 2, axis=0)], axis=0
    )
    t_src = np.arange(60 * 8000, dtype=np.float32) / 8000.0
    src_pcm = (0.25 * np.sin(2.0 * np.pi * (240.0 + 4.0 * t_src) * t_src)).astype(np.float32)
    rep_pcm = src_pcm[5 * 8000 : 5 * 8000 + int(9.8 * 8000)].copy()

    monkeypatch.setattr(
        rc,
        "probe_media_info",
        lambda p: {
            "width": 64,
            "height": 36,
            "duration": 20.0 if "rep" in str(p) else 60.0,
            "has_audio": True,
            "has_video": True,
        },
    )
    monkeypatch.setattr(rc, "_decode_rgb_frames", lambda p, fps, w=64, h=36: rep_frames if "rep" in str(p) else src_frames)
    monkeypatch.setattr(rc, "_decode_audio_mono", lambda p, sr=8000: rep_pcm if "rep" in str(p) else src_pcm)

    res = rc.audit_repurpose_craft("rep.mp4", "src.mp4", [], [], {"items": []})
    assert len(res["edl"]) == 2
    assert 0.05 <= res["gate_multiplier"] <= 1.0


def test_speech_attribution_uses_union_of_local_windows_across_distant_cuts():
    import repurpose_craft as rc

    rep_segs = [{"start": 0.0, "end": 3.0, "text": "Quantum zebra telescope completely invented middle words."}]
    src_segs = [
        {"start": 0.0, "end": 2.0, "text": "Opening scene greetings."},
        {"start": 500.0, "end": 504.0, "text": "Quantum zebra telescope completely invented middle words."},
        {"start": 1000.0, "end": 1002.0, "text": "Closing credits roll."},
    ]
    step_src_t = [0.0, 0.5, 1.0, 1000.0, 1000.5, 1001.0]
    step_aud_sim = [0.0] * 6
    res = rc._classify_speech_segments(rep_segs, src_segs, step_src_t, step_aud_sim)
    assert res["tagged_segments"][0]["kind"] == "NOVEL/TTS"
    assert res["tagged_segments"][0]["src_overlap"] == 0.0


def test_verifier_classifies_list_root_solution_json_as_malformed_policy_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("e2b")
    pytest.importorskip("harbor")
    import verifier
    from e2b.sandbox.commands.command_handle import CommandExitException

    mat_tar = tmp_path / "m.tar"
    with tarfile.open(mat_tar, "w"):
        pass
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "judge.py").write_text("# stub\n")
    (tests_dir / "test.sh").write_text("python3 /tests/judge.py\n")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "solution.json").write_text("[]")

    class _FakeFiles:
        async def write(self, path: str, data: bytes, **kwargs):
            return None

        async def read(self, path: str, format: str = "text"):
            raise FileNotFoundError("missing")

    class _FakeCommands:
        async def run(self, cmd: str, **kwargs):
            if cmd == "bash /tests/test.sh":
                raise CommandExitException(
                    stdout="", stderr="AttributeError: 'list' object has no attribute 'get'", exit_code=1, error=""
                )
            return SimpleNamespace(exit_code=0, stdout="VBENCH_BAKED_OK", stderr="")

    class _FakeSandbox:
        files = _FakeFiles()
        commands = _FakeCommands()

        async def kill(self):
            return True

    async def _fake_create(**kw):
        return _FakeSandbox()

    monkeypatch.setattr(verifier, "create_agentenv_sandbox", _fake_create)
    monkeypatch.setattr(verifier, "install_macos_system_dns", lambda: None)

    res = asyncio.run(
        verifier.grade_exported_output(
            task_id="agentic-vbench-sequencing-task4",
            exported_output_dir=out_dir,
            materials_tar_path=mat_tar,
            golden_dir=None,
            tests_dir=tests_dir,
            template_id="tpl",
            api_key="k",
        )
    )
    assert res["reward"] == 0.0 and res["gradeable"] is True
    assert res["policy_failure"] == "malformed_policy_output"
    assert res["policy_failure"] not in {"judge_crash", "judge_missing_reward"}


def test_vbench_rollout_scopes_kimi_counters_to_repurpose_only():
    pytest.importorskip("sglang")
    import vbench_rollout as vr

    seq_lost = SimpleNamespace(
        status="completed",
        tokens=[1],
        metadata={"instance_id": "seq-1", "base_task_id": "seq-1", "family": "sequencing", "lost_grader": True},
    )
    ev = vr.classify_episode(seq_lost)
    assert ev["family"] == "sequencing"
    assert ev["is_kimi_error"] is False
    assert vr.is_repurpose_kimi_outage(repurpose_finished=0, kimi_lost=0, total_lost=3, total_finished=10) is False
    assert vr.is_repurpose_kimi_outage(repurpose_finished=8, kimi_lost=1, total_lost=1, total_finished=24) is True
    assert vr.is_repurpose_kimi_outage(repurpose_finished=10, kimi_lost=2, total_lost=2, total_finished=40) is True
    assert vr.is_repurpose_kimi_outage(repurpose_finished=24, kimi_lost=1, total_lost=1, total_finished=64) is False
