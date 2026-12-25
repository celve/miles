"""Unit tests for Version 2 AgenticVBench plumbing: 10x clip renumbering, Kimi K3.1 judge, Whisper CLI/server."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import kimi_judge
import renumber
import transcribe_cli
import whisper_server


def test_clip_renumbering_generates_10_unique_non_identity_bijections_and_remaps_files(tmp_path: Path):
    perms = renumber.generate_clip_permutations("agentic-vbench-assembly-task1", 12, n_variants=10, seed=4438)
    assert len(perms) == 10
    identity = {str(i): str(i) for i in range(1, 13)}
    tuples = [tuple(p[str(i)] for i in range(1, 13)) for p in perms]
    assert len(set(tuples)) == 10
    assert all(p != identity for p in perms)

    mats = tmp_path / "materials"
    mats.mkdir()
    for i in range(1, 13):
        (mats / f"{i}.mp4").write_bytes(f"clip-{i}".encode())

    perm = perms[0]
    cmd = renumber.apply_clip_perm_shell_cmd(perm, materials_dir=str(mats))
    subprocess.run(cmd, shell=True, check=True)
    for old, new in perm.items():
        assert (mats / f"{new}.mp4").read_bytes() == f"clip-{old}".encode()


def test_remap_judge_py_and_solve_sh_for_assembly_and_sequencing():
    perm = {"1": "3", "2": "1", "3": "4", "4": "2"}
    asm_judge = "CORRECT_PICKS = ['1.mp4', '4.mp4']\n"
    seq_judge = "CORRECT_ORDER = ['4', '2', '1', '3']\n"
    solve_asm = "CORRECT = ['1.mp4', '4.mp4']\n"
    solve_seq = "CORRECT = ['4', '2', '1', '3']\n"

    assert renumber.remap_judge_py(asm_judge, "assembly", perm) == "CORRECT_PICKS = ['3.mp4', '2.mp4']\n"
    assert renumber.remap_judge_py(seq_judge, "sequencing", perm) == "CORRECT_ORDER = ['2', '1', '3', '4']\n"
    assert renumber.remap_solve_sh(solve_asm, perm) == "CORRECT = ['3.mp4', '2.mp4']\n"
    assert renumber.remap_solve_sh(solve_seq, perm) == "CORRECT = ['2', '1', '3', '4']\n"


def test_kimi_judge_scoring_rules_narrative_essential_ears_null_and_serious_faults():
    needs = {
        ("comedy-knead", "A-EARS"): "ears",
        ("comedy-knead", "A-WORDS"): "words",
        ("comedy-knead", "A-LEVELS"): "levels",
    }
    rubric_items = [
        {"id": "F-01", "pillar": 0, "weight": 2, "criterion": "Duration 60s"},
        {"id": "V-01", "pillar": 1, "weight": 4, "judge": "opus-vision", "criterion": "Visual ok"},
        {"id": "A-EARS", "pillar": 3, "weight": 10, "judge": "gemini-audio", "criterion": "Warm voice"},
        {"id": "A-WORDS", "pillar": 3, "weight": 4, "judge": "gemini-audio", "criterion": "Phrase spoken"},
        {"id": "A-LEVELS", "pillar": 3, "weight": -15, "judge": "gemini-audio", "criterion": "Long dead air"},
        {"id": "N-01", "pillar": 2, "weight": -45, "judge": "opus-vision", "criterion": "Central turn lands"},
        {"id": "V-BAD", "pillar": 4, "weight": -30, "judge": "opus-vision", "criterion": "Watermarked footage"},
    ]
    p0 = {"F-01": {"pass": True, "score": 2, "max": 2, "why": "60.0s"}}

    # Case 1: N-01 passes (narrative_essential fixed -> NO fault), A-WORDS is null ("I can't tell" -> 0 credit, stays in denom), A-EARS excluded.
    verdicts_ok = {
        "V-01": {"verdict": True, "why": "ok"},
        "A-WORDS": {"verdict": None, "why": "unsure"},
        "A-LEVELS": {"verdict": False, "why": "clean"},
        "N-01": {"verdict": True, "why": "turn present"},
        "V-BAD": {"verdict": False, "why": "no watermark"},
    }
    res = kimi_judge.compute_repurpose_score("comedy-knead", rubric_items, p0, verdicts_ok, needs)
    assert res["ceiling"] == 10  # 2 (F-01) + 4 (V-01) + 4 (A-WORDS); A-EARS (10) excluded
    assert res["raw_points"] == 6.0  # 2 + 4 + 0 (null)
    assert res["serious_fault_count"] == 0
    assert res["skipped_ears"] == 1
    assert res["cannot_tell"] == 1
    assert res["reward"] == pytest.approx(0.6)

    # Case 2: N-01 fails (key moment missing -> 1 fault) AND V-BAD fires (2nd fault) -> quartered!
    verdicts_faults = {**verdicts_ok, "N-01": {"verdict": False, "why": "missing"}, "V-BAD": {"verdict": True, "why": "bad"}}
    res2 = kimi_judge.compute_repurpose_score("comedy-knead", rubric_items, p0, verdicts_faults, needs)
    assert res2["serious_fault_count"] == 2
    assert res2["penalty_factor"] == pytest.approx(0.25)
    assert res2["reward"] == pytest.approx(0.15)


def test_kimi_judge_grouped_prompt_retries_missing_item_and_raises_on_persistent_missing():
    needs = {}
    rubric = {
        "items": [
            {"id": "F-01", "pillar": 0, "weight": 2, "criterion": "60s"},
            {"id": "V-01", "pillar": 1, "weight": 4, "judge": "opus-vision", "criterion": "Shot A"},
            {"id": "V-02", "pillar": 1, "weight": 4, "judge": "opus-vision", "criterion": "Shot B"},
        ]
    }
    prep = {
        "p0": {"items": {"F-01": {"pass": True, "score": 2, "max": 2, "why": "ok"}}},
        "evidence": {"1": [{"type": "text", "text": "ev"}]},
    }

    calls = []

    class _FakeClient:
        model = "kimi-test"

        def complete(self, *, content, **kwargs):
            calls.append(content[-1]["text"])
            if len(calls) == 1:
                return {"text": '{"0": {"pass": true, "why": "ok"}}', "seconds": 0.1, "errors": [], "usage": {}}
            return {"text": '{"0": {"pass": false, "why": "nope"}}', "seconds": 0.1, "errors": [], "usage": {}}

    out = kimi_judge.grade_repurpose_from_prep(task_id="boxing", rubric=rubric, prep=prep, client=_FakeClient(), needs_map=needs)
    assert len(calls) == 2
    assert out["reward"] == pytest.approx(0.6)
    assert "Some items say that something is absent. If it is absent, the item passes." in calls[0]

    class _BrokenClient:
        model = "kimi-test"

        def complete(self, *, content, **kwargs):
            return {"text": "not json", "seconds": 0.1, "errors": [], "usage": {}}

    with pytest.raises(kimi_judge.KimiJudgeInfraError):
        kimi_judge.grade_repurpose_from_prep(task_id="boxing", rubric=rubric, prep=prep, client=_BrokenClient(), needs_map=needs)


def test_kimi_audio_items_packaged_counts():
    needs = kimi_judge.load_audio_item_needs()
    assert len(needs) == 315
    assert sum(v == "ears" for v in needs.values()) == 194
    assert sum(v == "words" for v in needs.values()) == 94
    assert sum(v == "levels" for v in needs.values()) == 27
    assert len(kimi_judge.NARRATIVE_ESSENTIAL_FIXES) == 5


def test_kimi_rate_limiter_paces_starts(monkeypatch):
    clock = [100.0]
    sleeps: list[float] = []

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        clock[0] += dt

    monkeypatch.setattr(kimi_judge.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(kimi_judge.time, "sleep", fake_sleep)

    client = kimi_judge.RateLimitedKimiClient(api_key="dummy", rpm=60.0)
    for _ in range(3):
        client._pace()
    assert sleeps == [pytest.approx(1.0), pytest.approx(1.0)]


def test_whisper_server_and_transcribe_cli_cache_hit(tmp_path: Path, monkeypatch, capsys):
    media = tmp_path / "source.mp4"
    media.write_bytes(b"fake-video-bytes-for-hash-lookup")
    sha = hashlib.sha256(media.read_bytes()).hexdigest()

    cache = whisper_server.TranscriptCache(tmp_path / "cache")
    cache.put(sha, {"language": "en", "segments": [{"start": 1.2, "end": 3.4, "text": "Hello world", "language": "en"}]})

    class _StubEngine:
        backend = "stub"
        calls = 0

        def transcribe_path(self, path: Path):
            self.calls += 1
            return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "live"}]}

    engine = _StubEngine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), whisper_server.make_handler(cache, engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        monkeypatch.setattr(transcribe_cli, "BRIDGE_URL", url)
        rc = transcribe_cli.main([str(media)])
        captured = capsys.readouterr().out
        assert rc == 0
        assert "# language: en" in captured
        assert "[1.2-3.4] Hello world" in captured
        assert engine.calls == 0

        res = whisper_server.lookup_cached_sha(url, sha)
        assert res is not None and res["hit"] is True
    finally:
        server.shutdown()


def test_repurpose_template_resolution_and_timeout_cap(tmp_path: Path, monkeypatch):
    pytest.importorskip("harbor")
    import agent_function
    import verifier

    monkeypatch.setenv("VBENCH_MAX_CONCURRENT_UPLOADS", "16")
    assert verifier._upload_slot_count() == 16
    monkeypatch.delenv("VBENCH_MAX_CONCURRENT_UPLOADS", raising=False)
    assert verifier._upload_slot_count() == 32

    settings = agent_function.Settings(
        cache_dir=tmp_path,
        template_id="shared-tpl",
        max_turns=45,
        max_images=16,
        vision_enabled=True,
        image_role="tool",
        verifier_timeout_sec=1800,
        whisper_url="http://127.0.0.1:26400",
        kimi_url="http://127.0.0.1:26410",
        template_map={"comedy-knead": "rep-comedy-knead"},
    )
    assert agent_function.resolve_template_id({"instance_id": "comedy-knead"}, settings) == "rep-comedy-knead"
    assert agent_function.resolve_template_id({"instance_id": "agentic-vbench-assembly-task1__v0", "base_task_id": "agentic-vbench-assembly-task1"}, settings) == "shared-tpl"

    valid, reason = verifier._validate_repurpose_mp4(tmp_path / "missing.mp4")
    assert not valid and "missing" in reason

    tasks_dir = tmp_path / "tasks"
    (tasks_dir / "comedy-knead" / "tests").mkdir(parents=True)
    (tasks_dir / "comedy-knead" / "instruction.md").write_text("brief\n")
    (tasks_dir / "comedy-knead" / "task.toml").write_text('version = "1.0"\n')
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tasks_dir))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    monkeypatch.setenv("AGENT_TIMEOUT", "3600")
    cfg = agent_function.build_trial_config(
        {"instance_id": "comedy-knead", "family": "repurpose", "agent_name": "claude-code", "source_sha256": "a" * 64},
        "http://127.0.0.1:30100/sessions/s1/v1",
        {},
        settings,
    )
    assert cfg.environment.kwargs["prebuilt_template_id"] == "rep-comedy-knead"
    assert cfg.agent.override_timeout_sec == 1800.0
    assert cfg.verifier.kwargs["family"] == "repurpose"
    assert cfg.verifier.kwargs["source_sha256"] == "a" * 64
    assert cfg.verifier.kwargs["whisper_url"] == "http://127.0.0.1:26400"
    assert cfg.verifier.kwargs["kimi_url"] == "http://127.0.0.1:26410"
