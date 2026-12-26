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
    assert cfg.agent_timeout_multiplier == 1.0
    assert cfg.verifier_timeout_multiplier == 1.0
    assert cfg.verifier.kwargs["family"] == "repurpose"
    assert cfg.verifier.kwargs["source_sha256"] == "a" * 64
    assert cfg.verifier.kwargs["whisper_url"] == "http://127.0.0.1:26400"
    assert cfg.verifier.kwargs["kimi_url"] == "http://127.0.0.1:26410"

    # Also verify non-Repurpose resolves to 3600s x 1.0 (never 7200s from Harbor's default 2x multiplier).
    (tasks_dir / "asm1" / "tests").mkdir(parents=True)
    (tasks_dir / "asm1" / "instruction.md").write_text("brief\n")
    (tasks_dir / "asm1" / "task.toml").write_text('version = "1.0"\n')
    (tmp_path / "materials_tar").mkdir(exist_ok=True)
    (tmp_path / "materials_tar" / "asm1.tar").write_bytes(b"tar")
    cfg_as = agent_function.build_trial_config(
        {"instance_id": "asm1", "family": "assembly", "agent_name": "claude-code"},
        "http://127.0.0.1:30100/sessions/s1/v1",
        {},
        settings,
    )
    assert cfg_as.agent.override_timeout_sec == 3600.0
    assert cfg_as.agent_timeout_multiplier == 1.0
    assert cfg_as.verifier_timeout_multiplier == 1.0


def test_launcher_emits_no_rollout_shuffle_and_vbench_rollout(monkeypatch):
    import shlex
    import run_qwen3_8_27b_agentic_vbench as launcher

    captured = {}
    backend = SimpleNamespace(execute_train=lambda **kw: captured.update(kw))
    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: backend)
    monkeypatch.setattr(launcher.launch_common, "preflight_task_dirs", lambda *a: None)
    monkeypatch.setattr(launcher, "_worker_env", lambda args: {})

    launcher.execute(launcher.ScriptArgs(mode="train", prompt_data="train.jsonl", rollout_shuffle=False, num_rollout=30))
    args = shlex.split(captured["train_args"])
    assert "--no-rollout-shuffle" in args
    assert "--rollout-shuffle" not in args
    assert args[args.index("--rollout-function-path") + 1] == "vbench_rollout.RolloutFn"


def test_infra_abort_pickle_and_agent_function_outer_error_preserves_trial_dir(tmp_path: Path, monkeypatch):
    import asyncio
    import pickle
    from miles.rollout.agentic.errors import InfraAbort

    err = InfraAbort("VerifierInfraError", "kimi failed", metadata={"trial_dir": "/tmp/t1", "is_kimi_error": True})
    restored = pickle.loads(pickle.dumps(err))
    assert restored.exit_status == "VerifierInfraError"
    assert restored.metadata == {"trial_dir": "/tmp/t1", "is_kimi_error": True}

    pytest.importorskip("harbor")
    import agent_function as af
    import harbor.trial.trial as trial_mod

    monkeypatch.setattr(af.haf, "_ensure_provider_key", lambda: None)
    monkeypatch.setattr(af, "build_trial_config", lambda *a, **kw: SimpleNamespace(agent=SimpleNamespace(override_timeout_sec=1800.0)))
    monkeypatch.setenv("VBENCH_CACHE_DIR", str(tmp_path))

    tdir = tmp_path / "trial_outer_err"
    (tdir / "verifier" / "exported_output").mkdir(parents=True)

    class _ErrorTrial:
        paths = SimpleNamespace(trial_dir=tdir, verifier_dir=tdir / "verifier")

        @classmethod
        async def create(cls, config):
            return cls()

        async def run(self):
            raise RuntimeError("harbor crashed")

    monkeypatch.setattr(trial_mod, "Trial", _ErrorTrial)
    with pytest.raises(InfraAbort) as raised:
        asyncio.run(af.run("http://127.0.0.1:30100/sessions/x", "p", metadata={"instance_id": "t1", "family": "repurpose"}))
    assert raised.value.exit_status == "TrialRunError"
    assert raised.value.metadata["trial_dir"] == str(tdir)
    assert raised.value.metadata["lost_grader"] is True


def test_aborted_output_preserves_session_id_and_trial_dir():
    from miles.rollout.generate_hub.agentic_tool_call import _aborted_output
    from miles.utils.types import Sample

    s = Sample(index=0, prompt="p", metadata={"instance_id": "t1"})
    out = _aborted_output(
        s,
        "VerifierInfraError",
        use_v2=True,
        session_id="sess-123",
        extra_metadata={"trial_dir": "/tmp/trial_1", "lost_grader": True},
    )
    got = out.samples[0]
    assert got.metadata["session_id"] == "sess-123"
    assert got.metadata["trial_dir"] == "/tmp/trial_1"
    assert got.metadata["lost_grader"] is True


def test_paired_eval_resumes_without_collision_and_retries_lost_grader(tmp_path: Path):
    import asyncio
    import paired_eval
    from miles.rollout.base_types import GenerateFnOutput

    # 1. Existing aborted attempt 0 should resume cleanly at attempt 1 (no FileExistsError).
    slots_dir = tmp_path / "slots"
    slots_dir.mkdir()
    (slots_dir / "t1-42-0.json").write_text(
        json.dumps({"task": "t1", "seed": 42, "attempt": 0, "exit_status": "VerifierInfraError", "aborted": True, "reward": None})
    )

    # 2. First new attempt returns non-aborted judge_crash -> must be retried as lost grader; second succeeds.
    crash_dir = tmp_path / "t_crash"
    (crash_dir / "verifier").mkdir(parents=True)
    (crash_dir / "verifier" / "isolated_grade.json").write_text(
        json.dumps({"gradeable": True, "reward": 0.0, "policy_failure": "judge_crash", "verifier_sec": 12.0})
    )
    ok_dir = tmp_path / "t_ok"
    (ok_dir / "verifier").mkdir(parents=True)
    (ok_dir / "verifier" / "isolated_grade.json").write_text(
        json.dumps({"gradeable": True, "reward": 0.75, "policy_failure": None, "verifier_sec": 15.0})
    )

    calls = [0]

    async def fake_gen(req):
        calls[0] += 1
        if calls[0] == 1:
            sample = SimpleNamespace(status="completed", metadata={"exit_status": "Submitted", "reward": 0.0, "trial_dir": str(crash_dir)}, tokens=[1])
        else:
            sample = SimpleNamespace(status="completed", metadata={"exit_status": "Submitted", "reward": 0.75, "trial_dir": str(ok_dir)}, tokens=[1, 2])
        return GenerateFnOutput(samples=[sample])

    req = SimpleNamespace(
        args=SimpleNamespace(dump_details=str(tmp_path)),
        sample=SimpleNamespace(metadata={"instance_id": "t1"}),
        sampling_params={"sampling_seed": 42},
    )
    res = asyncio.run(paired_eval.run_slot(req, fake_gen, "aborted"))
    assert calls[0] == 2
    assert res.samples[0].metadata["reward"] == 0.75
    rec1 = json.loads((slots_dir / "t1-42-1.json").read_text())
    rec2 = json.loads((slots_dir / "t1-42-2.json").read_text())
    assert rec1["aborted"] is True and rec1["exit_status"] == "LostGrader:judge_crash"
    assert rec2["aborted"] is False and rec2["reward"] == 0.75


def test_family_preserving_sampler_and_kimi_recovery(tmp_path: Path):
    import asyncio
    import vbench_rollout as vr

    def mk_group(tid: str, fam: str):
        return [SimpleNamespace(metadata={"instance_id": tid, "base_task_id": tid.split("__v")[0], "family": fam}, tokens=[1])]

    # 3 rounds of 5 A/S + 3 Repurpose in exact order.
    rows = []
    for r in range(3):
        for i in range(5):
            rows.append(mk_group(f"asm-{r}-{i}__v0", "assembly"))
        for j in range(3):
            rows.append(mk_group(f"rep-{r}-{j}", "repurpose"))
    cursor = [0]

    def get_samples(n: int):
        out = rows[cursor[0] : cursor[0] + n]
        cursor[0] += n
        return out

    sampler = vr.FamilyPreservingSampler(get_samples)
    r0 = sampler.pull_initial_round(8)
    assert [vr.family_bucket(g) for g in r0].count("as") == 5
    assert [vr.family_bucket(g) for g in r0].count("repurpose") == 3

    # Refill a dropped Repurpose group -> must return Repurpose without corrupting Round 1's 5:3 mix!
    refill = sampler.pull_family("repurpose", avoid_base_ids={vr.base_task_id_of(g) for g in r0})
    assert vr.family_bucket(refill) == "repurpose"

    r1 = sampler.pull_initial_round(8)
    assert [vr.family_bucket(g) for g in r1].count("as") == 5
    assert [vr.family_bucket(g) for g in r1].count("repurpose") == 3
    assert len({vr.base_task_id_of(g) for g in r1}) == 8

    # Test Kimi outage recovery waits until probe succeeds and logs alerts.
    probes = [False, False, True]
    alert_file = tmp_path / "kimi.alert"
    waits = asyncio.run(
        vr.wait_for_kimi_recovery(
            "http://kimi.invalid",
            alert_paths=[alert_file],
            reason="rollout 0: 2/10 lost",
            poll_interval_s=0.0,
            probe_fn=lambda _url: probes.pop(0),
        )
    )
    assert waits == 2
    txt = alert_file.read_text()
    assert "KIMI_PAUSE" in txt and "KIMI_RESUMED" in txt


def test_repurpose_offline_prep_handles_silent_video_only_mp4(tmp_path: Path):
    import shutil
    import repurpose_offline_prep as prep

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe required")
    silent_mp4 = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=3", "-an", str(silent_mp4)],
        check=True,
    )
    has_audio, dur = prep._probe_media(str(silent_mp4))
    assert has_audio is False and dur >= 2.5
    y, sr = prep._load_sound_ffmpeg(str(silent_mp4))
    assert len(y) == 0 and sr == 16000
    notes = prep._sound_notes(SimpleNamespace(scene_cut_times=lambda _p: []), str(silent_mp4))
    assert "MISSING (video-only MP4, no audio stream)" in notes

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a valid mp4")
    with pytest.raises(subprocess.CalledProcessError):
        prep._probe_media(str(bad_mp4))


def test_verifier_acquires_upload_slot_before_creating_sandbox(tmp_path: Path, monkeypatch):
    import asyncio
    import contextlib
    import verifier

    order: list[str] = []

    @contextlib.asynccontextmanager
    async def fake_slot():
        order.append("slot_enter")
        try:
            yield
        finally:
            order.append("slot_exit")

    class _FakeFiles:
        async def write(self, path, data, request_timeout=300):
            order.append(f"write:{path}")

        async def read(self, path, format="text"):
            if path.endswith("reward.json"):
                return json.dumps({"reward": 1.0})
            return "{}"

    class _FakeCommands:
        async def run(self, cmd, cwd=None, timeout=60):
            if "test.sh" in cmd:
                order.append("run_test_sh")
            return SimpleNamespace(exit_code=0, stdout="VBENCH_BAKED_OK", stderr="")

    class _FakeSandbox:
        files = _FakeFiles()
        commands = _FakeCommands()

        async def kill(self):
            order.append("kill")

    async def fake_create(**kwargs):
        order.append("create_sandbox")
        return _FakeSandbox()

    monkeypatch.setattr(verifier, "upload_slot", fake_slot)
    monkeypatch.setattr(verifier, "create_agentenv_sandbox", fake_create)
    mat_tar = tmp_path / "m.tar"
    mat_tar.write_bytes(b"tar")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "judge.py").write_text("pass\n")
    (tests_dir / "test.sh").write_text("exit 0\n")

    res = asyncio.run(
        verifier.grade_exported_output(
            task_id="t1",
            exported_output_dir=out_dir,
            materials_tar_path=mat_tar,
            golden_dir=None,
            tests_dir=tests_dir,
            template_id="tpl",
            api_key="k",
        )
    )
    assert res["reward"] == 1.0
    assert order.index("slot_enter") < order.index("create_sandbox") < order.index("slot_exit") < order.index("run_test_sh")


def test_verifier_classifies_missing_policy_output_distinct_from_judge_crash(tmp_path: Path, monkeypatch):
    import asyncio
    import verifier
    from e2b.sandbox.commands.command_handle import CommandExitException

    class _FakeFiles:
        async def write(self, path, data, **kwargs):
            return None

        async def read(self, path, format="text"):
            raise FileNotFoundError("no such file")

    class _FakeCommands:
        async def run(self, cmd, **kwargs):
            if cmd == "bash /tests/test.sh":
                raise CommandExitException(
                    stdout="",
                    stderr="FileNotFoundError: [Errno 2] No such file or directory: '/workspace/output/cuts.json'",
                    exit_code=1,
                    error="",
                )
            return SimpleNamespace(exit_code=0, stdout="VBENCH_BAKED_OK", stderr="")

    class _FakeSandbox:
        files = _FakeFiles()
        commands = _FakeCommands()

        async def kill(self):
            return True

    async def fake_create(**kwargs):
        return _FakeSandbox()

    monkeypatch.setattr(verifier, "create_agentenv_sandbox", fake_create)
    monkeypatch.setattr(verifier, "install_macos_system_dns", lambda: None)

    mat_tar = tmp_path / "m.tar"
    mat_tar.write_bytes(b"tar")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "output.mp4").write_bytes(b"mp4")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "judge.py").write_text("pass\n")
    (tests_dir / "test.sh").write_text("exit 1\n")

    res = asyncio.run(
        verifier.grade_exported_output(
            task_id="exp-content-cut-mkbhd-task01",
            exported_output_dir=out_dir,
            materials_tar_path=mat_tar,
            golden_dir=None,
            tests_dir=tests_dir,
            template_id="tpl",
            api_key="k",
        )
    )
    assert res["reward"] == 0.0 and res["gradeable"] is True
    assert res["policy_failure"] == "missing_policy_output"


def test_paired_eval_run_slot_resumes_without_reroll_and_refuses_missing_cache(tmp_path: Path):
    import asyncio
    import paired_eval
    from miles.rollout.base_types import GenerateFnOutput
    from miles.utils.types import Sample

    assert "LostGrader:premature_judge_timeout" in paired_eval._RETRYABLE

    calls = 0

    async def fake_gen(req):
        nonlocal calls
        calls += 1
        s = Sample(index=0, prompt="p", tokens=[1, 2, 3], status=Sample.Status.COMPLETED)
        s.metadata = {"instance_id": "t1", "exit_status": "completed", "reward": 0.75, "session_id": f"sid-{calls}"}
        return GenerateFnOutput(samples=[s])

    req = SimpleNamespace(
        sample=SimpleNamespace(metadata={"instance_id": "t1"}),
        sampling_params={"sampling_seed": 414900},
        args=SimpleNamespace(dump_details=str(tmp_path)),
    )
    out1 = asyncio.run(paired_eval.run_slot(req, fake_gen, Sample.Status.ABORTED))
    assert calls == 1 and out1.samples[0].metadata["reward"] == 0.75
    cache_file = tmp_path / "slots/t1-414900-verified.pt"
    assert cache_file.is_file()

    # Second call on the same verified slot MUST reuse cached sample with zero extra generation.
    out2 = asyncio.run(paired_eval.run_slot(req, fake_gen, Sample.Status.ABORTED))
    assert calls == 1 and out2.samples[0].metadata["reward"] == 0.75

    # Removing verified sample cache MUST fail loudly rather than silently rerolling a verified slot.
    cache_file.unlink()
    with pytest.raises(RuntimeError, match="refusing to reroll"):
        asyncio.run(paired_eval.run_slot(req, fake_gen, Sample.Status.ABORTED))


def test_vbench_rollout_classify_and_sampler_save_load(tmp_path: Path):
    import vbench_rollout
    from miles.utils.types import Sample

    # 1. missing_policy_output is not a finished_edit; premature judge_timeout IS a lost_grader.
    t_miss = tmp_path / "t_miss"
    (t_miss / "verifier").mkdir(parents=True)
    (t_miss / "verifier/isolated_grade.json").write_text(json.dumps({"policy_failure": "missing_policy_output", "verifier_sec": 3.0}))
    s_miss = Sample(index=0, prompt="p", tokens=[1], status=Sample.Status.COMPLETED)
    s_miss.metadata = {"instance_id": "r1", "family": "repair", "trial_dir": str(t_miss), "exit_status": "completed"}
    ev_miss = vbench_rollout.classify_episode(s_miss)
    assert ev_miss["finished_edit"] is False and ev_miss["lost_grader"] is False

    t_prem = tmp_path / "t_prem"
    (t_prem / "verifier").mkdir(parents=True)
    (t_prem / "verifier/isolated_grade.json").write_text(json.dumps({"policy_failure": "judge_timeout", "verifier_sec": 45.0}))
    s_prem = Sample(index=1, prompt="p", tokens=[1], status=Sample.Status.COMPLETED)
    s_prem.metadata = {"instance_id": "r2", "family": "repair", "trial_dir": str(t_prem), "exit_status": "completed"}
    ev_prem = vbench_rollout.classify_episode(s_prem)
    assert ev_prem["lost_grader"] is True and ev_prem["finished_edit"] is True

    # 2. Sampler save/load preserves quota and buffers and never duplicates base_task_id in a resumed round.
    rows = []
    for r in range(4):
        for i in range(4):
            s = Sample(index=r * 4 + i, prompt="p")
            s.metadata = {"instance_id": f"task-{i}__v{r}", "base_task_id": f"task-{i}", "family": "assembly"}
            rows.append([s])
    # Insert a duplicate base_task_id at the resume boundary to verify deduplication.
    dup = Sample(index=99, prompt="p")
    dup.metadata = {"instance_id": "task-0__v9", "base_task_id": "task-0", "family": "assembly"}
    rows.insert(5, [dup])

    cursor = {"i": 0}

    def get_samples(n: int):
        out = rows[cursor["i"] : cursor["i"] + n]
        cursor["i"] += len(out)
        return out

    s1 = vbench_rollout.FamilyPreservingSampler(get_samples)
    g0 = s1.pull_initial_round(4)
    assert len({vbench_rollout.base_task_id_of(g) for g in g0}) == 4
    _ = s1.pull_family("as", avoid_base_ids={"task-0", "task-1", "task-2", "task-3"})
    s1.save_state(tmp_path / "ckpt")

    s2 = vbench_rollout.FamilyPreservingSampler(get_samples)
    assert s2.load_state(tmp_path / "ckpt") is True
    assert s2.round_quota == s1.round_quota
    g1 = s2.pull_initial_round(4)
    assert len({vbench_rollout.base_task_id_of(g) for g in g1}) == 4
