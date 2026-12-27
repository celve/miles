"""Isolated Harbor BaseVerifier: exports only /workspace/output and grades in a fresh no-network sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import math
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from build_template import default_template_name, install_macos_system_dns
from kimi_judge import KimiJudgeInfraError, RateLimitedKimiClient, grade_repurpose_from_prep
from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key
from renumber import apply_clip_perm_shell_cmd
from whisper_server import lookup_cached_sha, transcribe_local_file

HERE = Path(__file__).resolve().parent
MAX_EXPORT_BYTES = 512 * 1024 * 1024
DEFAULT_UPLOAD_SLOTS = 32


class VerifierInfraError(RuntimeError):
    """Raised when isolated grading fails for infrastructure/misconfiguration rather than bad policy output."""


class _OutputTooLargeError(RuntimeError):
    def __init__(self, size_bytes: int) -> None:
        super().__init__(f"Policy output tar exceeded limit ({size_bytes} > {MAX_EXPORT_BYTES} bytes)")
        self.size_bytes = size_bytes


_INFRA_STDERR_MARKERS = (
    "ModuleNotFoundError:",
    "ImportError:",
    "No such file or directory: '/tests/",
    "TASK MISCONFIGURED",
)


def _pack_directory_tar(src_dir: Path, dest_tar: Path) -> int:
    count = 0
    with tarfile.open(dest_tar, "w") as tf:
        if src_dir.is_dir():
            for p in sorted(x for x in src_dir.rglob("*") if x.is_file() and not x.is_symlink()):
                tf.add(p, arcname=p.relative_to(src_dir).as_posix())
                count += 1
    return count


def _extract_safe_tar(tar_path: Path, dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    extracted: list[str] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (root / member.name.lstrip("/")).resolve()
            if not str(target).startswith(str(root) + os.sep):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                target.write_bytes(src.read())
                extracted.append(target.relative_to(root).as_posix())
    return sorted(extracted)


def _resolve_e2b_api_key() -> str:
    spec = PROVIDER_CREDENTIALS["e2b"]
    (key_var,) = spec["key_env_vars"]
    return resolve_provider_api_key(key_var, spec["file_env_var"], spec["default_path"])


async def create_agentenv_sandbox(
    *,
    template_id: str,
    timeout: int,
    allow_internet_access: bool,
    metadata: dict[str, str],
    api_key: str,
):
    """Create an E2B/AgentENV sandbox and reconnect to its reserved ``_sandbox_url`` when provided."""
    install_macos_system_dns()
    from e2b import AsyncSandbox

    sandbox = await AsyncSandbox.create(
        template=template_id,
        timeout=timeout,
        allow_internet_access=allow_internet_access,
        metadata=metadata,
        api_key=api_key,
    )
    info = await sandbox.get_info()
    sandbox_url = (getattr(info, "metadata", None) or {}).get("_sandbox_url")
    if sandbox_url and sandbox_url != sandbox.envd_api_url:
        sandbox = await AsyncSandbox.connect(
            sandbox.sandbox_id,
            timeout=timeout,
            sandbox_url=sandbox_url,
            api_key=api_key,
        )
    return sandbox


def _upload_slot_count() -> int:
    return max(1, int(os.getenv("VBENCH_MAX_CONCURRENT_UPLOADS", str(DEFAULT_UPLOAD_SLOTS))))


@contextlib.asynccontextmanager
async def upload_slot(max_slots: int | None = None) -> AsyncIterator[None]:
    """Bound concurrent large sandbox file transfers across worker subprocesses."""
    slots = max(1, _upload_slot_count() if max_slots is None else max_slots)
    lock_dir = Path(tempfile.gettempdir())
    fd: int | None = None
    try:
        while fd is None:
            for idx in range(slots):
                path = lock_dir / f"vbench_upload_slot_{idx}.lock"
                cand = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(cand, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fd = cand
                    break
                except BlockingIOError:
                    os.close(cand)
            if fd is None:
                await asyncio.sleep(0.25)
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


async def grade_exported_output(
    *,
    task_id: str,
    exported_output_dir: Path,
    materials_tar_path: Path,
    golden_dir: Path | None,
    tests_dir: Path,
    template_id: str,
    timeout_sec: int = 600,
    api_key: str | None = None,
    base_task_id: str = "",
    clip_perm: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Grade ``exported_output_dir`` inside a fresh no-network verifier sandbox against pristine cached references."""
    install_macos_system_dns()
    from e2b import AsyncSandbox
    from e2b.sandbox.commands.command_handle import CommandExitException

    if not materials_tar_path.is_file():
        raise VerifierInfraError(f"Missing pristine materials tar: {materials_tar_path}")
    if not (tests_dir / "judge.py").is_file() or not (tests_dir / "test.sh").is_file():
        raise VerifierInfraError(f"Missing pinned judge.py/test.sh in {tests_dir}")

    key = api_key or _resolve_e2b_api_key()
    started = time.monotonic()
    baked_id = base_task_id or task_id

    with tempfile.TemporaryDirectory(prefix=f"vbench_grade_{task_id}_") as tmp:
        tmp_path = Path(tmp)
        output_tar = tmp_path / "output.tar"
        n_output_files = _pack_directory_tar(exported_output_dir, output_tar)

        tests_tar = tmp_path / "tests.tar"
        with tarfile.open(tests_tar, "w") as tf:
            tf.add(tests_dir / "judge.py", arcname="judge.py")
            tf.add(tests_dir / "test.sh", arcname="test.sh")
            if golden_dir is not None and golden_dir.is_dir():
                for gfile in sorted(p for p in golden_dir.rglob("*") if p.is_file()):
                    tf.add(gfile, arcname=gfile.relative_to(golden_dir).as_posix())

        sandbox = None
        try:
            async with upload_slot():
                sandbox = await create_agentenv_sandbox(
                    template_id=template_id,
                    timeout=max(timeout_sec + 120, 300),
                    allow_internet_access=False,
                    metadata={"owner": "lin4438-verifier", "task_id": task_id},
                    api_key=key,
                )
                baked = f"/opt/vbench_materials/{baked_id}.tar"
                prep = await sandbox.commands.run(
                    "rm -rf /workspace/materials /workspace/output /tests /logs && "
                    "mkdir -p /workspace/materials /workspace/output /tests /logs/verifier /logs/artifacts && "
                    f"if [ -f {shlex.quote(baked)} ]; then "
                    f"tar -xf {shlex.quote(baked)} -C /workspace/materials && rm -rf /opt/vbench_materials && echo VBENCH_BAKED_OK; "
                    "else rm -rf /opt/vbench_materials && echo VBENCH_BAKED_MISSING; fi",
                    timeout=120,
                )
                used_baked = "VBENCH_BAKED_OK" in (prep.stdout or "")
                if not used_baked:
                    await sandbox.files.write("/tmp/materials.tar", materials_tar_path.read_bytes(), request_timeout=300)
                await sandbox.files.write("/tmp/output.tar", output_tar.read_bytes(), request_timeout=300)
                await sandbox.files.write("/tmp/tests.tar", tests_tar.read_bytes(), request_timeout=300)
            unpack_mat = "" if used_baked else "tar -xf /tmp/materials.tar -C /workspace/materials && "
            rename_cmd = f" && {apply_clip_perm_shell_cmd(clip_perm)}" if clip_perm else ""
            unpack = await sandbox.commands.run(
                f"{unpack_mat}"
                "tar -xf /tmp/output.tar -C /workspace/output && "
                "tar -xf /tmp/tests.tar -C /tests && "
                f"chmod +x /tests/test.sh && rm -f /tmp/materials.tar /tmp/output.tar /tmp/tests.tar{rename_cmd}",
                timeout=120,
            )
            if unpack.exit_code != 0:
                raise VerifierInfraError(f"Verifier sandbox unpack failed: {unpack.stderr or unpack.stdout}")

            judge_timed_out = False
            try:
                res = await sandbox.commands.run("bash /tests/test.sh", cwd="/workspace", timeout=timeout_sec)
                exit_code, stdout, stderr = res.exit_code, res.stdout or "", res.stderr or ""
            except CommandExitException as exc:
                exit_code, stdout, stderr = exc.exit_code, exc.stdout or "", exc.stderr or ""
            except Exception as exc:
                if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
                    judge_timed_out = True
                    exit_code, stdout, stderr = 124, "", f"{type(exc).__name__}: {exc}"
                else:
                    raise VerifierInfraError(f"Verifier sandbox transport error for {task_id}: {exc}") from exc

            if judge_timed_out:
                return {
                    "task_id": task_id,
                    "gradeable": True,
                    "reward": 0.0,
                    "policy_failure": "judge_timeout",
                    "judge_exit_code": exit_code,
                    "n_output_files": n_output_files,
                    "details": {"reason": f"judge_timeout_after_{timeout_sec}s"},
                    "verifier_sec": round(time.monotonic() - started, 3),
                    "stdout_tail": stdout[-2000:],
                    "stderr_tail": stderr[-2000:],
                }

            reward_raw = None
            details_raw = None
            try:
                reward_raw = await sandbox.files.read("/logs/verifier/reward.json", format="text")
            except Exception as exc:
                if "notfound" not in type(exc).__name__.lower() and "no such file" not in str(exc).lower():
                    raise VerifierInfraError(f"Verifier sandbox read error for {task_id}: {exc}") from exc
            try:
                details_raw = await sandbox.files.read("/logs/verifier/details.json", format="text")
            except Exception:
                details_raw = None

            if exit_code == 2 or any(marker in stderr for marker in _INFRA_STDERR_MARKERS):
                raise VerifierInfraError(
                    f"Verifier misconfiguration for {task_id} (exit={exit_code}): {(stderr or stdout)[-800:]}"
                )

            if exit_code != 0 or reward_raw is None:
                is_missing_output = exit_code != 0 and (
                    n_output_files == 0
                    or ("FileNotFoundError" in stderr and "/workspace/output/" in stderr)
                    or ("JSONDecodeError" in stderr and "/workspace/output/" in stderr)
                )
                is_malformed_json_root = False
                if exit_code != 0 and not is_missing_output and "AttributeError:" in stderr and "has no attribute 'get'" in stderr:
                    sol_json = exported_output_dir / "solution.json"
                    if sol_json.is_file():
                        try:
                            is_malformed_json_root = not isinstance(json.loads(sol_json.read_text(encoding="utf-8")), dict)
                        except Exception:
                            is_malformed_json_root = True
                return {
                    "task_id": task_id,
                    "gradeable": True,
                    "reward": 0.0,
                    "policy_failure": (
                        "missing_policy_output"
                        if is_missing_output
                        else (
                            "malformed_policy_output"
                            if is_malformed_json_root
                            else ("judge_crash" if exit_code != 0 else "judge_missing_reward")
                        )
                    ),
                    "judge_exit_code": exit_code,
                    "n_output_files": n_output_files,
                    "details": json.loads(details_raw) if details_raw else {"reason": f"judge_exit_{exit_code}"},
                    "verifier_sec": round(time.monotonic() - started, 3),
                    "stdout_tail": stdout[-2000:],
                    "stderr_tail": stderr[-2000:],
                }

            reward_obj = json.loads(reward_raw)
            reward = float(reward_obj["reward"])
            if not math.isfinite(reward):
                raise VerifierInfraError(f"Non-finite reward {reward!r} for {task_id}")
            details = json.loads(details_raw) if details_raw else {}
            return {
                "task_id": task_id,
                "gradeable": True,
                "reward": reward,
                "policy_failure": None,
                "judge_exit_code": exit_code,
                "n_output_files": n_output_files,
                "details": details,
                "verifier_sec": round(time.monotonic() - started, 3),
                "stdout_tail": stdout[-2000:],
                "stderr_tail": stderr[-2000:],
            }
        except VerifierInfraError:
            raise
        except Exception as exc:
            raise VerifierInfraError(f"Isolated verifier sandbox error for {task_id}: {exc}") from exc
        finally:
            if sandbox is not None:
                try:
                    await sandbox.kill()
                except Exception:
                    pass


def _validate_repurpose_mp4(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing /workspace/output/repurpose.mp4"
    size = path.stat().st_size
    if size < 10_000:
        return False, f"repurpose.mp4 too small ({size} bytes)"
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return False, f"ffprobe failed: {proc.stderr[:200]}"
    try:
        info = json.loads(proc.stdout)
        dur = float((info.get("format") or {}).get("duration") or 0.0)
    except Exception as exc:
        return False, f"ffprobe parse failed: {exc}"
    if dur < 2.0:
        return False, f"repurpose.mp4 duration too short ({dur:.2f}s)"
    has_video = any(s.get("codec_type") == "video" for s in (info.get("streams") or []))
    if not has_video:
        return False, "repurpose.mp4 has no video stream"
    return True, f"duration={dur:.2f}s size={size}B"


async def grade_repurpose_output(
    *,
    task_id: str,
    exported_output_dir: Path,
    tests_dir: Path,
    template_id: str,
    whisper_url: str,
    kimi_url: str,
    source_sha256: str = "",
    timeout_sec: int = 900,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Grade a Repurpose edit: offline verifier sandbox prepares Pillar 0 + evidence, host grades with Kimi K3.1."""
    install_macos_system_dns()
    from e2b.sandbox.commands.command_handle import CommandExitException

    started = time.monotonic()
    repurpose_mp4 = exported_output_dir / "repurpose.mp4"
    n_output_files = sum(1 for p in exported_output_dir.rglob("*") if p.is_file()) if exported_output_dir.is_dir() else 0
    valid, reason = _validate_repurpose_mp4(repurpose_mp4)
    if not valid:
        return {
            "task_id": task_id,
            "gradeable": True,
            "reward": 0.0,
            "policy_failure": "invalid_repurpose_mp4",
            "judge_exit_code": 0,
            "n_output_files": n_output_files,
            "details": {"reason": reason},
            "verifier_sec": round(time.monotonic() - started, 3),
            "stdout_tail": "",
            "stderr_tail": "",
        }

    if not whisper_url:
        raise VerifierInfraError("Missing VBENCH_WHISPER_URL for Repurpose grading")
    if not kimi_url:
        raise VerifierInfraError("Missing VBENCH_KIMI_URL for Repurpose grading")
    for req_file in ("judge.py", "rubric.json", "config.yaml"):
        if not (tests_dir / req_file).is_file():
            raise VerifierInfraError(f"Missing {req_file} in {tests_dir}")

    try:
        rep_tr = await asyncio.to_thread(transcribe_local_file, whisper_url, repurpose_mp4)
    except Exception as exc:
        raise VerifierInfraError(f"Whisper transcription failed for {task_id}: {exc}") from exc
    repurpose_segments = rep_tr.get("segments") or []

    source_segments: list[dict[str, Any]] = []
    if source_sha256:
        try:
            src_tr = await asyncio.to_thread(lookup_cached_sha, whisper_url, source_sha256)
        except Exception as exc:
            raise VerifierInfraError(f"Whisper source lookup failed for {task_id}: {exc}") from exc
        if src_tr is None:
            raise VerifierInfraError(f"Missing pre-transcribed source cache entry {source_sha256} for {task_id}")
        source_segments = src_tr.get("segments") or []

    key = api_key or _resolve_e2b_api_key()
    prep_script = HERE / "repurpose_offline_prep.py"
    craft_script = HERE / "repurpose_craft.py"
    source_index_dir = os.getenv("VBENCH_SOURCE_INDEX_DIR", "").strip()
    cached_index = (Path(source_index_dir) / f"{source_sha256}.npz") if (source_index_dir and source_sha256) else None
    with tempfile.TemporaryDirectory(prefix=f"vbench_rep_grade_{task_id}_") as tmp:
        tmp_path = Path(tmp)
        output_tar = tmp_path / "output.tar"
        _pack_directory_tar(exported_output_dir, output_tar)

        (tmp_path / "repurpose_segments.json").write_text(json.dumps(repurpose_segments), encoding="utf-8")
        (tmp_path / "source_segments.json").write_text(json.dumps(source_segments), encoding="utf-8")
        tests_tar = tmp_path / "tests.tar"
        with tarfile.open(tests_tar, "w") as tf:
            tf.add(tests_dir / "judge.py", arcname="judge.py")
            tf.add(tests_dir / "rubric.json", arcname="rubric.json")
            tf.add(tests_dir / "config.yaml", arcname="config.yaml")
            tf.add(prep_script, arcname="repurpose_offline_prep.py")
            tf.add(craft_script, arcname="repurpose_craft.py")
            tf.add(tmp_path / "repurpose_segments.json", arcname="repurpose_segments.json")
            tf.add(tmp_path / "source_segments.json", arcname="source_segments.json")
            if cached_index is not None and cached_index.is_file():
                tf.add(cached_index, arcname="source_index.npz")

        sandbox = None
        try:
            async with upload_slot():
                sandbox = await create_agentenv_sandbox(
                    template_id=template_id,
                    timeout=max(timeout_sec + 120, 300),
                    allow_internet_access=False,
                    metadata={"owner": "lin4438-verifier", "task_id": task_id},
                    api_key=key,
                )
                setup = await sandbox.commands.run(
                    "rm -rf /workspace/output /tests /logs && mkdir -p /workspace/output /tests /logs/verifier",
                    timeout=60,
                )
                if setup.exit_code != 0:
                    raise VerifierInfraError(f"Repurpose verifier setup failed: {setup.stderr or setup.stdout}")
                await sandbox.files.write("/tmp/output.tar", output_tar.read_bytes(), request_timeout=300)
                await sandbox.files.write("/tmp/tests.tar", tests_tar.read_bytes(), request_timeout=300)
            unpack = await sandbox.commands.run(
                "tar -xf /tmp/output.tar -C /workspace/output && tar -xf /tmp/tests.tar -C /tests && rm -f /tmp/output.tar /tmp/tests.tar",
                timeout=120,
            )
            if unpack.exit_code != 0:
                raise VerifierInfraError(f"Repurpose verifier unpack failed: {unpack.stderr or unpack.stdout}")

            try:
                res = await sandbox.commands.run(
                    "python3 /tests/repurpose_offline_prep.py /workspace/output/repurpose.mp4 /baked/source.mp4 /tests /logs/verifier/prep.json",
                    cwd="/workspace",
                    timeout=timeout_sec,
                )
                exit_code, stdout, stderr = res.exit_code, res.stdout or "", res.stderr or ""
            except CommandExitException as exc:
                exit_code, stdout, stderr = exc.exit_code, exc.stdout or "", exc.stderr or ""

            if exit_code != 0:
                raise VerifierInfraError(
                    f"Repurpose offline prep failed for {task_id} (exit={exit_code}): {(stderr or stdout)[-800:]}"
                )
            async with upload_slot():
                prep_raw = await sandbox.files.read("/logs/verifier/prep.json", format="text", request_timeout=300)
            prep = json.loads(prep_raw)
        except VerifierInfraError:
            raise
        except Exception as exc:
            raise VerifierInfraError(f"Repurpose verifier sandbox error for {task_id}: {exc}") from exc
        finally:
            if sandbox is not None:
                try:
                    await sandbox.kill()
                except Exception:
                    pass

    rubric = json.loads((tests_dir / "rubric.json").read_text(encoding="utf-8"))
    client = RateLimitedKimiClient(proxy_url=kimi_url)
    try:
        kimi_result = await asyncio.to_thread(
            grade_repurpose_from_prep, task_id=task_id, rubric=rubric, prep=prep, client=client
        )
    except KimiJudgeInfraError as exc:
        raise VerifierInfraError(f"Kimi K3.1 judge failed for {task_id}: {exc}") from exc

    reward = float(kimi_result["reward"])
    if not math.isfinite(reward):
        raise VerifierInfraError(f"Non-finite Repurpose reward {reward!r} for {task_id}")
    return {
        "task_id": task_id,
        "gradeable": True,
        "reward": reward,
        "policy_failure": None,
        "judge_exit_code": 0,
        "n_output_files": n_output_files,
        "details": kimi_result,
        "verifier_sec": round(time.monotonic() - started, 3),
        "stdout_tail": stdout[-1000:],
        "stderr_tail": stderr[-1000:],
    }


class IsolatedAgentEnvVerifier(BaseVerifier):
    """Exports only /workspace/output from the policy sandbox, then runs isolated grading in a fresh sandbox."""

    def __init__(
        self,
        *,
        task: Task,
        trial_paths: TrialPaths,
        environment: BaseEnvironment,
        cache_dir: str,
        template_id: str = "",
        verifier_timeout_sec: int = 600,
        base_task_id: str = "",
        family: str = "",
        clip_perm: dict[str, str] | None = None,
        source_sha256: str = "",
        whisper_url: str = "",
        kimi_url: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(task=task, trial_paths=trial_paths, environment=environment, **kwargs)
        self.cache_dir = Path(cache_dir)
        self.template_id = template_id or default_template_name()
        task_timeout = int(getattr(getattr(task.config, "verifier", None), "timeout_sec", 0) or 0)
        self.verifier_timeout_sec = int(verifier_timeout_sec) if int(verifier_timeout_sec) > 0 else (task_timeout or 1800)
        self.base_task_id = base_task_id
        self.family = family
        self.clip_perm = clip_perm or {}
        self.source_sha256 = source_sha256
        self.whisper_url = whisper_url
        self.kimi_url = kimi_url

    async def _export_policy_output(self, export_dir: Path) -> list[str]:
        remote_tar = "/tmp/vbench_policy_output.tar"
        # Dereference nothing: omit symlinks so a policy cannot exfiltrate paths outside /workspace/output.
        pack = await self.environment.exec(
            "mkdir -p /workspace/output && "
            f'python3 -c "import os, tarfile; '
            f"tf = tarfile.open({remote_tar!r}, 'w'); "
            "root = '/workspace/output'; "
            "[(tf.add(os.path.join(dp, fn), arcname=os.path.relpath(os.path.join(dp, fn), root)) "
            "if not os.path.islink(os.path.join(dp, fn)) else None) "
            'for dp, _, fns in os.walk(root) for fn in sorted(fns)]; tf.close()" && '
            f"stat -c '%s' {remote_tar}",
            timeout_sec=120,
        )
        if pack.return_code != 0:
            raise VerifierInfraError(f"Failed to pack policy /workspace/output: {pack.stderr or pack.stdout}")
        size_line = (pack.stdout or "0").strip().splitlines()[-1]
        size_bytes = int(size_line) if size_line.isdigit() else 0
        if size_bytes > MAX_EXPORT_BYTES:
            await self.environment.exec(f"rm -f {shlex.quote(remote_tar)}", timeout_sec=15)
            raise _OutputTooLargeError(size_bytes)

        local_tar = self.trial_paths.verifier_dir / "policy_output.tar"
        local_tar.parent.mkdir(parents=True, exist_ok=True)
        async with upload_slot():
            await self.environment.download_file(remote_tar, local_tar)
        try:
            await self.environment.exec(f"rm -f {shlex.quote(remote_tar)}", timeout_sec=15)
        except Exception:
            pass
        files = _extract_safe_tar(local_tar, export_dir)
        local_tar.unlink(missing_ok=True)
        return files

    async def verify(self) -> VerifierResult:
        task_id = self.task.name
        export_dir = self.trial_paths.verifier_dir / "exported_output"
        try:
            exported_files = await self._export_policy_output(export_dir)
        except _OutputTooLargeError as exc:
            grade: dict[str, Any] = {
                "task_id": task_id,
                "gradeable": True,
                "reward": 0.0,
                "policy_failure": "output_too_large",
                "n_output_files": 0,
                "exported_files": [],
                "details": {"reason": str(exc), "size_bytes": exc.size_bytes},
                "verifier_sec": 0.0,
                "stdout_tail": "",
                "stderr_tail": "",
            }
        else:
            tests_dir = self.task.task_dir / "tests"
            if self.family == "repurpose":
                grade = await grade_repurpose_output(
                    task_id=self.base_task_id or task_id,
                    exported_output_dir=export_dir,
                    tests_dir=tests_dir,
                    template_id=self.template_id,
                    whisper_url=self.whisper_url,
                    kimi_url=self.kimi_url,
                    source_sha256=self.source_sha256,
                    timeout_sec=self.verifier_timeout_sec,
                )
            else:
                mat_id = self.base_task_id or task_id
                materials_tar = self.cache_dir / "materials_tar" / f"{mat_id}.tar"
                golden_dir = self.cache_dir / "golden" / mat_id
                grade = await grade_exported_output(
                    task_id=task_id,
                    exported_output_dir=export_dir,
                    materials_tar_path=materials_tar,
                    golden_dir=golden_dir if golden_dir.is_dir() else None,
                    tests_dir=tests_dir,
                    template_id=self.template_id,
                    timeout_sec=self.verifier_timeout_sec,
                    base_task_id=mat_id,
                    clip_perm=self.clip_perm or None,
                )
            grade["exported_files"] = exported_files

        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        (self.trial_paths.verifier_dir / "isolated_grade.json").write_text(
            json.dumps(grade, indent=2) + "\n", encoding="utf-8"
        )
        (self.trial_paths.verifier_dir / "reward.json").write_text(
            json.dumps({"reward": grade["reward"]}) + "\n", encoding="utf-8"
        )
        return VerifierResult(rewards={"reward": float(grade["reward"]), "gradeable": 1.0})
