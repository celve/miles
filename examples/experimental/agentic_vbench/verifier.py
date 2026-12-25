"""Isolated Harbor BaseVerifier: exports only /workspace/output and grades in a fresh no-network sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import math
import os
import shlex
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
from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key

MAX_EXPORT_BYTES = 512 * 1024 * 1024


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


_UPLOAD_SLOT_COUNT = int(os.getenv("VBENCH_MAX_CONCURRENT_UPLOADS", "2"))


@contextlib.asynccontextmanager
async def upload_slot(max_slots: int = _UPLOAD_SLOT_COUNT) -> AsyncIterator[None]:
    """Serialize large materials.tar uploads across worker subprocesses to avoid tunnel congestion."""
    slots = max(1, max_slots)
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
            sandbox = await create_agentenv_sandbox(
                template_id=template_id,
                timeout=max(timeout_sec + 120, 300),
                allow_internet_access=False,
                metadata={"owner": "lin4112-verifier", "task_id": task_id},
                api_key=key,
            )
            baked = f"/opt/vbench_materials/{task_id}.tar"
            prep = await sandbox.commands.run(
                "rm -rf /workspace/materials /workspace/output /tests /logs && "
                "mkdir -p /workspace/materials /workspace/output /tests /logs/verifier /logs/artifacts && "
                f"if [ -f {shlex.quote(baked)} ]; then "
                f"tar -xf {shlex.quote(baked)} -C /workspace/materials && rm -rf /opt/vbench_materials && echo VBENCH_BAKED_OK; "
                "else rm -rf /opt/vbench_materials && echo VBENCH_BAKED_MISSING; fi",
                timeout=120,
            )
            used_baked = "VBENCH_BAKED_OK" in (prep.stdout or "")

            async with upload_slot():
                if not used_baked:
                    await sandbox.files.write(
                        "/tmp/materials.tar", materials_tar_path.read_bytes(), request_timeout=300
                    )
                await sandbox.files.write("/tmp/output.tar", output_tar.read_bytes(), request_timeout=300)
                await sandbox.files.write("/tmp/tests.tar", tests_tar.read_bytes(), request_timeout=300)
            unpack_mat = "" if used_baked else "tar -xf /tmp/materials.tar -C /workspace/materials && "
            unpack = await sandbox.commands.run(
                f"{unpack_mat}"
                "tar -xf /tmp/output.tar -C /workspace/output && "
                "tar -xf /tmp/tests.tar -C /tests && "
                "chmod +x /tests/test.sh && rm -f /tmp/materials.tar /tmp/output.tar /tmp/tests.tar",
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
                return {
                    "task_id": task_id,
                    "gradeable": True,
                    "reward": 0.0,
                    "policy_failure": "judge_crash" if exit_code != 0 else "judge_missing_reward",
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
        **kwargs: Any,
    ) -> None:
        super().__init__(task=task, trial_paths=trial_paths, environment=environment, **kwargs)
        self.cache_dir = Path(cache_dir)
        self.template_id = template_id or default_template_name()
        task_timeout = int(getattr(getattr(task.config, "verifier", None), "timeout_sec", 0) or 0)
        self.verifier_timeout_sec = (
            int(verifier_timeout_sec) if int(verifier_timeout_sec) > 0 else (task_timeout or 1800)
        )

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
            materials_tar = self.cache_dir / "materials_tar" / f"{task_id}.tar"
            golden_dir = self.cache_dir / "golden" / task_id
            tests_dir = self.task.task_dir / "tests"

            grade = await grade_exported_output(
                task_id=task_id,
                exported_output_dir=export_dir,
                materials_tar_path=materials_tar,
                golden_dir=golden_dir if golden_dir.is_dir() else None,
                tests_dir=tests_dir,
                template_id=self.template_id,
                timeout_sec=self.verifier_timeout_sec,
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
