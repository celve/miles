"""Grade AgenticVBench Pro's Kdenlive task with Pro's own test.sh in a fresh no-network sandbox."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from harbor.models.verifier.result import VerifierResult
from verifier import (
    IsolatedAgentEnvVerifier,
    VerifierInfraError,
    _OutputTooLargeError,
    _pack_directory_tar,
    _resolve_e2b_api_key,
    create_agentenv_sandbox,
    upload_slot,
)

LOGS = "/logs/verifier"


class UngradeableError(RuntimeError):
    """Pro's grader reported ``gradeable: 0`` twice: there is no score, so the episode must not count as a zero."""


async def grade_once(output_dir: Path, *, template_id: str, timeout_sec: int, prepare: str = "true") -> dict[str, Any]:
    """Run Pro's test.sh on ``output_dir``; ``prepare`` is an extra shell command for controls."""
    from e2b.sandbox.commands.command_handle import CommandExitException

    started = time.monotonic()
    sandbox = await create_agentenv_sandbox(
        template_id=template_id,
        timeout=timeout_sec + 600,
        allow_internet_access=False,
        metadata={"owner": "kdenlive-grader"},
        api_key=_resolve_e2b_api_key(),
    )
    try:
        with tempfile.TemporaryDirectory(prefix="kdenlive_grade_") as tmp:
            output_tar = Path(tmp) / "output.tar"
            n_files = _pack_directory_tar(output_dir, output_tar)
            async with upload_slot():
                await sandbox.files.write("/tmp/output.tar", output_tar.read_bytes(), request_timeout=600)
        await sandbox.commands.run(
            f"mkdir -p /workspace/output && tar -xf /tmp/output.tar -C /workspace/output && {prepare}",
            user="root",
            timeout=300,
        )
        try:
            run = await sandbox.commands.run("bash -lc /tests/test.sh", user="root", cwd="/", timeout=timeout_sec)
        except CommandExitException as exc:
            run = exc

        async def read_json(name: str) -> dict[str, Any]:
            if not await sandbox.files.exists(f"{LOGS}/{name}", user="root"):
                return {}
            return json.loads(await sandbox.files.read(f"{LOGS}/{name}", format="text", user="root"))

        verdict, error, details = [await read_json(n) for n in ("reward.json", "grading_error.json", "details.json")]
        reward = float(verdict.get("reward", math.nan))
        gradeable = verdict.get("gradeable") == 1.0 and run.exit_code == 0 and math.isfinite(reward)
        return {
            "gradeable": gradeable,
            "reward": reward if gradeable else None,
            "pro_reward_json": verdict,
            "grading_error": error,
            "exit_code": run.exit_code,
            "n_output_files": n_files,
            "details": details,
            "stderr_tail": (run.stderr or "")[-2000:],
            "verifier_sec": round(time.monotonic() - started, 1),
        }
    finally:
        await sandbox.kill()


class KdenliveVerifier(IsolatedAgentEnvVerifier):
    """Exports only /workspace/output, grades it apart, and never turns ``gradeable: 0`` into a reward."""

    async def verify(self) -> VerifierResult:
        export_dir = self.trial_paths.verifier_dir / "exported_output"
        attempts: list[dict[str, Any]] = []
        try:
            exported = await self._export_policy_output(export_dir)
            for _ in range(2):
                attempts.append(
                    await grade_once(export_dir, template_id=self.template_id, timeout_sec=self.verifier_timeout_sec)
                )
                if attempts[-1]["gradeable"]:
                    break
            grade = {**attempts[-1], "exported_files": exported}
        except _OutputTooLargeError as exc:
            grade = {"gradeable": True, "reward": 0.0, "exported_files": [], "policy_failure": str(exc)}
        except (VerifierInfraError, asyncio.CancelledError):
            raise
        except Exception as exc:
            raise VerifierInfraError(f"Kdenlive grading sandbox failed: {type(exc).__name__}: {exc}") from exc
        grade["attempts"] = len(attempts)
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        (self.trial_paths.verifier_dir / "isolated_grade.json").write_text(json.dumps(grade, indent=2) + "\n")
        if not grade["gradeable"]:
            raise UngradeableError(json.dumps(grade["grading_error"] or grade["pro_reward_json"]))
        return VerifierResult(rewards={"reward": grade["reward"], "gradeable": 1.0})
