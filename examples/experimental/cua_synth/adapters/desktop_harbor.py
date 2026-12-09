"""Desktop records as Harbor task dirs for `examples/experimental/harbor/harbor_agent_function.py`.

A task launches from the record's template (`HARBOR_ENV_TYPE=e2b`,
`HARBOR_ENV_KWARGS='{"prebuilt_template_id": "<template>"}'`, one run per template). Harbor uploads the loose
`environment/` files to the workdir after start and runs `reset.sh` as the environment healthcheck, before
the agent; `tests/` reaches the sandbox only after the agent. A `python-reward` task scores with its own
`tests/test.sh`; an `osworld-evaluator` task needs the host-side `DesktopVerifier`
(`HARBOR_VERIFIER_IMPORT_PATH=examples.experimental.cua_synth.adapters.desktop_harbor:DesktopVerifier`,
`HARBOR_VERIFIER_KWARGS='{"scalecua_dir": ..., "judges_dir": ...}'`), which also runs python-reward tasks.
`agent_env` holds what the row's agent, computer-1, needs on top: the desktop the template already runs, at its size.
"""

import asyncio
import base64
import json
import shlex
import tempfile
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.adapters.desktop import (
    _REWARD,
    GUEST_DIR,
    SOURCES,
    as_user,
    guest_files,
    is_upstream,
    script_command,
    verifier_command,
)
from examples.experimental.cua_synth.adapters.desktop_osworld import GUARD, GUEST_GUARD
from examples.experimental.cua_synth.record import TaskRecord

# Both templates run Xvfb at this size; computer-1 otherwise assumes 1024x900 and its clicks land off target.
SCREEN = {"desktop_width": 1920, "desktop_height": 1080}
# /2: generated verifiers run under the guard; a /1 dir runs them unguarded, so it is re-emitted, never loaded.
FORMAT = "harbor-task-dir/2"
VERIFIER_IMPORT_PATH = "examples.experimental.cua_synth.adapters.desktop_harbor:DesktopVerifier"
# Harbor uploads environment/ into the workdir, which must already exist, so GUEST_DIR's parent is the workdir.
_WORKDIR, _GUEST_NAME = GUEST_DIR.rsplit("/", 1)
_COPY_HERE = 'here="$(cd "$(dirname "$0")" && pwd)"'


def _toml_str(value: str) -> str:
    return json.dumps(value)


def harbor_task(record: TaskRecord, source: str, agent_name: str = "computer-1") -> dict[str, Any]:
    """The record as a Harbor task dir (`files`, base64 by relative path) plus its prompt row and run settings."""
    template = SOURCES[source].template
    osworld = record.verifier.lang == "osworld-evaluator"
    files = {f"environment/{_GUEST_NAME}/{rel}": data for rel, data in guest_files(record, source).items()}
    files["instruction.md"] = record.instruction.encode()
    files["task.toml"] = (
        f"""[metadata]
cua_synth_record = {_toml_str(record.id)}
cua_synth_template = {_toml_str(template)}
cua_synth_verifier = {_toml_str(record.verifier.lang)}

[agent]
timeout_sec = 1800.0

[verifier]
timeout_sec = 600.0

[environment]
workdir = {_toml_str(_WORKDIR)}

[environment.healthcheck]
command = {_toml_str(f"sh {GUEST_DIR}/reset.sh")}
timeout_sec = 1200.0
retries = 1
""".encode()
    )
    files["solution/oracle"] = record.oracle.source.encode()
    oracle = as_user(script_command(record.oracle, "/tmp/cua_synth-oracle"))
    files["solution/solve.sh"] = (
        f'#!/bin/sh\n{_COPY_HERE}\ncp "$here/oracle" /tmp/cua_synth-oracle && chmod 644 /tmp/cua_synth-oracle\n'
        f"{oracle}\nrc=$?\nsleep 3\nexit $rc\n"
    ).encode()
    if osworld:
        wrapped = {"trusted": is_upstream(record), "evaluator": json.loads(record.verifier.source)}
        files["tests/evaluator.json"] = json.dumps(wrapped).encode()
        files["tests/test.sh"] = (
            f"#!/bin/sh\necho 'this task needs HARBOR_VERIFIER_IMPORT_PATH={VERIFIER_IMPORT_PATH}' >&2\nexit 1\n"
        ).encode()
    else:
        files["tests/reward.py"] = record.verifier.source.encode()
        run, copy_guard = verifier_command(record, "/tmp/cua_synth-reward.py"), ""
        if not is_upstream(record):
            files["tests/guard.sh"] = GUARD.read_bytes()
            copy_guard = f'cp "$here/guard.sh" {GUEST_GUARD} && chmod 644 {GUEST_GUARD}\n'
        files["tests/test.sh"] = (
            f'#!/bin/sh\n{_COPY_HERE}\ncp "$here/reward.py" /tmp/cua_synth-reward.py && chmod 644 /tmp/cua_synth-reward.py\n'
            + copy_guard
            + f"mkdir -p /logs/verifier\n({run}) > /tmp/cua_synth-reward.out\nrc=$?\ncat /tmp/cua_synth-reward.out\n"
            # A reward script that fails is a broken verifier, so no reward.txt, as the gate's parse_reward rules.
            '[ "$rc" = 0 ] || { echo "reward.py exited $rc" >&2; exit 1; }\n'
            "python3 -c " + shlex.quote(_PARSE) + " < /tmp/cua_synth-reward.out > /logs/verifier/reward.txt\n"
        ).encode()
    return {
        "format": FORMAT,
        "instance_id": record.id,
        "template": template,
        "env_kwargs": {"prebuilt_template_id": template},
        "verifier_import_path": VERIFIER_IMPORT_PATH if osworld else None,
        "agent_env": {"HARBOR_CUA_DESKTOP": "existing", "HARBOR_AGENT_KWARGS": json.dumps(SCREEN)},
        "row": {"prompt": record.instruction, "metadata": {"instance_id": record.id, "agent_name": agent_name}},
        "files": {rel: base64.b64encode(data).decode() for rel, data in sorted(files.items())},
    }


_PARSE = (
    "import re, sys; v = re.findall(" + repr(_REWARD.pattern) + ", sys.stdin.read()); "
    "print(v[-1]) if v else sys.exit('no REWARD line')"
)


def write_task_dir(native: dict[str, Any], tasks_dir: Path) -> Path:
    if native.get("format") != FORMAT:
        raise ValueError(
            f"{native.get('instance_id')}: task dir format {native.get('format')!r} is not {FORMAT!r}; "
            "re-emit it from its record with DesktopSubstrate.to_native"
        )
    root = Path(tasks_dir) / native["instance_id"]
    for rel, data in native["files"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
        if path.suffix == ".sh":
            path.chmod(0o755)
    return root


try:
    from harbor.models.verifier.result import VerifierResult
    from harbor.verifier.base import BaseVerifier
    from harbor.verifier.verifier import Verifier
except ImportError:  # Harbor is only on rollout workers
    BaseVerifier = object


class DesktopVerifier(BaseVerifier):
    """Judges `tests/evaluator.json` host-side through the bridge; any other task goes to Harbor's own verifier."""

    _judges: dict = {}

    def __init__(self, *, scalecua_dir: str, judges_dir: str, **kwargs):
        super().__init__(**kwargs)
        self._judge_key = (scalecua_dir, judges_dir)

    def _judge(self):
        from examples.experimental.cua_synth.adapters.desktop_osworld import OSWorldJudge

        if self._judge_key not in self._judges:
            self._judges[self._judge_key] = OSWorldJudge(*self._judge_key)
        return self._judges[self._judge_key]

    async def verify(self) -> "VerifierResult":
        evaluator_path = self.task.paths.tests_dir / "evaluator.json"
        if not evaluator_path.exists():
            return await Verifier(
                task=self.task,
                trial_paths=self.trial_paths,
                environment=self.environment,
                override_env=self.override_env,
                logger=self.logger,
                verifier_env=self.verifier_env,
                step_name=self.step_name,
            ).verify()
        wrapped = json.loads(evaluator_path.read_text())
        sandbox = self.environment._sandbox
        verdict = await asyncio.to_thread(self._judge_in_thread, sandbox, wrapped["evaluator"], wrapped["trusted"])
        if verdict.error is not None:
            raise RuntimeError(f"osworld evaluator failed: {verdict.error}")
        return VerifierResult(rewards={"reward": verdict.score})

    def _judge_in_thread(self, sandbox, evaluator: dict, trusted: bool):
        from examples.experimental.scalecua_desktop.bridge import SandboxBridge

        judge = self._judge()
        with SandboxBridge(sandbox) as bridge, tempfile.TemporaryDirectory() as cache:
            return judge.verdict(bridge.vm_ip, evaluator, self.task.name, cache, trusted=trusted)
