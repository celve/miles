"""Label each sandbox with the run that created it, and kill the ones a stopped run left running.

A run's id is its ``--run-uuid``; ``agentic_tool_call`` hands it to every agent call in ``MILES_SANDBOX_RUN_ID``, which
a driver outside a run, such as an evaluator, sets itself. The browser-page backend labels its sandboxes
``miles-run=<id>``, and Harbor labels its own ``harbor.job_id=<harbor_job_id(id)>``, since Miles runs each trial
under that job id. An agent tears its sandbox down when it is cancelled, but a process that is killed tears down
nothing, so a launcher sweeps the run's labels once its job has stopped, and a run stopped any other way is swept by
hand::

    python -m miles.rollout.agentic.sandbox_run --kill-run <run id>
"""

import argparse
import contextlib
import logging
import os
import shlex
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key

logger = logging.getLogger(__name__)

RUN_ID_ENV_VAR = "MILES_SANDBOX_RUN_ID"
RUN_LABEL = "miles-run"
HARBOR_JOB_LABEL = "harbor.job_id"
_HARBOR_JOB_NAMESPACE = uuid.UUID("5f0b8f53-2f1e-4b8e-9a51-6d3c0e6b1a72")
_KILL_CONCURRENCY = 16


def current_run_id() -> str | None:
    return os.environ.get(RUN_ID_ENV_VAR) or None


def run_labels() -> dict[str, str]:
    """The metadata that marks a sandbox as this run's; empty when the run has no id."""
    run_id = current_run_id()
    return {RUN_LABEL: run_id} if run_id else {}


def harbor_job_id(run_id: str) -> uuid.UUID:
    """The Harbor job id a run's trials share, which Harbor's E2B environment writes as ``harbor.job_id``."""
    return uuid.uuid5(_HARBOR_JOB_NAMESPACE, run_id)


def run_queries(run_id: str) -> list[dict[str, str]]:
    return [{RUN_LABEL: run_id}, {HARBOR_JOB_LABEL: str(harbor_job_id(run_id))}]


def kill_run(run_id: str, *, dry_run: bool = False) -> list[str]:
    """Kill every sandbox carrying one of the run's labels; return their ids. Raises if any kill failed."""
    from e2b import Sandbox, SandboxQuery  # optional dependency: only runs with e2b-backed sandboxes have any

    spec = PROVIDER_CREDENTIALS["e2b"]
    opts = {"api_key": resolve_provider_api_key(spec["key_env_vars"][0], spec["file_env_var"], spec["default_path"])}
    found: set[str] = set()
    for metadata in run_queries(run_id):
        paginator = Sandbox.list(query=SandboxQuery(metadata=metadata), **opts)
        while paginator.has_next:
            found.update(info.sandbox_id for info in paginator.next_items())
    ids = sorted(found)
    if dry_run or not ids:
        return ids
    with ThreadPoolExecutor(min(_KILL_CONCURRENCY, len(ids))) as pool:
        outcomes = list(pool.map(lambda sandbox_id: _kill(Sandbox, sandbox_id, opts), ids))
    if failed := [f"{sandbox_id}: {error!r}" for sandbox_id, error in zip(ids, outcomes, strict=True) if error]:
        raise RuntimeError(f"{len(failed)} of run {run_id}'s {len(ids)} sandboxes were not killed: {failed}")
    return ids


def _kill(sandbox_cls, sandbox_id: str, opts: dict) -> Exception | None:
    try:
        sandbox_cls.kill(sandbox_id, **opts)  # False when it is already gone
    except Exception as e:
        return e
    return None


def sweep_after_job(backend, config, *, api_key_file: str | None) -> Callable[[], None] | None:
    """``execute_train``'s ``after_job_stopped`` for a launcher whose host holds the sandbox service's key.

    None on kubernetes, whose launcher detaches on Ctrl-C and so never sees its job stop."""
    from miles.utils.external_utils.command_utils import repo_base_dir

    if config.cluster_backend.value != "ray":
        return None
    command = f"cd {repo_base_dir} && {kill_run_command(config.run_uuid, api_key_file=api_key_file)}"
    return lambda: backend.exec_command_cpu(command)


def kill_run_command(run_id: str, *, api_key_file: str | None = None) -> str:
    """The shell command a launcher runs once its job has stopped; a failed sweep never fails the launcher."""
    key = f"{PROVIDER_CREDENTIALS['e2b']['file_env_var']}={shlex.quote(api_key_file)} " if api_key_file else ""
    return f"{key}python3 -m {__spec__.name} --kill-run {shlex.quote(run_id)} || true"


@contextlib.contextmanager
def sweep_on_exit(run_id: str) -> Iterator[None]:
    """Run the block with SIGTERM ending it as SIGINT does, then kill the run's sandboxes however the block ended.

    For a driver that creates sandboxes in its own processes. Only the main thread can take SIGTERM over."""
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _exit_on_sigterm) if on_main else None
    try:
        yield
    finally:
        if on_main:
            signal.signal(signal.SIGTERM, previous)
        try:
            killed = kill_run(run_id)
            logger.info(f"killed {len(killed)} sandbox(es) left by run {run_id}")
        except Exception as e:
            logger.warning(f"sweeping run {run_id}'s sandboxes failed; rerun `{kill_run_command(run_id)}`: {e!r}")


def _exit_on_sigterm(signum, frame) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kill-run", required=True, metavar="RUN_ID", help=f"the run's {RUN_ID_ENV_VAR}")
    parser.add_argument("--dry-run", action="store_true", help="list the run's sandboxes without killing them")
    args = parser.parse_args(argv)
    try:
        ids = kill_run(args.kill_run, dry_run=args.dry_run)
    except Exception as e:
        print(f"sweeping run {args.kill_run}: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"{'found' if args.dry_run else 'killed'} {len(ids)} sandbox(es): {' '.join(ids)}")


if __name__ == "__main__":
    main()
