"""Label each sandbox with the run that created it, and kill the ones a stopped run left running.

A run's id is its ``--run-uuid``; ``agentic_tool_call`` hands it to every agent call in ``MILES_SANDBOX_RUN_ID``, which
a driver outside a run, such as an evaluator, sets itself. The browser-page backend labels its sandboxes
``miles-run=<id>``, and Harbor labels its own ``harbor.job_id=<harbor_job_id(id)>``, since Miles runs each trial
under that job id. An agent tears its sandbox down when it is cancelled, but a process that is killed tears down
nothing. So a Ray run's driver starts a sweeper that outlives it and kills the run's labelled sandboxes once the driver
has exited, however the run stopped; by hand::

    python -m miles.rollout.agentic.sandbox_run --kill-run <run uuid>
"""

import argparse
import contextlib
import logging
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key

logger = logging.getLogger(__name__)

RUN_ID_ENV_VAR = "MILES_SANDBOX_RUN_ID"
RUN_LABEL = "miles-run"
HARBOR_JOB_LABEL = "harbor.job_id"
_HARBOR_JOB_NAMESPACE = uuid.UUID("5f0b8f53-2f1e-4b8e-9a51-6d3c0e6b1a72")
_KILL_CONCURRENCY = 16
# after the driver exits: Ray ends the job's other processes, and a create the service accepted finishes
_SWEEP_DELAY_S = 30.0
_PARENT_POLL_S = 1.0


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

    opts = {"api_key": resolve_provider_api_key(*_key_lookup())}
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


def start_exit_sweeper(run_id: str, *, delay_s: float = _SWEEP_DELAY_S) -> None:
    """Start a process that kills the run's sandboxes once this one, the run's driver, has exited, however it exits.

    It is not a descendant of the driver and runs in a session of its own, so ``ray job stop``, which signals the
    driver and all its descendants, and a kill of the driver's process group both leave it running. Started only where
    the sandbox service's key can be read; a sweeper that cannot start is logged, never fatal to the run."""
    try:
        resolve_provider_api_key(*_key_lookup())
    except Exception:
        return
    log_path = os.path.join(tempfile.gettempdir(), f"miles-sandbox-sweep-{run_id}.log")
    command = [sys.executable, "-m", __spec__.name, "--kill-run", run_id, "--delay", str(delay_s)]
    try:
        command += ["--after-exit-of", str(os.getpid()), "--started-at", repr(_start_time(os.getpid()))]
        with open(log_path, "ab") as log:
            # the intermediate process exits at once, so the sweeper is orphaned out of the driver's process tree
            subprocess.run(
                [sys.executable, "-c", _DETACH, *command],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)},
                check=True,
                timeout=30,
            )
    except Exception as e:
        logger.warning(
            f"no sweeper for run {run_id}'s sandboxes; after it stops, run `{kill_run_command(run_id)}`: {e!r}"
        )
        return
    logger.info(f"once this driver exits, {log_path} logs the sweep of run {run_id}'s sandboxes")


_DETACH = "import subprocess, sys; subprocess.Popen(sys.argv[1:], start_new_session=True, stdin=subprocess.DEVNULL)"


def _key_lookup() -> tuple[str, str, str]:
    spec = PROVIDER_CREDENTIALS["e2b"]
    return spec["key_env_vars"][0], spec["file_env_var"], spec["default_path"]


def _start_time(pid: int) -> float:
    """``pid``'s start time, which tells it from a later process reusing the id; raises if there is no such process."""
    import psutil  # a ray dependency, so present wherever a driver runs

    return psutil.Process(pid).create_time()


def _wait_for_exit(pid: int, started_at: float | None, delay_s: float) -> None:
    """Wait until ``pid``, the process that started at ``started_at`` (by default, the one running now), is gone."""
    import psutil

    try:
        started_at = started_at if started_at is not None else _start_time(pid)
        while _start_time(pid) == started_at:
            time.sleep(_PARENT_POLL_S)
    except psutil.NoSuchProcess:
        pass
    time.sleep(delay_s)


def kill_run_command(run_id: str) -> str:
    return f"python -m {__spec__.name} --kill-run {shlex.quote(run_id)}"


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
            logger.warning(f"sweeping run {run_id}'s sandboxes failed; run `{kill_run_command(run_id)}`: {e!r}")


def _exit_on_sigterm(signum, frame) -> None:
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kill-run", required=True, metavar="RUN_ID", help=f"the run's {RUN_ID_ENV_VAR}")
    parser.add_argument("--dry-run", action="store_true", help="list the run's sandboxes without killing them")
    parser.add_argument("--after-exit-of", type=int, metavar="PID", help="first wait until this process exits")
    parser.add_argument("--started-at", type=float, help="that process's start time (default: read now)")
    parser.add_argument("--delay", type=float, default=_SWEEP_DELAY_S, help="seconds to wait after that exit")
    args = parser.parse_args(argv)
    if args.after_exit_of is not None:
        _wait_for_exit(args.after_exit_of, args.started_at, args.delay)
    try:
        ids = kill_run(args.kill_run, dry_run=args.dry_run)
    except Exception as e:
        print(f"sweeping run {args.kill_run}: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"{'found' if args.dry_run else 'killed'} {len(ids)} sandbox(es): {' '.join(ids)}")


if __name__ == "__main__":
    main()
