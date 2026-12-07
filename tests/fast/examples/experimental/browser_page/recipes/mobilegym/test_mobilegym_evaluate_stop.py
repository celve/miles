"""A SIGTERM to evaluate.py ends its scoring processes and sweeps the run's sandboxes at once, not after every chunk."""

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]


def test_sigterm_stops_the_scoring_processes_then_sweeps(tmp_path):
    (tmp_path / "slow_chunk.py").write_text(
        textwrap.dedent(
            """
            import os, time
            from pathlib import Path

            def slow(records, args, concurrency):
                Path(os.environ["STARTED_DIR"], str(os.getpid())).touch()
                time.sleep(120)
                return []
            """
        )
    )
    driver = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import slow_chunk
        from examples.experimental.browser_page.recipes.mobilegym import evaluate
        from miles.rollout.agentic import sandbox_run

        evaluate._score_chunk = slow_chunk.slow
        sandbox_run.kill_run = lambda run_id, **kwargs: open({str(tmp_path / "swept")!r}, "w").write(run_id) and []
        evaluate.main(["--base-url", "http://127.0.0.1:9", "--limit", "4", "--processes", "2", "--out", "/dev/null"])
        """
    )
    started = tmp_path / "started"
    started.mkdir()
    env = {**os.environ, "STARTED_DIR": str(started), "MILES_SANDBOX_RUN_ID": "eval-7"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    proc = subprocess.Popen([sys.executable, "-c", driver], cwd=REPO, env=env)
    try:
        deadline = time.monotonic() + 60
        while len(list(started.iterdir())) < 2:
            assert proc.poll() is None and time.monotonic() < deadline, "the scoring processes never started"
            time.sleep(0.1)

        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=30)

        assert code == 128 + signal.SIGTERM
        assert (tmp_path / "swept").read_text() == "eval-7"
        for pid in (int(p.name) for p in started.iterdir()):
            assert not _alive(pid)
    finally:
        proc.kill()
        proc.wait()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
