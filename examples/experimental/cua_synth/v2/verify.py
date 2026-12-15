"""Score a saved episode off the sandbox, exactly as it was scored live.

A desktop pair is scored by its record's ``python-reward`` verifier (``desktop_evidence.score``), which returns the
verdict's ``desktop_evidence.report``; an end the live episode would have been held on (``desktop_evidence.unscorable``:
not settled, a forced close, an uncaptured file changed), or a start bundle standing in for a missing end, is refused. A MobileGym pair is scored as the X11 sandbox's ``/task/reward`` scored it.

Both run ``mobilegym_adapter.score``: the live reward on the page's state, this on a start and an end bundle. The
record's verifier must be an ``assert`` one (``mobilegym-assert``); a template judge reads parameters that only the
reset sampled. It needs a MobileGym checkout at the template's pinned commit, given or on ``MOBILEGYM_ROOT``, and
bench_env's Python requirements other than its browser driver.

    report = await verify(record, trace.start, trace.last)      # {"reward", "is_correct", "signals", ...}
    report = await verify_trace(Trace.load(path))
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import subprocess
from pathlib import Path

from examples.experimental.browser_page.recipes.mobilegym import mobilegym_adapter, mobilegym_template
from examples.experimental.cua_synth.v2 import desktop_evidence
from examples.experimental.cua_synth.v2.bundle import Bundle, Episode, Trace


def load_adapter(mobilegym_root: str | os.PathLike | None = None):
    """The MobileGym adapter, reading bench_env from ``mobilegym_root`` (default ``$MOBILEGYM_ROOT``)."""
    root = Path(mobilegym_root or os.environ.get("MOBILEGYM_ROOT") or mobilegym_adapter.MOBILEGYM_ROOT)
    if not (root / "bench_env").is_dir():
        raise FileNotFoundError(f"no MobileGym checkout at {root}: set MOBILEGYM_ROOT")
    if (root / ".git").exists():
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        if head.strip() != mobilegym_template.MOBILEGYM_COMMIT:
            raise ValueError(f"{root} is at {head.strip()}, not the template's {mobilegym_template.MOBILEGYM_COMMIT}")
    mobilegym_adapter.MOBILEGYM_ROOT = str(root)
    return mobilegym_adapter


async def verify(
    record: dict, start: Bundle, end: Bundle, episode: Episode | None = None, *, mobilegym_root=None
) -> dict:
    """The reward report for ``record`` from ``start`` to ``end``; ``episode`` defaults to the end bundle's."""
    if start.family == end.family == "desktop":
        if start.kind != "start":
            raise ValueError(
                f"a desktop verifier starts from the reset's own state, a start bundle, not a {start.kind}"
            )
        held = desktop_evidence.unscorable(start, end)
        if held is not None:
            raise ValueError("the live episode would have been held, not scored: {}: {}".format(*held))
        verdict = await asyncio.to_thread(desktop_evidence.score, record, start, end, episode)
        return desktop_evidence.report(verdict)
    if start.family != "mobilegym" or end.family != "mobilegym":
        raise ValueError(f"MobileGym scores MobileGym bundles, not {start.family} and {end.family}")
    if start.kind != "start":
        raise ValueError(f"the judge starts from the reset's own state, a start bundle, not a {start.kind} one")
    episode = episode or end.episode
    if episode is None:
        raise ValueError("no episode facts: the end bundle has none, so pass the stop reason, steps and answer")
    adapter = load_adapter(mobilegym_root)
    facts = adapter.episode_facts({"episode": dataclasses.asdict(episode)})
    task, max_steps = adapter.offline_task(record)
    from bench_env.env.base import Observation

    def observation(bundle: Bundle):
        state = {"apps": bundle.sources["apps"], "os": bundle.sources["os"]}
        return Observation(route=bundle.sources["route"], state=state)

    return await adapter.score(record, task, observation(start), observation(end), facts, max_steps)


async def verify_trace(trace: Trace, record: dict | None = None, episode: Episode | None = None, **kwargs) -> dict:
    """Score a saved trace from its start to its last bundle, by its own record unless another is given."""
    return await verify(record or dict(trace.record), trace.start, trace.last, episode, **kwargs)
