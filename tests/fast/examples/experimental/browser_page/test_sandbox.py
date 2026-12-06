"""The e2b provider's create pacing and the cleanup of a stopped run's sandboxes, against fake e2b SDKs."""

import asyncio
import sys
import time
import types

import pytest
from examples.experimental.browser_page import sandbox
from examples.experimental.browser_page.sandbox import SandboxSpec, open_sandbox

from .fakes import FakePageServer, install_fake_e2b


@pytest.fixture
async def page():
    server = FakePageServer()
    await server.start()
    yield server
    await server.stop()


async def _open_at_once(spec: SandboxSpec, count: int) -> None:
    async def one():
        async with open_sandbox(spec):
            await asyncio.sleep(0.05)

    await asyncio.gather(*(one() for _ in range(count)))


async def test_creates_across_the_rollout_start_an_interval_apart(page, monkeypatch, tmp_path):
    monkeypatch.setenv("MILES_ROLLOUT_LIMITS_SCOPE", f"pace-{tmp_path.name}")
    e2b = install_fake_e2b(monkeypatch, page.host)
    starts = []
    create = e2b.create.__func__

    async def timed(cls, **kwargs):
        starts.append(time.monotonic())
        return await create(cls, **kwargs)

    monkeypatch.setattr(e2b, "create", classmethod(timed))

    await _open_at_once(SandboxSpec(template="t", create_interval_s=0.2, create_concurrency=8), 4)

    gaps = [b - a for a, b in zip(sorted(starts), sorted(starts)[1:], strict=False)]
    assert len(starts) == 4 and min(gaps) >= 0.19
    assert {s.kwargs["request_timeout"] for s in e2b.created} == {60.0}


async def test_no_interval_creates_at_once(page, monkeypatch, tmp_path):
    monkeypatch.setenv("MILES_ROLLOUT_LIMITS_SCOPE", f"nopace-{tmp_path.name}")
    e2b = install_fake_e2b(monkeypatch, page.host)
    start = time.monotonic()

    await _open_at_once(SandboxSpec(template="t", create_interval_s=0), 4)

    assert len(e2b.created) == 4 and time.monotonic() - start < 0.5


async def test_kill_run_kills_every_sandbox_labelled_with_the_run(monkeypatch):
    listed, killed = [], []

    class SandboxQuery:
        def __init__(self, metadata):
            self.metadata = metadata

    class Paginator:
        def __init__(self, pages):
            self.pages = pages

        @property
        def has_next(self):
            return bool(self.pages)

        async def next_items(self):
            return self.pages.pop(0)

    class AsyncSandbox:
        @staticmethod
        def list(query, **opts):
            listed.append(query.metadata)
            info = lambda i: types.SimpleNamespace(sandbox_id=i)  # noqa: E731
            return Paginator([[info("a"), info("b")], [info("c")]])

        @staticmethod
        async def kill(sandbox_id, **opts):
            killed.append(sandbox_id)

    module = types.ModuleType("e2b")
    module.AsyncSandbox, module.SandboxQuery = AsyncSandbox, SandboxQuery
    monkeypatch.setitem(sys.modules, "e2b", module)
    monkeypatch.setenv("E2B_API_KEY", "e2b_" + "0" * 40)

    assert await sandbox.kill_run("run-7") == ["a", "b", "c"]
    assert listed == [{"browser-page-run": "run-7"}] and killed == ["a", "b", "c"]


async def test_live_sandboxes_never_exceed_max_live(page, monkeypatch, tmp_path):
    monkeypatch.setenv("MILES_ROLLOUT_LIMITS_SCOPE", f"live-{tmp_path.name}")
    e2b = install_fake_e2b(monkeypatch, page.host)
    live = peak = 0

    async def one():
        nonlocal live, peak
        async with open_sandbox(SandboxSpec(template="t", create_interval_s=0, max_live=2)):
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0.1)
            live -= 1

    await asyncio.gather(*(one() for _ in range(5)))

    assert len(e2b.created) == 5 and peak == 2 and all(s.killed for s in e2b.created)
