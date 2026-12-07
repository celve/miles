"""The e2b provider's create pacing and live-sandbox limit, against fake e2b SDKs."""

import asyncio
import time

import pytest
from examples.experimental.browser_page.sandbox import SandboxSpec, open_sandbox

from miles.rollout.agentic.errors import InfraAbort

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


async def test_a_create_cancelled_in_flight_kills_the_sandbox_it_made(page, monkeypatch, tmp_path):
    monkeypatch.setenv("MILES_ROLLOUT_LIMITS_SCOPE", f"cancel-{tmp_path.name}")
    e2b = install_fake_e2b(monkeypatch, page.host)
    create = e2b.create.__func__
    accepted = asyncio.Event()

    async def slow(cls, **kwargs):
        sandbox = await create(cls, **kwargs)
        accepted.set()
        await asyncio.sleep(0.2)  # the service made it but has not answered yet
        return sandbox

    monkeypatch.setattr(e2b, "create", classmethod(slow))

    async def episode():
        async with open_sandbox(SandboxSpec(template="t", create_interval_s=0)):
            pass

    task = asyncio.create_task(episode())
    await accepted.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [sandbox] = e2b.created
    assert sandbox.killed


async def test_a_create_whose_reply_failed_kills_the_sandbox_it_made_and_no_other(page, monkeypatch, tmp_path):
    monkeypatch.setenv("MILES_ROLLOUT_LIMITS_SCOPE", f"noreply-{tmp_path.name}")
    e2b = install_fake_e2b(monkeypatch, page.host)

    async with open_sandbox(SandboxSpec(template="t", create_interval_s=0)):
        e2b.reply_error = TimeoutError("request timed out")
        with pytest.raises(InfraAbort):
            async with open_sandbox(SandboxSpec(template="t", create_interval_s=0)):
                pass
        sibling, failed = e2b.created
        assert failed.killed and not sibling.killed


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
