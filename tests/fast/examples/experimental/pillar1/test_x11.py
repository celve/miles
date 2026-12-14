import contextlib
import shlex
from types import SimpleNamespace

import pytest
from examples.experimental.browser_page.page_client import PageError
from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.pillar1 import desktop, x11
from examples.experimental.pillar1.actions import Click, Drag, Key, Scroll, Type, Wait
from examples.experimental.pillar1.records import DesktopTask, MobileGymTask, WebHarborTask
from examples.experimental.pillar1.x11_chrome import session as x11_chrome
from examples.experimental.pillar1.x11_chrome.templates import MOBILEGYM_DISPLAY, WEBHARBOR_DISPLAY

from miles.rollout.agentic.errors import InfraAbort

BLOCKED = "blocked: /usr/bin/xfce4-terminal /usr/bin/xterm\n"


class FakeSession:
    """Runs no command: ``answers`` maps a command's first word to its result."""

    instruction = "Open the report."

    def __init__(self, **answers):
        self.answers, self.ran, self.observed = answers, [], []
        self.sandbox = SimpleNamespace(files=SimpleNamespace(read=self._read))
        self.screen, self.display, self.max_steps = (1920, 1080), WEBHARBOR_DISPLAY, 30
        self.steps, self.actions = 0, []

    async def run(self, command, *, user=None, timeout_s, envs=None):
        self.ran.append((user, command))
        word = shlex.split(command)[1] if command.startswith("DISPLAY=") else command.split()[0]
        exit_code, stdout, stderr = self.answers.get(word, (0, "", ""))
        return SimpleNamespace(exit_code=exit_code, stdout=stdout, stderr=stderr)

    async def _read(self, path, format, user):
        assert (path, format, user) == (x11.DESKTOP_SHOT, "bytes", x11.DESKTOP_USER)
        return bytearray(b"png")

    async def observe(self, name=None, **args):
        self.observed.append((name, args))
        if name == "scroll" and self.answers.get("page_error"):
            raise PageError("page_error", 409, "the page is gone")
        return b"png"


@pytest.fixture
def no_settle(monkeypatch):
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(x11.asyncio, "sleep", sleep)
    return sleeps


async def test_desktop_input_is_xdotool_on_display_0_as_the_desktop_user(no_settle):
    session = FakeSession()
    screen = x11.DesktopScreen(session)
    for action in (Click(5, 6), Drag(1, 2, 3, 4), Scroll(5, 6, dy=2), Key("ctrl+l"), Type("hello world")):
        await screen.act(action)
    assert [user for user, _ in session.ran] == ["user"] * 5
    assert all(command.startswith("DISPLAY=:0 xdotool ") for _, command in session.ran)
    assert session.ran[-1][1] == "DISPLAY=:0 xdotool type --delay 12 -- 'hello world'"
    assert screen.size == (1920, 1080) and screen.max_turns == 30


async def test_text_xdotool_cannot_type_is_pasted(no_settle):
    session = FakeSession()
    await x11.DesktopScreen(session).act(Type("读书笔记"))
    (_, copy), (_, paste) = session.ran
    assert "xclip -selection clipboard" in copy and "读书笔记" in copy
    assert paste == "DISPLAY=:0 xdotool key ctrl+v"


async def test_refused_input_is_the_policys_and_a_failed_paste_is_infra(no_settle):
    with pytest.raises(x11_chrome.InputError, match="Unknown keysym"):
        await x11.DesktopScreen(FakeSession(xdotool=(1, "", "(symbol) No such key name 'Bogus'. Unknown keysym"))).act(
            Key("Bogus")
        )
    with pytest.raises(InfraAbort):
        await x11.DesktopScreen(FakeSession(printf=(1, "", "no display"))).act(Type("读"))


async def test_each_observed_desktop_action_is_counted_and_listed_as_a_trace_names_it(no_settle):
    session = FakeSession()
    screen = x11.DesktopScreen(session)
    await screen.observe(None)
    await screen.observe(Click(1, 2))
    await screen.observe(Key("ctrl+s"))
    assert session.steps == 2
    assert [a["name"] for a in session.actions] == ["click", "key"]
    assert session.actions[1] == {"name": "key", "args": {"key": "ctrl+s"}}


async def test_wait_only_waits(no_settle):
    session = FakeSession()
    await x11.DesktopScreen(session).act(Wait(3))
    assert session.ran == [] and no_settle == [3]


async def test_the_desktop_settles_after_an_action_before_its_root_window_screenshot(no_settle):
    session = FakeSession()
    screen = x11.DesktopScreen(session)
    assert await screen.observe(None) == b"png" and no_settle == []
    await screen.observe(Wait(1))
    assert no_settle == []
    await screen.observe(Click(1, 1))
    assert no_settle == [x11.DESKTOP_SETTLE_S]
    assert session.ran[-1] == ("user", f"DISPLAY=:0 import -silent -window root {x11.DESKTOP_SHOT}")
    assert session.steps == 2
    with pytest.raises(InfraAbort) as e:
        await x11.DesktopScreen(FakeSession(**{"import": (1, "", "unable to open X server")})).observe(None)
    assert e.value.exit_status == "DesktopScreenshotFailed"


async def test_the_terminal_block_runs_as_root_and_a_left_terminal_loses_the_sandbox():
    session = FakeSession(bash=(0, BLOCKED, ""))
    screen = x11.DesktopScreen(session)
    await screen.block_terminals()
    ((user, command),) = session.ran
    assert user == "root" and command.endswith(" block user")
    assert screen.blocked == ["/usr/bin/xfce4-terminal", "/usr/bin/xterm"]
    for answer in ((0, "STILL-RUNNABLE xterm\n" + BLOCKED, ""), (1, "", "boom"), (0, "", "")):
        with pytest.raises(InfraAbort) as e:
            await x11.DesktopScreen(FakeSession(bash=answer)).block_terminals()
        assert e.value.exit_status == "TerminalBlockFailed"


async def test_chrome_input_is_xdotool_as_the_agent_user_and_its_observations_record_the_action(no_settle):
    session = FakeSession()
    screen = x11.ChromeScreen(session, family="webharbor", max_turns=20)
    await screen.act(Click(5, 6))
    assert session.ran == [("ubuntu", "DISPLAY=:0 xdotool mousemove 5 6 click --repeat 1 --delay 80 1")]
    await screen.observe(None)
    await screen.observe(Click(5, 6))
    await screen.observe(Key("ctrl+l"))
    await screen.observe(Type("hi"))
    assert session.observed == [
        (None, {}),
        ("click", {"x": 5, "y": 6, "button": "left", "count": 1}),
        ("key", {"key": "ctrl+l"}),
        ("type", {"text": "hi"}),
    ]
    assert screen.size == (WEBHARBOR_DISPLAY.width, WEBHARBOR_DISPLAY.height) and no_settle == []
    with pytest.raises(InfraAbort) as e:
        await x11.ChromeScreen(FakeSession(page_error=True), family="webharbor", max_turns=20).observe(
            Scroll(1, 1, dy=1)
        )
    assert e.value.exit_status == "X11ChromeObserveFailed"


@pytest.fixture
def sessions(monkeypatch):
    opened = []

    def opener(kind):
        @contextlib.asynccontextmanager
        async def open_(task, spec, **_):
            session = FakeSession(bash=(0, BLOCKED, ""))
            session.display = MOBILEGYM_DISPLAY if isinstance(task, MobileGymTask) else WEBHARBOR_DISPLAY
            session.max_steps = 12
            opened.append((kind, spec, session))
            yield session

        return open_

    monkeypatch.setattr(x11.desktop, "open_desktop_session", opener("desktop"))
    monkeypatch.setattr(x11.x11_chrome, "open_session", opener("chrome"))
    return opened


async def test_each_family_opens_its_own_screen(sessions):
    spec = SandboxSpec(max_live=64)
    desktop_task = DesktopTask(record=None, source="scalecua", guest_files={}, harbor={})
    async with x11.open_screen(desktop_task, spec) as screen:
        ((kind, opened_spec, session),) = sessions
        assert kind == "desktop" and opened_spec.ttl_s == desktop.TTL_S and opened_spec.max_live == 64
        assert screen.family == "desktop" and session.ran[0][0] == "root"
    async with x11.open_screen(WebHarborTask(record=None, task_dir=None, env_kwargs={}), spec) as screen:
        assert (screen.family, screen.max_turns, screen.user) == ("webharbor", 20, "ubuntu")
    async with x11.open_screen(MobileGymTask(record=None, task={}), spec) as screen:
        assert (screen.family, screen.max_turns, screen.size) == ("mobilegym", 12, (576, 1280))
