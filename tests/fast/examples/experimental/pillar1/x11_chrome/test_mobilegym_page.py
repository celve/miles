"""The guest's adapter with the browser driver stood in for, as the X11 MobileGym template runs it (no Playwright)."""

import importlib.util
import sys

import cdp
import pytest
from examples.experimental.browser_page.recipes.mobilegym import mobilegym_template

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("playwright") is not None, reason="the stand-in is installed only without Playwright"
)


@pytest.fixture
def guest_adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(mobilegym_template.HERE))
    names = ("playwright", "playwright.async_api", "mobilegym_adapter", "mobilegym_synth", "mobilegym_page")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    import mobilegym_page

    yield mobilegym_page.load_adapter()
    for name in names:
        sys.modules.pop(name, None)
    sys.modules.update(saved)


class Page:
    def __init__(self, raises=None):
        self.raises = raises

    def is_closed(self):
        return False

    async def evaluate(self, expression, arg=None):
        if self.raises and arg is not None:  # the patch itself, past the check that setState is loaded
            raise self.raises
        return True


class Env:
    def __init__(self, page):
        self.page = page

    async def get_observation(self):
        return "re-read"


RECORD = {"task_id": "t", "patches": [{"apps": {"notes": {"pinned": True}}}]}


async def test_a_start_patch_applies_through_the_guest_page(guest_adapter):
    obs, extra = await guest_adapter.mobilegym_synth.after_setup(Env(Page()), None, RECORD, "initial")
    assert (obs, extra) == ("re-read", {})


async def test_a_patch_that_throws_in_the_page_is_the_records_fault_and_a_timeout_is_not(guest_adapter):
    synth = guest_adapter.mobilegym_synth
    with pytest.raises(synth.InvalidRecord, match="start patch 0 threw"):
        await synth.after_setup(Env(Page(cdp.CdpError("TypeError: x is undefined"))), None, RECORD, "initial")
    with pytest.raises(TimeoutError):
        await synth.after_setup(Env(Page(TimeoutError())), None, RECORD, "initial")
