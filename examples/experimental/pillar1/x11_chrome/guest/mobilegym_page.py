"""MobileGym's phone, emulated on an ordinary Chrome page, and its recipe's adapter without a browser driver installed."""

import importlib
import sys
import types

import cdp


async def emulate_phone(page: cdp.Page) -> None:
    """Touch input and the recipe's mobile user agent, held as long as this DevTools connection is.

    X11's mouse then reaches the app as touch: a click is a tap and a drag is a swipe. The viewport is the window's."""
    device = load_adapter().DEVICE
    call = page.connection.call
    await call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=1)
    await call("Emulation.setEmitTouchEventsForMouse", enabled=True, configuration="mobile")
    await call("Emulation.setUserAgentOverride", userAgent=device["user_agent"])


def load_adapter():
    """The recipe's ``mobilegym_adapter``, whose bench_env names a browser driver's types at import and never calls it.

    ``mobilegym_synth`` blames the record for the driver's ``Error``, a page script that threw, which here is a
    ``ScriptError``; any other DevTools failure stays the sandbox's."""
    if "playwright.async_api" not in sys.modules:
        names = ("async_playwright", "Browser", "BrowserContext", "Page", "Playwright")
        api = types.ModuleType("playwright.async_api")
        api.__dict__.update(dict.fromkeys(names, object))
        api.Error = cdp.ScriptError
        api.TimeoutError = type("TimeoutError", (cdp.ScriptError,), {})
        sys.modules["playwright"] = types.ModuleType("playwright")
        sys.modules["playwright.async_api"] = api
    return importlib.import_module("mobilegym_adapter")
