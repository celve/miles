"""MobileGym's phone, emulated on an ordinary Chrome page, and its recipe's adapter."""

import importlib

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
    """The recipe's ``mobilegym_adapter``, its browser driver stood in for by this page's DevTools errors."""
    adapter = importlib.import_module("mobilegym_adapter")
    adapter.install_playwright_stub(error=cdp.CdpError)
    return adapter
