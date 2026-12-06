"""Run one validated action on a Playwright page.

Coordinates are CSS pixels. On a context with touch, long press and swipe are real touch
sequences sent through CDP, since Playwright's touchscreen API only taps.
"""

import asyncio
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from protocol import Action, ApiError

_SWIPE_STEPS_PER_SECOND = 60


def _check_in_viewport(page: Page, x: float, y: float) -> None:
    viewport = page.viewport_size
    if not (0 <= x <= viewport["width"] and 0 <= y <= viewport["height"]):
        raise ApiError(
            "invalid_action", f"({x}, {y}) is outside the {viewport['width']}x{viewport['height']} viewport"
        )


async def _touch(cdp, event: str, points: list[tuple[float, float]]) -> None:
    await cdp.send(
        "Input.dispatchTouchEvent",
        {"type": event, "touchPoints": [{"x": x, "y": y} for x, y in points]},
    )


async def _long_press(page: Page, cdp, has_touch: bool, x: float, y: float, duration_ms: float) -> None:
    if has_touch:
        await _touch(cdp, "touchStart", [(x, y)])
        await asyncio.sleep(duration_ms / 1000)
        await _touch(cdp, "touchEnd", [])
    else:
        await page.mouse.move(x, y)
        await page.mouse.down()
        await asyncio.sleep(duration_ms / 1000)
        await page.mouse.up()


async def _swipe(page: Page, cdp, has_touch: bool, start: tuple, end: tuple, duration_ms: float) -> None:
    steps = max(2, int(duration_ms / 1000 * _SWIPE_STEPS_PER_SECOND))
    path = [
        (start[0] + (end[0] - start[0]) * i / steps, start[1] + (end[1] - start[1]) * i / steps)
        for i in range(1, steps + 1)
    ]
    pause = duration_ms / 1000 / steps
    if has_touch:
        await _touch(cdp, "touchStart", [start])
        for point in path:
            await asyncio.sleep(pause)
            await _touch(cdp, "touchMove", [point])
        await _touch(cdp, "touchEnd", [])
    else:
        await page.mouse.move(*start)
        await page.mouse.down()
        for point in path:
            await asyncio.sleep(pause)
            await page.mouse.move(*point)
        await page.mouse.up()


async def run_action(page: Page, cdp, *, has_touch: bool, action: Action, timeout_ms: int) -> None:
    p = action.params
    if "x" in p:
        _check_in_viewport(page, p["x"], p["y"])
    if "x1" in p:
        _check_in_viewport(page, p["x1"], p["y1"])
        _check_in_viewport(page, p["x2"], p["y2"])

    match action.type:
        case "click":
            await page.mouse.click(p["x"], p["y"], button=p["button"])
        case "double_click":
            await page.mouse.dblclick(p["x"], p["y"])
        case "tap":
            if not has_touch:
                raise ApiError("invalid_action", "tap needs a context reset with has_touch")
            await page.touchscreen.tap(p["x"], p["y"])
        case "long_press":
            await _long_press(page, cdp, has_touch, p["x"], p["y"], p["duration_ms"])
        case "type":
            await page.keyboard.type(p["text"])
        case "key":
            try:
                await page.keyboard.press(p["key"])
            except PlaywrightError as e:
                if "Unknown key" not in str(e):
                    raise
                raise ApiError("invalid_action", f"unknown key {p['key']!r}") from e
        case "scroll":
            await page.mouse.move(p["x"], p["y"])
            await page.mouse.wheel(p["dx"], p["dy"])
        case "swipe":
            await _swipe(page, cdp, has_touch, (p["x1"], p["y1"]), (p["x2"], p["y2"]), p["duration_ms"])
        case "navigate":
            await page.goto(p["url"], timeout=timeout_ms)
        case "back":
            # go_back returns None both with no history and for a same-document entry, so it says nothing
            await page.go_back(timeout=timeout_ms)
        case "wait":
            await asyncio.sleep(p["ms"] / 1000)
