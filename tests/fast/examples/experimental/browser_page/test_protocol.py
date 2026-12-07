"""The page server's request contract, which needs no browser."""

import protocol
import pytest
from protocol import ApiError, parse_action, parse_evaluate, parse_reset, parse_task


def _kind(fn, body) -> str:
    with pytest.raises(ApiError) as info:
        fn(body)
    return info.value.kind


def test_reset_defaults_and_mobile_options():
    assert parse_reset({"url": "about:blank"}).context_kwargs() == {
        "viewport": {"width": 1280, "height": 720},
        "device_scale_factor": 1.0,
        "is_mobile": False,
        "has_touch": False,
        "locale": "en-US",
        "timezone_id": "UTC",
    }
    options = parse_reset(
        {
            "url": "http://localhost/app",
            "viewport": {"width": 360, "height": 800},
            "device_scale_factor": 3,
            "is_mobile": True,
            "has_touch": True,
            "locale": "zh-CN",
            "timezone_id": "Asia/Shanghai",
            "user_agent": "UA",
            "init_scripts": ["window.a = 1"],
            "wait_until": "domcontentloaded",
            "timeout_ms": 5000,
        }
    )
    assert options.context_kwargs()["viewport"] == {"width": 360, "height": 800}
    assert options.context_kwargs()["user_agent"] == "UA"
    assert options.init_scripts == ("window.a = 1",)
    assert (options.wait_until, options.timeout_ms) == ("domcontentloaded", 5000)


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"url": "x", "viewprt": {}},
        {"url": "x", "viewport": {"width": 0, "height": 800}},
        {"url": "x", "viewport": {"width": 360}},
        {"url": "x", "device_scale_factor": True},
        {"url": "x", "device_scale_factor": 0},
        {"url": "x", "init_scripts": [1]},
        {"url": "x", "wait_until": "idle"},
        {"url": "x", "timeout_ms": 1.5},
    ],
)
def test_reset_rejects_malformed_bodies(body):
    assert _kind(parse_reset, body) == "bad_request"


def test_action_fills_defaults():
    assert parse_action({"type": "click", "x": 1, "y": 2}).params == {"x": 1, "y": 2, "button": "left"}
    assert parse_action({"type": "long_press", "x": 1, "y": 2}).params["duration_ms"] == 800
    assert parse_action({"type": "scroll", "x": 1, "y": 2, "dy": 300}).params == {"x": 1, "y": 2, "dx": 0, "dy": 300}
    assert parse_action({"type": "back"}).params == {}


@pytest.mark.parametrize(
    "body",
    [
        {"type": "fly"},
        {"type": []},
        {"type": {}},
        {"x": 1, "y": 2},
        {"type": "click", "x": 1},
        {"type": "click", "x": "1", "y": 2},
        {"type": "click", "x": True, "y": 2},
        {"type": "click", "x": 1, "y": 2, "button": "side"},
        {"type": "click", "x": 1, "y": 2, "text": "a"},
        {"type": "wait", "ms": protocol.MAX_WAIT_MS + 1},
        {"type": "long_press", "x": 1, "y": 2, "duration_ms": -1},
        {"type": "type"},
    ],
)
def test_action_rejects_malformed_bodies(body):
    assert _kind(parse_action, body) == "bad_request"


def test_evaluate_and_task_bodies():
    assert parse_evaluate({"expression": "1 + 1"}) == ("1 + 1", None, protocol.DEFAULT_TIMEOUT_MS)
    assert parse_evaluate({"expression": "(a) => a", "arg": [1], "timeout_ms": 10}) == ("(a) => a", [1], 10)
    assert _kind(parse_evaluate, {"expression": " "}) == "bad_request"
    assert _kind(parse_evaluate, {"expression": "1", "timeout_ms": 0}) == "bad_request"
    assert parse_task({"task": {"id": 3}}) == {"id": 3}
    assert _kind(parse_task, {}) == "bad_request"


def test_error_status_splits_caller_and_infra_failures():
    caller_side = {"bad_request", "not_ready", "invalid_action", "page_error"}
    for kind, status in protocol.ERROR_STATUS.items():
        assert (status < 500) == (kind in caller_side), kind
    assert ApiError("not_ready", "m").body() == {"error": {"kind": "not_ready", "message": "m"}}
