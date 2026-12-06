"""The page server's wire contract: request validation and error kinds.

It imports no Playwright, so the contract is testable where no browser is installed.
The README's "HTTP contract" section documents what this module enforces.
"""

from dataclasses import dataclass, field
from typing import Any

# 4xx kinds come from the request, the page or the agent's action; 5xx kinds mean the sandbox or
# the recipe's adapter failed, which a training client treats as an infrastructure abort.
ERROR_STATUS = {
    "bad_request": 400,
    "not_ready": 409,
    "invalid_action": 422,
    "page_error": 422,
    "adapter_error": 500,
    "internal": 500,
    "no_adapter": 501,
    "browser_error": 503,
    "timeout": 504,
}

MAX_WAIT_MS = 60_000
DEFAULT_TIMEOUT_MS = 30_000
WAIT_UNTIL = ("load", "domcontentloaded", "networkidle", "commit")
MOUSE_BUTTONS = ("left", "right", "middle")


class ApiError(Exception):
    def __init__(self, kind: str, message: str):
        assert kind in ERROR_STATUS, kind
        super().__init__(message)
        self.kind = kind
        self.message = message

    @property
    def status(self) -> int:
        return ERROR_STATUS[self.kind]

    def body(self) -> dict:
        return {"error": {"kind": self.kind, "message": self.message}}


@dataclass(frozen=True)
class ResetOptions:
    url: str
    viewport_width: int = 1280
    viewport_height: int = 720
    device_scale_factor: float = 1.0
    is_mobile: bool = False
    has_touch: bool = False
    locale: str = "en-US"
    timezone_id: str = "UTC"
    user_agent: str | None = None
    init_scripts: tuple[str, ...] = ()
    wait_until: str = "load"
    timeout_ms: int = DEFAULT_TIMEOUT_MS

    def context_kwargs(self) -> dict[str, Any]:
        kwargs = {
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "device_scale_factor": self.device_scale_factor,
            "is_mobile": self.is_mobile,
            "has_touch": self.has_touch,
            "locale": self.locale,
            "timezone_id": self.timezone_id,
        }
        if self.user_agent is not None:
            kwargs["user_agent"] = self.user_agent
        return kwargs


@dataclass(frozen=True)
class Action:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


_NUM = (int, float)
_REQUIRED = object()

# per action type: field -> (accepted types, default or _REQUIRED); coordinates are CSS pixels
_ACTION_FIELDS: dict[str, dict[str, tuple[tuple[type, ...], Any]]] = {
    "click": {"x": (_NUM, _REQUIRED), "y": (_NUM, _REQUIRED), "button": ((str,), "left")},
    "double_click": {"x": (_NUM, _REQUIRED), "y": (_NUM, _REQUIRED)},
    "tap": {"x": (_NUM, _REQUIRED), "y": (_NUM, _REQUIRED)},
    "long_press": {"x": (_NUM, _REQUIRED), "y": (_NUM, _REQUIRED), "duration_ms": (_NUM, 800)},
    "type": {"text": ((str,), _REQUIRED)},
    "key": {"key": ((str,), _REQUIRED)},
    "scroll": {"x": (_NUM, _REQUIRED), "y": (_NUM, _REQUIRED), "dx": (_NUM, 0), "dy": (_NUM, 0)},
    "swipe": {
        "x1": (_NUM, _REQUIRED),
        "y1": (_NUM, _REQUIRED),
        "x2": (_NUM, _REQUIRED),
        "y2": (_NUM, _REQUIRED),
        "duration_ms": (_NUM, 300),
    },
    "navigate": {"url": ((str,), _REQUIRED)},
    "back": {},
    "wait": {"ms": (_NUM, _REQUIRED)},
}
ACTION_TYPES = tuple(_ACTION_FIELDS)

_RESET_FIELDS: dict[str, tuple[type, ...]] = {
    "url": (str,),
    "viewport": (dict,),
    "device_scale_factor": _NUM,
    "is_mobile": (bool,),
    "has_touch": (bool,),
    "locale": (str,),
    "timezone_id": (str,),
    "user_agent": (str, type(None)),
    "init_scripts": (list,),
    "wait_until": (str,),
    "timeout_ms": (int,),
}


def _require_object(body: Any, what: str) -> dict:
    if not isinstance(body, dict):
        raise ApiError("bad_request", f"{what} body must be a JSON object")
    return body


def _check_type(name: str, value: Any, types: tuple[type, ...]) -> None:
    # bool is an int subclass, so a JSON true must not pass as a number
    if isinstance(value, bool) and bool not in types:
        raise ApiError("bad_request", f"{name} must be {_type_names(types)}, got a boolean")
    if not isinstance(value, types):
        raise ApiError("bad_request", f"{name} must be {_type_names(types)}, got {type(value).__name__}")


def _type_names(types: tuple[type, ...]) -> str:
    return " or ".join("null" if t is type(None) else "a number" if t in _NUM else t.__name__ for t in types)


def _reject_unknown(body: dict, known, what: str) -> None:
    unknown = sorted(set(body) - set(known))
    if unknown:
        raise ApiError("bad_request", f"unknown {what} field(s): {', '.join(unknown)}")


def parse_reset(body: Any) -> ResetOptions:
    body = _require_object(body, "reset")
    _reject_unknown(body, _RESET_FIELDS, "reset")
    if "url" not in body:
        raise ApiError("bad_request", "reset needs a url")
    for name, value in body.items():
        _check_type(name, value, _RESET_FIELDS[name])
    kwargs = {k: v for k, v in body.items() if k not in ("viewport", "init_scripts")}
    if "viewport" in body:
        viewport = body["viewport"]
        _reject_unknown(viewport, ("width", "height"), "viewport")
        for side in ("width", "height"):
            value = viewport.get(side)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ApiError("bad_request", f"viewport.{side} must be a positive integer")
        kwargs["viewport_width"], kwargs["viewport_height"] = viewport["width"], viewport["height"]
    if "init_scripts" in body:
        if not all(isinstance(s, str) for s in body["init_scripts"]):
            raise ApiError("bad_request", "init_scripts must be a list of strings")
        kwargs["init_scripts"] = tuple(body["init_scripts"])
    if kwargs.get("device_scale_factor", 1) <= 0:
        raise ApiError("bad_request", "device_scale_factor must be positive")
    if kwargs.get("wait_until", "load") not in WAIT_UNTIL:
        raise ApiError("bad_request", f"wait_until must be one of {', '.join(WAIT_UNTIL)}")
    if kwargs.get("timeout_ms", 1) <= 0:
        raise ApiError("bad_request", "timeout_ms must be positive")
    return ResetOptions(**kwargs)


def parse_action(body: Any) -> Action:
    body = _require_object(body, "action")
    kind = body.get("type")
    if not isinstance(kind, str) or kind not in _ACTION_FIELDS:
        raise ApiError("bad_request", f"action type must be one of {', '.join(ACTION_TYPES)}, got {kind!r}")
    spec = _ACTION_FIELDS[kind]
    _reject_unknown({k: v for k, v in body.items() if k != "type"}, spec, f"{kind} action")
    params = {}
    for name, (types, default) in spec.items():
        if name not in body:
            if default is _REQUIRED:
                raise ApiError("bad_request", f"{kind} action needs {name}")
            params[name] = default
            continue
        _check_type(name, body[name], types)
        params[name] = body[name]
    if kind == "click" and params["button"] not in MOUSE_BUTTONS:
        raise ApiError("bad_request", f"button must be one of {', '.join(MOUSE_BUTTONS)}")
    for name in ("duration_ms", "ms"):
        if name in params and not 0 <= params[name] <= MAX_WAIT_MS:
            raise ApiError("bad_request", f"{name} must be between 0 and {MAX_WAIT_MS}")
    return Action(type=kind, params=params)


def parse_evaluate(body: Any) -> tuple[str, Any, int]:
    body = _require_object(body, "evaluate")
    _reject_unknown(body, ("expression", "arg", "timeout_ms"), "evaluate")
    expression = body.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise ApiError("bad_request", "evaluate needs a non-empty expression string")
    timeout_ms = body.get("timeout_ms", DEFAULT_TIMEOUT_MS)
    if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms <= 0:
        raise ApiError("bad_request", "timeout_ms must be a positive integer")
    return expression, body.get("arg"), timeout_ms


def parse_task(body: Any) -> Any:
    body = _require_object(body, "task")
    _reject_unknown(body, ("task",), "task")
    if "task" not in body:
        raise ApiError("bad_request", "task body needs a task field")
    return body["task"]
