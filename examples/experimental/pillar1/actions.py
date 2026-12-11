"""Pillar 1's seven screen actions, read from a model reply and turned into X11 input.

A reply holds one action, alone on a line that starts with ``Action:``, written as a call::

    Action: click(x=640, y=360)
    Action: click(812, 94, button="right", count=1)
    Action: drag(x1=100, y1=200, x2=400, y2=200)
    Action: scroll(x=640, y=500, dy=5)
    Action: type(text="nature ambience")
    Action: key(keys="ctrl+l")
    Action: wait(seconds=2)
    Action: done(answer="47")

The call is read with ``ast`` and only literal arguments are accepted. A reply with no such line, more than one, or an
action whose arguments do not fit is a format failure. Points are pixels of the screenshot the model saw, or with
``grid1000`` thousandths of its width and height (0-999, Qwen3-VL's grid); a parsed action always holds screen pixels.
"""

import ast
import inspect
import math
import re
from dataclasses import asdict, dataclass
from typing import Literal

Coordinates = Literal["pixel", "grid1000"]
COORDINATES: tuple[Coordinates, ...] = ("pixel", "grid1000")
GRID = 1000
MAX_WAIT_S = 10.0
MAX_SCROLL = 25
BUTTONS = {"left": "1", "middle": "2", "right": "3"}


class FormatError(ValueError):
    """The reply holds no single valid action; the episode ends as a format failure."""


@dataclass(frozen=True)
class Click:
    x: int
    y: int
    button: str = "left"
    count: int = 1


@dataclass(frozen=True)
class Drag:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class Scroll:
    """``dy`` wheel notches down (negative: up), ``dx`` right (negative: left)."""

    x: int
    y: int
    dx: int = 0
    dy: int = 0


@dataclass(frozen=True)
class Type:
    text: str


@dataclass(frozen=True)
class Key:
    """One key or one chord, in xdotool's names: ``"Return"``, ``"ctrl+l"``."""

    keys: str


@dataclass(frozen=True)
class Wait:
    seconds: float


@dataclass(frozen=True)
class Done:
    answer: str | None = None


Action = Click | Drag | Scroll | Type | Key | Wait | Done
ACTIONS: dict[str, type] = {
    "click": Click,
    "drag": Drag,
    "scroll": Scroll,
    "type": Type,
    "key": Key,
    "wait": Wait,
    "done": Done,
}
NAMES = {cls: name for name, cls in ACTIONS.items()}
_POINTS = {Click: (("x", "y"),), Drag: (("x1", "y1"), ("x2", "y2")), Scroll: (("x", "y"),)}

_ACTION_LINE = re.compile(r"^[ \t>*`]*Action[ \t*]*:(.*)$", re.MULTILINE | re.IGNORECASE)
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
_KEY_NAMES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "super": "super",
    "win": "super",
    "windows": "super",
    "meta": "super",
    "cmd": "super",
    "command": "super",
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "space": "space",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "arrowup": "Up",
    "arrowdown": "Down",
    "arrowleft": "Left",
    "arrowright": "Right",
    "pageup": "Prior",
    "page_up": "Prior",
    "pgup": "Prior",
    "pagedown": "Next",
    "page_down": "Next",
    "pgdn": "Next",
    "home": "Home",
    "end": "End",
    "insert": "Insert",
    **{f"f{n}": f"F{n}" for n in range(1, 13)},
}
_MODIFIERS = frozenset({"ctrl", "alt", "shift", "super"})


def parse(reply: str, *, screen: tuple[int, int], coordinates: Coordinates = "pixel") -> Action:
    """The one action of ``reply``, its points in pixels of ``screen`` (width, height); else ``FormatError``."""
    text = _THINKING.sub("", reply).rpartition("</think>")[2]
    lines = _ACTION_LINE.findall(text)
    if len(lines) != 1:
        raise FormatError(f"a reply needs exactly one 'Action:' line, found {len(lines)}")
    name, args, kwargs = _call(lines[0])
    cls = ACTIONS[name]
    try:
        bound = inspect.signature(cls).bind(*args, **kwargs)
    except TypeError as e:
        raise FormatError(f"{name}: {e}") from None
    bound.apply_defaults()
    values = dict(bound.arguments)
    for pair in _POINTS.get(cls, ()):
        for axis, field in zip(screen, pair, strict=True):
            values[field] = _point(values[field], axis, coordinates, f"{name}.{field}")
    return _checked(cls, values)


def _call(line: str) -> tuple[str, list, dict]:
    try:
        node = ast.parse(line.strip(" \t*`"), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise FormatError(f"not a call: {line[:200]!r}") from None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ACTIONS):
        raise FormatError(f"not one of {', '.join(ACTIONS)}: {line[:200]!r}")
    name = node.func.id
    if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
        raise FormatError(f"{name}: no * or ** arguments")
    keywords = [k.arg for k in node.keywords]
    if len(set(keywords)) != len(keywords):
        raise FormatError(f"{name}: an argument is given twice")
    try:
        args = [ast.literal_eval(a) for a in node.args]
        kwargs = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        raise FormatError(f"{name}: arguments must be literals") from None
    return name, args, kwargs


def _number(value, where: str) -> float:
    # an int never overflows here; math.isfinite(10**400) would
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or isinstance(value, float)
        and not math.isfinite(value)
    ):
        raise FormatError(f"{where} must be a number, not {value!r}")
    return value


def _point(value, size: int, coordinates: Coordinates, where: str) -> int:
    value = _number(value, where)
    if coordinates == "grid1000":
        if not 0 <= value < GRID:
            raise FormatError(f"{where}={value} is off the 0-{GRID - 1} grid")
        return int(value * size / GRID)
    pixel = round(value)
    if not 0 <= pixel < size:
        raise FormatError(f"{where}={value} is off the {size}-pixel screen")
    return pixel


def _integer(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FormatError(f"{where} must be an integer, not {value!r}")
    return value


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise FormatError(f"{where} must be a non-empty string, not {value!r}")
    return value


def _checked(cls: type, values: dict) -> Action:
    if cls is Click:
        if not isinstance(values["button"], str) or values["button"] not in BUTTONS:
            raise FormatError(f"click.button must be one of {', '.join(BUTTONS)}, not {values['button']!r}")
        if _integer(values["count"], "click.count") not in (1, 2, 3):
            raise FormatError(f"click.count must be 1, 2 or 3, not {values['count']}")
    elif cls is Scroll:
        dx, dy = _integer(values["dx"], "scroll.dx"), _integer(values["dy"], "scroll.dy")
        if (dx, dy) == (0, 0) or max(abs(dx), abs(dy)) > MAX_SCROLL:
            raise FormatError(f"scroll needs dx or dy between -{MAX_SCROLL} and {MAX_SCROLL}, not 0")
    elif cls is Type:
        _text(values["text"], "type.text")
    elif cls is Key:
        values["keys"] = _keys(_text(values["keys"], "key.keys"))
    elif cls is Wait:
        if not 0 < _number(values["seconds"], "wait.seconds") <= MAX_WAIT_S:
            raise FormatError(f"wait.seconds must be above 0 and at most {MAX_WAIT_S:g}, not {values['seconds']}")
    elif cls is Done and values["answer"] is not None and not isinstance(values["answer"], str):
        raise FormatError(f"done.answer must be a string, not {values['answer']!r}")
    return cls(**values)


def _keys(keys: str) -> str:
    chord = re.sub(r"\s*\+\s*", "+", keys.strip())
    if not chord or any(c.isspace() for c in chord):
        raise FormatError(f"key.keys must be one key or one combination, not {keys!r}")
    parts = chord.split("+")
    if not all(parts):
        raise FormatError(f"key.keys has an empty key in {keys!r}")
    names = [_KEY_NAMES.get(p.lower(), p) for p in parts]
    # "ctrl+L" means ctrl+l: xdotool would add shift for the capital
    if len(names) > 1 and len(names[-1]) == 1 and names[-1].isupper() and "shift" not in names:
        names[-1] = names[-1].lower()
    return "+".join(names)


def xdotool_argv(action: Action) -> list[str]:
    """The xdotool arguments that perform a pointer or key action; ``Type``, ``Wait`` and ``Done`` have none."""
    if isinstance(action, Click):
        point = ["mousemove", str(action.x), str(action.y)]
        return [*point, "click", "--repeat", str(action.count), "--delay", "80", BUTTONS[action.button]]
    if isinstance(action, Drag):
        # ten steps over 0.2 s: MobileGym's swipes ignore a single jump
        argv = ["mousemove", str(action.x1), str(action.y1), "mousedown", "1"]
        for i in range(1, 11):
            x, y = action.x1 + (action.x2 - action.x1) * i // 10, action.y1 + (action.y2 - action.y1) * i // 10
            argv += ["sleep", "0.02", "mousemove", str(x), str(y)]
        return [*argv, "mouseup", "1"]
    if isinstance(action, Scroll):
        argv = ["mousemove", str(action.x), str(action.y)]
        for notches, forward, back in ((action.dy, "5", "4"), (action.dx, "7", "6")):
            if notches:
                argv += ["click", "--repeat", str(abs(notches)), "--delay", "40", forward if notches > 0 else back]
        return argv
    if isinstance(action, Key):
        return ["key", "--delay", "80", action.keys]
    raise ValueError(f"{type(action).__name__} is not sent through xdotool")


def describe(action: Action) -> str:
    """The action as one call, as the model would write it."""
    args = ", ".join(f"{name}={value!r}" for name, value in asdict(action).items())
    return f"{NAMES[type(action)]}({args})"
