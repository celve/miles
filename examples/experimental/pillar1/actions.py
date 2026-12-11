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

The call is read with ``ast`` and only literal arguments are accepted. Names and spellings that can mean only one of
the seven (``double_click``, ``right-click``, ``press``, ``drag(x=, y=, x=, y=)``, ...) are read as that action; a
reply with no such line, more than one, or an action whose arguments do not fit is a format failure. Points are
pixels of the screenshot the model saw, or with ``grid1000`` thousandths of its width and height (0-1000, Qwen3-VL's
grid); a parsed action always holds screen pixels.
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
    seconds: float = 3.0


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

# Names the model writes for one of the seven, with the arguments the name implies (keys: lowercase, no ' ', '_', '-').
_ALIASES: dict[str, tuple[str, dict]] = {
    **{name: (name, {}) for name in ACTIONS},
    "leftclick": ("click", {"button": "left"}),
    "rightclick": ("click", {"button": "right"}),
    "middleclick": ("click", {"button": "middle"}),
    "doubleclick": ("click", {"count": 2}),
    "tripleclick": ("click", {"count": 3}),
    "press": ("key", {}),
    "hotkey": ("key", {}),
    "swipe": ("drag", {}),
    "finish": ("done", {}),
}
_ARGUMENT_NAMES = {
    "drag": {
        **dict.fromkeys(("start_x", "from_x", "startX", "fromX"), "x1"),
        **dict.fromkeys(("start_y", "from_y", "startY", "fromY"), "y1"),
        **dict.fromkeys(("end_x", "to_x", "endX", "toX"), "x2"),
        **dict.fromkeys(("end_y", "to_y", "endY", "toY"), "y2"),
    },
    "scroll": {"delta_x": "dx", "delta_y": "dy"},
    "key": {"key": "keys"},
    "wait": {"time": "seconds", "duration": "seconds"},
}
# The actions whose one argument is a string, which the model often leaves unquoted: type(text=New York).
_STRING_FIELDS = {"type": "text", "key": "keys", "done": "answer"}
_RAW_STRING = re.compile(r"\(\s*(?:([A-Za-z_]\w*)\s*=\s*)?(.*?)\s*\)\s*", re.DOTALL)
# A comma before a name= or next to a quote starts another argument: text=New York, "Boston".
_ANOTHER_ARGUMENT = re.compile(r",\s*[A-Za-z_]\w*\s*=(?!=)|[\"']\s*,|,\s*[\"']")
# Every word, or pair of words, that a ( follows: the names a second call in the text would carry.
_CALLED_NAMES = re.compile(r"(?<![A-Za-z])(?=([A-Za-z]+(?:[ _-][A-Za-z]+)?)\s*\()")
_CALL_NAME = re.compile(r"\s*([A-Za-z]+(?:[ _-][A-Za-z]+)*)\s*(\(.*)$", re.DOTALL)
_BARE_DONE = re.compile(r"\s*(?:done|finish)\s*(?:\(\s*\))?[.!]?\s*$", re.IGNORECASE)
_ACTION_LINE = re.compile(r"[ \t>*`]*Action[ \t*]*:(.*)", re.IGNORECASE)
# The label may also end a line of prose: "... from the Invoice Replies folder. Action: click(x=1460, y=41)".
_INLINE_ACTION = re.compile(r"\bAction[ \t*]*:(.*)")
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
    lines = _labelled_lines(text) or _bare_call(text)
    if len(lines) != 1:
        raise FormatError(f"a reply needs exactly one 'Action:' line, found {len(lines)}")
    name, args, kwargs, implied = _call(lines[0])
    cls = ACTIONS[name]
    signature = inspect.signature(cls)
    try:
        bound = signature.bind_partial(*args, **kwargs)
        for field, value in implied.items():
            given = bound.arguments.setdefault(field, value)
            if (given.lower() if isinstance(given, str) else given) != value:
                raise TypeError(f"the name says {field}={value!r}, the call {field}={given!r}")
        bound = signature.bind(**bound.arguments)
    except TypeError as e:
        raise FormatError(f"{name}: {e}") from None
    bound.apply_defaults()
    values = dict(bound.arguments)
    for pair in _POINTS.get(cls, ()):
        for axis, field in zip(screen, pair, strict=True):
            values[field] = _point(values[field], axis, coordinates, f"{name}.{field}")
    return _checked(cls, values)


def _labelled_lines(text: str) -> list[str]:
    """What follows the first Action: label on each line that has one; later labels on that line are the call's text."""
    found = (_ACTION_LINE.match(line) or _INLINE_ACTION.search(line) for line in text.splitlines())
    return [match.group(1) for match in found if match]


def _bare_call(text: str) -> list[str]:
    """A reply that is nothing but one call of an action, its Action: label left out: click(x=882, y=88)."""
    stripped = text.strip(" \t\r\n*`")
    match = None if "\n" in stripped else _CALL_NAME.fullmatch(stripped)
    return [stripped] if match and re.sub(r"[ _-]", "", match.group(1)).lower() in _ALIASES else []


def _call(line: str) -> tuple[str, list, dict, dict]:
    """The action's name, its literal arguments under the action's own names, and the arguments its alias implies."""
    line = line.strip(" \t*`")
    if _BARE_DONE.fullmatch(line):
        return "done", [], {}, {}
    match = _CALL_NAME.match(line)
    alias = _ALIASES.get(re.sub(r"[ _-]", "", match.group(1)).lower()) if match else None
    if alias is None:
        raise FormatError(f"not one of {', '.join(ACTIONS)}: {line[:200]!r}")
    name, implied = alias
    source, field = name + match.group(2), _STRING_FIELDS.get(name)
    try:
        node = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        if (raw := _raw_string(name, match.group(2))) is not None:
            return name, [], raw, implied
        raise FormatError(f"not a call: {line[:200]!r}") from None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name):
        raise FormatError(f"not one call of {name}: {line[:200]!r}")
    # the parser drops a comment, so click(1, 2) # or click(3, 4) would otherwise read as its first call
    if ast.get_source_segment(source, node) != source.rstrip():
        raise FormatError(f"text after the call of {name}: {line[:200]!r}")
    if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
        raise FormatError(f"{name}: no * or ** arguments")
    keywords = _argument_names(name, [k.arg for k in node.keywords])
    if len(set(keywords)) != len(keywords):
        raise FormatError(f"{name}: an argument is given twice")
    try:
        args = [_literal(a, source, i == 0 and field is not None) for i, a in enumerate(node.args)]
        kwargs = {k: _literal(v.value, source, k == field) for k, v in zip(keywords, node.keywords, strict=True)}
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        if _one_unquoted_argument(node) and (raw := _raw_string(name, match.group(2))) is not None:
            return name, [], raw, implied
        raise FormatError(f"{name}: arguments must be literals") from None
    return name, args, kwargs, implied


def _literal(node: ast.expr, source: str, text: bool):
    """``node``'s value; a number given as a text argument is that text as written, so type(text=0) types 0."""
    value = ast.literal_eval(node)
    if text and isinstance(value, int | float) and not isinstance(value, bool):
        return ast.get_source_segment(source, node)
    return value


def _raw_string(name: str, arguments: str) -> dict | None:
    """The one string argument of a type, key or done call, taken as written when it is not a literal.

    Text holding another argument (``, name=`` or a quote next to a comma), another action (``Action:`` or a call of
    one), a quote that closes the call before its end (``")``), or unquoted text with unbalanced parentheses, is more
    than one argument or call, so None."""
    field = _STRING_FIELDS.get(name)
    match = _RAW_STRING.fullmatch(arguments) if field else None
    if match is None or _ARGUMENT_NAMES.get(name, {}).get(match.group(1), match.group(1)) not in (None, field):
        return None
    value = match.group(2)
    if _ANOTHER_ARGUMENT.search(value) or _names_an_action(value):
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        inner = value[1:-1]
        return None if re.search(re.escape(value[0]) + r"\s*\)", inner) else {field: inner}
    return {field: value} if _balanced(value) else None


def _names_an_action(text: str) -> bool:
    if re.search(r"\bAction\s*:", text, re.IGNORECASE):
        return True
    return any(re.sub(r"[ _-]", "", m.group(1)).lower() in _ALIASES for m in _CALLED_NAMES.finditer(text))


def _one_unquoted_argument(node: ast.Call) -> bool:
    """A call with one argument and no string in it: type(text=Chicago), key(keys=ctrl+l), not "a" or "b"."""
    arguments = [*node.args, *(k.value for k in node.keywords)]
    return len(arguments) == 1 and not any(
        isinstance(n, ast.Constant) and isinstance(n.value, str) for n in ast.walk(arguments[0])
    )


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth < 0:
            return False
    return depth == 0


def _argument_names(name: str, keywords: list[str]) -> list[str]:
    """``keywords`` under the action's own names; a drag's first ``x``/``y`` is its start and the second its end."""
    renamed = [_ARGUMENT_NAMES.get(name, {}).get(k, k) for k in keywords]
    if name == "drag":
        seen = {"x": 0, "y": 0}
        for i, k in enumerate(renamed):
            if k in seen:
                seen[k] += 1
                renamed[i] = f"{k}{seen[k]}"
    return renamed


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
        if not 0 <= value <= GRID:
            raise FormatError(f"{where}={value} is off the 0-{GRID} grid")
        # 1000, which Qwen3-VL also writes, is the last pixel
        return min(int(value * size / GRID), size - 1)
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
        if isinstance(values["button"], str):
            values["button"] = values["button"].lower()
        if not isinstance(values["button"], str) or values["button"] not in BUTTONS:
            raise FormatError(f"click.button must be one of {', '.join(BUTTONS)}, not {values['button']!r}")
        if _integer(values["count"], "click.count") not in (1, 2, 3):
            raise FormatError(f"click.count must be 1, 2 or 3, not {values['count']}")
    elif cls is Scroll:
        dx, dy = _integer(values["dx"], "scroll.dx"), _integer(values["dy"], "scroll.dy")
        if (dx, dy) == (0, 0):
            raise FormatError("scroll needs dx or dy, not both 0")
        # a longer scroll keeps its direction and is cut to the most one turn may scroll
        values["dx"], values["dy"] = (max(-MAX_SCROLL, min(MAX_SCROLL, d)) for d in (dx, dy))
    elif cls is Type:
        _text(values["text"], "type.text")
    elif cls is Key:
        values["keys"] = _keys(_text(values["keys"], "key.keys"))
    elif cls is Wait:
        if not _number(values["seconds"], "wait.seconds") > 0:
            raise FormatError(f"wait.seconds must be above 0, not {values['seconds']}")
        values["seconds"] = min(values["seconds"], MAX_WAIT_S)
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
