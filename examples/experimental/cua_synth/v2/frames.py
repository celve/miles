"""What each screenshot of a trace showed: the frame-text files the explore driver saves beside a trace's bundles.

``<trace>/frames/<frame>.json`` (``cua_synth.v2.frame/1``) holds the page's text elements at that screenshot, with their
boxes in X11 screen pixels and whether the element cut its text short; ``<frame>.png`` beside it is the screenshot.

    frames = load_frames(trace_dir)
    shown_on(frames, "Alice Chen")          # the first frame index showing it whole, else None
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

FRAME_SCHEMA = "cua_synth.v2.frame/1"


@dataclass(frozen=True)
class Text:
    text: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    truncated: bool = False


@dataclass(frozen=True)
class Frame:
    frame: int
    viewport: tuple[int, int]
    texts: tuple[Text, ...]

    @classmethod
    def from_dict(cls, body: dict) -> Frame:
        if body.get("schema") != FRAME_SCHEMA:
            raise ValueError(f"frame schema {body.get('schema')!r} is not {FRAME_SCHEMA!r}")
        texts = tuple(Text(t["text"], tuple(t["box"]), bool(t.get("truncated"))) for t in body["texts"])
        return cls(int(body["frame"]), tuple(body["viewport"]), texts)

    def to_dict(self) -> dict:
        texts = [{"text": t.text, "box": list(t.box), "truncated": t.truncated} for t in self.texts]
        return {"schema": FRAME_SCHEMA, "frame": self.frame, "viewport": list(self.viewport), "texts": texts}

    def shows(self, needle: str) -> bool:
        """Whether one whole, untruncated text element inside the viewport holds ``needle``."""
        width, height = self.viewport
        want = _norm(needle)
        return bool(want) and any(
            holds(t.text, needle)
            and not t.truncated
            and 0 <= t.box[0] < t.box[2] <= width
            and 0 <= t.box[1] < t.box[3] <= height
            for t in self.texts
        )


def load_frames(trace_dir: Path) -> list[Frame]:
    """The trace's frame-text files in frame order; none when the trace saved none."""
    folder = Path(trace_dir) / "frames"
    frames = [Frame.from_dict(json.loads(p.read_text())) for p in folder.glob("*.json")] if folder.is_dir() else []
    return sorted(frames, key=lambda f: f.frame)


def shown_on(frames: list[Frame], needle: str) -> int | None:
    return next((f.frame for f in frames if f.shows(needle)), None)


# one number as it reads: a sign no Latin letter or digit precedes (Room-30 is a name, 为-30 a negative), a leading
# decimal point and clock or decimal parts belong to it
NUMBER = re.compile(r"(?:(?<![0-9A-Za-z])[-+−])?(?:\d+(?:[.,:]\d+)*|[.,]\d+(?:[.,:]\d+)*)")


def numbers(text: str) -> list[str]:
    """The numbers ``text`` reads as, each whole and spelled as NFKC gives it: "-30", "－30", ".30" and "20:30" are
    not "30"."""
    return [m.group() for m in NUMBER.finditer(unicodedata.normalize("NFKC", text))]


def holds(text: str, needle: str) -> bool:
    """Whether ``text`` holds ``needle`` as a whole token: a number as one of the numbers it reads as, with no Latin
    letter next to it, and other text with no Latin letter or digit, sign or number part running on at an edge where
    the needle has one ("30" is not in "12306", "30.5", "-30" or "20:30")."""
    want, said = _norm(needle), _norm(text)
    if not want:
        return False
    if NUMBER.fullmatch(want):
        return any(m.group() == want and not re.match(r"[a-z]", said[m.end() : m.end() + 1])
                   and not re.match(r"[a-z]", said[max(m.start() - 1, 0) : m.start()])
                   for m in NUMBER.finditer(said))  # fmt: skip
    before = r"(?<![0-9a-z])(?<![0-9][.,:])(?<![-+−.,])" if re.match(r"[0-9a-z]", want) else ""
    after = r"(?![0-9a-z])(?![.,:][0-9])" if re.search(r"[0-9a-z]$", want) else ""
    return re.search(before + re.escape(want) + after, said) is not None


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
