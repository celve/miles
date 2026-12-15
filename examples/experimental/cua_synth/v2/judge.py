"""S5's independent judge: does an end state fulfil the instruction? (design §5, D1).

The judge sees the instruction, the episode's final answer, the material start→end diff and, in frames mode, the
trace's key frames. It never sees the verifier or the spec. It answers ``completed``, ``failed`` or ``cant_tell`` with a
reason, and says whether the instruction itself is clear. Probe states are mutated bundles with no screens, so they are
judged in diff-only mode. Its model is an OpenAI-compatible endpoint of a family other than the author's; which one is
P3's calibration's pick, so the judge takes any ``Generator``.

    judge = Judge(generator, family="glm", author_family="qwen")
    verdict = judge.label(Evidence.of_trace(instruction, trace_dir, masks), masks, context={"state": "rollout:0"})
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from examples.experimental.cua_synth.generator import Generator
from examples.experimental.cua_synth.v2 import snapshot_diff
from examples.experimental.cua_synth.v2.author import change_frames, describe, key_frames
from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Masks, diff, material
from pydantic import BaseModel, ConfigDict, Field

STAGE = "judge"
VERDICTS = ("completed", "failed", "cant_tell")
FRAME_SETS = ("key", "context")
PROMPTS = ("v1", "v2")
CONTEXT_LAST = 3
MAX_CONTEXT_FRAMES = 16

SYSTEM = """You check whether a phone-use agent did what a user asked. You see the user's request, the agent's final
answer, every change the episode made to the phone's state (before and after), and, when given, screenshots from the
episode. Judge the end state alone: whether the phone's state now fulfils the request. How the episode ended and how
many steps it took do not matter.

- "completed": every part of the request holds in the end state, on the record the user means, and nothing the user
  did not ask for was changed in a way they would object to.
- "failed": a part is missing, partial or wrong (a wrong value, or the right value on the wrong record), or the episode
  changed something the user did not ask for.
- "cant_tell": the evidence does not decide it. Say what is missing.

Also rate the request itself: "clear"; "ambiguous" when two reasonable readings lead to different end states; or
"not_visible" when it asks for or names something the user could not have seen on screen.
Reply with one JSON object only."""

SYSTEM_DESKTOP = SYSTEM.replace("phone-use", "desktop-use").replace("phone's state", "desktop's documents and settings")

RULES = """

Read every request strictly:
- A setting, filter, option or field the request did not name that changed is a change the user did not ask for, so
  the verdict is "failed", even when everything the request named also holds.
- When the request names an action (such as bookmark, like, follow, share, reply or delete), only that action counts:
  a different action on the right item is "failed".
- When the request names one record (a particular comment, message, note, contact, event or item), the change must land
  on that record: match its id, author or text in the changes, not only the kind of change. The same action on a
  neighbouring record is "failed"."""


class JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["completed", "failed", "cant_tell"]
    reason: str
    instruction: Literal["clear", "ambiguous", "not_visible"] = Field(
        default="clear", description="whether the request itself can be followed as written"
    )


@dataclass(frozen=True)
class Evidence:
    """One end state as the judge sees it; no ``frames`` is diff-only mode, and ``frame_set`` picks which frames."""

    instruction: str
    start: Bundle
    end: Bundle
    frames: tuple[Path, ...] = ()

    @classmethod
    def of_trace(
        cls, instruction: str, trace_dir: Path, masks: Masks, *, frames: bool = True, frame_set: str = "key"
    ) -> Evidence:
        trace = Trace.load(trace_dir)
        shown = frame_paths(trace, trace_dir, masks, frame_set) if frames else ()
        return cls(instruction, trace.start, trace.last, shown)


@dataclass(frozen=True)
class Judgement:
    verdict: str
    reason: str
    instruction: str
    mode: str  # "frames" or "diff_only"
    call_id: str
    digest: str

    @property
    def decided(self) -> bool:
        return self.verdict != "cant_tell"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Judge:
    """Labels end states through ``generator``, one logged call per distinct prompt; ``prompt`` and ``frame_set``
    are the setup calibration froze, and callers choose a state's frames by ``frame_set``."""

    def __init__(
        self, generator: Generator, *, family: str, author_family: str, prompt: str = "v1", frame_set: str = "key"
    ):
        check_families(family, author_family)
        if prompt not in PROMPTS or frame_set not in FRAME_SETS:
            raise ValueError(f"prompt {prompt!r}, frame_set {frame_set!r}; one of {PROMPTS}, one of {FRAME_SETS}")
        self.generator, self.family = generator, family.strip().lower()
        self.prompt, self.frame_set = prompt, frame_set
        self._seen: dict[str, Judgement] = {}

    def label(self, evidence: Evidence, masks: Masks, *, context: dict | None = None) -> Judgement:
        prompt = messages(evidence, masks, self.prompt)
        digest = _digest(prompt)
        if digest in self._seen:
            return self._seen[digest]
        call_id = f"judge-{digest[:16]}"
        mode = "frames" if evidence.frames else "diff_only"
        reply = self.generator.ask(
            prompt, JudgeReply, stage=STAGE, call_id=call_id, context={**(context or {}), "mode": mode}
        )
        judgement = Judgement(reply.verdict, reply.reason, reply.instruction, mode, call_id, digest)
        self._seen[digest] = judgement
        return judgement


def check_families(judge: str, author: str) -> None:
    """D1: the judge, and the repair that shares its family, is never the author's family."""
    if not judge.strip() or not author.strip():
        raise ValueError("name the judge's and the author's model families")
    if judge.strip().lower() == author.strip().lower():
        raise ValueError(f"the judge's family {judge!r} is the author's: D1 needs another family")


def frame_paths(trace: Trace, trace_dir: Path, masks: Masks, frame_set: str = "key") -> tuple[Path, ...]:
    """The trace's frames of ``frame_set`` that have a screenshot on disk: ``key`` (``author.key_frames``) or
    ``context`` (``context_frames``)."""
    folder = Path(trace_dir) / "frames"
    if frame_set == "key":
        numbers = key_frames(trace, masks)
    elif frame_set == "context":
        numbers = context_frames(trace, masks, [int(p.stem) for p in folder.glob("*.png") if p.stem.isdigit()])
    else:
        raise ValueError(f"frame_set {frame_set!r}; one of {FRAME_SETS}")
    return tuple(p for n in numbers if (p := folder / f"{n}.png").exists())


def context_frames(trace: Trace, masks: Masks, on_disk: Sequence[int]) -> list[int]:
    """Frame 0, each frame where the material change moved and the frame before it (the screen its action was taken
    on), and the last ``CONTEXT_LAST`` frames on disk; past ``MAX_CONTEXT_FRAMES``, the earliest changes are dropped,
    each with its frame before."""
    disk = set(on_disk)
    chosen = {0, *sorted(disk)[-CONTEXT_LAST:]} & disk
    for n in reversed(change_frames(trace, masks)[1:]):
        pair = {n - 1, n} & disk
        if len(chosen | pair) > MAX_CONTEXT_FRAMES:
            break
        chosen |= pair
    return sorted(chosen)


def messages(evidence: Evidence, masks: Masks, prompt: str = "v1") -> list[dict]:
    episode = evidence.end.episode
    body: dict[str, Any] = {
        "request": evidence.instruction,
        "final_answer": episode.answer if episode else None,
        "changes": [describe(c) for c in material(diff(evidence.start, evidence.end), masks)],
        "screenshots": len(evidence.frames) or "none: judge from the changes alone",
        "reply_schema": JudgeReply.model_json_schema(),
    }
    content: list[dict] = [{"type": "text", "text": json.dumps(body, ensure_ascii=False, indent=1)}]
    for path in evidence.frames:
        content.append({"type": "text", "text": f"screenshot {path.stem}"})
        content.append({"type": "image_url", "image_url": {"url": _data_url(path)}})
    system = SYSTEM_DESKTOP if evidence.end.family == "desktop" else SYSTEM
    system += RULES if prompt == "v2" else ""
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def prompt_digest() -> str:
    """What freezing the judge's prompt pins: the modules that build what it sees, constants included."""
    code = "".join(inspect.getsource(sys.modules[f.__module__]) for f in (messages, describe, diff, snapshot_diff.walk))
    return "sha256:" + hashlib.sha256(code.encode()).hexdigest()


def _data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _digest(prompt: Sequence[dict]) -> str:
    return hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
