"""Evidence bundles: the state a v2 verifier reads, saved so any verifier can be scored again off the sandbox.

A ``Bundle`` is one capture of a family's named state sources, stamped with the step (actions taken) and the frame
(the screenshot the state follows) it was read at, and, on an episode's last capture, the episode's facts. Sources by
family:

- ``mobilegym``: ``apps`` and ``os``, the whole ``__SIM__.getState()``, and ``route``, the foreground route. A start
  bundle holds the judge's own initial observation, read at reset, with ``frame`` None and ``step`` 0.

- ``desktop``: ``files``, ``config`` and ``gsettings`` (``desktop_evidence``), and ``gate``, the typed-code gate's
  reason or None. A desktop trace holds a start bundle and an end bundle, the end one read after the settle step.

A ``Trace`` is one episode's bundles in a directory: ``trace.json`` names the record, template and actions, and each
bundle is a gzipped JSON file beside it, written as the episode runs so an early exit keeps what was captured:

    writer = TraceWriter(path, family="mobilegym", record=record, template=alias)
    writer.add(bundle)                    # kind "start", then "step" per action, then "end"
    trace = Trace.load(path)              # trace.start, trace.steps, trace.end, trace.actions
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.v2.snapshot_diff import BUNDLE_SCHEMA

SCHEMA = BUNDLE_SCHEMA
TRACE_SCHEMA = "cua_synth.v2.trace/1"
FAMILY_SOURCES = {"mobilegym": ("apps", "os", "route"), "desktop": ("files", "config", "gsettings", "gate")}
KINDS = ("start", "step", "end")


class BundleError(ValueError):
    """A bundle or trace that does not follow its schema."""


@dataclass(frozen=True)
class Episode:
    """How an episode ended: ``stop_reason`` as MobileGym names it (``x11_chrome.session.STOP_REASONS``, on desktop
    too), the actions taken, and the agent's answer."""

    stop_reason: str
    steps: int
    answer: str | None = None

    @classmethod
    def from_dict(cls, body: Mapping) -> Episode:
        stop_reason, steps, answer = body.get("stop_reason"), body.get("steps"), body.get("answer")
        if not isinstance(stop_reason, str) or isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise BundleError(f"an episode is a stop reason and a step count, not {dict(body)!r}")
        if answer is not None and not isinstance(answer, str):
            raise BundleError(f"an episode's answer is a string or null, not {answer!r}")
        return cls(stop_reason, steps, answer)


@dataclass(frozen=True)
class Bundle:
    family: str
    kind: str
    sources: Mapping[str, Any]
    step: int
    frame: int | None = None
    episode: Episode | None = None
    # where it came from: task id, template, action, capture time, how the episode exited
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        expected = FAMILY_SOURCES.get(self.family)
        if expected is None:
            raise BundleError(f"no bundle family {self.family!r}; known: {sorted(FAMILY_SOURCES)}")
        if self.kind not in KINDS:
            raise BundleError(f"bundle kind {self.kind!r} is not one of {KINDS}")
        if set(self.sources) != set(expected):
            raise BundleError(f"a {self.family} bundle holds the sources {expected}, not {sorted(self.sources)}")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise BundleError(f"step must be a non-negative integer, not {self.step!r}")
        if self.frame is not None and (isinstance(self.frame, bool) or not isinstance(self.frame, int)):
            raise BundleError(f"frame must be an integer or null, not {self.frame!r}")

    @classmethod
    def from_snapshot(cls, family: str, kind: str, snapshot: Mapping, meta: Mapping | None = None) -> Bundle:
        """A bundle from the X11 guest's ``/snapshot`` answer: ``{state: {apps, os}, route, frame, step, episode}``."""
        state = snapshot.get("state") or {}
        episode = snapshot.get("episode")
        return cls(
            family=family,
            kind=kind,
            sources={
                "apps": state.get("apps") or {},
                "os": state.get("os") or {},
                "route": snapshot.get("route") or {},
            },
            step=snapshot.get("step", 0),
            frame=snapshot.get("frame"),
            episode=None if episode is None else Episode.from_dict(episode),
            meta=dict(meta or {}),
        )

    def with_episode(self, episode: Episode | None) -> Bundle:
        return dataclasses.replace(self, episode=episode)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "family": self.family,
            "kind": self.kind,
            "step": self.step,
            "frame": self.frame,
            "episode": None if self.episode is None else dataclasses.asdict(self.episode),
            "meta": dict(self.meta),
            "sources": dict(self.sources),
        }

    @classmethod
    def from_dict(cls, body: Mapping) -> Bundle:
        if body.get("schema") != SCHEMA:
            raise BundleError(f"bundle schema {body.get('schema')!r} is not {SCHEMA!r}")
        episode = body.get("episode")
        return cls(
            family=body.get("family"),
            kind=body.get("kind"),
            sources=body.get("sources") or {},
            step=body.get("step"),
            frame=body.get("frame"),
            episode=None if episode is None else Episode.from_dict(episode),
            meta=body.get("meta") or {},
        )

    def save(self, path: Path) -> None:
        data = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
        _write_atomic(Path(path), gzip.compress(data, mtime=0))

    @classmethod
    def load(cls, path: Path) -> Bundle:
        return cls.from_dict(json.loads(gzip.decompress(Path(path).read_bytes())))


class TraceWriter:
    """Writes one episode's bundles as they are captured; ``trace.json`` is rewritten after each one."""

    def __init__(self, path: Path, *, family: str, record: Mapping, template: str | None = None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.body = {
            "schema": TRACE_SCHEMA,
            "family": family,
            "template": template,
            "record": dict(record),
            "bundles": [],
            "errors": [],
        }
        self._write()

    def add(self, bundle: Bundle) -> None:
        if bundle.family != self.body["family"]:
            raise BundleError(f"a {bundle.family} bundle in a {self.body['family']} trace")
        names = self.body["bundles"]
        if (bundle.kind == "start") != (not names) or (names and names[-1].startswith("end")):
            raise BundleError(f"a {bundle.kind} bundle after {names[-1] if names else 'nothing'}")
        name = "start" if bundle.kind == "start" else "end" if bundle.kind == "end" else f"step-{bundle.step:03d}"
        bundle.save(self.path / f"{name}.json.gz")
        names.append(f"{name}.json.gz")
        self._write()

    def error(self, what: str) -> None:
        """A capture that failed: the trace keeps what came before it."""
        self.body["errors"].append(what)
        self._write()

    def _write(self) -> None:
        text = json.dumps(self.body, ensure_ascii=False, indent=1, sort_keys=True)
        _write_atomic(self.path / "trace.json", text.encode())


@dataclass(frozen=True)
class Trace:
    family: str
    template: str | None
    record: Mapping[str, Any]
    start: Bundle
    steps: tuple[Bundle, ...]
    end: Bundle | None
    errors: tuple[str, ...] = ()

    @property
    def actions(self) -> list[dict]:
        """Each step's action as the harness observed it: ``{"name": ..., "args": {...}}``; a desktop trace, which
        captures no step, lists them on its end bundle."""
        if self.family == "desktop" and not self.steps and self.end is not None:
            return list(self.end.meta.get("actions") or [])
        return [b.meta.get("action") for b in self.steps]

    @property
    def last(self) -> Bundle:
        """The episode's final state: the end bundle, else the last one captured."""
        return self.end or (self.steps[-1] if self.steps else self.start)

    @classmethod
    def load(cls, path: Path) -> Trace:
        path = Path(path)
        body = json.loads((path / "trace.json").read_text())
        if body.get("schema") != TRACE_SCHEMA:
            raise BundleError(f"trace schema {body.get('schema')!r} is not {TRACE_SCHEMA!r}")
        bundles = [Bundle.load(path / name) for name in body["bundles"]]
        if not bundles or bundles[0].kind != "start":
            raise BundleError(f"{path} holds no start bundle")
        end = bundles[-1] if bundles[-1].kind == "end" else None
        return cls(
            family=body["family"],
            template=body.get("template"),
            record=body["record"],
            start=bundles[0],
            steps=tuple(b for b in bundles if b.kind == "step"),
            end=end,
            errors=tuple(body.get("errors") or ()),
        )


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
