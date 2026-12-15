"""S5's verifier-only repair: a revised spec from the states where the verifier and the judge disagree (design §5).

The instruction and the required entries froze when S3 ended. A repair may only add, drop or reclass incidental and
forbidden entries and change match modes; every required entry, and every entry a literal binds, keeps its index and
its content otherwise, and no entry becomes required. Fixed code then compiles the revised spec, as for the author. The
packet holds the disagreements alone, never the held-out evidence, which the caller leaves out.

    packet = build_packet(spec, start, explorer_end, masks, disagreeing_states)
    revised = Repairer(generator, family="glm").repair(frozen, spec, packet, start, explorer_end)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from examples.experimental.cua_synth.generator import Generator
from examples.experimental.cua_synth.v2.author import describe
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import Masks, diff, material
from examples.experimental.cua_synth.v2.spec import DesktopEntry, Entry, Spec, SpecError, compile_spec
from pydantic import BaseModel, ConfigDict, model_validator

STAGE = "repair"
FREE = ("match", "options")

SYSTEM = """You repair the checker of a phone-use task. The task's checker is compiled from a spec: one entry per
changed field, "required" (the request asks for it), "incidental" (allowed, not asked) or "forbidden"; any change the
spec does not list is forbidden. An independent judge read some end states differently from the checker; you see each
such state's changes, the checker's verdict and the judge's reason.

Revise the spec so the checker agrees with the judge where the judge is right. You may only:
- add, remove or reclass "incidental" and "forbidden" entries (an incidental field is a single value, or a record
  added or removed whole);
- change an entry's "match" between "exact" and "any_of" (with "options" the request itself names).
Never change the request, never add a required entry, and keep every required entry at its position with its path,
entity, key, field and value. Reply with one JSON object only: the whole revised entry list and your reason."""

SYSTEM_DESKTOP = SYSTEM.replace("phone-use", "desktop-use")


class RepairReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: list[Entry]
    reason: str

    @model_validator(mode="before")
    @classmethod
    def _unnumbered(cls, body: Any) -> Any:
        """The packet numbers each entry (``index``), which a reply may copy back; the order already carries it."""
        if isinstance(body, dict) and isinstance(body.get("entries"), list):
            entries = [
                {k: v for k, v in e.items() if k != "index"} if isinstance(e, dict) else e for e in body["entries"]
            ]
            return {**body, "entries": entries}
        return body


class DesktopRepairReply(RepairReply):
    entries: list[DesktopEntry]


def build_packet(spec: Spec, start: Bundle, explorer_end: Bundle, masks: Masks, states: Sequence[Any]) -> dict:
    """What repair reads: the spec, the explorer's change, and each disagreeing state (``id``, ``kind``, ``start``,
    ``end``, ``score`` and ``judgement``)."""
    return {
        "instruction": spec.instruction,
        "entries": [{"index": i, **e.model_dump(by_alias=True, mode="json")} for i, e in enumerate(spec.entries)],
        "explorer_changes": [describe(c) for c in material(diff(start, explorer_end), masks)],
        "disagreements": [
            {
                "state": s.id,
                "kind": s.kind,
                "checker": "passes" if s.score == 1.0 else "fails",
                "judge": s.judgement.verdict,
                "judge_reason": s.judgement.reason,
                "changes": [describe(c) for c in material(diff(s.start, s.end), masks)],
            }
            for s in states
        ],
    }


def check_frozen(frozen: Spec, entries: Sequence[Entry]) -> None:
    """Raise ``SpecError`` when ``entries`` change what S3 froze."""
    kept = {i for i, e in enumerate(frozen.entries) if e.cls == "required"} | {b.entry for b in frozen.literals}
    for i in sorted(kept):
        if i >= len(entries) or _frozen_part(entries[i]) != _frozen_part(frozen.entries[i]):
            raise SpecError(f"entry {i} is frozen: a repair changes only its match")
    added = [i for i, e in enumerate(entries) if i not in kept and e.cls == "required"]
    if added:
        raise SpecError(f"entries {added}: a repair adds no required entry")


class Repairer:
    def __init__(self, generator: Generator, *, family: str):
        self.generator, self.family = generator, family.strip().lower()

    def repair(
        self,
        frozen: Spec,
        spec: Spec,
        packet: dict,
        start: Bundle,
        explorer_end: Bundle,
        *,
        context: dict | None = None,
        during: Sequence[Bundle] = (),
    ) -> tuple[Spec, str]:
        """The revised spec and the model's reason; a reply that breaks the freeze or does not compile raises, logged."""

        def revised(reply: RepairReply) -> Spec:
            return spec.model_copy(update={"entries": list(reply.entries)})

        def check(reply: RepairReply) -> RepairReply:
            check_frozen(frozen, reply.entries)
            compile_spec(revised(reply), start, explorer_end, during)
            return reply

        reply = self.generator.ask(
            messages(packet, start.family), _reply(start.family), stage=STAGE, context=context, check=check
        )
        return revised(reply), reply.reason


def messages(packet: dict, family: str = "mobilegym") -> list[dict]:
    body = {**packet, "reply_schema": _reply(family).model_json_schema()}
    return [
        {"role": "system", "content": SYSTEM_DESKTOP if family == "desktop" else SYSTEM},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False, indent=1)},
    ]


def _frozen_part(entry: Entry) -> dict:
    return entry.model_dump(by_alias=True, mode="json", exclude=set(FREE))


def _reply(family: str) -> type[RepairReply]:
    return DesktopRepairReply if family == "desktop" else RepairReply
