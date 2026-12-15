"""Real explorer-like traces and fixture author replies for the v2 author, compiler and S3.4 gate tests.

``fixtures/parity_r4.json.gz`` holds eleven LIN-3986 parity traces recorded on the X11 MobileGym template
``mobilegym-x11-57da304ea4`` (run r4) and ``notes.rename``, a scripted retitle of the note 购物清单 recorded live on the
same template, packed against a shared base state, with the r4 run's no-op masks. Packing gives a
top-level app or os key no bundle of a trace changed the base trace's value: resets differ only in clock-seeded strings
there, and an untouched key never reaches a diff. ``write_trace`` unpacks one into a trace directory ``Trace.load`` reads.
"""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path

from examples.experimental.cua_synth.v2.bundle import Bundle, Trace
from examples.experimental.cua_synth.v2.diff import Masks
from examples.experimental.cua_synth.v2.frames import Frame, Text
from examples.experimental.cua_synth.v2.spec import AuthorReply

FIXTURE = Path(__file__).parent / "fixtures" / "parity_r4.json.gz"
# two LIN-3992 S4 rollouts that post the same WeChat moment about a minute apart, packed the same way
WECHAT = Path(__file__).parent / "fixtures" / "wechat_moments.json.gz"
# LIN-3995's P2 funnel try calendar/create@0 (template mobilegym-x11-57da304ea4): one event added to an empty list
CALENDAR = Path(__file__).parent / "fixtures" / "calendar_create.json.gz"
SMS30 = Path(__file__).parent / "fixtures" / "sms30.json.gz"
GALLERY_DELETE = Path(__file__).parent / "fixtures" / "gallery_delete.json.gz"
# LIN-3995's round-2 try x/communicate@0 (template mobilegym-x11-57da304ea4): a reply added to the id-keyed map x.posts
X_REPLY = Path(__file__).parent / "fixtures" / "x_reply.json.gz"
VIEWPORT = (576, 1280)


@functools.cache
def _packed(fixture: Path = FIXTURE) -> dict:
    return json.loads(gzip.decompress(fixture.read_bytes()))


def masks(app: str) -> Masks:
    return Masks.from_dict(_packed()["masks"][app])


def write_trace(trace_id: str, out: Path, frames: list[Frame] = (), fixture: Path = FIXTURE) -> Path:
    """The packed trace unpacked into ``out`` as ``TraceWriter`` writes one, with ``frames`` as its frame texts."""
    packed, base = _packed(fixture)["traces"][trace_id], _packed(fixture)["base"]
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for body in packed["bundles"]:
        sources = {"route": body["sources"]["route"]}
        for part in ("apps", "os"):
            kept = {k: v for k, v in base[part].items() if k not in body["sources"][part + "_removed"]}
            sources[part] = kept | body["sources"][part]
        bundle = Bundle.from_dict({**body, "sources": sources})
        name = "start" if bundle.kind == "start" else "end" if bundle.kind == "end" else f"step-{bundle.step:03d}"
        bundle.save(out / f"{name}.json.gz")
        names.append(f"{name}.json.gz")
    (out / "trace.json").write_text(json.dumps({**packed["trace"], "bundles": names}, ensure_ascii=False))
    if frames:
        (out / "frames").mkdir(exist_ok=True)
        for frame in frames:
            (out / "frames" / f"{frame.frame}.json").write_text(json.dumps(frame.to_dict(), ensure_ascii=False))
    return out


def load(trace_id: str, tmp_path: Path, frames: list[Frame] = (), fixture: Path = FIXTURE) -> Trace:
    return Trace.load(write_trace(trace_id, tmp_path / trace_id, frames, fixture))


def frame(index: int, *texts: str | Text) -> Frame:
    """A frame showing each text whole, one per row, inside the phone's viewport."""
    rows = [t if isinstance(t, Text) else Text(t, (20, 100 + 60 * i, 500, 150 + 60 * i)) for i, t in enumerate(texts)]
    return Frame(index, VIEWPORT, tuple(rows))


def reply(instruction: str, entries: list[dict], literals: list[dict] = ()) -> AuthorReply:
    return AuthorReply.model_validate({"instruction": instruction, "entries": entries, "literals": list(literals)})


def _field(path, target, cls="required", source="apps", **kw):
    return {"class": cls, "source": source, "path": path, "entity": "field", "value": {"target": target}, **kw}


PHOTO = "IMG_20260320_yiheyuan_wanshoushan.jpg"
ALARM_MIRROR = 'services.alarm_manager.alarms["com.android.deskclock:{}"]'

# trace id -> (app, fixture author reply, the texts its screens show)
CASES: dict[str, tuple[str, AuthorReply, tuple[str, ...]]] = {
    "notes.create": (
        "notes",
        reply(
            'Add a note titled "Groceries" that says "milk"',
            [
                {
                    "class": "required",
                    "path": "notes.notes",
                    "entity": "new_row",
                    "field": "title",
                    "value": {"target": "Groceries"},
                },
                {
                    "class": "required",
                    "path": "notes.notes",
                    "entity": "new_row",
                    "field": "content",
                    "value": {"target": "milk"},
                },
            ],
            [{"text": "Groceries", "entry": 0}, {"text": "milk", "entry": 1}],
        ),  # fmt: skip
        ("购物清单",),
    ),
    "notes.rename": (
        "notes",
        reply(
            'Rename the note "购物清单" to "Groceries"',
            [
                {
                    "class": "required",
                    "path": "notes.notes",
                    "entity": "row",
                    "key": {"title": "购物清单"},
                    "field": "title",
                    "value": {"target": "Groceries"},
                }
            ],
            [{"text": "购物清单", "entry": 0, "to": "key"}, {"text": "Groceries", "entry": 0}],
        ),  # fmt: skip
        ("购物清单", "租房待办"),
    ),
    "notes.list_view": (
        "notes",
        reply("Show the notes as a single list", [_field("notes.settings.notesViewMode", "list")]),
        (),
    ),
    "notes.list_view_and_count": (
        "notes",
        reply(
            "Show the notes as a list and hide word counts",
            [_field("notes.settings.notesViewMode", "list"), _field("notes.settings.showWordCount", False)],
        ),
        (),
    ),
    "notes.todo_done": (
        "notes",
        reply(
            'Tick off the to-do "明天去车站"',
            [
                {
                    "class": "required",
                    "path": "notes.todos",
                    "entity": "row",
                    "key": {"text": "明天去车站"},
                    "field": "completed",
                    "role": "the to-do the user names",
                    "value": {"target": True},
                }
            ],
            [{"text": "明天去车站", "entry": 0, "to": "key"}],
        ),  # fmt: skip
        ("明天去车站", "给妈妈打电话"),
    ),
    "gallery.favorite": (
        "gallery",
        reply(
            f'Add the photo "{PHOTO}" to favorites',
            [
                {
                    "class": "required",
                    "source": "os",
                    "path": "providers.media.favorites",
                    "entity": "member",
                    "value": {"discovered": f"os:fileSystem.nodes[name={PHOTO}].path"},
                }
            ],
            [{"text": PHOTO, "entry": 0}],
        ),  # fmt: skip
        (PHOTO,),
    ),
    "clock.enable_alarm": (
        "clock",
        reply(
            "Turn on the 5:00 alarm",
            [
                {
                    "class": "required",
                    "path": "clock.alarms",
                    "entity": "row",
                    "key": {"hour": 5, "minute": 0},
                    "field": "enabled",
                    "value": {"target": True},
                },
                {"class": "incidental", "source": "os", "path": ALARM_MIRROR.format("a2")},
            ],
            [{"text": "5:00", "entry": 0, "to": "key"}],
        ),  # fmt: skip
        ("5:00", "4:30"),
    ),
    "clock.disable_alarm": (
        "clock",
        reply(
            "Turn off the 4:30 alarm",
            [
                {
                    "class": "required",
                    "path": "clock.alarms",
                    "entity": "row",
                    "key": {"hour": 4, "minute": 30},
                    "field": "enabled",
                    "value": {"target": False},
                },
                {"class": "incidental", "source": "os", "path": ALARM_MIRROR.format("a1")},
            ],
            [{"text": "4:30", "entry": 0, "to": "key"}],
        ),  # fmt: skip
        ("5:00", "4:30"),
    ),
    "settings.bluetooth_off": (
        "settings",
        reply(
            "Turn Bluetooth off",
            [
                _field("settings.global.bluetoothEnabled", False, source="os"),
                _field("preferences.bluetooth_enabled", False, cls="incidental", source="os"),
            ],
        ),
        (),
    ),
    "contacts.star": (
        "contacts",
        reply(
            'Add "Alice Chen" to favorites',
            [
                {
                    "class": "required",
                    "source": "os",
                    "path": "providers.contacts.contacts",
                    "entity": "row",
                    "key": {"displayName": "Alice Chen"},
                    "field": "starred",
                    "value": {"target": True},
                }
            ],
            [{"text": "Alice Chen", "entry": 0, "to": "key"}],
        ),  # fmt: skip
        ("Alice Chen", "张三"),
    ),
}
