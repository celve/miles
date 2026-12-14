"""Live and archived scores of desktop evidence bundles on the ScaleCUA training template, and a replay diagnostic.

Each trace is a v2 desktop record (a ``python-reward`` verifier over the start and end bundles), scripted xdotool
actions (no model) on LibreOffice Writer and Impress, gedit, VLC, GIMP or Chrome's settings, the answer and how the
episode ends. Every episode runs on Pillar 1's own path: ``x11.open_screen`` resets the template and captures the start
bundle, ``DesktopScreen`` acts and observes, and ``Verifier.verify`` runs the settle step and scores the end bundle in
the guest, under the guard. ``record`` runs each trace from a fresh reset and compares that live report with the one
``verify_trace`` gives offline from the saved trace. ``noop`` learns each app's volatile masks from three runs of its
reset that do nothing: the reset launches the app and the settle step closes it, one run waiting first, one without the
app. ``replay`` reruns a trace's actions from a fresh reset; it reached the same masked end state when its start
matches the original's up to the reset masks and its masked change matches (``diff.run_signature``). ``report``
summarizes the three.

Run from the celve/miles checkout with the AgentENV variables (``E2B_API_URL``, ``E2B_SANDBOX_URL``,
``E2B_API_KEY_FILE``) set:

    python -m examples.experimental.cua_synth.v2.desktop_parity record <out> [trace ...] [--concurrency 4]
    python -m examples.experimental.cua_synth.v2.desktop_parity noop <out> [app ...]
    python -m examples.experimental.cua_synth.v2.desktop_parity replay <out> [trace ...]
    python -m examples.experimental.cua_synth.v2.desktop_parity rescore <out> [trace ...]
    python -m examples.experimental.cua_synth.v2.desktop_parity report <out>
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import shutil
import struct
import time
import traceback
import zipfile
import zlib
from pathlib import Path

from examples.experimental.browser_page.sandbox import SandboxSpec
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import desktop_evidence
from examples.experimental.cua_synth.v2.bundle import Trace
from examples.experimental.cua_synth.v2.diff import (
    Masks,
    NoopRun,
    diff,
    drop_reason,
    learn_masks,
    learn_reset_masks,
    material,
    run_signature,
)
from examples.experimental.cua_synth.v2.verify import verify_trace
from examples.experimental.pillar1.actions import Action, Click, Key, Type, Wait
from examples.experimental.pillar1.records import V2_DESKTOP_TEMPLATES, materialize
from examples.experimental.pillar1.verify import Verifier
from examples.experimental.pillar1.x11 import open_screen

TEMPLATE = next(iter(V2_DESKTOP_TEMPLATES))
DOCS = "/home/user/Documents"
LIST = f"{DOCS}/list.txt"
REPORT = f"{DOCS}/report.docx"
RED = "/home/user/Pictures/red.png"
PREFS = "/home/user/.config/google-chrome/Default/Preferences"
VLCRC = "/home/user/.config/vlc/vlcrc"
GIMPRC = "/home/user/.config/GIMP/2.10/gimprc"
NOOP_WAIT_S = 20.0

# Every verifier reads the start and end bundles; ``files``/``config``/``gsettings`` are the end bundle's.
PRELUDE = """import io, json, sys, zipfile, base64
start, end = (json.load(open(p)) for p in sys.argv[1:3])
files, config, gsettings = (end["sources"][s] for s in ("files", "config", "gsettings"))
before = start["sources"]
def text(path):
    value = files.get(path)
    return value if isinstance(value, str) else None
def member(path, name):
    value = files.get(path)
    if not isinstance(value, dict) or "base64" not in value:
        return None
    try:
        return zipfile.ZipFile(io.BytesIO(base64.b64decode(value["base64"]))).read(name).decode()
    except (KeyError, zipfile.BadZipFile):
        return None
def reward(value):
    print("REWARD:", float(value))
"""


def png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    row = b"\x00" + bytes(rgb) * width

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def docx(text: str) -> bytes:
    """A one-paragraph Word document LibreOffice opens."""
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
            'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
            'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/'
            'document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.'
            'main+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
            '2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
        ),
        "word/document.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{w}"><w:body><w:p><w:r><w:t>{text}</w:t>'
            "</w:r></w:p></w:body></w:document>"
        ),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(zipfile.ZipInfo(name, (2024, 1, 1, 0, 0, 0)), data)
    return out.getvalue()


SEEDS = {"list.txt": b"eggs\n", "report.docx": docx("Draft report."), "red.png": png(64, 64, (255, 0, 0))}
APPS = {
    # family: (launch argv, seed files with their paths, seconds the reset waits)
    "gedit": (["gedit", LIST], {"list.txt": LIST}, 3),
    "gedit_new": (["gedit"], {}, 3),
    "writer": (["soffice", "--writer", REPORT], {"report.docx": REPORT}, 8),
    "writer_new": (["soffice", "--writer"], {}, 8),
    "impress": (["soffice", "--impress"], {}, 12),
    "vlc": (["vlc"], {}, 5),
    "gimp": (["gimp", RED], {"red.png": RED}, 20),
    "gimp_new": (["gimp"], {}, 20),
    "chrome": (["google-chrome"], {}, 6),
}
FAMILY = {"gedit": "text_editor", "writer": "writer", "impress": "impress", "vlc": "vlc", "gimp": "gimp"}
FAMILY |= {"chrome": "chrome"}


def family_of(app: str) -> str:
    return FAMILY[app.removesuffix("_new")]


def reset(app: str) -> dict:
    argv, seeds, wait = APPS[app]
    config = []
    if seeds:
        files = [{"url": f"./{name}", "path": path} for name, path in seeds.items()]
        config.append({"type": "download", "parameters": {"files": files}})
    config += [
        {"type": "launch", "parameters": {"command": argv}},
        {"type": "sleep", "parameters": {"seconds": wait}},
    ]
    return {"config": config, "files": {name: base64.b64encode(SEEDS[name]).decode() for name in seeds}}


def record(trace_id: str, app: str, instruction: str, check: str) -> RuntimeTaskRecord:
    return RuntimeTaskRecord(
        id=f"cua_synth:v2parity-{trace_id}",
        template=TEMPLATE,
        instruction=instruction,
        reset=reset(app),
        verify={"lang": "python-reward", "source": PRELUDE + check, "reward": "success"},
        split="train",
        family=family_of(app),
    )


def click(x: int, y: int) -> Click:
    return Click(x, y)


def key(keys: str) -> Key:
    return Key(keys)


# Points read off the template's 1920x1080 screen with each app as its reset leaves it.
GEDIT_TEXT = click(400, 300)
GEDIT_PREFS = [click(748, 48), Wait(1.0), click(684, 416), Wait(2.0)]
APPEND_MILK = [GEDIT_TEXT, key("ctrl+End"), key("Return"), Type("milk")]
SAVE_AS = [key("ctrl+shift+s"), Wait(2.0)]
VLC_PREFS = [key("ctrl+p"), Wait(2.0)]
VLC_SAVE, VLC_CANCEL = click(1258, 940), click(1344, 940)
GIMP_INVERT = [click(302, 62), Wait(1.0), click(324, 364), Wait(2.0)]
GIMP_OVERWRITE = [click(16, 62), Wait(1.0), click(108, 372), Wait(3.0)]
GIMP_PREFS = [click(54, 62), Wait(1.0), click(110, 648), Wait(3.0)]
CHROME_APPEARANCE = [key("ctrl+l"), Type("chrome://settings/appearance"), key("Return"), Wait(3.0)]
# the first key enters the placeholder's text: typed with the rest it was once reordered ("Radmapo")
IMPRESS_TITLE = [click(846, 332), Wait(1.5), Type("R"), Wait(1.0), Type("oadmap"), key("Escape"), key("Escape")]
LIST_LINES = f"lines = (text({LIST!r}) or '').split()\n"
DOCUMENT = "word/document.xml"

TRACES: dict[str, tuple[RuntimeTaskRecord, list[Action], str | None, str]] = {
    "gedit-append-save": (
        record(
            "gedit-append-save",
            "gedit",
            "Add milk on a new line at the end of the shopping list and save it.",
            LIST_LINES + "reward(1.0 if lines == ['eggs', 'milk'] else 0.5 if 'milk' in lines else 0.0)\n",
        ),
        [*APPEND_MILK, key("ctrl+s")],
        "",
        "done",
    ),
    "gedit-append-unsaved": (
        record(
            "gedit-append-unsaved",
            "gedit",
            "Add milk on a new line at the end of the shopping list and save it.",
            LIST_LINES + "reward(1.0 if lines == ['eggs', 'milk'] else 0.0)\n",
        ),
        APPEND_MILK,
        "",
        "done",
    ),
    "gedit-replace-save": (
        record(
            "gedit-replace-save",
            "gedit",
            "Replace the whole shopping list with bread and save it.",
            LIST_LINES + "reward(lines == ['bread'])\n",
        ),
        [GEDIT_TEXT, key("ctrl+a"), Type("bread"), key("ctrl+s")],
        "",
        "done",
    ),
    "gedit-save-as": (
        record(
            "gedit-save-as",
            "gedit_new",
            "Write draft in a new document and save it as draft.txt in Documents.",
            f"reward((text({DOCS + '/draft.txt'!r}) or '').strip() == 'draft')\n",
        ),
        [GEDIT_TEXT, Type("draft"), *SAVE_AS, Type(f"{DOCS}/draft.txt"), key("Return"), Wait(1.0)],
        "",
        "done",
    ),
    "gedit-grid-pref": (
        record(
            "gedit-grid-pref",
            "gedit_new",
            "Make gedit show a grid pattern behind the text.",
            "reward(gsettings['org.gnome.gedit.preferences.editor']['background-pattern'] == \"'grid'\")\n",
        ),
        [*GEDIT_PREFS, click(792, 528), Wait(1.0), key("Escape")],
        "",
        "done",
    ),
    "writer-new-docx": (
        record(
            "writer-new-docx",
            "writer_new",
            "Write Quarterly memo in a new document and save it as memo.docx in Documents.",
            f"reward('Quarterly memo' in (member({DOCS + '/memo.docx'!r}, {DOCUMENT!r}) or ''))\n",
        ),
        [Type("Quarterly memo"), key("ctrl+s"), Wait(2.0), Type(f"{DOCS}/memo.docx"), key("Return"), Wait(2.0)],
        "",
        "done",
    ),
    "writer-append-docx": (
        record(
            "writer-append-docx",
            "writer",
            "Add Approved. at the end of the report and save it in its format.",
            f"reward('Approved.' in (member({REPORT!r}, {DOCUMENT!r}) or ''))\n",
        ),
        [key("ctrl+End"), Type(" Approved."), key("ctrl+s"), Wait(2.0), key("Return"), Wait(2.0)],
        "",
        "done",
    ),
    "writer-bold-docx": (
        record(
            "writer-bold-docx",
            "writer",
            "Make the whole report bold and save it in its format.",
            f"reward('<w:b/>' in (member({REPORT!r}, {DOCUMENT!r}) or ''))\n",
        ),
        [key("ctrl+a"), key("ctrl+b"), key("ctrl+s"), Wait(2.0), key("Return"), Wait(2.0)],
        "",
        "done",
    ),
    "writer-unsaved": (
        record(
            "writer-unsaved",
            "writer",
            "Add Rejected. at the end of the report and save it.",
            f"reward('Rejected.' in (member({REPORT!r}, {DOCUMENT!r}) or ''))\n",
        ),
        [key("ctrl+End"), Type(" Rejected.")],
        "",
        "done",
    ),
    "impress-title-pptx": (
        record(
            "impress-title-pptx",
            "impress",
            "Title the first slide Roadmap and save the presentation as deck.pptx in Documents.",
            f"reward('Roadmap' in (member({DOCS + '/deck.pptx'!r}, 'ppt/slides/slide1.xml') or ''))\n",
        ),
        [*IMPRESS_TITLE, key("ctrl+s"), Wait(2.0), Type(f"{DOCS}/deck.pptx"), key("Return"), Wait(3.0)],
        "",
        "done",
    ),
    "impress-title-unsaved": (
        record(
            "impress-title-unsaved",
            "impress",
            "Title the first slide Roadmap and save the presentation as deck.pptx in Documents.",
            f"reward({DOCS + '/deck.pptx'!r} in files)\n",
        ),
        IMPRESS_TITLE,
        None,
        "max_turns",
    ),
    "vlc-one-instance": (
        record(
            "vlc-one-instance",
            "vlc",
            "Allow only one instance of VLC.",
            f"reward(config[{VLCRC!r}].get('one-instance') == '1')\n",
        ),
        [*VLC_PREFS, click(634, 726), VLC_SAVE, Wait(2.0)],
        "",
        "done",
    ),
    "vlc-pause-minimized": (
        record(
            "vlc-pause-minimized",
            "vlc",
            "Make VLC pause playback when it is minimized.",
            f"reward(config[{VLCRC!r}].get('qt-pause-minimized') == '1')\n",
        ),
        [*VLC_PREFS, click(1048, 542), VLC_SAVE, Wait(2.0)],
        "",
        "done",
    ),
    "vlc-cancelled": (
        record(
            "vlc-cancelled",
            "vlc",
            "Allow only one instance of VLC.",
            f"reward(config[{VLCRC!r}].get('one-instance') == '1')\n",
        ),
        [*VLC_PREFS, click(634, 726), VLC_CANCEL, Wait(1.0)],
        "",
        "done",
    ),
    "gimp-invert-overwrite": (
        record(
            "gimp-invert-overwrite",
            "gimp",
            "Invert the colours of red.png and overwrite the file.",
            f"old = before['files'].get({RED!r}); new = files.get({RED!r})\n"
            "reward(isinstance(new, dict) and new != old and base64.b64decode(new['base64'])[:4] == b'\\x89PNG')\n",
        ),
        [*GIMP_INVERT, *GIMP_OVERWRITE],
        "",
        "done",
    ),
    "gimp-invert-unsaved": (
        record(
            "gimp-invert-unsaved",
            "gimp",
            "Invert the colours of red.png and overwrite the file.",
            f"reward(files.get({RED!r}) != before['files'].get({RED!r}))\n",
        ),
        GIMP_INVERT,
        "",
        "done",
    ),
    "gimp-undo-levels": (
        record(
            "gimp-undo-levels",
            "gimp_new",
            "Set GIMP's minimal number of undo levels to 10.",
            f"reward(config.get({GIMPRC!r}, {{}}).get('undo-levels') == '10')\n",
        ),
        [*GIMP_PREFS, Click(554, 562, count=3), Type("10"), key("Tab"), Wait(1.0), click(766, 882), Wait(1.0)],
        "",
        "done",
    ),
    "chrome-home-button": (
        record(
            "chrome-home-button",
            "chrome",
            "Show the home button in Chrome's toolbar.",
            f"reward(config[{PREFS!r}].get('browser', {{}}).get('show_home_button') is True)\n",
        ),
        [*CHROME_APPEARANCE, click(1266, 374), Wait(2.0)],
        "",
        "done",
    ),
    "chrome-bookmarks-bar": (
        record(
            "chrome-bookmarks-bar",
            "chrome",
            "Show the bookmarks bar in Chrome.",
            f"reward(config[{PREFS!r}].get('bookmark_bar', {{}}).get('show_on_all_tabs') is True)\n",
        ),
        [key("ctrl+shift+b"), Wait(2.0)],
        "",
        "done",
    ),
    "chrome-settings-visit": (
        record(
            "chrome-settings-visit",
            "chrome",
            "Show the home button in Chrome's toolbar.",
            f"reward(config[{PREFS!r}].get('browser', {{}}).get('show_home_button') is True)\n",
        ),
        CHROME_APPEARANCE,
        "",
        "done",
    ),
}


def _spec() -> SandboxSpec:
    return SandboxSpec(ttl_s=1800)


async def _episode(
    rec: RuntimeTaskRecord, actions: list[Action], answer: str | None, end: str, evidence: Path
) -> dict:
    """One scripted episode from a fresh reset on Pillar 1's path, scored live; the trace lands in ``evidence``, any
    earlier one there removed first so it cannot stand in for an episode that captured nothing."""
    shutil.rmtree(evidence, ignore_errors=True)
    started = time.monotonic()
    verifier = Verifier()
    verifier.check(rec)
    async with open_screen(materialize(rec), _spec(), evidence=evidence) as screen:
        await screen.observe(None)
        for action in actions:
            await screen.act(action)
            await screen.observe(action)
        verdict = await verifier.verify(rec, screen.session, answer, end=end)
    return {"live": desktop_evidence.report(verdict), "wall_s": round(time.monotonic() - started, 1)}


async def _record_one(out: Path, trace_id: str) -> dict:
    rec, actions, answer, end = TRACES[trace_id]
    row = {"id": trace_id, "steps": len(actions)}
    try:
        row |= await _episode(rec, actions, answer, end, out / "traces" / trace_id)
        trace = Trace.load(out / "traces" / trace_id)
        row["offline"] = await verify_trace(trace)
        row["equal"] = row["offline"] == row["live"]
        row["settle"] = trace.end.meta.get("settle") if trace.end else None
    except Exception as e:
        row["exception"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    print(json.dumps({k: row.get(k) for k in ("id", "equal", "live", "exception")}), flush=True)
    return row


async def _replay_one(out: Path, trace_id: str) -> dict:
    rec, actions, answer, end = TRACES[trace_id]
    row = {"id": trace_id}
    try:
        row |= await _episode(rec, actions, answer, end, out / "replay" / trace_id)
        row |= _compare(out, trace_id)
    except Exception as e:
        row["exception"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    print(json.dumps({k: row.get(k) for k in ("id", "same", "differences", "exception")}), flush=True)
    return row


def _app(trace_id: str) -> str:
    return TRACES[trace_id][0].family


def _masks(out: Path, family: str, kind: str = "") -> Masks | None:
    path = out / "masks" / f"{family}{kind}.json"
    return Masks.from_dict(json.loads(path.read_text())) if path.exists() else None


NOOP_APPS = {"text_editor": "gedit", "writer": "writer", "impress": "impress", "vlc": "vlc", "gimp": "gimp"}
NOOP_APPS |= {"chrome": "chrome"}


async def _noop_one(out: Path, family: str) -> dict:
    """Three no-op runs of the app's reset, one after a wait: each opens the app and the settle step closes it."""
    app = NOOP_APPS[family]
    runs = []
    for name, actions in (("still", []), ("wait", [Wait(NOOP_WAIT_S)]), ("again", [])):
        rec = record(f"noop-{family}-{name}", app, f"Leave {family} as it is.", "reward(0)\n")
        evidence = out / "noop" / family / name
        await _episode(rec, actions, "", "done", evidence)
        trace = Trace.load(evidence)
        runs.append(NoopRun(trace.start, trace.last, opened_app=True))
    meta = {"family": "desktop", "app": family, "template": TEMPLATE}
    masks, reset_masks = learn_masks(runs, **meta), learn_reset_masks(runs, **meta)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "masks" / f"{family}.json").write_text(json.dumps(masks.to_dict(), ensure_ascii=False, indent=1))
    (out / "masks" / f"{family}.resets.json").write_text(
        json.dumps(reset_masks.to_dict(), ensure_ascii=False, indent=1)
    )
    row = {"app": family, "patterns": len(masks.patterns), "reset_patterns": len(reset_masks.patterns)}
    print(json.dumps(row), flush=True)
    return row


def _rescore(out: Path, ids: list[str]) -> list[dict]:
    rows = [{"id": trace_id, "rescored": True, **_compare(out, trace_id)} for trace_id in ids]
    for row in rows:
        print(json.dumps({k: row.get(k) for k in ("id", "same", "differences")}), flush=True)
    return rows


def _compare(out: Path, trace_id: str) -> dict:
    """Whether a replay reached the original's masked end state: starts equal up to the reset masks, and changes
    equal up to both masks (a path two untouched resets already disagree on carries nothing the actions decided), each
    bundle seen as ``desktop_evidence.replay_view``."""
    original, replayed = Trace.load(out / "traces" / trace_id), Trace.load(out / "replay" / trace_id)
    family = _app(trace_id)
    masks, reset_masks = _masks(out, family) or Masks(), _masks(out, family, ".resets") or Masks()
    start_left = reset_masks.apply(diff(original.start, replayed.start))
    both = Masks(masks.patterns | reset_masks.patterns)
    view = desktop_evidence.replay_view
    first, second = (run_signature(view(t.start), view(t.last), both) for t in (original, replayed))
    return {
        "same_start": not start_left,
        "same": not start_left and first == second,
        "differences": sorted(set(first) ^ set(second))[:10] + [c.source + ":" + c.path for c in start_left][:10],
    }


def _rows(out: Path, name: str) -> dict:
    path, latest = out / f"{name}.jsonl", {}
    for line in path.read_text().splitlines() if path.exists() else []:
        row = json.loads(line)
        latest[row.get("id") or row.get("app")] = row
    return latest


def _report(out: Path) -> dict:
    """The three runs' counts, and each recorded trace's masked change and drop, from its saved bundles."""
    recorded, replayed = _rows(out, "record"), _rows(out, "replay")
    traces = {}
    for trace_id in recorded:
        if not (out / "traces" / trace_id / "trace.json").exists():
            continue
        trace, family = Trace.load(out / "traces" / trace_id), _app(trace_id)
        masks = _masks(out, family) or Masks()
        traces[trace_id] = {
            "masks": family if _masks(out, family) else None,
            "masked": [c.source + ":" + c.path for c in material(diff(trace.start, trace.last), masks)],
            "drop": drop_reason(trace, masks, [family]),
            "settle": (trace.end.meta.get("settle") or {}) if trace.end else None,
        }
    return {
        "traces": len(TRACES),
        "recorded": len(recorded),
        "equal": sum(bool(r.get("equal")) for r in recorded.values()),
        "scores": sorted(r["live"]["score"] for r in recorded.values() if "live" in r),
        "raw_scores": sorted(r["live"]["raw_score"] for r in recorded.values() if "live" in r),
        "replayed": len(replayed),
        "same_masked_end": sum(bool(r.get("same")) for r in replayed.values()),
        "not_equal": sorted(i for i, r in recorded.items() if not r.get("equal")),
        "not_same": sorted(i for i, r in replayed.items() if not r.get("same")),
        "by_trace": traces,
    }


async def _gather(job, out: Path, names: list[str], concurrency: int) -> list[dict]:
    gate = asyncio.Semaphore(concurrency)

    async def one(name):
        async with gate:
            return await job(out, name)

    return list(await asyncio.gather(*(one(n) for n in names)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "noop", "replay", "rescore", "report"))
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report = json.dumps(_report(args.out), ensure_ascii=False, indent=1)
        (args.out / "report.json").write_text(report)
        print(report)
        return
    if args.mode == "rescore":
        rows = _rescore(args.out, args.names or list(TRACES))
    elif args.mode == "noop":
        names = args.names or sorted({rec.family for rec, *_ in TRACES.values()})
        rows = asyncio.run(_gather(_noop_one, args.out, names, args.concurrency))
    else:
        job = _record_one if args.mode == "record" else _replay_one
        rows = asyncio.run(_gather(job, args.out, args.names or list(TRACES), args.concurrency))
    with open(args.out / f"{'replay' if args.mode == 'rescore' else args.mode}.jsonl", "a") as f:
        for row in rows:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            f.write(json.dumps({**row, "at": stamp}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
