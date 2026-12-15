"""A desktop task spec and its compiler: the spec in, a ``python-reward`` verifier out, by fixed code (design §3 S3, D6).

A desktop spec is the same ``spec.Spec`` the author writes for MobileGym, over a desktop bundle's state as the diff
reads it (``snapshot_diff.state``: a document as its paragraphs). An entry's ``path`` is the change's path as the
author saw it, keyed by file path, config key or gsettings key: ``["/home/user/Documents/list.txt"]``,
``["/home/user/.config/vlc/vlcrc"].one-instance``, ``["org.gnome.gedit.preferences.editor"].background-pattern``.

- ``entity``: ``field`` (a config or gsettings value; on a file, only its removal or an incidental change) or
  ``member`` (a paragraph, a line or a list value ``added`` or ``removed``; an absent document is empty). A list with a
  required member is checked whole, in the explorer's order, so its members are all required and name exactly the
  explorer's change; a list with incidental members only may gain and lose those, in any order. Rows and
  ``discovered`` values are refused: no desktop row has an identity of its own, and a desktop frame carries no
  on-screen text for the visibility rule.
- ``class``: ``required``, ``incidental`` or ``forbidden``, as on MobileGym: every change the spec does not allow fails,
  less the template's volatile paths (``desktop_masks.json``, keyed to the template the masks were learned on).
- ``match``: ``exact`` or ``any_of``; values are matched as the same value of the same kind.

A required document change needs an instruction that says to save, since the settle step closes every app without
saving. A required setting is named in the instruction by the label the app shows for it (``desktop_labels.json``):
desktop frames carry no text, so this is what keeps an instruction about the setting the verifier checks. Config and gsettings entries name state the task's app writes (``diff.DESKTOP_CONFIG_OWNERS``,
``GSETTINGS_OWNERS``). The verifier is ``snapshot_diff``'s source with the checks appended, run untrusted.

    verifier = compile(spec, trace.start, trace.last)      # {"kind": "desktop-check", "checks": {...}}
    record = record(spec, verifier, trace.record)          # the explorer's record with the spec's instruction and verifier
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import fnmatch
import functools
import io
import itertools
import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from examples.experimental.browser_page.recipes.mobilegym.mobilegym_synth import path_steps
from examples.experimental.cua_synth.runtime_catalog import RuntimeTaskRecord
from examples.experimental.cua_synth.v2 import snapshot_diff
from examples.experimental.cua_synth.v2.bundle import Bundle
from examples.experimental.cua_synth.v2.diff import DESKTOP_CONFIG_OWNERS, GSETTINGS_OWNERS, Change, Masks
from examples.experimental.cua_synth.v2.spec import (
    _QUOTED,
    MAX_ANY_OF,
    Entry,
    Spec,
    SpecError,
    _norm,
    displays,
    instruction_literals,
    same,
)
from examples.experimental.pillar1.records import V2_REWARD

VERIFIER_KIND = "desktop-check"
MASKS = Path(__file__).with_name("desktop_masks.json")
MASKS_SCHEMA = "cua_synth.v2.desktop_masks/1"
LABELS = Path(__file__).with_name("desktop_labels.json")
LABELS_SCHEMA = "cua_synth.v2.desktop_labels/1"
SOURCES = snapshot_diff.DESKTOP_SOURCES
# a setting's value no one states in words: a switch is asked for as "turn on" or "allow"
SWITCHES = frozenset({"true", "false", "0", "1"})
PROBE_FILE = "/home/user/Documents/probe.txt"
_SAVE = re.compile(r"\bsav(?:e|es|ed|ing)\b", re.IGNORECASE)
_WORD = re.compile(r"\w+")
_TURN_ON = frozenset({"enable", "activate", "check", "tick"})
_TURN_OFF = frozenset({"disable", "deactivate", "uncheck", "untick", "deselect", "hide"})
# a verb a switch's label or name opens with, which commands the switch on
_LABEL_VERBS = frozenset({"show", "display", "allow", "save", "highlight", "start"})
_GLUE = re.compile(r"(?<=[a-z])[A-Z]\w*")
# a substitution: change/replace [the word] "old" [in the first line] to/with "new"
_SUBSTITUTE = re.compile(
    r"\b(?:change|replace|turn|rename|swap)\s+(?:(?:the|its|first|last|word|text|phrase)\s+){0,3}$", re.I
)
_SUBSTITUTE_TO = re.compile(r"(?:\s+(?:in|on|of|at|within)\b[^\"“”;:!?]{0,60}?)?\s+(?:to|with|into)\s+", re.I)
# a substitution: change ... "new" instead of "old"
_INSTEAD = re.compile(r"\s+instead\s+of\s+", re.IGNORECASE)
_CLAUSE = re.compile(r"[;:!?]|\.(?:\s|$)|\b(?:and|but|then|while|also)\b", re.IGNORECASE)
_CHANGE = re.compile(r"\b(?:change|replace)\b", re.IGNORECASE)
_NEGATED = re.compile(
    r"\b(?:not|no|nor|neither|never|keep|leave|without|except|unless|avoid\w*|refrain\w*|prevent\w*|stop\w*)\b"
    r"|n['’‘`´]t\b",
    re.IGNORECASE,
)
# where a quoted label names a setting: right after a verb that switches one, or in set "<label>" to ...; or listed
# right after a label quoted there
_AT_SWITCH = re.compile(
    r"\b(?:enable|disable|activate|deactivate|check|uncheck|tick|untick|toggle|"
    r"turn\s+(?:on|off)|switch\s+(?:on|off))\s+(?:(?:the|both|option|setting|checkbox)\s+)?$",
    re.IGNORECASE,
)
_AT_OPTION = re.compile(r"\b(?:to|as|select|choose|pick|enable|turn\s+on|switch\s+on)\s+(?:the\s+)?$", re.IGNORECASE)
# a single quote is left alone: it is also the apostrophe of "don't"
_DOUBLE_QUOTED = re.compile(r'"[^"]*"|“[^”]*”|「[^」]*」|『[^』]*』|《[^》]*》')
_CHOOSE = frozenset({"to", "into", "as", "select", "choose", "pick", "use", "enable", "on", "show", "display"})
_SET_VERBS = frozenset({"show", "shows", "ask", "asks", "display", "displays", "play", "plays", "start", "starts"})
_STATE = frozenset({"currently", "already", "still", "now", "is", "was", "are", "been"})
# the whole text as the object of the replacement or deletion, followed only by the document it is in: "replace the
# existing text in report.docx with ...", "delete all text"; never a narrowed object ("the text "eggs"", "the text
# after the first word", "the text in the first two lines")
_WHOLE_OBJECT = re.compile(
    r"\b(?:replac|delet|clear|eras|remov|chang|overwrit|rewrit)\w*\s+(?:all\s+(?:of\s+)?)?(?:(?:the|its)\s+)?"
    r"(?:(?:existing|current|whole|entire|first|only|single)\s+)*(text|contents?|lines|line)"
    r"(?:\s+(?:in|of|from|inside)\s+(?:the\s+)?([\w./-]*\w\.[A-Za-z]\w*|document|file)\b)?"
    r"(?=\s*(?:(?:with|to|so)\b|,?\s*(?:and|then)\b|[.;]?\s*$|[.;]\s))",
    re.IGNORECASE,
)
_FILE_NAME = re.compile(r"[\w./-]*\w\.[A-Za-z]\w*")
_PRONOUNS = frozenset({"it", "this", "that", "them"})
_ASSIGN = frozenset({"set", "switch", "change", "turn", "select", "choose", "make", "use", "put"})
_CLAUSES = re.compile(r"[,;:.!?]|\b(?:and|then|but)\b", re.IGNORECASE)
_SUBORDINATE = frozenset({"with", "while", "if", "when", "since", "because", "once", "after", "before", "given"})
_LISTED = re.compile(r"\s*(?:,\s*(?:and|or)?|and|or)\s+(?:the\s+)?", re.IGNORECASE)
_AT_SET = re.compile(r"\bset\s+(?:the\s+)?$", re.IGNORECASE)
_SET_TO = re.compile(r"\s+to\b", re.IGNORECASE)
# a GVariant number as gsettings prints it, its type first: "uint32 8"
_TYPED = re.compile(r"(?:u?int(?:16|32|64)|byte|double) (\S+)")

Mutation = Callable[[dict], "str | None"]


@dataclasses.dataclass(frozen=True)
class DesktopMasks(Masks):
    """The template's volatile paths (``desktop_masks.json``): exact keys, key prefixes and suffixes."""

    rules: tuple = dataclasses.field(default=(), compare=False)
    template: str = ""

    def covers(self, change: Change) -> bool:
        return snapshot_diff.covered(self.rules, change.source, change.keys)


@functools.cache
def masks() -> DesktopMasks:
    body = json.loads(MASKS.read_text())
    if body.get("schema") != MASKS_SCHEMA:
        raise ValueError(f"{MASKS}: schema {body.get('schema')!r} is not {MASKS_SCHEMA!r}")
    rules = tuple(pattern for group in body["groups"] for pattern in group["patterns"])
    return DesktopMasks(rules=rules, template=body["template"], meta={"template": body["template"]})


class Inexpressible(SpecError):
    """A try whose every change is a value no entry can state, refused before any author call."""


@functools.cache
def _labels_file() -> dict:
    body = json.loads(LABELS.read_text())
    if body.get("schema") != LABELS_SCHEMA:
        raise ValueError(f"{LABELS}: schema {body.get('schema')!r} is not {LABELS_SCHEMA!r}")
    return body


@functools.cache
def labels() -> dict[tuple[str, str, str], dict]:
    """``desktop_labels.json`` by ``(source, file or schema, key)``."""
    return {(e["source"], e["file"], e["key"]): e for e in _labels_file()["labels"]}


def label_of(source: str, keys) -> dict | None:
    """The app's label for the setting at ``keys``: a config file by its name then its key path, a gsettings schema
    then its key."""
    if source not in ("config", "gsettings") or len(keys) < 2:
        return None
    head = keys[0].rsplit("/", 1)[-1] if source == "config" else keys[0]
    return labels().get((source, head, ".".join(str(k) for k in keys[1:])))


def _app_written(spec: Spec, entry: Entry) -> bool:
    """Whether ``entry`` is a setting the app writes itself (``desktop_labels.json`` ``app_writes``), derived from a
    setting the spec requires where it names one."""
    keys = keys_of(entry)
    head = keys[0].rsplit("/", 1)[-1] if entry.source == "config" else keys[0]
    key = ".".join(str(k) for k in keys[1:])
    required = {".".join(str(k) for k in keys_of(e)[1:]) for e in spec.required() if keys_of(e)[:1] == keys[:1]}
    return any(
        (w["source"], w["file"]) == (entry.source, head)
        and fnmatch.fnmatchcase(key, w["key"])
        and (not w.get("with") or required & set(w["with"]))
        for w in _labels_file()["app_writes"]
    )


def check_template(template: str | None) -> None:
    """Refuse a template the volatile masks were not learned on: a changed image needs its masks learned again."""
    if template != masks().template:
        raise SpecError(f"the desktop masks were learned on {masks().template}, not {template!r}; learn them again")


# ---- checking -----------------------------------------------------------------------------------------------


def check(spec: Spec, start: Bundle, end: Bundle) -> None:
    """Raise ``SpecError`` for a desktop spec the compiler cannot turn into a check of exactly what it names."""
    before, after = snapshot_diff.state(start.sources), snapshot_diff.state(end.sources)
    for i, entry in enumerate(spec.entries):
        _check_entry(entry, spec.app, before, after, f"entry {i} ({entry.source}:{entry.path})")
    scopes = [(e, keys_of(e)) for e in spec.entries]
    for (a, ka), (b, kb) in itertools.combinations(scopes, 2):
        listed = a.entity == b.entity == "member" and ka == kb
        if a.source == b.source and not listed and (ka[: len(kb)] == kb or kb[: len(ka)] == ka):
            raise SpecError(f"entries {a.source}:{a.path} and {b.source}:{b.path} overlap; list each field once")
    if not spec.required():
        raise SpecError("a spec needs at least one required entry")
    _check_deltas(spec, before, after)
    _check_incidental(spec, before, after)
    _check_slips(spec)
    if any(e.source == "files" and e.entity == "member" for e in spec.required()) and not _SAVE.search(
        spec.instruction
    ):
        raise SpecError("a required document change needs an instruction that says to save: apps close unsaved")
    _check_affirmative(spec)
    _check_literals(spec, before)
    _check_labels(spec)


def _check_incidental(spec: Spec, before: dict, after: dict) -> None:
    """A setting the explorer changed is incidental only when the app writes it itself; any other is the explorer's
    change, which the instruction must ask for. One the explorer left unchanged (S5 allows those) is skipped."""
    for index, entry in enumerate(spec.entries):
        if entry.cls != "incidental" or entry.source not in ("config", "gsettings") or _app_written(spec, entry):
            continue
        keys = keys_of(entry)
        was, now = (snapshot_diff.resolve(state.get(entry.source), keys) for state in (before, after))
        if was == now:
            continue
        change = f"{was!r:.60} -> {now!r:.60}"
        label = label_of(entry.source, keys)
        mend = (
            f"make it required, with the instruction asking to set {label['label']!r}"
            if label
            else "it has no known label, so no instruction can ask for it and this try is no task"
        )
        raise SpecError(
            f"incidental entry {index} ({entry.source}:{entry.path}) changes {change}, a setting the explorer "
            f"changed, not one the app writes itself: {mend}"
        )


def _check_labels(spec: Spec) -> None:
    """Each required setting is named by its label's words outside the values the instruction states, and a setting
    with options by its value's label, read in the command clauses that name it."""
    for index, entry in enumerate(spec.entries):
        if entry.cls != "required" or entry.source == "files":
            continue
        named = _naming_tokens(spec, entry, index)
        label = label_of(entry.source, keys_of(entry))
        if label is None:
            raise SpecError(
                f"required entry {index} ({entry.source}:{entry.path}) is a setting with no known label "
                "(desktop_labels.json), so its instruction cannot be checked: require another change"
            )
        if not _said(label["words"], named):
            raise SpecError(
                f"required entry {index} is the setting {label['where']} shows as {label['label']!r}: "
                "name it by that label in the instruction"
            )
        for value in admitted(entry) if label.get("unit") else ():
            if not _with_unit(value, entry.source, label["unit"], spec.instruction):
                raise SpecError(
                    f"required entry {index} sets {label['label']!r} to {value!r}: say the value with its unit, "
                    f"{' or '.join(' '.join(w) for w in label['unit'])}"
                )
        if _switch_way(entry, label) and None in _turns(spec.instruction):
            raise SpecError(
                f"required entry {index} is the switch {label['label']!r}, but the instruction turns a setting with "
                "both on and off after the verb (turn ... on ... off): say turn on or turn off before the setting"
            )
        if (way := _unturned(entry, label, spec.instruction)) is not None:
            raise SpecError(
                f"required entry {index} turns {label['label']!r} {way}, but the instruction never says to turn it "
                f"{way}: say turn {way} ({'enable' if way == 'on' else 'disable, uncheck'})"
            )
        if (wrong := _turned(entry, label, spec.instruction)) is not None:
            raise SpecError(
                f"required entry {index} turns {label['label']!r} {wrong[0]}, but the instruction asks to turn it "
                f"{wrong[1]}: say the change the explorer made"
            )
        options = label.get("options") or {}
        commands = _assignment(spec, label)
        for value in admitted(entry) if options else ():
            allowed = [w for v in admitted(entry) for w in options.get(str(v), [])]
            if not any(_chosen(w, commands, allowed, _names(spec)) for w in options.get(str(value), [[str(value)]])):
                raise SpecError(
                    f"required entry {index} sets {label['label']!r} to {value!r}, which the app shows as "
                    f"{' / '.join(' '.join(w) for w in options.get(str(value), []))!r}: name that option as "
                    "the one to choose (switch it to ..., select ..., turn on ...)"
                )
            chosen = [w for v in admitted(entry) for w in options.get(str(v), [])]
            if others := [
                " ".join(w)
                for k, alts in options.items()
                for w in alts
                if w not in chosen and _said_not_from(w, _without(_tokens(commands), chosen))
            ]:
                raise SpecError(
                    f"required entry {index} sets {label['label']!r} to {value!r}, but the instruction also names its "
                    f"option {others[0]!r}: name only the option the explorer set"
                )


def _said_not_from(words: list[str], tokens: list[str]) -> bool:
    """Whether ``words`` occur in ``tokens`` other than as a setting's starting value, right after "from" ("from [the]
    GTK [theme] ...")."""
    return any(tokens[i : i + len(words)] == words and _before(tokens, i) != "from" for i in range(len(tokens)))


def _assignment(spec: Spec, label: dict) -> str:
    """The clause that sets this setting last: the last command clause that names it and has a destination, or one
    whose assignment verb (set, switch ...) acts on "it" when the nearest clause before it naming a setting names this
    one alone; or, with none, the clauses that name it. A setting set twice is read at its final assignment."""
    labels = [lab for e in spec.required() if e.source != "files" and (lab := label_of(e.source, keys_of(e)))]
    naming, assigning, last = [], [], set()
    for clause in _clauses(spec.instruction, _names(spec)):
        tokens = _tokens(clause)
        named = {lab["label"] for lab in labels if _said(lab["words"], tokens)}
        cue = set(tokens) & (_CHOOSE | {"back"})
        if label["label"] in named:
            naming.append(clause)
            if cue:
                assigning.append(clause)
        elif not named and cue and set(tokens) & _PRONOUNS and set(tokens) & _ASSIGN and last == {label["label"]}:
            assigning.append(clause)
        last = named or last
    return assigning[-1] if assigning else ". ".join(naming)


def _names(spec: Spec) -> list[str]:
    """The labels and names of the spec's required settings, which the clause split keeps whole ("Continue
    playback?")."""
    out = []
    for entry in spec.required():
        if entry.source != "files" and (label := label_of(entry.source, keys_of(entry))):
            out += [label["label"], *label.get("names", [])]
    return out


def _without(tokens: list[str], phrases: list[list[str]]) -> list[str]:
    """``tokens`` with each occurrence of ``phrases`` blanked out, longest first, so "grid" is not read inside "no
    grid"."""
    out = list(tokens)
    for words in sorted(phrases, key=len, reverse=True):
        for i in range(len(out) - len(words) + 1):
            if words and out[i : i + len(words)] == words:
                out[i : i + len(words)] = [""] * len(words)
    return out


def _chosen(words: list[str], instruction: str, allowed: list[list[str]], keep: list[str] = ()) -> bool:
    """Whether ``words`` are the destination of a setting command, not merely named. Within one command clause (split
    at punctuation, and, then, but; a clause opening with with/while/if/when/... states a condition, not a command):
    right after to/as/select/use/turn on ... ("switch the theme to [the] Classic"), or listed with "or" after another
    allowed option so ("to Classic or QT"), with no destination after it and no state described ("currently set to");
    or as an adverb opening a clause before the verb it sets ("In VLC, always show ...")."""
    opening = rf"(?:^|[,;:.!?])\s*{r'\s+'.join(map(re.escape, words))}\s+(?:{'|'.join(_SET_VERBS)})\b"
    if re.search(opening, instruction, re.I):
        return True
    for clause in _clauses(instruction, keep):
        tokens = _tokens(clause)
        for i in range(len(tokens)):
            if tokens[i : i + len(words)] != words:
                continue
            j = i
            while _before(tokens, j) == "or":
                k = _cue(tokens, j) - 1
                listed = [w for w in allowed if w and k >= 0 and tokens[k - len(w) + 1 : k + 1] == w]
                if not listed:
                    break
                j = k - len(listed[0]) + 1
            cue = _cue(tokens, j)
            later = set(tokens[i + len(words) :]) & (_CHOOSE | {"back"})
            if _before(tokens, j) in _CHOOSE and not later and not set(tokens[max(0, cue - 3) : cue]) & _STATE:
                return True
    return False


def _clauses(instruction: str, keep: list[str] = ()) -> list[str]:
    """The instruction's clauses, split at punctuation and at and/then/but outside its quoted texts and the labels in
    ``keep``; a clause opening with with/while/if/when/... states a condition, not a command, and is left out."""
    masked = _DOUBLE_QUOTED.sub(lambda m: "x" * len(m.group(0)), instruction)
    for text in keep:
        masked = re.sub(re.escape(text), lambda m: "x" * len(m.group(0)), masked, flags=re.IGNORECASE)
    cuts = [0, *(p for m in _CLAUSES.finditer(masked) for p in (m.start(), m.end())), len(instruction)]
    pieces = [instruction[a:b] for a, b in zip(cuts[::2], cuts[1::2], strict=True)]
    return [c for c in pieces if (t := _tokens(c)) and t[0] not in _SUBORDINATE]


def _cue(tokens: list[str], i: int) -> int:
    """The index of the word before ``tokens[i]``, past any article."""
    while i > 0 and tokens[i - 1] in ("the", "a", "an"):
        i -= 1
    return i - 1


def _before(tokens: list[str], i: int) -> str | None:
    """The word before ``tokens[i]``, past any article."""
    while i > 0 and tokens[i - 1] in ("the", "a", "an"):
        i -= 1
    return tokens[i - 1] if i > 0 else None


def _check_affirmative(spec: Spec) -> None:
    """Refuse an instruction that negates anything ("do not switch it to ..."): a desktop spec states only the changes
    the explorer made. Double-quoted texts, and an option label of a value set right where a value is chosen ("to
    Never"), are not read as negations."""
    text = _DOUBLE_QUOTED.sub(" ", spec.instruction)
    for entry in spec.required():
        for value in admitted(entry):
            for words in _options(entry, value):
                phrase = r"\s+".join(map(re.escape, words))
                text = re.sub(rf"(?<=\b(?:to|as)\s)(?:the\s+)?{phrase}\b", " ", text, flags=re.IGNORECASE)
    if said := _NEGATED.search(text):
        raise SpecError(
            f"the instruction says {said.group(0)!r}: state only the changes the task makes, with nothing negated"
        )


def _with_unit(value: Any, source: str, unit: list[list[str]], instruction: str) -> bool:
    units = "|".join(r"\s+".join(map(re.escape, words)) for words in unit)
    return any(
        re.search(rf"(?<!\w){re.escape(d)}\s*(?:{units})\b", instruction, re.IGNORECASE)
        for d in value_displays(value, source)
    )


def _turned(entry: Entry, label: dict, instruction: str) -> tuple[str, str] | None:
    """``(made, asked)`` when a switch's value is the opposite of the only way the instruction turns things."""
    if label.get("options") or label.get("unit"):
        return None
    ways = _directions(instruction)
    on, off = "on" in ways, "off" in ways
    if on == off:
        return None
    for value in admitted(entry):
        text = str(value).strip("'").lower()
        if text in SWITCHES and (text in ("true", "1")) != on:
            return ("on" if text in ("true", "1") else "off", "on" if on else "off")
    return None


def _turns(instruction: str) -> list[str | None]:
    """Each switch command's direction, per clause: a one-word command (enable, uncheck ...), "turn on/off X", or
    "turn X on/off" with up to four words between and no other on/off after the verb in its clause; None for a "turn"
    with several ("turn Show tips on startup off", "turn the button on the toolbar off"), whose direction is unsure."""
    out: list[str | None] = []
    for tokens in map(_tokens, _CLAUSES.split(instruction)):
        for j, token in enumerate(tokens):
            if token in _TURN_ON or token in _TURN_OFF:
                out.append("on" if token in _TURN_ON else "off")
            elif token in ("turn", "switch") and tokens[j + 1 : j + 2] in (["on"], ["off"]):
                out.append(tokens[j + 1])
            elif token in ("turn", "switch"):
                ways = [(k, w) for k, w in enumerate(tokens[j + 1 :]) if w in ("on", "off")]
                if len(ways) > 1:
                    out.append(None)
                elif ways and ways[0][0] <= 4:
                    out.append(ways[0][1])
    return out


def _directions(instruction: str) -> set[str]:
    """The ways the instruction's switch commands surely turn."""
    return {way for way in _turns(instruction) if way}


def _commands(tokens: list[str], j: int) -> bool:
    """Whether ``tokens[j]`` is in a command's place: opening its clause, or after "set ... to" ("set it to start")."""
    return j == 0 or (tokens[j - 1] == "to" and bool(_ASSIGN & set(tokens[: j - 1])))


def _switch_way(entry: Entry, label: dict) -> str | None:
    """ "on" or "off" for a switch entry, else None."""
    values = {str(v).strip("'").lower() for v in admitted(entry)}
    if label.get("options") or label.get("unit") or not values or not values <= SWITCHES:
        return None
    return "on" if values <= {"true", "1"} else "off" if values <= {"false", "0"} else None


def _unturned(entry: Entry, label: dict, instruction: str) -> str | None:
    """The way a switch turns when the instruction has no word that turns a switch, and for an on value neither names
    the setting as the state to choose ("switch the interface to the minimal view") nor commands it by the verb its
    label opens with, in a command's place ("show the home button", not "find the Highlight current line setting"):
    "delete the browsing history" names a switch, never its value."""
    way = _switch_way(entry, label)
    if way is None or _directions(instruction):
        return None
    if way == "off":
        return way
    if any(_chosen(w, instruction, label["words"]) for w in label["words"]):
        return None
    verbs = {_tokens(t)[0] for t in [label["label"], *label.get("names", [])]} & _LABEL_VERBS
    commanded = any(
        tokens[j] in verbs and _commands(tokens, j) and tokens[i : i + len(w)] == w
        for tokens in map(_tokens, _clauses(instruction))
        for w in label["words"]
        for j in range(len(tokens))
        for i in range(j, len(tokens))
    )
    return None if commanded else way


def _naming_tokens(spec: Spec, entry: Entry, index: int) -> list[str]:
    """The instruction's words less its quoted texts and the entry's own values, which state a value, not a setting; a
    quoted setting name stays."""
    text = spec.instruction
    literals = instruction_literals(spec.instruction)
    names = _setting_names(spec, literals)
    for quoted in literals:
        if index not in names.get(_norm(quoted), ()):
            text = text.replace(quoted, " ")
    stated = {t for v in admitted(entry) for d in value_displays(v, entry.source) for t in _tokens(d)}
    return [t for t in _tokens(text) if t not in stated]


def _options(entry: Entry, value: Any) -> list[list[str]]:
    """The label words of the option ``value`` is, for a setting with options; empty for any other."""
    label = label_of(entry.source, keys_of(entry)) if entry.entity == "field" and entry.source != "files" else None
    return ((label or {}).get("options") or {}).get(str(value), [])


def _option_said(entry: Entry, value: Any, instruction: str) -> bool:
    """Whether the instruction names ``value`` by its option's label, as a setting with options is asked for."""
    return _said(_options(entry, value), _tokens(instruction))


def _tokens(text: str) -> list[str]:
    text = re.sub(r"full[\s-]+screen", "fullscreen", text.lower())
    return _WORD.findall(text)


def _said(alternatives: list[list[str]], tokens: list[str]) -> bool:
    """Whether every word of one alternative is a word of the instruction."""
    return any(all(w in tokens for w in words) for words in alternatives)


def inexpressible(changes: list[Change]) -> list[str]:
    """The changes no entry can state as a required value: an object, or a list holding objects, at a setting."""

    def plain(value):
        return value is None or _scalar(value) or (isinstance(value, list) and all(_scalar(v) for v in value))

    return [
        f"{c.source}:{c.path}" for c in changes if c.source != "files" and not (plain(c.before) and plain(c.after))
    ]


def as_stored(spec: Spec, end: Bundle) -> Spec:
    """``spec`` with each setting's target written as the explorer's end stores it when they differ only in form: a
    gsettings value's GVariant text (quotes, a number's type) around the content the author wrote and the instruction
    states, or a config number or switch the author wrote as text. A stored string's content is never changed: a
    config string holds what the user typed, quotes included."""
    said = {_norm(t) for t in instruction_literals(spec.instruction)} | {
        _norm(w) for w in _WORD.findall(spec.instruction)
    }
    after = snapshot_diff.state(end.sources)
    entries = []
    for entry in spec.entries:
        if entry.entity == "field" and entry.source != "files" and entry.value is not None:
            try:
                stored = snapshot_diff.resolve(after.get(entry.source), keys_of(entry))
            except SpecError:
                stored = None
            if _stored_form(entry.source, entry.value.target, stored, said):
                entry = entry.model_copy(update={"value": entry.value.model_copy(update={"target": stored})})
        entries.append(entry)
    return spec.model_copy(update={"entries": entries})


def _stored_form(source: str, target: Any, stored: Any, said: set[str]) -> bool:
    if not (_scalar(stored) and _scalar(target)) or stored == target:
        return False
    if source == "gsettings" and isinstance(stored, str) and isinstance(target, str):
        content = _gvariant(stored)
        return content is not None and (_gvariant(target) or target) == content and _norm(content) in said
    if isinstance(stored, str):
        return isinstance(target, (int, float)) and not isinstance(target, bool) and json.dumps(target) == stored
    return isinstance(target, str) and json.dumps(stored) == target


def _gvariant(text: str) -> str | None:
    """A GVariant value's content as gsettings prints it: a typed number's digits, a quoted string's text."""
    if typed := _TYPED.fullmatch(text):
        return typed.group(1)
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"" else None


def _check_entry(entry: Entry, app: str, before: dict, after: dict, where: str) -> None:
    if entry.source not in SOURCES:
        raise SpecError(f"{where}: a desktop entry reads {SOURCES}, not {entry.source}")
    if entry.entity not in ("field", "member"):
        raise SpecError(f"{where}: a desktop entry is a field or a member; desktop rows have no identity")
    keys = keys_of(entry, where)
    owners = _owners(entry.source, keys)
    if owners is not None and app not in owners:
        raise SpecError(f"{where}: {keys[0]} is written by {sorted(owners)}, not the task's app {app!r}")
    if snapshot_diff.covered(masks().rules, entry.source, keys):
        raise SpecError(f"{where}: a volatile path changes on its own; the spec cannot speak for it")
    if entry.value is not None and entry.value.discovered is not None:
        raise SpecError(f"{where}: a desktop value is a target; no frame text shows a discovered one on screen")
    if entry.match == "normalized":
        raise SpecError(f"{where}: normalized is refused; match exact or any_of")
    if entry.entity == "member":
        _check_member(entry, keys, before, after, where)
    elif entry.source == "files" and entry.cls == "required" and _target(entry) is not None:
        raise SpecError(f"{where}: a document's text is required by members; a file field only removes the file")
    if entry.cls != "required":
        return
    if entry.value is None:
        raise SpecError(f"{where}: a required entry states its value")
    values = admitted(entry)
    if not all(v is None or _scalar(v) for v in values):
        raise SpecError(f"{where}: a desktop value is a text, number or boolean, not {values}")
    if entry.match == "any_of" and (len(entry.options) < 2 or not any(same(_target(entry), o) for o in values)):
        raise SpecError(f"{where}: any_of lists at least two options, the value among them")
    if entry.match == "any_of" and (entry.entity == "member" or None in values):
        raise SpecError(f"{where}: a member or a removal matches exactly")
    if len(values) > MAX_ANY_OF:
        raise SpecError(f"{where}: more than {MAX_ANY_OF} admitted values")


def _check_member(entry: Entry, keys: tuple, before: dict, after: dict, where: str) -> None:
    if entry.cls == "forbidden":
        return
    if entry.value is None and (entry.cls == "required" or entry.change == "removed"):
        raise SpecError(f"{where}: a required or removed member states its value")
    if entry.value is not None and not isinstance(_target(entry), str) and not _scalar(_target(entry)):
        raise SpecError(f"{where}: a member is a paragraph, a line or a plain value")
    for name, state in (("start", before), ("explorer's end", after)):
        value = snapshot_diff.resolve(state.get(entry.source), keys)
        if not isinstance(value, list) and not (value is None and entry.source == "files"):
            raise SpecError(f"{where}: the {name} holds no list of paragraphs or values there, but {value!r:.80}")


def _check_literals(spec: Spec, before: dict) -> None:
    """The MobileGym literal rule on desktop values: every quoted text or number of the instruction states an entry's
    value or names a required setting, and every value a required entry admits is stated, written as a whole word, or a
    switch. A removed line is also stated by a word changed inside it, or by a task that replaces a document's whole
    text."""
    literals = instruction_literals(spec.instruction)
    said = {_norm(t) for t in literals}
    edits = _word_edits(spec, literals)
    named = _setting_names(spec, literals)
    for b in spec.literals:
        if _norm(b.text) not in said:
            raise SpecError(f"literal {b.text!r} is not a quoted text or number of the instruction")
        if b.entry in named.get(_norm(b.text), ()):
            continue
        if not 0 <= b.entry < len(spec.entries) or b.to != "value":
            raise SpecError(f"literal {b.text!r} binds no value of an entry: desktop entries have no keys")
        entry = spec.entries[b.entry]
        if entry.cls == "incidental":
            raise SpecError(
                f"literal {b.text!r} states the value of incidental entry {b.entry}: the instruction asks for it, "
                "so require it"
            )
        shown = [d for v in _bindable(entry) for d in value_displays(v, entry.source)]
        shown += [" ".join(w) for v in _bindable(entry) for w in _options(entry, v)]
        if _norm(b.text) not in {_norm(d) for d in shown} | edits.get(b.entry, set()):
            raise SpecError(f"literal {b.text!r} does not state the value of entry {b.entry} (shown as {shown})")
    accounted = {_norm(b.text) for b in spec.literals} | set(named) | {t for texts in edits.values() for t in texts}
    if unbound := [t for t in literals if _norm(t) not in accounted]:
        raise SpecError(f"the instruction's literals {unbound} are bound to no entry")
    words = {_norm(w) for w in _WORD.findall(spec.instruction)}
    replaced = _replaced_whole(spec, before)
    for index, entry in enumerate(spec.entries):
        if entry.cls != "required" or index in replaced or index in edits:
            continue
        said = {_norm(b.text) for b in spec.literals if b.entry == index}
        for value in admitted(entry):
            shown = {_norm(d) for d in value_displays(value, entry.source)}
            if value is None or isinstance(value, bool) or str(value).strip("'") in SWITCHES:
                continue
            if _option_said(entry, value, spec.instruction):
                continue
            if not (said & shown or (entry.entity == "field" and shown & words)):
                raise SpecError(f"required entry {index} admits {value!r}, which the instruction never states")


def _document_members(spec: Spec) -> list[tuple[str, list, list[tuple[int, Entry]]]]:
    """The spec's required text members by document: ``(source, keys, [(index, entry)])``."""
    out: dict[str, list[tuple[int, Entry]]] = {}
    for index, entry in enumerate(spec.entries):
        if entry.cls == "required" and entry.entity == "member" and isinstance(_target(entry), str):
            out.setdefault(json.dumps([entry.source, list(keys_of(entry))]), []).append((index, entry))
    return [(*json.loads(k), members) for k, members in out.items()]


def _bare(text: str) -> str:
    where = snapshot_diff.LOCATED.match(text)
    return text[where.end() :] if where else text


def _word_edits(spec: Spec, literals: list[str]) -> dict[int, set[str]]:
    """The quoted texts that state a removed and an added line as one word changed between them, in the instruction's
    direction: "change the word "Draft" to "Final"" states "Draft report." removed and "Final report." added."""
    out: dict[int, set[str]] = {}
    for _, _, members in _document_members(spec):
        for (i, old), (j, new) in itertools.permutations(members, 2):
            if old.change != "removed" or new.change != "added":
                continue
            was, now = _bare(old.value.target), _bare(new.value.target)
            for a, b in itertools.permutations(literals, 2):
                word = re.compile(rf"(?<!\w){re.escape(a)}(?!\w)")
                if len(word.findall(was)) != 1 or word.sub(lambda _, b=b: b, was) != now:
                    continue
                if _directed(spec.instruction, a, b):
                    out.setdefault(i, set()).add(_norm(a))
                    out.setdefault(j, set()).add(_norm(b))
    return out


def _quoted_spans(instruction: str, text: str) -> list[re.Match]:
    return [m for m in _QUOTED.finditer(instruction) if _norm(next(g for g in m.groups() if g)) == _norm(text)]


def _directed(instruction: str, old: str, new: str) -> bool:
    """Whether the instruction substitutes the quoted ``new`` for ``old`` in one phrase:
    change/replace [the word] ``old`` [in ...] to/with/into ``new``, or change ... ``new`` instead of ``old``."""
    for a in _quoted_spans(instruction, old):
        for b in _quoted_spans(instruction, new):
            if a.end() <= b.start():
                lead, gap = instruction[: a.start()], instruction[a.end() : b.start()]
                said = _SUBSTITUTE.search(lead) and _SUBSTITUTE_TO.fullmatch(gap) and not _CLAUSE.search(gap)
            elif b.end() <= a.start() and _INSTEAD.fullmatch(instruction[b.end() : a.start()]):
                lead = instruction[: b.start()]
                said = _CHANGE.search(lead[max((m.end() for m in _CLAUSE.finditer(lead)), default=0) :])
            else:
                continue
            clause = lead[max((m.end() for m in _CLAUSE.finditer(lead)), default=0) :]
            if said and not _NEGATED.search(clause):
                return True
    return False


def _the_file(name: str, paths: set[str]) -> str | None:
    """The one path ``name`` names among ``paths``: an absolute name the path itself, a relative one its trailing
    components."""
    named = [p for p in paths if p == name or (not name.startswith("/") and p.endswith("/" + name))]
    return named[0] if len(named) == 1 else None


def _replaced_whole(spec: Spec, before: dict) -> set[int]:
    """The removed lines of a document whose every line, each distinct, the spec removes, under an instruction that
    replaces or deletes its whole text as its object: "replace the text with ...", or "the line" of a one-line
    document, names them as surely as quoting them; "replace the word ...", "the text "eggs"", any narrower object
    ("the text after the first word", "the text in list.txt, starting after ..."), or such words inside a quoted
    text do not. The command covers the one file it names, or with none named the spec's one document when every file
    the instruction names is that one."""
    unquoted = _DOUBLE_QUOTED.sub('""', spec.instruction)
    commands = [(m.group(1).lower(), m.group(2)) for m in _WHOLE_OBJECT.finditer(unquoted)]
    if not commands:
        return set()
    documents = _document_members(spec)
    paths = {str(keys[0]) for _, keys, _ in documents if keys}
    for source in {source for source, _, _ in documents}:
        if isinstance(before.get(source), dict):
            paths |= set(before[source])
    named = [_the_file(n, paths) for n in _FILE_NAME.findall(unquoted)]
    out: set[int] = set()
    for source, keys, members in documents:
        path = str(keys[0]) if keys else ""
        sole = len(documents) == 1 and all(n == path for n in named)
        objects = {
            o for o, at in commands if (_the_file(at, paths) == path if at and _FILE_NAME.fullmatch(at) else sole)
        }
        if not objects:
            continue
        start = snapshot_diff.resolve(before.get(source), keys)
        lines = [_bare(v) for v in start or [] if isinstance(v, str) and v.strip()]
        removed = {i: _bare(e.value.target) for i, e in members if e.change == "removed"}
        whole = "line" not in objects or len(lines) == 1
        if whole and lines and len(set(lines)) == len(lines) == len(removed) and set(lines) == set(removed.values()):
            out |= set(removed)
    return out


def _setting_names(spec: Spec, literals: list[str]) -> dict[str, set[int]]:
    """The required settings each quoted text names: by the setting's label or a name the app shows for it, whole or
    short of one word ("Start in minimal view" of "Start in minimal view mode"), each time it is quoted right after a
    verb that acts on a setting (enable, turn on, set ...); or by the option label of a value it admits, each time
    quoted where a value is chosen (to, as, select ...). Names, not values, so they need no binding."""
    labels: dict[str, set[int]] = {}
    out: dict[str, set[int]] = {}
    for index, entry in enumerate(spec.entries):
        if entry.cls != "required" or entry.source == "files":
            continue
        label = label_of(entry.source, keys_of(entry))
        if label is None:
            continue
        names = [_tokens(name) for name in [label["label"], *label.get("names", [])]]
        options = {" ".join(w) for v in admitted(entry) for w in _options(entry, v)}
        for text in literals:
            tokens = _tokens(text)
            if any(len(tokens) >= len(name) - 1 and _run(tokens, name) for name in names if tokens):
                labels.setdefault(_norm(text), set()).add(index)
            spans = _quoted_spans(spec.instruction, text)
            if _norm(text) in options and all(_AT_OPTION.search(spec.instruction[: m.start()]) for m in spans):
                out.setdefault(_norm(text), set()).add(index)
    at = _label_positions(spec.instruction, labels)
    for text, indexes in labels.items():
        if all(m.start() in at for m in _quoted_spans(spec.instruction, text)):
            out.setdefault(text, set()).update(indexes)
    return out


def _label_positions(instruction: str, labels: dict[str, set[int]]) -> set[int]:
    """The starts of the quotes at a setting's place: a label quoted right after a verb that switches a setting or in
    set "<label>" to ..., and a label listed right after one of those ("turn on "A", "B" and "C")."""
    at: set[int] = set()
    previous = None
    for m in _QUOTED.finditer(instruction):
        text = _norm(next(g for g in m.groups() if g))
        lead, rest = instruction[: m.start()], instruction[m.end() :]
        listed = (
            previous is not None
            and previous.start() in at
            and _LISTED.fullmatch(instruction[previous.end() : m.start()])
        )
        if text in labels and (_AT_SWITCH.search(lead) or (_AT_SET.search(lead) and _SET_TO.match(rest)) or listed):
            at.add(m.start())
        previous = m
    return at


def _run(words: list[str], name: list[str]) -> bool:
    return any(name[i : i + len(words)] == words for i in range(len(name) - len(words) + 1))


def _check_slips(spec: Spec) -> None:
    """Refuse a required line that is an explorer's slip: a piece of a line it removed ("eg" of "eggs"), or one that
    glues new text onto a removed line's word ("- Team offsiteDraft report .")."""
    for _, _, members in _document_members(spec):
        removed = [_bare(e.value.target) for _, e in members if e.change == "removed"]
        for index, entry in members:
            line = _bare(entry.value.target)
            if entry.change != "added" or not line.strip():
                continue
            for old in removed:
                if line != old and line.strip() in old:
                    raise SpecError(
                        f"required entry {index} adds {line!r}, a piece of the removed {old!r}: the explorer left "
                        "part of a line it was editing, a slip no user asks for, so this try is no task"
                    )
                glued = [m.group(0) for m in _GLUE.finditer(line) if m.group(0) in _WORD.findall(old)]
                if glued:
                    raise SpecError(
                        f"required entry {index} adds {line!r}, which runs text into {glued[0]!r} of the removed "
                        f"{old!r}: a typing slip no user asks for, so this try is no task"
                    )


def keys_of(entry: Entry, where: str = "") -> tuple[str, ...]:
    """An entry's location as diff keys: a file path; a config file and its key path; a gsettings schema and key. A
    file path written bare (``/home/user/Documents/list.txt``) is that one key."""
    if entry.source == "files" and entry.path.startswith("/"):
        return (entry.path,)
    try:
        steps = path_steps(entry.path)
    except ValueError as e:
        raise SpecError(f"{where or entry.path}: {e}") from e
    if not steps or any(isinstance(s, tuple) for s in steps):
        raise SpecError(f"{where or entry.path}: a desktop path names keys only, no row selector")
    width = {"files": (1, 1), "config": (2, 64), "gsettings": (2, 2)}.get(entry.source, (1, 64))
    if not width[0] <= len(steps) <= width[1]:
        raise SpecError(
            f"{where or entry.path}: a {entry.source} path has {width[0]}–{width[1]} keys, not {len(steps)}: write "
            'it as the change shows it, a file as ["/home/user/Documents/list.txt"], a setting as its file then its key'
        )
    return tuple(steps)


def _owners(source: str, keys: tuple) -> frozenset[str] | None:
    if source == "config":
        return DESKTOP_CONFIG_OWNERS.get(keys[0].rsplit("/", 1)[-1], frozenset())
    if source == "gsettings":
        return next((a for p, a in GSETTINGS_OWNERS.items() if keys[0] == p or keys[0].startswith(p + ".")), None)
    return None


def admitted(entry: Entry) -> list[Any]:
    return list(entry.options) if entry.match == "any_of" else [_target(entry)]


def _target(entry: Entry) -> Any:
    return None if entry.value is None else entry.value.target


def _bindable(entry: Entry) -> list:
    return admitted(entry) if entry.value is not None else []


def value_displays(value: Any, source: str) -> list[str]:
    """How a desktop value of ``source`` reads in an instruction: as ``spec.displays`` does, a gsettings value as its
    GVariant content, and a presentation paragraph without its slide and placeholder lead."""
    out = displays(value)
    if isinstance(value, str) and source == "gsettings" and (content := _gvariant(value)) is not None:
        out += displays(content)
    if isinstance(value, str) and source == "files" and (where := snapshot_diff.LOCATED.match(value)):
        out.append(value[where.end() :])
    return out


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


# ---- compiling ----------------------------------------------------------------------------------------------


def compile(spec: Spec, start: Bundle, end: Bundle) -> dict:  # noqa: A001 - spec.compile_spec's desktop half
    """The desktop verifier's checks for ``spec``; ``record`` turns them into a ``python-reward`` source. A list with
    a required member is checked whole: it must hold the explorer's end sequence and differ from the rollout's start by
    the explorer's change, whose paragraphs ``check`` showed are the members the spec names; a document's structure
    (its format, its slides) comes with them."""
    check(spec, start, end)
    before, after = snapshot_diff.state(start.sources), snapshot_diff.state(end.sources)
    assertions, allowed, members = [], [], {}
    for keys, group in _member_lists(spec).items():
        source, path = json.loads(keys)
        delta = _delta(before, after, source, path)
        if any(e.cls == "required" for e in group):
            expected = snapshot_diff.resolve(after.get(source), path)
            assertions.append({"source": source, "keys": path, "op": "sequence", "expected": expected, **delta})
            allowed.append([source, path])
            continue
        added = sum(e.change == "added" for e in group if e.cls == "incidental")
        removed = [_target(e) for e in group if e.cls == "incidental" and e.change == "removed"]
        added += sum(not _paragraph(v) for v in delta["added"])
        removed += [v for v in delta["removed"] if not _paragraph(v)]
        members[keys] = {"source": source, "keys": path, "added": added, "removed": removed}
    for entry in spec.entries:
        if entry.entity != "field" or entry.cls == "forbidden":
            continue
        if entry.cls == "required":
            assertions.append(_assertion(entry, list(keys_of(entry))))
        allowed.append([entry.source, list(keys_of(entry))])
    checks = {
        "schema": snapshot_diff.CHECKS_SCHEMA,
        "app": spec.app,
        "assertions": assertions,
        "allowed": allowed,
        "members": list(members.values()),
        "masks": [list(p) for p in masks().rules],
    }
    return {"kind": VERIFIER_KIND, "checks": checks}


def _member_lists(spec: Spec) -> dict[str, list[Entry]]:
    """The spec's member entries by list, keyed ``json.dumps([source, keys])``."""
    lists: dict[str, list[Entry]] = {}
    for entry in spec.entries:
        if entry.entity == "member" and entry.cls != "forbidden":
            lists.setdefault(json.dumps([entry.source, list(keys_of(entry))]), []).append(entry)
    return lists


def _check_deltas(spec: Spec, before: dict, after: dict) -> None:
    """A required field is one the explorer changed; a document's structure change is one its named paragraphs need; a
    list with a required member: every member is required, and they name exactly the explorer's change there."""
    for index, entry in enumerate(spec.entries):
        if entry.cls == "required" and entry.entity == "field":
            old, new = (snapshot_diff.resolve(state.get(entry.source), keys_of(entry)) for state in (before, after))
            if snapshot_diff.canonical(old) == snapshot_diff.canonical(new):
                raise SpecError(
                    f"required entry {index} ({entry.source}:{entry.path}) holds {new!r} at the start and at the "
                    "explorer's end: the explorer never changed it, so no task can require it; require a change listed"
                )
    for keys, group in _member_lists(spec).items():
        source, path = json.loads(keys)
        if unneeded := _unneeded_structure(group, before, after, source, path):
            raise SpecError(
                f"{source}:{path}: the explorer also changed {unneeded}, which no paragraph the spec names needs"
            )
        if not any(e.cls == "required" for e in group):
            continue
        if any(e.cls != "required" for e in group):
            raise SpecError(f"{source}:{path}: a list with a required member is checked whole; require its others")
        if not isinstance(snapshot_diff.resolve(after.get(source), path), list):
            raise SpecError(f"{source}:{path}: the explorer's end holds no list there to require members of")
        for change, values in _delta(before, after, source, path).items():
            values = [v for v in values if _paragraph(v)]
            named = [_target(e) for e in group if e.change == change]
            if snapshot_diff.canonical(sorted(map(snapshot_diff.canonical, named))) != snapshot_diff.canonical(
                sorted(map(snapshot_diff.canonical, values))
            ):
                raise SpecError(f"{source}:{path}: the explorer {change} {values}, but the spec names {named}")


def _unneeded_structure(group: list[Entry], before: dict, after: dict, source: str, path: list) -> list:
    """The structure items the explorer added or removed that the spec's paragraphs do not need: a format only with the
    document made, a slide only with an added paragraph on it, and no removal, since a paragraph's removal never needs
    its slide or its format gone (a file's deletion is a field entry)."""
    old = snapshot_diff.resolve(before.get(source), path)
    out = []
    for change, items in _delta(before, after, source, path).items():
        named = [_target(e) for e in group if e.change == change]
        on = {m.group(1) for p in named if isinstance(p, str) and (m := snapshot_diff.LOCATED.match(p))}
        for item in items:
            if _paragraph(item):
                continue
            needed = change == "added" and (not old if "format" in item else str(item.get("slide")) in on)
            if not needed:
                out.append(item)
    return out


def _delta(before: dict, after: dict, source: str, path: list) -> dict:
    """What the explorer ``added`` to and ``removed`` from the list at ``path``, an absent one being empty."""
    old, new = (snapshot_diff.resolve(state.get(source), path) for state in (before, after))
    old, new = (v if isinstance(v, list) else [] for v in (old, new))
    return {
        "added": snapshot_diff.multiset_difference(new, old),
        "removed": snapshot_diff.multiset_difference(old, new),
    }


def _paragraph(value: Any) -> bool:
    """A member a spec names: not a document's ``{"format"}`` or ``{"slide"}`` structure."""
    return not isinstance(value, dict)


def _assertion(entry: Entry, keys: list) -> dict:
    options = [
        (
            {"source": entry.source, "keys": keys, "op": "absent"}
            if v is None
            else {"source": entry.source, "keys": keys, "op": "eq", "expected": v}
        )
        for v in admitted(entry)
    ]
    return options[0] if len(options) == 1 else {"op": "any_of", "options": options}


def record(spec: Spec, verifier: dict, base: dict) -> dict:
    """The v2 desktop row: ``base`` (the explorer's record: template, reset, family) with the spec's instruction and
    the compiled ``python-reward`` verifier."""
    check_template(base.get("template"))
    verify = {"lang": "python-reward", "source": reward_source(verifier), "reward": V2_REWARD}
    try:
        row = RuntimeTaskRecord.model_validate({**base, "instruction": spec.instruction, "verify": verify})
    except ValueError as e:
        raise SpecError(f"the explorer's record does not make a desktop row: {e}") from e
    return row.model_dump(mode="json")


def reward_source(verifier: dict) -> str:
    return snapshot_diff.reward_source(verifier["checks"])


def scope_path(source: str, keys: tuple) -> str:
    """A change's location for ``spec.under``: every key bracketed, so a dot in a file name never reads as a step."""
    parts = (f"[{json.dumps(list(k) if isinstance(k, tuple) else k, ensure_ascii=False)}]" for k in keys)
    return source + "".join(parts)


def entry_scope(entry: Entry) -> str:
    return scope_path(entry.source, keys_of(entry))


# ---- probes and malformed bundles ---------------------------------------------------------------------------

NA = "n/a: "


def probe_mutations(spec: Spec, start: Bundle, end: Bundle) -> list[tuple[str, Mutation]]:
    """``gate.probes``' desktop cases, each a mutation of the explorer's end sources: per required entry a value no
    match admits, the value on another setting or document with its own undone, and the entry undone; then one forbidden
    edit beside the change and one change the spec forbids. A document is rewritten as text of the paragraphs the
    probe wants, which is what the verifier reads of it."""
    checks = compile(spec, start, end)["checks"]
    ctx = _Context(spec, start.sources, checks)
    out = []
    for i, entry in enumerate(spec.required()):
        for kind, mutate in (("wrong_value", _wrong_value), ("wrong_record", _wrong_record), ("partial", _partial)):
            out.append((f"{kind}:{i}", lambda s, e=entry, m=mutate: m(e, ctx, s)))
    for i, keys in enumerate(k for k, g in _member_lists(spec).items() if g[0].cls == "required"):
        out.append((f"reordered:{i}", lambda s, k=keys: _reordered(json.loads(k), s)))
    out.append(("collateral", lambda s: _collateral(ctx, s)))
    out.append(("forbidden", lambda s: _forbidden(ctx, s)))
    return out


@dataclasses.dataclass(frozen=True)
class _Context:
    spec: Spec
    start: dict
    checks: dict

    def forbidden(self, source: str, keys: tuple) -> bool:
        return snapshot_diff.unexpected(self.checks, source, keys) is not None


def _view(sources: dict, source: str, keys: tuple) -> Any:
    return snapshot_diff.resolve(snapshot_diff.state(sources).get(source), keys)


def _put(sources: dict, source: str, keys: tuple, value: Any, *, raw: bool = False) -> None:
    """Write ``value`` (None removes it) where ``keys`` lead, a document as the file it reads as unless ``raw``."""
    if source == "files" and isinstance(value, list) and not raw:
        value = office_file(value) if value and isinstance(value[0], dict) else "".join(f"{p}\n" for p in value)
    holder = sources[source]
    for key in keys[:-1]:
        holder = holder.setdefault(key, {})
    if value is None:
        holder.pop(keys[-1], None)
    else:
        holder[keys[-1]] = value


_ROLE_TYPES = {"subtitle": "subTitle"}  # a role's PowerPoint placeholder type, where the two names differ
_ROLE_CLASSES = {"body": "outline"}  # and its Impress presentation class


def office_file(view: list) -> dict:
    """A captured office file whose ``snapshot_diff.document`` view is ``view``; a paragraph a presentation cannot
    place goes in a text box on its last slide."""
    kind, items = view[0]["format"], view[1:]
    texts = [_xml_text(p) for p in items if _paragraph(p)]
    if kind == "docx":
        body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{t}</w:t></w:r></w:p>' for t in texts)
        return _zipped({"word/document.xml": f"<w:document {_NS['w']}><w:body>{body}</w:body></w:document>"})
    if kind == "odt":
        body = "".join(f"<text:p>{t}</text:p>" for t in texts)
        return _odf("text", f"<office:text>{body}</office:text>")
    slides: list[dict] = []
    for item in items:
        if not _paragraph(item):
            slides.append({})
            continue
        where = snapshot_diff.LOCATED.match(item)
        if not slides:
            slides.append({})
        slide = slides[min(int(where.group(1)), len(slides)) - 1] if where else slides[-1]
        label = (where.group(2), where.group(3)) if where else ("text", "extra")
        slide.setdefault(label, []).append(_xml_text(item[where.end() :] if where else item))
    if kind == "pptx":
        return _pptx(slides)
    return _odf("presentation", f"<office:presentation>{''.join(map(_odp_page, slides))}</office:presentation>")


def _xml_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_NS = {
    "w": 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"',
    "p": 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"',
    "odf": 'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"',
}


def _pptx(slides: list[dict]) -> dict:
    slide_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"
    ids = "".join(f'<p:sldId id="{256 + i}" r:id="rId{i + 1}"/>' for i in range(len(slides)))
    rels = "".join(
        f'<Relationship Id="rId{i + 1}" Type="{slide_type}" Target="slides/slide{i + 1}.xml"/>'
        for i in range(len(slides))
    )
    parts = {
        "ppt/presentation.xml": f"<p:presentation {_NS['p']}><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>",
        "ppt/_rels/presentation.xml.rels": (
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>'
        ),
    }
    for i, shapes in enumerate(slides, 1):
        tree = ""
        for (role, _), paragraphs in shapes.items():
            ph = "" if role == "text" else f'<p:nvPr><p:ph type="{_ROLE_TYPES.get(role, role)}"/></p:nvPr>'
            body = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in paragraphs)
            tree += f"<p:sp><p:nvSpPr>{ph}</p:nvSpPr><p:txBody>{body}</p:txBody></p:sp>"
        parts[f"ppt/slides/slide{i}.xml"] = f"<p:sld {_NS['p']}><p:cSld><p:spTree>{tree}</p:spTree></p:cSld></p:sld>"
    return _zipped(parts)


def _odp_page(shapes: dict) -> str:
    frames, notes = "", ""
    for (role, _), paragraphs in shapes.items():
        cls = "" if role == "text" else f' presentation:class="{_ROLE_CLASSES.get(role, role)}"'
        frame = f"<draw:frame{cls}><draw:text-box>{''.join(f'<text:p>{t}</text:p>' for t in paragraphs)}</draw:text-box></draw:frame>"
        if role == "notes":
            notes += frame
        else:
            frames += frame
    return f"<draw:page>{frames}{f'<presentation:notes>{notes}</presentation:notes>' if notes else ''}</draw:page>"


def _odf(kind: str, body: str) -> dict:
    content = f"<office:document-content {_NS['odf']}><office:body>{body}</office:body></office:document-content>"
    return _zipped({"mimetype": f"application/vnd.oasis.opendocument.{kind}", "content.xml": content})


def _zipped(parts: dict) -> dict:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in parts.items():
            z.writestr(name, data)
    return {"base64": base64.b64encode(out.getvalue()).decode()}


def _raw(sources: dict, source: str, keys: tuple) -> Any:
    return snapshot_diff.resolve(sources.get(source), keys)


def _wrong_value(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    keys, values = keys_of(entry), admitted(entry)
    if entry.entity == "member":
        if entry.change == "removed":
            return NA + "a removed member has no value to get wrong"
        members = _view(sources, entry.source, keys)
        if not isinstance(members, list) or values[0] not in members:
            return "the end lacks the added member"
        wrong = _other(values, values[0])
        if wrong is None:
            return NA + "a switch whose both values are admitted"
        members[members.index(values[0])] = wrong
        _put(sources, entry.source, keys, members)
        return None
    current = _raw(sources, entry.source, keys)
    wrong = "x" if current is None else _other(values, current)
    if wrong is None:
        return NA + "a boolean whose both values are admitted"
    _put(sources, entry.source, keys, wrong)
    return None


def _wrong_record(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    """The entry's change made on another setting of the same file or schema, or another document, its own undone."""
    keys = keys_of(entry)
    if entry.entity == "field" and entry.source != "files":
        value, own = _raw(sources, entry.source, keys), _raw(ctx.start, entry.source, keys)
        siblings = _raw(sources, entry.source, keys[:-1])
        others = [k for k, v in sorted((siblings or {}).items()) if k != keys[-1] and _scalar(v) and v != value]
        others = [k for k in others if ctx.forbidden(entry.source, (*keys[:-1], k))]
        if value is None or not others:
            return NA + "no other setting beside it"
        _put(sources, entry.source, keys, copy.deepcopy(own))
        _put(sources, entry.source, (*keys[:-1], others[0]), value)
        return None
    if entry.entity == "member" and entry.change == "added":
        documents = snapshot_diff.state(sources)["files"]
        others = sorted(p for p, v in documents.items() if isinstance(v, list) and p != keys[0])
        if entry.source != "files" or not others:
            return NA + "no other document"
        _partial(entry, ctx, sources)
        _put(sources, "files", (others[0],), [*documents[others[0]], _target(entry)])
        return None
    return NA + "a file's removal or a removed member names no other record"


def _partial(entry: Entry, ctx: _Context, sources: dict) -> str | None:
    """This entry undone, every other change kept."""
    keys = keys_of(entry)
    if entry.entity == "field":
        _put(sources, entry.source, keys, copy.deepcopy(_raw(ctx.start, entry.source, keys)))
        return None
    members = _view(sources, entry.source, keys)
    members = members if isinstance(members, list) else []
    value = _target(entry)
    if entry.change == "added":
        members = [m for m in members if not same(m, value)]
    else:
        members = [*members, value]
    _put(sources, entry.source, keys, members or (None if entry.source == "files" else []))
    return None


def _reordered(location: list, sources: dict) -> str | None:
    """A required list's members in another order: its first two unequal members swapped."""
    source, keys = location
    members = _view(sources, source, tuple(keys))
    texts = [i for i, m in enumerate(members) if _paragraph(m)] if isinstance(members, list) else []
    pair = next(((texts[0], j) for j in texts[1:] if not same(members[j], members[texts[0]])), None)
    if pair is None:
        return NA + "a list of one value has no other order"
    i, j = pair
    members[i], members[j] = members[j], members[i]
    _put(sources, source, tuple(keys), members)
    return None


def _collateral(ctx: _Context, sources: dict) -> str | None:
    """One forbidden edit beside the change: another paragraph in a changed document, or another setting of a changed
    file or schema."""
    for entry in ctx.spec.required():
        keys = keys_of(entry)
        if entry.entity == "member":
            members = _view(sources, entry.source, keys)
            members = members if isinstance(members, list) else []
            extra = next(p for n in itertools.count(1) if (p := f"See appendix {n} for the details.") not in members)
            _put(sources, entry.source, keys, [*members, extra])
            return None
        if entry.source == "files":
            continue
        siblings = _raw(sources, entry.source, keys[:-1]) or {}
        for k, v in sorted(siblings.items(), key=lambda kv: (-_shared(kv[0], keys[-1]), kv[0])):
            if k != keys[-1] and _scalar(v) and ctx.forbidden(entry.source, (*keys[:-1], k)):
                _put(sources, entry.source, (*keys[:-1], k), _other([v], v))
                return None
    return NA + "no forbidden field beside the change"


def _forbidden(ctx: _Context, sources: dict) -> str | None:
    """A change the spec forbids: its first forbidden entry's location, else a new document in Documents."""
    for entry in ctx.spec.entries:
        if entry.cls == "forbidden":
            keys = keys_of(entry)
            current = (
                _view(sources, entry.source, keys) if entry.entity == "member" else _raw(sources, entry.source, keys)
            )
            if entry.entity == "member":
                _put(sources, entry.source, keys, [*(current or []), "forbidden"])
            else:
                _put(sources, entry.source, keys, "x" if current is None else _other([current], current))
            return None
    if PROBE_FILE in (sources.get("files") or {}):
        return "the end already holds the probe's file"
    _put(sources, "files", (PROBE_FILE,), ["forbidden"])
    return None


def _shared(key: str, near: str) -> int:
    """How many leading ``/`` segments two setting names share, so a registry key's own group comes first."""
    return (
        sum(
            1
            for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(key.split("/"), near.split("/"), strict=False))
        )
        - 1
    )


def _other(admitted_values: list, current: Any) -> Any:
    """A value of ``current``'s kind no admitted value equals; None only for a switch that admits both."""
    if isinstance(current, bool):
        return next((c for c in (not current, current) if c not in admitted_values), None)
    if isinstance(current, (int, float)):
        candidates = (current + n for n in itertools.count(1))
    elif isinstance(current, str) and current in SWITCHES:
        flipped = {"true": "false", "false": "true", "0": "1", "1": "0"}[current]
        return None if flipped in admitted_values else flipped
    elif isinstance(current, str) and re.fullmatch(r"-?\d+", current):
        candidates = (str(int(current) + n) for n in itertools.count(1))
    elif isinstance(current, str):
        # never ``current`` with a suffix, which the judge reads as the same value with an artifact
        where = snapshot_diff.LOCATED.match(current)
        place, text = (current[: where.end()], current[where.end() :]) if where else ("", current)
        quote = "'" if len(text) > 1 and text[0] == text[-1] == "'" else ""
        candidates = (f"{place}{quote}other{n or ''}{quote}" for n in itertools.count())
    else:
        candidates = (f"x{n}" for n in itertools.count())
    return next(c for c in candidates if c not in admitted_values and c != current)


def malformed_mutations(spec: Spec) -> list[tuple[str, Mutation]]:
    """Broken copies of the end state, each of which the verifier scores 0 without raising."""
    entry = spec.required()[0]
    keys = keys_of(entry)
    nest: Any = "x"
    for _ in range(64):
        nest = [nest]

    def top(source: str, value: Any) -> Mutation:
        return lambda s: s.__setitem__(source, value)

    def at(value: Callable[[Any], Any]) -> Mutation:
        def mutate(s: dict) -> str | None:
            _put(s, entry.source, keys, value(_raw(s, entry.source, keys)), raw=True)
            return None

        return mutate

    def container(value: Any) -> Mutation:
        def mutate(s: dict) -> str | None:
            if len(keys) < 2:
                return "no container above a file"
            _put(s, entry.source, keys[:-1], value, raw=True)
            return None

        return mutate

    return [
        ("files_a_list", top("files", [])),
        ("config_null", top("config", None)),
        ("gsettings_a_string", top("gsettings", "corrupt")),
        ("files_empty", top("files", {})),
        ("value_wrapped", at(lambda v: [v])),
        ("value_an_object", at(lambda v: {"value": v})),
        ("value_deep_junk", at(lambda v: {"junk": nest})),
        ("container_null", container(None)),
        ("container_a_list", container([])),
        ("document_bad_base64", lambda s: _documents(s, {"base64": "!!not base64!!"})),
        ("document_not_zip", lambda s: _documents(s, {"base64": base64.b64encode(b"PK\x03\x04junk").decode()})),
        ("document_bad_xml", lambda s: _documents(s, _zipped({"word/document.xml": "<w:document><w:body><w:p>"}))),
        ("document_size_only", lambda s: _documents(s, {"size": 3})),
    ]


def _documents(sources: dict, value: Any) -> str | None:
    files = sources.get("files") or {}
    if not files:
        return "no file to break"
    for path in files:
        files[path] = copy.deepcopy(value)
    return None
