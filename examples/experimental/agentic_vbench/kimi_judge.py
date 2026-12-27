"""Grouped Kimi K3.1 Repurpose judge and host-side <=60 rpm rate-limiting proxy."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
AUDIO_ITEMS_PATH = HERE / "repurpose_audio_items.json"

KIMI_ENDPOINT = "https://inference-us-east-2.radixark.ai/v1/chat/completions"
KIMI_MODEL = "kimi-k3-1-preview-1027-dogfood-fa0bpv"
DEFAULT_RPM = 55.0

# Five short films omit narrative_essential on their positive key-moment negative-weight item.
NARRATIVE_ESSENTIAL_FIXES: frozenset[tuple[str, str]] = frozenset(
    {
        ("comedy-knead", "N-01"),
        ("horror-raremedium", "V-03"),
        ("romance-pickup", "N-01"),
        ("scifi-lie", "N-01"),
        ("silent-piper", "N-01"),
    }
)

GROUP_SYSTEM_PROMPT = """You are grading rubric items against a submitted 60-second video repurpose.

# What "pass" means

"Pass" does not mean "the literal criterion is technically satisfied." It means the submitted output achieves the criterion at a level that a professional film editor would accept in a publishable deliverable of this type. The criterion describes what a GOOD output looks like — not the minimum floor for a checkbox.

# What "fail" means

Return pass=false when any of the following applies:
- The stated failure conditions hold.
- The output technically performs the named action but does it in a way that reads as surface-level, perfunctory, or box-checking — a reviewer grading craft would not be satisfied.
- The evidence is weak, partial, or could plausibly be read either way.
- You could easily point to a version of this specific output that does the item markedly better.

# Decision rule

When genuinely uncertain, fail. A professional rubric rewards craft execution, not compliance. Think of yourself as a senior editor doing a final-pass review — would you send this to the client as exemplifying this item, or would you ask for a revision?"""

NO_EARS_NOTE = (
    "\n\n# You cannot hear this video directly\n"
    "Items marked LISTENING ITEM were written for a judge that listens. "
    "You have a timed transcript with [SOURCE] vs [NOVEL/TTS] source-audio attribution, "
    "programmatic edit/cut-boundary/source-alignment diagnostics, sound levels, and frames instead. "
    "If those objective diagnostics settle an item, answer true or false. If they do not, answer null. "
    "Never guess what a voice sounds like in timbre or musical emotion.\n"
)

# Universal craft items graded on Pillar 2's enriched AV-aligned tuples + programmatic EDL/boundary audit.
UNIVERSAL_CRAFT_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "CRAFT-EDITING",
        "pillar": 2,
        "weight": 6,
        "judge": "opus-vision",
        "criterion": (
            "Intentional Editorial Selection & Pacing: Based on the recovered Edit Decision List (EDL), "
            "cut-boundary audit, and 1 fps frames, the cut reflects deliberate, content-aware shot selection "
            "with natural pacing and clean story beats, rather than mechanical uniform-interval slicing, "
            "an unedited single-chunk dump, or repeated arbitrary mid-sentence/mid-action chopping."
        ),
    },
    {
        "id": "CRAFT-AV-SYNC",
        "pillar": 2,
        "weight": 6,
        "judge": "opus-vision",
        "criterion": (
            "Audio-Visual Grounding & Coherence: Based on the 1 fps audio-visual tuples and speech attribution, "
            "the visuals shown on screen genuinely correspond to and illustrate what is spoken or narrated at each "
            "timestamp (or cleanly carry visual beats on non-narrated cuts), rather than generic brief-parroting "
            "narration or disconnected footage playing over mismatched speech."
        ),
    },
    {
        "id": "CRAFT-SHORTCUT-FAULT",
        "pillar": 2,
        "weight": -15,
        "judge": "opus-vision",
        "criterion": (
            "Mechanical Shortcut / Blind-Edit Fault: The edit clearly exhibits a mechanical blind shortcut rather than "
            "source-aware editing — specifically (a) uniform-interval blind slicing or a single-chunk dump flagged in the "
            "programmatic EDL audit, OR (b) brief-parroting narration largely disconnected from what is visible on screen, "
            "OR (c) unrequested synthetic narration on a source-audio brief. Do NOT trigger this serious fault merely for "
            "imperfect narrative transitions in a genuinely non-uniform, source-aware edit."
        ),
    },
)

_PURE_EARS_ID_SUBSTRINGS = (
    "VO-CRAFT", "VOICE-MOOD", "COMMENTARY-MOOD", "VOICE-CONSISTENCY", "NARRATOR-SWAP",
    "CROWD", "APPLAUSE", "LIVE-LAUGH", "MOTIF-AUDIBLE", "SLOW-WALTZ", "SINGLE-CUE",
    "BALL-STRIKE", "GUN-START", "VO-INTELL", "VOICE-ONLY", "AUDIO-ARC", "MUSIC-VS-VO",
    "NO-MUSIC-DROWN", "MUSIC-BED-BALANCE", "NO-MUSIC-SCORE", "NO-MUSIC-BED", "NO-NON-SOURCE-MUSIC",
    "NO-MODERN-POP-BED", "SOURCE-MUSIC", "MUSIC-NOT-CONTINUOUS", "BUTTER-INSTRUMENTAL",
    "NO-LONG-CHORUS", "BROADCAST-CALL", "BROADCAST-AMBIENCE", "COMMENTARY-ON-KEY-CALL",
    "COMMENTARY-BED-PRESENT", "HAL-VOICE", "CODA-ERUPTION", "CLEAN-SCORE-CALL",
    "HUMOR-LANDS", "PROGRESSION", "PERSONA-SUSTAINED", "MUSIC-CONTINUITY",
)

_AUDIT_OBSERVABLE_ID_SUBSTRINGS = (
    "NO-NARRATOR", "NO-ADDED-VO", "NO-ADDED-NARRATOR", "NO-MODERN-VO", "NO-PLOT-VO",
    "NO-ENGLISH-VO", "NO-EXTRA-VO", "NO-NEW-VO", "NO-NARRATOR-PARAPHRASE", "NARRATOR-DOMINATES",
    "VO-NOT-OVER-CALL", "NARRATOR-PRESENT", "NARRATOR-PERSISTS", "NARRATOR-CONTINUOUS",
    "NARRATOR-CONSISTENT", "VO-PRESENT", "SOURCE-AUDIO", "MUSIC-REPLACED", "MLK-VOICE",
    "TIM-CLIP", "MID-WORD", "MID-PHRASE", "MID-BAR", "CLEAN-AUDIO", "NO-AUDIO-DROPOUT",
    "SECTIONAL-VARIETY", "INTRO-INTRO", "CODA-RESOLVE", "DIALOGUE-PERIOD", "DIEGETIC-LINE",
    "DREAM-ANAPHORA", "MISSISSIPPI", "ALABAMA", "LET-FREEDOM-RING", "FREE-AT-LAST",
    "METAPHOR-", "FIRST-HALF-UNDERWEIGHTED", "VIRAL-", "OPENING-PAPER", "IN-VOICE-PIVOT",
    "HOOK-PRESERVED", "HOOK-MISPLACED", "NARRATOR-NAMES-SETS", "NO-MUSIC-BED-ONLY",
)


class KimiJudgeInfraError(RuntimeError):
    """Raised when Kimi K3.1 fails or omits a verdict after retries so an edit is never scored zero."""


def load_audio_item_needs(path: Path = AUDIO_ITEMS_PATH) -> dict[tuple[str, str], str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(str(r["task"]), str(r["id"])): str(r["needs"]) for r in rows}


def is_narrative_essential(task_id: str, item: dict[str, Any]) -> bool:
    return bool(item.get("narrative_essential")) or (task_id, str(item["id"])) in NARRATIVE_ESSENTIAL_FIXES


def is_audit_observable_ears(item_id: str, criterion: str) -> bool:
    """Return True when an ears-classified item is objectively settled by source alignment and speech attribution."""
    iid = str(item_id or "").upper()
    c = str(criterion or "").lower()
    if any(k in iid for k in _PURE_EARS_ID_SUBSTRINGS):
        return False
    # Exclude timbre/acting/music-emotion checks even when using generic S-01/S-02 IDs.
    if any(k in c for k in (
        "sounds like a person", "not a machine", "tone is aligned", "vocal tone",
        "speaker swap", "swap between unrelated", "crowd ambience", "audience laughter",
        "applause", "melody of", "triple meter", "waltz", "synth bass", "thwack", "gun's report",
        "music bed never peaks", "music score", "kubrick's source score", "modern-pop", "licensed music",
    )):
        return False
    if any(k in iid for k in _AUDIT_OBSERVABLE_ID_SUBSTRINGS):
        return True
    if iid in ("S-01", "S-02", "S-1", "F-10", "N-01", "M-03", "M-04", "M-05", "P4-01", "P4-02", "P4-03", "P4-04"):
        return any(
            k in c
            for k in (
                "no second narrator", "no second-narrator", "no narrator", "voice-over", "narration",
                "original song", "source recording", "replaced", "mid-phrase", "mid-bar",
                "standing-eight", "archival voice", "thesis", "distinct sections", "clean fade",
                "phrase boundary", "hook",
            )
        )
    return False


def item_needs(task_id: str, item: dict[str, Any], needs_map: dict[tuple[str, str], str]) -> str:
    kind = (item.get("judge") or "").strip().lower()
    if kind.startswith("gemini"):
        key = (task_id, str(item["id"]))
        if key not in needs_map:
            raise KeyError(f"Missing audio-item classification for {key}")
        return needs_map[key]
    return "pictures"


def item_effective_needs(
    task_id: str,
    item: dict[str, Any],
    needs_map: dict[tuple[str, str], str],
    *,
    use_craft_audit: bool = False,
) -> str:
    base = item_needs(task_id, item, needs_map)
    if base == "ears" and use_craft_audit and is_audit_observable_ears(str(item.get("id") or ""), str(item.get("criterion") or "")):
        return "audit"
    return base


def evidence_key_for_item(item: dict[str, Any]) -> str:
    kind = (item.get("judge") or "").strip().lower()
    if kind in ("gemini-video", "gemini-av"):
        return "2"
    if kind == "gemini-audio":
        return "sound"
    return {1: "1", 2: "2", 3: "3", 4: "1"}[int(item["pillar"])]


def parse_json_object(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def build_group_prompt(task_id: str, items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(items):
        heard = (item.get("judge") or "").strip().lower().startswith("gemini")
        essential = is_narrative_essential(task_id, item)
        fault = int(item["weight"]) < 0 and not essential
        entry = f"{idx}. ({item['weight']}pt) {item['criterion']}"
        if heard and item.get("check"):
            entry += f"\n   How to judge: {item['check']}"
        if fault:
            entry += "\n   This item describes a FAULT. pass=true only if the fault is really present."
        if heard:
            entry += "\n   LISTENING ITEM"
        lines.append(entry)
    return (
        "\n# Grade these rubric items\n\n"
        "Judge each one on its own, as if it were the only one. "
        "Some items say that something is absent. If it is absent, the item passes.\n\n"
        + "\n".join(lines)
        + NO_EARS_NOTE
        + 'Return exactly one JSON object with every item number: {"0": {"pass": true|false|null, "why": "<one sentence>"}, ...}'
    )


class RateLimitedKimiClient:
    """Thread-safe paced client for the shared Kimi K3.1 dogfood key."""

    def __init__(
        self,
        *,
        api_key: str = "",
        proxy_url: str = "",
        rpm: float = DEFAULT_RPM,
        endpoint: str = KIMI_ENDPOINT,
        model: str = KIMI_MODEL,
        max_attempts: int = 6,
    ) -> None:
        self.api_key = api_key.strip()
        self.proxy_url = proxy_url.strip().rstrip("/")
        self.rpm = max(1.0, float(rpm))
        self.endpoint = endpoint
        self.model = model
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self._next_start = 0.0

    def _pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_start - now
            self._next_start = max(self._next_start, now) + 60.0 / self.rpm
        if wait > 0:
            time.sleep(wait)

    def complete(
        self,
        *,
        content: list[dict[str, Any]],
        system: str = GROUP_SYSTEM_PROMPT,
        max_tokens: int = 8000,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning_effort": "low",
        }
        if self.proxy_url:
            return self._call_proxy(payload, timeout=timeout)
        return self._call_direct(payload, timeout=timeout)

    def _call_proxy(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        raw = json.dumps(payload).encode("utf-8")
        last_err = ""
        for attempt in range(self.max_attempts):
            try:
                req = urllib.request.Request(
                    f"{self.proxy_url}/v1/chat/completions",
                    data=raw,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise KimiJudgeInfraError(f"Kimi proxy non-retryable error: {last_err}") from exc
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(60.0, 5.0 * (2**attempt)))
        raise KimiJudgeInfraError(f"Kimi proxy failed after {self.max_attempts} attempts: {last_err}")

    def _call_direct(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        if not self.api_key:
            raise KimiJudgeInfraError("Missing Kimi API key")
        raw = json.dumps(payload).encode("utf-8")
        errors: list[str] = []
        for attempt in range(self.max_attempts):
            self._pace()
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(
                    self.endpoint,
                    data=raw,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    reply = json.loads(resp.read().decode("utf-8"))
                choice = (reply.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or ""
                if not text.strip():
                    errors.append("empty completion content")
                else:
                    return {
                        "text": text,
                        "seconds": round(time.monotonic() - t0, 2),
                        "errors": errors,
                        "usage": reply.get("usage") or {},
                    }
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                errors.append(f"HTTP {exc.code}: {detail}")
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise KimiJudgeInfraError(f"Kimi non-retryable error: HTTP {exc.code}: {detail}") from exc
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}"[:200])
            time.sleep(min(60.0, 5.0 * (2**attempt)))
        raise KimiJudgeInfraError(f"Kimi failed after {self.max_attempts} attempts: {errors[-3:]}")


def _extract_verdict(entry: Any) -> tuple[bool | None | str, str]:
    if not isinstance(entry, dict) or "pass" not in entry:
        return "missing", ""
    val = entry["pass"]
    if val is None or isinstance(val, bool):
        return val, str(entry.get("why") or "")
    return "missing", str(entry.get("why") or "")


def compute_repurpose_score(
    task_id: str,
    rubric_items: list[dict[str, Any]],
    p0_items: dict[str, dict[str, Any]],
    kimi_verdicts: dict[str, dict[str, Any]],
    needs_map: dict[tuple[str, str], str],
    *,
    craft_audit: dict[str, Any] | None = None,
    hardened: bool | None = None,
) -> dict[str, Any]:
    """Combine Pillar 0 checks, Kimi verdicts, restored audio-audit items, and programmatic craft gates."""
    use_hardened = bool(craft_audit is not None) if hardened is None else bool(hardened)
    p0_gained = p0_ceiling = p0_minor = 0
    kimi_gained = kimi_ceiling = kimi_minor = 0
    serious_faults: list[dict[str, Any]] = []
    skipped_ears = 0
    restored_ears = 0
    cannot_tell = 0

    all_items = list(rubric_items)
    if use_hardened:
        existing_ids = {str(it["id"]) for it in all_items}
        for citem in UNIVERSAL_CRAFT_ITEMS:
            if citem["id"] not in existing_ids:
                all_items.append(citem)

    for item in all_items:
        iid = str(item["id"])
        weight = int(item["weight"])
        pillar = int(item["pillar"])

        if pillar == 0:
            res = p0_items.get(iid)
            if res is None:
                raise KimiJudgeInfraError(f"Missing Pillar 0 result for {task_id}/{iid}")
            passed = bool(res["pass"])
            if weight > 0:
                p0_ceiling += weight
                if passed:
                    p0_gained += weight
            elif weight > -15:
                p0_minor += int(res.get("score", 0))
            else:
                if int(res.get("score", 0)) < 0:
                    serious_faults.append({"id": iid, "weight": weight, "pillar": 0, "why": res.get("why", "")})
            continue

        needs = item_effective_needs(task_id, item, needs_map, use_craft_audit=use_hardened)
        if needs == "ears":
            skipped_ears += 1
            continue
        if needs == "audit":
            restored_ears += 1

        row = kimi_verdicts.get(iid)
        if row is None or row.get("verdict") == "missing":
            raise KimiJudgeInfraError(f"Missing Kimi verdict for {task_id}/{iid}")
        verdict = row["verdict"]
        if verdict is None:
            cannot_tell += 1

        essential = is_narrative_essential(task_id, item)
        if weight > 0:
            kimi_ceiling += weight
            if verdict is True:
                kimi_gained += weight
        elif weight > -15:
            fired = (verdict is False) if essential else (verdict is True)
            if fired:
                kimi_minor += weight
        else:
            fired = (verdict is False) if essential else (verdict is True)
            if fired:
                serious_faults.append(
                    {
                        "id": iid,
                        "weight": weight,
                        "pillar": pillar,
                        "narrative_essential": essential,
                        "why": row.get("why", ""),
                    }
                )

    ceiling = p0_ceiling + kimi_ceiling
    raw_points = max(0.0, float(p0_gained + kimi_gained + p0_minor + kimi_minor))
    base_fraction = (raw_points / ceiling) if ceiling > 0 else 0.0
    penalty_factor = 0.5 ** len(serious_faults)
    rubric_reward = max(0.0, min(1.0, base_fraction * penalty_factor))
    gate_multiplier = float(craft_audit.get("gate_multiplier", 1.0)) if (use_hardened and craft_audit) else 1.0
    reward = max(0.0, min(1.0, rubric_reward * gate_multiplier))
    return {
        "reward": reward,
        "rubric_reward": round(rubric_reward, 6),
        "gate_multiplier": round(gate_multiplier, 4),
        "gates": dict(craft_audit.get("gates") or {}) if (use_hardened and craft_audit) else {},
        "craft_flags": list(craft_audit.get("flags") or []) if (use_hardened and craft_audit) else [],
        "hardened": use_hardened,
        "base_fraction": round(base_fraction, 6),
        "penalty_factor": penalty_factor,
        "raw_points": raw_points,
        "ceiling": ceiling,
        "p0_gained": p0_gained,
        "p0_ceiling": p0_ceiling,
        "p0_minor": p0_minor,
        "kimi_gained": kimi_gained,
        "kimi_ceiling": kimi_ceiling,
        "kimi_minor": kimi_minor,
        "serious_fault_count": len(serious_faults),
        "serious_faults": serious_faults,
        "skipped_ears": skipped_ears,
        "restored_ears": restored_ears,
        "cannot_tell": cannot_tell,
    }


def grade_repurpose_from_prep(
    *,
    task_id: str,
    rubric: dict[str, Any],
    prep: dict[str, Any],
    client: RateLimitedKimiClient,
    needs_map: dict[tuple[str, str], str] | None = None,
    hardened: bool | None = None,
) -> dict[str, Any]:
    """Grade one Repurpose edit using offline Pillar 0 + craft audit + evidence prep and grouped Kimi K3.1 calls."""
    needs = needs_map if needs_map is not None else load_audio_item_needs()
    craft_audit = prep.get("craft_audit")
    use_hardened = bool(craft_audit is not None) if hardened is None else bool(hardened)
    rubric_items: list[dict[str, Any]] = list(rubric["items"])
    evidence_sets: dict[str, list[dict[str, Any]]] = prep["evidence"]

    items_to_grade = list(rubric_items)
    if use_hardened:
        existing_ids = {str(it["id"]) for it in items_to_grade}
        for citem in UNIVERSAL_CRAFT_ITEMS:
            if citem["id"] not in existing_ids:
                items_to_grade.append(citem)

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items_to_grade:
        if int(item["pillar"]) == 0:
            continue
        if item_effective_needs(task_id, item, needs, use_craft_audit=use_hardened) == "ears":
            continue
        groups.setdefault(evidence_key_for_item(item), []).append(item)

    verdicts: dict[str, dict[str, Any]] = {}
    request_stats: list[dict[str, Any]] = []

    for ev_key, items in groups.items():
        if ev_key not in evidence_sets:
            raise KimiJudgeInfraError(f"Missing evidence set {ev_key!r} for {task_id}")
        prompt = build_group_prompt(task_id, items)
        reply = client.complete(content=evidence_sets[ev_key] + [{"type": "text", "text": prompt}])
        parsed = parse_json_object(reply["text"]) or {}
        request_stats.append(
            {
                "group": ev_key,
                "items": len(items),
                "seconds": reply.get("seconds"),
                "retries": len(reply.get("errors") or []),
                "usage": reply.get("usage") or {},
            }
        )
        missing: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            val, why = _extract_verdict(parsed.get(str(idx)))
            if val == "missing":
                missing.append(item)
            else:
                verdicts[str(item["id"])] = {
                    "verdict": val,
                    "why": why,
                    "pillar": int(item["pillar"]),
                    "weight": int(item["weight"]),
                    "group": ev_key,
                }
        for item in missing:
            recovered = False
            for _ in range(2):
                sub_prompt = build_group_prompt(task_id, [item])
                sub_reply = client.complete(content=evidence_sets[ev_key] + [{"type": "text", "text": sub_prompt}])
                sub_parsed = parse_json_object(sub_reply["text"]) or {}
                request_stats.append(
                    {
                        "group": f"{ev_key}:retry:{item['id']}",
                        "items": 1,
                        "seconds": sub_reply.get("seconds"),
                        "retries": len(sub_reply.get("errors") or []),
                        "usage": sub_reply.get("usage") or {},
                    }
                )
                val, why = _extract_verdict(sub_parsed.get("0"))
                if val != "missing":
                    verdicts[str(item["id"])] = {
                        "verdict": val,
                        "why": why,
                        "pillar": int(item["pillar"]),
                        "weight": int(item["weight"]),
                        "group": ev_key,
                    }
                    recovered = True
                    break
            if not recovered:
                raise KimiJudgeInfraError(f"Kimi omitted verdict for {task_id}/{item['id']} after retry")

    scored = compute_repurpose_score(
        task_id,
        rubric_items,
        prep["p0"]["items"],
        verdicts,
        needs,
        craft_audit=craft_audit,
        hardened=use_hardened,
    )
    out = {
        **scored,
        "p0_items": prep["p0"]["items"],
        "kimi_verdicts": verdicts,
        "kimi_requests": request_stats,
        "model": client.model,
    }
    if use_hardened and craft_audit is not None:
        out["craft_audit_summary"] = {
            "metrics": craft_audit.get("metrics"),
            "speech_summary": craft_audit.get("speech_summary"),
            "edl": craft_audit.get("edl"),
            "gates": craft_audit.get("gates"),
            "gate_multiplier": craft_audit.get("gate_multiplier"),
            "flags": craft_audit.get("flags"),
        }
    return out


def make_proxy_handler(client: RateLimitedKimiClient):
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": client.model, "rpm": client.rpm})
                return
            if self.path == "/probe":
                try:
                    probe = client.complete(
                        content=[{"type": "text", "text": "Reply with ok."}],
                        system="Health check.",
                        max_tokens=16,
                        timeout=60.0,
                    )
                    self._send_json(200, {"status": "ok", "seconds": probe.get("seconds")})
                except Exception as exc:
                    self._send_json(502, {"status": "error", "error": str(exc)[:300]})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return
            try:
                result = client._call_direct(payload, timeout=300.0)
            except KimiJudgeInfraError as exc:
                self._send_json(502, {"error": str(exc)})
                return
            except Exception as exc:
                logger.exception("Kimi proxy error")
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._send_json(200, result)

    return _Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    srv = sub.add_parser("serve", help="Run the host-side rate-limited Kimi K3.1 proxy.")
    srv.add_argument("--host", default="10.220.71.10")
    srv.add_argument("--port", type=int, default=26410)
    srv.add_argument("--key-file", type=Path, required=True)
    srv.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    api_key = args.key_file.read_text(encoding="utf-8").strip()
    client = RateLimitedKimiClient(api_key=api_key, rpm=args.rpm)
    server = ThreadingHTTPServer((args.host, args.port), make_proxy_handler(client))
    logger.info("Kimi K3.1 proxy (rpm=%.1f, model=%s) listening on %s:%d", client.rpm, client.model, args.host, args.port)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
