"""The run evidence WebHarbor's verifiers read, written as its OpenCode capture writes it.

``tests/build_trajectory.py`` turns ``/logs/agent`` into the trajectory a verifier judges. Of the captures it reads, only
the ATIF ``trajectory.json`` carries each page's text, which verifiers on 27 sites need. Every agent action becomes two ATIF
steps: the action, at the page it was made on, and a snapshot of the page it led to. Verifiers read a click that left a page
from such a pair, and a page's text from the snapshot. A few also ask which control was used, so typing carries the
selector of the field it went into and a click that of the link or button under it, with its label, as they were on the page
before the action.
"""

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

TOOLS = {
    "click": "browser_click",
    "drag": "browser_drag",
    "scroll": "browser_scroll",
    "type": "browser_type",
    "key": "browser_press",
    "wait": "browser_wait",
}
MAX_TEXT_CHARS = 200_000


class Evidence:
    def __init__(self, agent_dir: Path, access_log: Path, start_url: str):
        self.agent_dir, self.access_log, self.start_url = agent_dir, access_log, start_url
        self.steps: list[dict] = []
        self.shots: list[dict] = []

    def record(self, name: str | None, args: dict, *, tab: dict, png: bytes, now: float) -> None:
        """One observation: the action before it (None for the first, the start page), the tab shown, the screenshot."""
        page = self.steps[-1]["tab"] if self.steps else {}
        tool = TOOLS[name] if name else None
        file = f"step_{len(self.shots):03d}.png"
        (self.agent_dir / "screenshots").mkdir(parents=True, exist_ok=True)
        (self.agent_dir / "screenshots" / file).write_bytes(png)
        self.shots.append({"file": file, "ts": now})
        self.steps.append({"tool": tool, "args": {**args, **_control(name, args, page)}, "tab": tab, "ts": now})

    def finish(self, answer: str | None) -> None:
        log = [json.loads(line) for line in self.access_log.read_text().splitlines() if line.strip()]
        steps: list[dict] = []

        def add(tool: str, args: dict, ts: float, observed: dict | None = None) -> None:
            steps.append(_atif(len(steps) + 1, tool, args, ts, observed))

        page_at = 0.0
        for step in self.steps:
            tab, now = step["tab"], step["ts"]
            if step["tool"]:
                add(step["tool"], step["args"], page_at)
            if urlsplit(tab["url"]).netloc != urlsplit(self.start_url).netloc:
                continue
            served = served_at(log, tab["url"], now)
            page_at = served or page_at
            if step["tool"] and served:
                add("browser_snapshot", {}, served, tab)
            else:
                add("browser_navigate", {"url": tab["url"]}, now, tab)
        done = answer is not None
        self._write(
            "trajectory.json",
            {
                "schema_version": "ATIF-v1.2",
                "agent": {"name": "pillar1-x11", "version": "1", "model_name": "pillar1-x11"},
                "steps": steps,
            },
        )
        self._write(
            "termination.json",
            {
                "terminated": True,
                "termination_reason": "agent_done" if done else "max_steps",
                "success_self_report": done,
            },
        )
        (self.agent_dir / "screenshot_manifest.jsonl").write_text("".join(json.dumps(s) + "\n" for s in self.shots))
        (self.agent_dir / "final_answer.txt").write_text(answer or "")

    def _write(self, name: str, body: dict) -> None:
        (self.agent_dir / name).write_text(json.dumps(body, ensure_ascii=False))


def _control(name: str | None, args: dict, page: dict) -> dict:
    if name == "type" and page.get("focus"):
        return {"selector": page["focus"]}
    if name == "click":
        for control in reversed(page.get("controls", [])):
            left, top, right, bottom = control["box"]
            if left <= args["x"] < right and top <= args["y"] < bottom:
                return {"selector": control["selector"], "label": control["label"]}
    return {}


def served_at(log: list[dict], url: str, until: float) -> float | None:
    """When the site last served ``url`` by ``until``, or None when build_trajectory would read another page there.

    build_trajectory gives an ATIF step the URL of the last log line whose time is not after the step's."""
    page = _page(url)
    times = [r["ts"] for r in log if r["ts"] <= until and (r["path"], r["query"]) == page]
    if not times:
        return None
    at = max(times)
    read = next(r for r in reversed(log) if r["ts"] <= at)
    return at if (read["path"], read["query"]) == page else None


def _page(url: str) -> tuple[str, str]:
    parts = urlsplit(url)  # the access log holds WSGI's decoded path and raw query
    return unquote(parts.path) or "/", parts.query


def _atif(n: int, tool: str, args: dict, ts: float, observed: dict | None) -> dict:
    results = []
    if observed:
        # build_trajectory keeps an observation's text only when it holds a Playwright-MCP style [ref=...] marker.
        text = f"- document [ref=e1]:\n{observed['text'][:MAX_TEXT_CHARS]}"
        results = [{"content": f"Page URL: {observed['url']}\nPage Title: {observed['title']}\n{text}"}]
    return {
        "step_id": n,
        "timestamp": repr(ts),
        "source": "agent",
        "message": "",
        "tool_calls": [{"tool_call_id": str(n), "function_name": tool, "arguments": args}],
        "observation": {"results": results},
    }
