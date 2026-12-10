"""Oracle kit for WebHarbor tasks: drive the mirror over HTTP as the agent user and leave what an agent harness leaves.

Uploaded beside a ``webharbor-oracle`` script as ``/solution/wh_oracle.py``. The script runs as the task's agent
user, who reaches only the mirror (``WH_START_URL``) and cannot read its DB, so every write goes through the
site's own pages, whose access log the verifier reads for the URLs. Like WebHarbor's OpenCode harness, the kit
records its actions (pages opened, form values typed, forms sent) as a Harbor ATIF trajectory, and after each
page writes a PNG of the page's text (not a browser capture) with its manifest entry; ``answer`` writes the final
answer and an ``agent_done`` termination record.

    from wh_oracle import Site
    site = Site()
    site.get("/search", q="nature ambience")
    site.submit("/login", {"email": "alice@example.com", "password": "pw"})
    site.answer("Mountain Stream in Late Summer.mp3, uploaded by Atlas Media Lab")
"""

import html.parser
import http.cookiejar
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

AGENT_DIR = Path(os.environ.get("WH_AGENT_DIR", "/logs/agent"))


class _Page(html.parser.HTMLParser):
    """The page's title, visible text and forms (action, method, fields with their default values)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.text, self.forms = "", [], []
        self._skip, self._in_title = 0, False
        self._textarea: str | None = None
        self._select: dict | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "form":
            self.forms.append(
                {"action": a.get("action") or "", "method": (a.get("method") or "get").lower(), "fields": {}}
            )
        elif tag == "textarea" and self.forms and a.get("name"):
            self._textarea = a["name"]
            self.forms[-1]["fields"].setdefault(a["name"], "")
        elif tag == "select" and self.forms and a.get("name"):
            # A multiple or listbox select starts with nothing chosen; a drop-down with its first option.
            listbox = "multiple" in a or int(a.get("size") or 1) > 1
            self._select = {"name": a["name"], "listbox": listbox, "first": None, "chosen": [], "option": None}
        elif tag == "option" and self._select is not None:
            self._select["option"] = {
                "value": a.get("value"),
                "text": "",
                "selected": "selected" in a,
                "disabled": "disabled" in a,
            }
        elif tag == "input" and self.forms and a.get("name"):
            if a.get("type") in ("checkbox", "radio") and "checked" not in a:
                return
            self.forms[-1]["fields"].setdefault(a["name"], a.get("value") or "")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "textarea":
            self._textarea = None
        elif tag == "option" and self._select is not None:
            self._close_option()
        elif tag == "select" and self._select is not None:
            self._close_option()
            chosen, first = self._select["chosen"], self._select["first"]
            if self._select["listbox"]:
                value = chosen
            else:
                value = chosen[-1] if chosen else (first or "")
            self.forms[-1]["fields"].setdefault(self._select["name"], value)
            self._select = None

    def _close_option(self):
        option, self._select["option"] = self._select["option"], None
        if option is None:
            return
        value = option["value"] if option["value"] is not None else option["text"].strip()
        if self._select["first"] is None and not option["disabled"]:
            self._select["first"] = value
        if option["selected"]:
            self._select["chosen"].append(value)

    def handle_data(self, data):
        if self._textarea is not None:
            self.forms[-1]["fields"][self._textarea] += data
        if self._select is not None and self._select["option"] is not None:
            self._select["option"]["text"] += data
        if self._in_title:
            self.title += data
        elif not self._skip and data.strip():
            self.text.append(data.strip())


class Site:
    def __init__(self, start_url: str | None = None):
        self.start = (start_url or os.environ["WH_START_URL"]).rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.page: _Page | None = None
        self.html = ""
        self.url = self.start + "/"
        self.shots = 0
        self.steps: list[dict] = []
        (AGENT_DIR / "screenshots").mkdir(parents=True, exist_ok=True)

    def get(self, path: str = "/", **params) -> str:
        """Open a page (``params`` become the query string); return its visible text."""
        query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
        url = self._abs(path) + query
        self._step("browser_navigate", {"url": url})
        return self._open(urllib.request.Request(url))

    def post(self, path: str, data: dict) -> str:
        self._step("browser_click", {"element": f"submit {path}"})
        return self._send(path, data)

    def _send(self, path: str, data: dict) -> str:
        body = urllib.parse.urlencode(data, doseq=True).encode()
        text = self._open(urllib.request.Request(self._abs(path), data=body, method="POST"))
        self._step("browser_snapshot", {})
        return text

    def submit(self, path: str, values: dict, *, form: int | None = None) -> str:
        """Open ``path``, fill the form holding every key of ``values`` (or form number ``form``) and send it."""
        self.get(path)
        forms = self.page.forms
        chosen = forms[form] if form is not None else next((f for f in forms if set(values) <= set(f["fields"])), None)
        if chosen is None:
            raise ValueError(
                f"no form on {path} has the fields {sorted(values)}; forms: {[sorted(f['fields']) for f in forms]}"
            )
        for name, value in values.items():
            self._step("browser_type", {"element": name, "text": str(value)})
        self._step("browser_click", {"element": "submit"})
        fields = {**chosen["fields"], **values}
        action = urllib.parse.urljoin(self.url, chosen["action"] or self.url)
        if chosen["method"] == "post":
            return self._send(action, fields)
        text = self._open(urllib.request.Request(action + "?" + urllib.parse.urlencode(fields, doseq=True)))
        self._step("browser_snapshot", {})
        return text

    def answer(self, text: str) -> None:
        """Finish as an agent does: the final answer and an ``agent_done`` termination record."""
        (AGENT_DIR / "final_answer.txt").write_text(text)
        (AGENT_DIR / "termination.json").write_text(
            json.dumps({"terminated": True, "termination_reason": "agent_done", "success_self_report": True})
        )
        trajectory = {
            "schema_version": "ATIF-v1.2",
            "agent": {"name": "wh_oracle", "version": "1"},
            "steps": self.steps,
        }
        (AGENT_DIR / "trajectory.json").write_text(json.dumps(trajectory))

    def _step(self, tool: str, arguments: dict) -> None:
        """One action, timed so the verifier pairs it with the access-log record of the page it acted on."""
        title = self.page.title.strip() if self.page else ""
        self.steps.append(
            {
                "step_id": len(self.steps) + 1,
                "timestamp": repr(time.time()),
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": str(len(self.steps)), "function_name": tool, "arguments": arguments}],
                "observation": {"results": [{"content": f"Page URL: {self.url}\nPage Title: {title}"}]},
            }
        )

    def _abs(self, path: str) -> str:
        return path if path.startswith("http") else self.start + "/" + path.lstrip("/")

    def _open(self, request: urllib.request.Request) -> str:
        with self.opener.open(request, timeout=60) as resp:
            self.url = resp.geturl()
            body = resp.read().decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
        self.html = body
        self.page = _Page()
        self.page.feed(body)
        text = "\n".join(self.page.text)
        self._screenshot(text)
        if self.steps:  # what the last action showed, in the page-snapshot form WebHarbor's trajectory builder reads
            lines = "\n".join(f"- text [ref=e{i}]: {line}" for i, line in enumerate(text.splitlines()))
            content = f"Page URL: {self.url}\nPage Title: {self.page.title.strip()}\n{lines}"
            self.steps[-1]["observation"] = {"results": [{"content": content}]}
        return text

    def _screenshot(self, text: str) -> None:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (1280, 800), "white")
        draw = ImageDraw.Draw(image)
        lines = [self.url, self.page.title.strip(), ""] + [line[:160] for line in text.splitlines()[:45]]
        for i, line in enumerate(lines):
            draw.text((12, 10 + 17 * i), line, fill="black")
        name = f"step_{self.shots:03d}.png"
        image.save(AGENT_DIR / "screenshots" / name)
        with (AGENT_DIR / "screenshot_manifest.jsonl").open("a") as f:
            f.write(json.dumps({"ts": time.time(), "file": name, "url": self.url}) + "\n")
        self.shots += 1
