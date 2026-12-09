"""Oracle kit for WebHarbor tasks: drive the mirror over HTTP as the agent user and leave what an agent harness leaves.

Uploaded beside a ``webharbor-oracle`` script as ``/solution/wh_oracle.py``. The script runs as the task's agent
user, who reaches only the mirror (``WH_START_URL``) and cannot read its DB, so every write goes through the
site's own pages. The site logs each request in its access log, from which the verifier rebuilds the trajectory.
After each page the kit writes a PNG of the page's text (not a browser capture) and its manifest entry, and
``answer`` writes the final answer and an ``agent_done`` termination record, as WebHarbor's harnesses do.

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

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "form":
            self.forms.append({"action": a.get("action") or "", "method": (a.get("method") or "get").lower(), "fields": {}})
        elif tag in ("input", "textarea", "select") and self.forms and a.get("name"):
            if a.get("type") in ("checkbox", "radio") and "checked" not in a:
                return
            self.forms[-1]["fields"].setdefault(a["name"], a.get("value") or "")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip and data.strip():
            self.text.append(data.strip())


class Site:
    def __init__(self, start_url: str | None = None):
        self.start = (start_url or os.environ["WH_START_URL"]).rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.page: _Page | None = None
        self.url = self.start + "/"
        self.shots = 0
        (AGENT_DIR / "screenshots").mkdir(parents=True, exist_ok=True)

    def get(self, path: str = "/", **params) -> str:
        """Open a page (``params`` become the query string); return its visible text."""
        query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
        return self._open(urllib.request.Request(self._abs(path) + query))

    def post(self, path: str, data: dict) -> str:
        body = urllib.parse.urlencode(data, doseq=True).encode()
        return self._open(urllib.request.Request(self._abs(path), data=body, method="POST"))

    def submit(self, path: str, values: dict, *, form: int | None = None) -> str:
        """Open ``path``, fill the form holding every key of ``values`` (or form number ``form``) and send it."""
        self.get(path)
        forms = self.page.forms
        chosen = forms[form] if form is not None else next((f for f in forms if set(values) <= set(f["fields"])), None)
        if chosen is None:
            raise ValueError(f"no form on {path} has the fields {sorted(values)}; forms: {[sorted(f['fields']) for f in forms]}")
        fields = {**chosen["fields"], **values}
        action = urllib.parse.urljoin(self.url, chosen["action"] or self.url)
        if chosen["method"] == "post":
            return self.post(action, fields)
        return self._open(urllib.request.Request(action + "?" + urllib.parse.urlencode(fields, doseq=True)))

    def answer(self, text: str) -> None:
        """Finish as an agent does: the final answer and an ``agent_done`` termination record."""
        (AGENT_DIR / "final_answer.txt").write_text(text)
        (AGENT_DIR / "termination.json").write_text(
            json.dumps({"terminated": True, "termination_reason": "agent_done", "success_self_report": True})
        )

    def _abs(self, path: str) -> str:
        return path if path.startswith("http") else self.start + "/" + path.lstrip("/")

    def _open(self, request: urllib.request.Request) -> str:
        with self.opener.open(request, timeout=60) as resp:
            self.url = resp.geturl()
            body = resp.read().decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
        self.page = _Page()
        self.page.feed(body)
        text = "\n".join(self.page.text)
        self._screenshot(text)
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
