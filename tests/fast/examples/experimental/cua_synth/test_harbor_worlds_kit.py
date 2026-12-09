"""The WebHarbor kits: the oracle kit drives a local site and leaves a harness's evidence; the verifier kit judges a run."""

import http.server
import importlib.util
import json
import sqlite3
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path

import pytest

from examples.experimental.cua_synth.adapters.harbor_worlds import WEBHARBOR_ORACLE_KIT, classify

from .harbor_fixtures import WH_TEST_SH

KIT = WEBHARBOR_ORACLE_KIT.parent


class _Shop(http.server.BaseHTTPRequestHandler):
    log: list[str] = []

    def do_GET(self):
        self.log.append(f"GET {self.path} {self.headers.get('Cookie') or ''}")
        if self.path.startswith("/login"):
            body = '<form action="/login" method="post"><input type="hidden" name="csrf" value="tok"><input name="email"><input name="password"></form>'
        else:
            body = "<title>Shop</title><script>var x;</script><p>Blue Kettle 2L</p>"
        self._send(body)

    def do_POST(self):
        data = urllib.parse.parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        self.log.append(f"POST {self.path} {sorted((k, v[0]) for k, v in data.items())}")
        self.send_response(302)
        self.send_header("Location", "/account")
        self.send_header("Set-Cookie", "session=s1")
        self.end_headers()

    def _send(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def shop():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Shop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Shop.log = []
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


def _kit(name, monkeypatch, agent_dir):
    monkeypatch.setenv("WH_AGENT_DIR", str(agent_dir))
    spec = importlib.util.spec_from_file_location(f"kit_{name}", KIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_oracle_kit_logs_in_through_the_form_and_finishes_like_a_harness(shop, tmp_path, monkeypatch):
    kit = _kit("wh_oracle", monkeypatch, tmp_path)
    site = kit.Site(shop)
    assert site.get("/item", q="kettle") == "Blue Kettle 2L"
    site.submit("/login", {"email": "a@b.c", "password": "pw"})
    site.get("/")
    site.answer("Blue Kettle 2L")
    assert _Shop.log[2] == "POST /login [('csrf', 'tok'), ('email', 'a@b.c'), ('password', 'pw')]"
    assert _Shop.log[-1].endswith("session=s1")
    manifest = [json.loads(line) for line in (tmp_path / "screenshot_manifest.jsonl").read_text().splitlines()]
    assert [m["file"] for m in manifest] == [f"step_{i:03d}.png" for i in range(4)]
    assert (tmp_path / "screenshots/step_000.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (tmp_path / "final_answer.txt").read_text() == "Blue Kettle 2L"
    assert json.loads((tmp_path / "termination.json").read_text())["termination_reason"] == "agent_done"
    calls = [s["tool_calls"][0] for s in json.loads((tmp_path / "trajectory.json").read_text())["steps"]]
    assert [c["function_name"] for c in calls] == [
        "browser_navigate",
        "browser_navigate",
        "browser_type",
        "browser_type",
        "browser_click",
        "browser_snapshot",
        "browser_navigate",
    ]
    assert calls[2]["arguments"] == {"element": "email", "text": "a@b.c"}
    with pytest.raises(ValueError, match="no form"):
        site.submit("/login", {"username": "x"})


def _run_dir(root: Path, *, answer: str, added: bool) -> Path:
    run = root / "run"
    run.mkdir()
    steps = [{"url": "http://localhost:40100/search?q=kettle"}, {"url": "http://localhost:40100/item/7/"}]
    (run / "trajectory.json").write_text(
        json.dumps(
            {
                "task_id": "shop--0",
                "steps": steps,
                "final_answer": answer,
                "terminated": True,
                "termination_reason": "agent_done",
            }
        )
    )
    for name, rows in (("initial.db", [(1, "Blue")]), ("after.db", [(1, "Blue")] + ([(2, "Red")] if added else []))):
        conn = sqlite3.connect(run / name)
        conn.execute("CREATE TABLE cart (id INTEGER PRIMARY KEY, item TEXT)")
        conn.execute("CREATE TABLE users (email TEXT)")
        conn.executemany("INSERT INTO cart VALUES (?, ?)", rows)
        conn.commit()
        conn.close()
    return run


VERIFIER = """from wh_verify import guard
def main(run):
    run.check("searched", "kettle" in run.query_values("/search", "q"))
    run.check("opened_item", run.visited("/item/7"))
    run.check("answer", run.answer_has("Blue Kettle", ("2L", "2 litre")))
    run.check("added_red", [r["item"] for r in run.added_rows("cart")] == ["Red"])
    run.check("users_unchanged", run.unchanged("users") and not run.changed_rows("cart"))
    {crash}
guard(main)
"""


@pytest.mark.parametrize(
    ("answer", "added", "crash", "verdict"),
    [
        ("It is the Blue Kettle, 2L.", True, "", {"pass": True}),
        ("It is the Blue Kettle, 3L.", True, "", {"pass": False}),
        ("It is the Blue Kettle, 2L.", False, "", {"pass": False}),
        ("It is the Blue Kettle, 2L.", True, "run.query('SELECT * FROM nope')", {"pass": False, "infra_error": True}),
    ],
)
def test_verifier_kit_judges_a_run_dir_as_test_sh_runs_it(tmp_path, answer, added, crash, verdict):
    run = _run_dir(tmp_path, answer=answer, added=added)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "wh_verify.py").write_text((KIT / "wh_verify.py").read_text())
    (tests / "verify_0.py").write_text(VERIFIER.format(crash=crash))
    out = subprocess.run(
        [sys.executable, "verify_0.py", "--run_dir", str(run)], cwd=tests, capture_output=True, text=True, timeout=60
    )
    result = json.loads(out.stdout)
    assert {k: result.get(k) for k in verdict} == verdict
    assert out.returncode == (0 if verdict["pass"] else 1)


WRAPPED = {
    "fails_a_check": VERIFIER.format(crash=""),
    "raises_in_main": VERIFIER.format(crash="run.query('SELECT * FROM nope')"),
    "dies_before_printing": "import sys\nsys.exit('boom')\n",
    "hangs": "import time\ntime.sleep(30)\n",
}


@pytest.mark.parametrize(
    ("verifier", "drop", "expect"),
    [
        ("fails_a_check", None, "score 0"),
        ("raises_in_main", None, "error: verifier_error"),
        ("dies_before_printing", None, "error: verifier printed no verdict"),
        ("hangs", None, "error: verifier timed out"),
        ("fails_a_check", "after.db", "infra: input_missing"),
    ],
)
def test_wrapper_verdicts_reach_the_gate_as_score_error_or_infra(tmp_path, verifier, drop, expect):
    run = _run_dir(tmp_path, answer="It is the Blue Kettle, 3L.", added=True)
    if drop:
        (run / drop).unlink()
    tests, logs = tmp_path / "tests", tmp_path / "logs"
    tests.mkdir(), logs.mkdir()
    (tests / "wh_verify.py").write_text((KIT / "wh_verify.py").read_text())
    (tests / "verify_0.py").write_text(WRAPPED[verifier])
    (tmp_path / "test.sh").write_text(WH_TEST_SH)
    subprocess.run(
        ["bash", str(tmp_path / "test.sh"), str(run), str(logs), "2", str(tests / "verify_0.py")],
        check=True,
        timeout=60,
    )
    rewards = json.loads((logs / "reward.json").read_text())
    out = classify(
        "webharbor", exception_type=None, exception_message="", rewards=rewards, verifier_dir=logs, agent_dir=tmp_path
    )
    if out.infra:
        got = f"infra: {out.infra}"
    elif out.verdict.error:
        got = f"error: {out.verdict.error}"
    else:
        got = f"score {out.verdict.score:g}"
    assert got.startswith(expect), got
