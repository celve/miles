import hashlib
import json
import shutil
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from . import EXAMPLE_DIR

SCRIPT = EXAMPLE_DIR / "wildawm_restore_webharbor.sh"
DB_FILES = {"amazon": "amazon_store.db", "arxiv": "arxiv.db"}

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "curl", "sha256sum")), reason="needs bash, curl and sha256sum"
)


def _make_db(path, papers):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE papers (id INTEGER PRIMARY KEY, title TEXT, author_affiliations_json TEXT)")
    db.executemany("INSERT INTO papers VALUES (?, ?, ?)", papers)
    db.commit()
    db.close()


def _sql(statement):
    def startup(path):
        db = sqlite3.connect(path)
        db.execute(statement)
        db.commit()
        db.close()
        return 200

    return startup


_backfill = _sql("UPDATE papers SET author_affiliations_json = '[\"MIT\"]' WHERE author_affiliations_json = '[]'")
_retitle = _sql("UPDATE papers SET title = 'Another paper'")
_misderive = _sql("UPDATE papers SET author_affiliations_json = 'not json' WHERE author_affiliations_json = '[]'")
_grow = _sql("INSERT INTO papers (title, author_affiliations_json) VALUES ('New', '[]')")


def _serves(path):
    return 200


def _replace_with_own_seed(path):
    path.unlink()
    _make_db(path, [(1, "Own", "[]")])
    return 200


def _never_ready(path):
    return 503


def _rewrites_but_never_ready(path):
    _backfill(path)
    return 503


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _restore(tmp_path, startups):
    """Run the restore against a fake WebHarbor whose /restart/<site> applies ``startups[site]`` to the served DB
    and answers with the status it returns; the settled table pins what ``_backfill`` makes of the arxiv seed."""
    root, world = tmp_path / "websyn", tmp_path / "world"
    (world / "webharbor").mkdir(parents=True)
    for site in startups:
        _make_db(world / "webharbor" / DB_FILES[site], [(1, "A", '["CMU"]'), (2, "B", "[]"), (3, "C", "[]")])
    settled = tmp_path / "settled.db"
    _make_db(settled, [(1, "A", '["CMU"]'), (2, "B", "[]"), (3, "C", "[]")])
    seed_sha = _sha(settled)
    _backfill(settled)
    sites_json = tmp_path / "sites.json"
    sites_json.write_text(json.dumps({"sites": [{"id": site} for site in startups]}))

    class Control(BaseHTTPRequestHandler):
        def do_POST(self):
            site = self.path.removeprefix("/restart/")
            self.send_response(startups[site](root / site / "instance" / DB_FILES[site]))
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Control)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "WILDAWM_WORLD_DIR": str(world),
            "WILDAWM_WEBHARBOR_ROOT": str(root),
            "WILDAWM_WEBHARBOR_SITES": str(sites_json),
            "WILDAWM_CONTROL_URL": f"http://127.0.0.1:{server.server_port}",
            "WILDAWM_RESTORE_SETTLE_SEC": "0",
            "WILDAWM_RESTORE_SETTLED": f"arxiv {seed_sha} {_sha(settled)}",
        }
        result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
    return result, root, world


def test_a_site_whose_app_fills_derived_fields_on_start_is_restored_with_the_world_copy_matching(tmp_path):
    result, root, world = _restore(tmp_path, {"amazon": _serves, "arxiv": _backfill})

    assert result.returncode == 0, result.stderr
    assert "all sites restored and verified" in result.stdout
    served = root / "arxiv" / "instance" / "arxiv.db"
    assert (world / "webharbor" / "arxiv.db").read_bytes() == served.read_bytes()
    rows = sqlite3.connect(served).execute("SELECT author_affiliations_json FROM papers ORDER BY id").fetchall()
    assert rows == [('["CMU"]',), ('["MIT"]',), ('["MIT"]',)]


@pytest.mark.parametrize(
    "startup",
    [_replace_with_own_seed, _grow, _retitle, _misderive, _never_ready, _rewrites_but_never_ready],
    ids=[
        "serves-another-db",
        "never-settles",
        "stable-wrong-content",
        "wrong-derived-value",
        "never-ready",
        "rewrites-but-never-ready",
    ],
)
def test_a_site_that_does_not_serve_the_seed_still_fails_the_restore(tmp_path, startup):
    result, _, world = _restore(tmp_path, {"arxiv": startup})

    assert result.returncode == 1
    assert "FATAL: arxiv never served the world seed bytes" in result.stderr
    rows = sqlite3.connect(world / "webharbor" / "arxiv.db").execute("SELECT * FROM papers ORDER BY id").fetchall()
    assert rows == [(1, "A", '["CMU"]'), (2, "B", "[]"), (3, "C", "[]")]
