"""Prepared WildAWM and WebHarbor task dirs in the layout of ChilleD/WildAWM and ChilleD/WebHarbor-Tasks, built small."""

import json
import sqlite3
from pathlib import Path

CONTRACT = "## Completion contract\nFinish every step."
SDK = "# WildAWM verification SDK stand-in\n"
WRAPPER = "# verify_wrapper stand-in\n"
WILDAWM_SOLVE = (
    "#!/bin/bash\nset -euo pipefail\n\npython3 /solution/golden.py \\\n    --workspace /workspace \\\n"
    "    --data-dir /world/data \\\n    --webharbor-dir /world/webharbor \\\n    --baseline-dir /baseline\n\n"
    "bash /opt/wildawm-harbor/restore_webharbor.sh\n"
)
CHECK = """from _verify_sdk import World, Result, parse_common_args
a = parse_common_args(); w = World(a); r = Result("t")
r.check("saved", lambda: w.web_new_rows("google_map", "saved_place", where="place_id = (SELECT id FROM place WHERE name = ?)",
        params=("The Standard Spa Miami Beach",)), "id")
r.check("email", lambda: w.email_sent(to_contains="elena", body_mentions=["March 9"]), "id")
r.finish()
"""
GOLDEN = '''"""Golden."""
import sqlite3
HOTEL = "The Standard Spa Miami Beach"
BODY = "Visit the week of March 9"
open("/workspace/visit_shortlist.txt", "w").write("Vela")
sqlite3.connect("/world/webharbor/gmaps.db").execute("INSERT INTO saved_place VALUES (?)", (HOTEL,))
sqlite3.connect("/world/data/email.db").execute("INSERT INTO messages VALUES (?, ?)", ("elena", BODY))
'''


def wildawm_task(root: Path, name: str, *, persona: str = "abc123-sam-lee", day: int = 3, blob: str = "b1") -> Path:
    d = root / name
    for sub in ("tests", "solution", "environment/runtime"):
        (d / sub).mkdir(parents=True)
    (d / "task.toml").write_text(
        f'schema_version = "1.4"\n\n[task]\nname = "wildawm/{name}"\nversion = "1.0.0"\ndescription = "Upstream"\n\n'
        f'[metadata]\npersona = "{persona}"\nday = {day}\nsites = ["google_map"]\nmcp_domains = ["email"]\n'
        'interface_flow = "cli: rank accounts -> mcp: read the thread -> web: save the hotel -> mcp: email Elena"\n'
        f'world_blob_sha256 = "{blob}"\n\n[environment]\ncpus = 2\n\n[environment.env]\nFAKETIME = "@2027-02-16 10:00:00"\n'
    )
    (d / "instruction.md").write_text(f"Plan the visit for {name}.\n\n{CONTRACT}\n")
    (d / "tests/_verify_sdk.py").write_text(SDK)
    (d / "tests/verify_wrapper.py").write_text(WRAPPER)
    (d / "tests/check.py").write_text(CHECK)
    (d / "tests/test.sh").write_text("#!/bin/bash\npython3 /tests/verify_wrapper.py\n")
    (d / "solution/golden.py").write_text(GOLDEN)
    (d / "solution/solve.sh").write_text(WILDAWM_SOLVE)
    (d / "environment/Dockerfile").write_text("FROM wildawm/runtime\nCOPY world.tar.zst /opt/world.tar.zst\n")
    (d / "environment/world.tar.zst").write_bytes(b"not read by these tests")
    return d


def wildawm_world(root: Path) -> Path:
    """An unpacked world: MCP app DBs (one empty), web site DBs and workspace files."""
    w = root / "world"
    for sub in ("data", "webharbor", "workspace/Documents"):
        (w / sub).mkdir(parents=True)
    (w / "meta.json").write_text(json.dumps({"frozen_clock_date": "2027-02-16", "frozen_clock_time": "10:00:00"}))
    _db(
        w / "data/email.db",
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, to_recipients TEXT, body TEXT)",
        [(1, "elena@vela.com", "hello"), (2, "dana@corp.com", "x" * 200)],
    )
    _db(w / "data/slack.db", "CREATE TABLE channels (id INTEGER PRIMARY KEY, name TEXT)", [(1, "general")])
    _db(w / "data/slack.db", "CREATE TABLE users (id INTEGER PRIMARY KEY, is_bot INTEGER)", [(1, 1), (2, 0), (3, 0)])
    (w / "data/canvas_lms.db").write_bytes(b"")
    _db(
        w / "webharbor/gmaps.db",
        "CREATE TABLE place (id INTEGER PRIMARY KEY, name TEXT)",
        [(7, "The Standard Spa Miami Beach")],
    )
    _db(
        w / "webharbor/gmaps.db",
        "CREATE TABLE user (id INTEGER PRIMARY KEY, email TEXT, name TEXT, password_hash TEXT)",
        [(1, "alice.j@test.com", "Alice", "hash:x"), (2, "Sam.Lee@vela.com", "Sam Lee", "hash:Maps!2027")],
    )
    _db(
        w / "webharbor/gmaps.db",
        "CREATE TABLE saved_list (id INTEGER PRIMARY KEY, user_id INTEGER, name TEXT)",
        [(1, 1, "Miami")],
    )
    _db(w / "webharbor/espn.db", "CREATE TABLE team (id INTEGER PRIMARY KEY, name TEXT)", [(1, "Heat")])
    _db(
        w / "webharbor/espn.db",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, password_hash TEXT)",
        [(1, "alice.j@test.com", "hash:x"), (2, "sam.lee@vela.com", "hash:another password")],
    )
    _db(
        w / "webharbor/espn.db",
        "CREATE TABLE favorite (id INTEGER PRIMARY KEY, fan INTEGER REFERENCES users(id), team_id INTEGER)",
        [(1, 1, 1)],
    )
    (w / "workspace/Documents/accounts.md").write_text("Vela: red")
    (w / "workspace/Documents/credentials.md").write_text(CREDENTIALS)
    return w


CREDENTIALS = "### google_map\n- **Email:** sam.lee@vela.com\n- **Password:** `Maps!2027`\n"


def fake_signs_in(password_hash: str, passwords: frozenset[str]) -> bool:
    """The index's bcrypt check, for fixture hashes written as ``hash:<password>``."""
    return password_hash in {f"hash:{p}" for p in passwords}


WH_VERIFY = """from verify_lib import check
TASK_ID = "shop--{n}"
FILENAME = "Blue Kettle 2L"
print(check(FILENAME))
"""
WH_LLM_VERIFY = """from verify_lib import judge_answer
print(judge_answer("x"))
"""
WH_LIB = """def check(x):
    return x
def _chat(messages):
    return "yes"
def judge_answer(answer):
    return _chat([answer])
"""


def webharbor_task(root: Path, n: int, *, llm: bool = False) -> Path:
    d = root / f"shop--{n}"
    (d / "tests").mkdir(parents=True)
    (d / "environment").mkdir()
    (d / "task.toml").write_text(
        f'version = "1.0"\n\n[task]\nname = "webharbor/shop--{n}"\ndescription = "Find the kettle"\n\n'
        '[metadata]\nbenchmark = "webharbor"\nwebsite = "shop"\nupstream_url = "https://www.shop.com/"\n\n'
        '[environment]\ndocker_image = "wildawm/webharbor:shop-v1"\n\n[environment.env]\nWH_SITE = "shop"\n'
        f'WH_PORT = "40100"\nWH_DB_NAME = "shop.db"\nWH_TASK_ID = "shop--{n}"\nWH_START_URL = "http://localhost:40100/"\n'
        f'WH_VERIFY_MODULE = "verify_{n}"\n\n[agent]\nuser = "ubuntu"\n\n[verifier]\nenvironment_mode = "shared"\n\n'
        '[verifier.env]\nWH_TASK_QUES = "Find the <kettle>"\n'
    )
    (d / "instruction.md").write_text(f"Find the kettle {n}.\n")
    (d / "tests" / f"verify_{n}.py").write_text(WH_LLM_VERIFY if llm else WH_VERIFY.format(n=n))
    (d / "tests/verify_lib.py").write_text(WH_LIB)
    (d / "tests/test.sh").write_text(WEBHARBOR_TEST_SH)
    (d / "environment/README.md").write_text("prebuilt image\n")
    return d


def webharbor_seeds(root: Path) -> Path:
    seeds = root / "seeds"
    _db(
        seeds / "shop.db",
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL)",
        [(1, "Blue Kettle 2L", 30.0), (2, "Red Kettle 1L", 20.0)],
    )
    return seeds


def _db(path: Path, schema: str, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(schema)
    table = schema.split()[2]
    conn.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
    conn.commit()
    conn.close()


# WebHarbor-Tasks' tests/test.sh, one script for every task (ChilleD/WebHarbor-Tasks 3b1da40d).
WEBHARBOR_TEST_SH = (Path(__file__).parent / "webharbor_test.sh").read_text()
