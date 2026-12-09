"""Build the Harbor-worlds index: one entry per WildAWM world and WebHarbor site, each with a prompt-sized context.

    python -m examples.experimental.cua_synth.adapters.harbor_worlds_index --tasks-dir /data/harbor_tasks \
        --webharbor-seeds /data/webharbor_env --contract wa/tools/contracts/completion_contract.md --out worlds.json

``--tasks-dir`` holds task dirs prepared by ``examples/experimental/harbor/prepare_web_tasks.py``. A WildAWM
world is one ``world.tar.zst`` (tasks sharing ``world_blob_sha256``); its SQLite schemas come from that archive.
A WebHarbor world is one site; its schema comes from ``--webharbor-seeds``/``<site>.db``, a copy of the site
image's ``/var/lib/webharbor/initial.db``, the start state its verifier compares against. WebHarbor tasks whose verifier calls an
LLM are left out and listed in the index's ``excluded``. A WildAWM context's ``state_schema.acting_user`` names the user the
task acts as in each MCP app and web site.
"""

import argparse
import ast
import csv
import functools
import io
import json
import logging
import re
import sqlite3
import tarfile
import tempfile
import tomllib
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from examples.experimental.cua_synth.adapters.harbor_worlds import WorldEntry, WorldIndex
from examples.experimental.cua_synth.substrate import World, WorldContext

logger = logging.getLogger(__name__)

# The WebHarbor sites every WildAWM world serves, by the name WildAWM's verifier SDK uses, and their DB files.
WILDAWM_WEB_DB = {
    "allrecipes": "allrecipes.db",
    "amazon": "amazon_store.db",
    "apple": "apple_store.db",
    "arxiv": "arxiv.db",
    "bbc_news": "bbc_news.db",
    "booking": "booking.db",
    "github": "github_mirror.db",
    "google_flights": "google_flights.db",
    "google_map": "gmaps.db",
    "google_search": "google_search.db",
    "huggingface": "hf.db",
    "wolfram_alpha": "wolfram_alpha.db",
    "cambridge_dictionary": "cambridge.db",
    "coursera": "coursera.db",
    "espn": "espn.db",
}
# How each WildAWM MCP server picks the user it acts as (wildawm/apps/<app>), and the columns naming that user.
MCP_ACTING_USER = {
    "slack": (
        "SELECT id FROM users ORDER BY is_bot != 0, id LIMIT 1",
        ("messages.user_id", "reactions.user_id", "files.user_id", "channel_members.user_id"),
    ),
    "calendar": ("SELECT MIN(user_id) FROM calendars", ("calendars.user_id",)),
    "notification_feed": ("SELECT MIN(user_id) FROM notifications", ("notifications.user_id",)),
    "support_tickets": ("SELECT MIN(user_id) FROM tickets", ("tickets.user_id",)),
    "direct_messages": (
        "SELECT MIN(user_id) FROM participants WHERE user_id > 0",
        ("participants.user_id", "messages.sender_id"),
    ),
    "canvas_lms": ("SELECT MIN(user_id) FROM submissions", ("submissions.user_id",)),
    "library_system": (
        "SELECT MIN(id) FROM patrons",
        ("loans.patron_id", "reservations.patron_id", "searches.patron_id"),
    ),
}
EMAIL_SENDER = "user@example.com"  # wildawm/apps/email's DEFAULT_SENDER, stamped on every message the agent sends
_VAULT = re.compile(r"credential|vault|password|secret", re.I)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_FIELD = re.compile(r"^\W*(username|user name|login|user|password)[*_\s]*[:=][*_\s`]*([^\s`|*]+)", re.I | re.M)
_LLM_CALLS = ("llm_", "_chat")
DEFAULT_BUDGET = 32000


def main(argv: list[str] | None = None) -> WorldIndex:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks-dir", type=Path, required=True)
    p.add_argument(
        "--webharbor-seeds", type=Path, help="dir of <site>.db, each image's initial.db (needed for WebHarbor)"
    )
    p.add_argument("--contract", type=Path, help="WildAWM's completion contract, appended to emitted instructions")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="most characters of JSON per world context")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    index = build_index(
        args.tasks_dir,
        webharbor_seeds=args.webharbor_seeds,
        contract=args.contract.read_text() if args.contract else None,
        budget=args.budget,
    )
    args.out.write_text(index.model_dump_json(indent=1))
    sizes = sorted(len(w.context.model_dump_json()) for w in index.worlds)
    by_kind = defaultdict(int)
    for w in index.worlds:
        by_kind[w.kind] += 1
    print(
        f"{len(index.worlds)} worlds {dict(by_kind)}, {sum(len(w.tasks) for w in index.worlds)} tasks, "
        f"{len(index.excluded)} excluded; context chars median {sizes[len(sizes) // 2] if sizes else 0}, "
        f"max {sizes[-1] if sizes else 0}; multi-app worlds {sum(len(w.context.apps) >= 2 for w in index.worlds)}"
    )
    return index


def build_index(
    tasks_dir: Path, *, webharbor_seeds: Path | None, contract: str | None, budget: int = DEFAULT_BUDGET
) -> WorldIndex:
    groups: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
    excluded: dict[str, str] = {}
    for task_dir in sorted(p for p in Path(tasks_dir).iterdir() if (p / "task.toml").is_file()):
        config = tomllib.loads((task_dir / "task.toml").read_text())
        kind = task_kind(config)
        if kind == "webharbor":
            module = config["environment"]["env"]["WH_VERIFY_MODULE"]
            if llm := llm_calls(task_dir / "tests", module):
                excluded[task_dir.name] = f"verifier calls an LLM ({', '.join(sorted(llm))})"
                continue
            key = config["metadata"]["website"]
        else:
            key = config["metadata"]["world_blob_sha256"]
        groups[(kind, key)].append((task_dir.name, config))
    worlds = []
    for (kind, _), tasks in sorted(groups.items()):
        tasks.sort(key=lambda t: _task_order(t[0]))
        examples = [_instruction(tasks_dir / name, contract) for name, _ in tasks]
        if kind == "wildawm":
            context = wildawm_context(tasks_dir / tasks[0][0], [c for _, c in tasks], examples, budget=budget)
        else:
            if webharbor_seeds is None:
                raise ValueError("WebHarbor tasks need --webharbor-seeds")
            try:
                context = webharbor_context(tasks[0][1], webharbor_seeds, examples, budget=budget)
            except FileNotFoundError as e:
                excluded.update({name: f"no seed DB for its site: {e}" for name, _ in tasks})
                continue
        names = [n for n, _ in tasks]
        worlds.append(
            WorldEntry(
                kind=kind,
                context=context,
                base_task=names[0],
                tasks=names,
                instructions=dict(zip(names, examples, strict=True)),
            )
        )
    ids = [w.context.world.id for w in worlds]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two worlds share an id: {sorted(i for i in ids if ids.count(i) > 1)[:5]}")
    return WorldIndex(worlds=worlds, wildawm_contract=contract, excluded=excluded)


def catalog(index: WorldIndex, splits: dict[str, str] | None = None) -> list[dict]:
    """The pooled upstream tasks keyed by task dir name, as the failure-driven strategy maps trial records; with
    ``splits`` (world id to split), only the train-split worlds' tasks."""
    rows = []
    for w in index.worlds:
        if splits is not None and splits[w.context.world.id] != "train":
            continue
        app = w.context.apps[0] if w.kind == "webharbor" else None
        for task in w.tasks:
            rows.append(
                {"task_id": task, "world_id": w.context.world.id, "instruction": w.instructions[task], "app": app}
            )
    return rows


def task_kind(config: dict) -> str:
    if config.get("metadata", {}).get("benchmark") == "webharbor":
        return "webharbor"
    if str(config.get("task", {}).get("name", "")).startswith("wildawm/"):
        return "wildawm"
    raise ValueError(f"neither a WildAWM nor a WebHarbor task: {config.get('task', {}).get('name')!r}")


def _task_order(name: str) -> tuple:
    head, _, num = name.rpartition("--")
    return (head, int(num)) if num.isdigit() else (name, 0)


def _instruction(task_dir: Path, contract: str | None) -> str:
    text = (task_dir / "instruction.md").read_text()
    if contract and text.rstrip().endswith(contract.strip()):
        text = text.rstrip()[: -len(contract.strip())]
    return text.strip()


def llm_calls(tests_dir: Path, module: str) -> set[str]:
    """LLM helpers the verify module reaches, directly or through a function of a module beside it."""
    defs: dict[str, set[str]] = {}
    for path in tests_dir.glob("*.py"):
        for node in ast.walk(_parse(path)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(node.name, set()).update(_called_names(node))
    reaching = {name for name in defs if name.startswith(_LLM_CALLS)}
    changed = True
    while changed:
        grown = {name for name, calls in defs.items() if calls & reaching} | reaching
        changed, reaching = grown != reaching, grown
    top = _called_names(_parse(tests_dir / f"{module}.py"))
    return {c for c in top if c in reaching or c.startswith(_LLM_CALLS)}


def _parse(path: Path) -> ast.AST:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # upstream verifiers hold invalid escapes like "\\."
        return ast.parse(path.read_text())


def _called_names(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    return names


def wildawm_context(base_task: Path, configs: list[dict], examples: list[str], *, budget: int) -> WorldContext:
    meta = configs[0]["metadata"]
    persona, day = meta["persona"], int(meta["day"])
    with tempfile.TemporaryDirectory() as tmp:
        world = extract_world(base_task / "environment" / "world.tar.zst", Path(tmp))
        clock = json.loads((world / "meta.json").read_text())
        mcp = {db.stem: sqlite_summary(db) for db in sorted((world / "data").glob("*.db")) if db.stat().st_size > 0}
        web = {
            site: {"db": dbfile, "tables": compact_tables(sqlite_summary(world / "webharbor" / dbfile, samples=0))}
            for site, dbfile in WILDAWM_WEB_DB.items()
            if (world / "webharbor" / dbfile).is_file()
        }
        files = sorted(
            str(p.relative_to(world / "workspace")) for p in (world / "workspace").rglob("*") if p.is_file()
        )
        acting = acting_user(world, {site: entry["db"] for site, entry in web.items()})
    used_sites = {s for c in configs for s in c["metadata"].get("sites", [])}
    apps = [
        *(app for app, tables in mcp.items() if any(t["rows"] for t in tables.values())),
        *(f"web:{s}" for s in web),
    ]
    if files:
        apps.append("files")
    description = (
        f"WildAWM world: the working day of persona {persona}, day {day}, clock frozen at "
        f"{clock.get('frozen_clock_date')} {clock.get('frozen_clock_time', '')}. The agent reaches the MCP apps "
        f"({', '.join(mcp)}) as tools, the {len(web)} web sites through a browser at their real domains (local "
        f"mirrors holding this persona's accounts), and the workspace /workspace through a shell."
    )
    world_id = f"wildawm.{persona[:6]}-d{day}"
    schema = {"acting_user": acting, "mcp": mcp, "web": web}
    context = WorldContext(
        world=World(id=world_id, family=f"wildawm.{persona}"),
        description=description,
        state_schema=schema,
        apps=apps,
        files=files,
        example_tasks=examples,
    )
    return fit_budget(context, used_sites=used_sites, budget=budget)


def webharbor_context(config: dict, seeds: Path, examples: list[str], *, budget: int) -> WorldContext:
    site, env = config["metadata"]["website"], config["environment"]["env"]
    seed = seeds / f"{site}.db"
    if not seed.is_file():
        raise FileNotFoundError(f"no {seed}")
    description = (
        f"WebHarbor mirror of {config['metadata'].get('upstream_url', site)}, served at {env['WH_START_URL']} "
        f"in the sandbox with the same pages and behaviour, backed by one SQLite DB "
        f"(/opt/WebSyn/{site}/instance/{env['WH_DB_NAME']}; the untouched seed is /var/lib/webharbor/initial.db)."
    )
    context = WorldContext(
        world=World(id=f"webharbor.{site}", family=f"webharbor.{site}"),
        description=description,
        state_schema={"db": env["WH_DB_NAME"], "url": env["WH_START_URL"], "tables": sqlite_summary(seed)},
        apps=[f"web:{site}"],
        example_tasks=examples,
    )
    return fit_budget(context, used_sites=set(), budget=budget)


def acting_user(world: Path, web_dbs: dict[str, str]) -> dict[str, Any]:
    """Who the task acts as: each MCP app's fixed user, and on each web site the persona's own account, the one a
    password in its credential files in the workspace (``sign_in``) signs in to; elsewhere ``account`` is None."""
    sign_in = sorted(
        str(p.relative_to(world / "workspace"))
        for p in (world / "workspace").rglob("*")
        if p.is_file() and _VAULT.search(str(p.relative_to(world / "workspace"))) and p.stat().st_size < 200_000
    )
    vault = vault_keys([(world / "workspace" / f).read_text(errors="replace") for f in sign_in], sign_in)
    mcp: dict[str, Any] = {}
    for app, (sql, columns) in MCP_ACTING_USER.items():
        db = world / "data" / f"{app}.db"
        if not db.is_file() or not db.stat().st_size:
            continue
        try:
            uid = _scalar(db, sql)
        except sqlite3.DatabaseError as e:
            logger.warning("%s: no acting user for %s: %s", world, app, e)
            continue
        mcp[app] = {"user_id": 1 if uid is None else uid, "columns": list(columns)}  # the servers' empty-DB fallback
    if (world / "data" / "email.db").is_file():
        mcp["email"] = {"sender": EMAIL_SENDER, "columns": ["messages.sender"]}
    web = {}
    for site, dbfile in web_dbs.items():
        if (account := web_account(world / "webharbor" / dbfile, *vault)) is not None:
            web[site] = account
    return {"sign_in": sign_in, "mcp": mcp, "web": web}


def vault_keys(texts: list[str], names: list[str]) -> tuple[set[str], set[str], frozenset[str]]:
    """The emails and usernames (lowercased) and the passwords credential files list: free text, ``Username:`` and
    ``Password:`` lines, and CSV columns."""
    emails, usernames, passwords = set(), set(), set()
    for text, name in zip(texts, names, strict=True):
        emails |= {e.lower() for e in _EMAIL.findall(text)}
        for key, value in _FIELD.findall(text):
            if key.lower() == "password":
                passwords.add(value)
            else:
                usernames.add(value.lower())
        if name.endswith(".csv"):
            for row in csv.DictReader(io.StringIO(text)):
                for k, v in row.items():
                    if k and v and "pass" in k.lower():
                        passwords.add(v)
                    elif k and v and ("user" in k.lower() or "login" in k.lower()):
                        usernames.add(v.lower())
    return emails, usernames, frozenset(passwords)


@functools.cache
def signs_in(password_hash: str, passwords: frozenset[str]) -> bool:
    """Whether one of ``passwords`` is the one a site's bcrypt ``password_hash`` was made from."""
    import bcrypt  # only the index build checks sign-ins

    def check(password: str) -> bool:
        try:
            return bcrypt.checkpw(password.encode(), password_hash.encode())
        except ValueError:  # not a bcrypt hash
            return False

    with ThreadPoolExecutor(16) as pool:  # bcrypt releases the GIL
        return any(pool.map(check, sorted(passwords)))


def web_account(db: Path, emails: set[str], usernames: set[str], passwords: frozenset[str]) -> dict[str, Any] | None:
    """A site DB's user table, the persona's row in it (the vault names it and holds a password that signs in to it),
    how to look that row up, and each table's columns naming a user (``user_id``, or a foreign key to the user table);
    None for a site with no user table."""
    conn = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        user_table = next((t for t in tables if t.lower() in ("user", "users")), None)
        if user_table is None:
            return None
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{user_table}")')}
        rows = conn.execute(f'SELECT * FROM "{user_table}"').fetchall()
        owned = {}
        for t in tables:
            if t == user_table:
                continue
            fks = {r[3] for r in conn.execute(f'PRAGMA foreign_key_list("{t}")') if r[2] == user_table}
            names = {r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')}
            if found := sorted(fks | ({"user_id"} & names)):
                owned[t] = found
    finally:
        conn.close()
    key = "email" if "email" in cols else None
    secret = next((c for c in sorted(cols) if "password" in c), None)
    named = [
        r
        for r in rows
        if (key and str(r[key] or "").lower() in emails)
        or ("username" in cols and str(r["username"] or "").lower() in usernames)
    ]
    hits = [r for r in named if secret and r[secret] and signs_in(str(r[secret]), passwords)]
    account = lookup = None
    if len(hits) == 1:
        account = {k: hits[0][k] for k in ("id", "email", "username", "name") if k in cols}
        by = "email" if account.get("email") else "username"
        value = str(account[by]).replace("'", "''")
        lookup = f"SELECT id FROM {user_table} WHERE {by} = '{value}'"
    return {"user_table": user_table, "account": account, "lookup": lookup, "owned": owned}


def _scalar(db: Path, sql: str) -> Any:
    conn = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    try:
        row = conn.execute(sql).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def extract_world(archive: Path, dst: Path) -> Path:
    """Unpack a WildAWM ``world.tar.zst`` (members under ``world/``) into ``dst``; return the world dir."""
    import zstandard  # only the index build reads world archives

    with archive.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            tf.extractall(dst, filter="data")
    return dst / "world"


def sqlite_summary(path: Path, *, samples: int = 3, width: int = 60) -> dict[str, dict[str, Any]]:
    """Each table's columns, row count and first rows as records (values cut to ``width``), read without touching the file."""
    conn = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        out = {}
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            cols = [f"{r[1]} {r[2]}".strip() for r in conn.execute(f"PRAGMA table_info({quoted})")]
            rows = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            entry: dict[str, Any] = {"columns": cols, "rows": rows}
            if samples and rows:
                cur = conn.execute(f"SELECT * FROM {quoted} LIMIT {samples}")
                names = [d[0] for d in cur.description]
                entry["sample"] = [
                    {n: _cut(v, width) for n, v in zip(names, row, strict=True)} for row in cur.fetchall()
                ]
            out[table] = entry
        return out
    finally:
        conn.close()


def compact_tables(tables: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Each table as one line of column names and its row count."""
    return {t: f"{', '.join(c.split()[0] for c in d['columns'])} ({d['rows']} rows)" for t, d in tables.items()}


def _cut(value: Any, width: int) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, str) and len(value) > width:
        return value[:width] + "…"
    return value


def fit_budget(context: WorldContext, *, used_sites: set[str], budget: int) -> WorldContext:
    """Shed detail, least useful first, until the context's JSON fits ``budget`` characters."""
    for step in _SHRINK_STEPS:
        if len(context.model_dump_json()) <= budget:
            break
        context = step(context, used_sites)
    if (size := len(context.model_dump_json())) > budget:
        logger.warning("context of %s is %d characters, over the %d budget", context.world.id, size, budget)
    return context


def _fewer_examples(context: WorldContext, used: set[str]) -> WorldContext:
    return context.model_copy(update={"example_tasks": [e[:600] for e in context.example_tasks[:4]]})


def _one_sample(context: WorldContext, used: set[str]) -> WorldContext:
    return _samples(context, 1)


def _no_samples(context: WorldContext, used: set[str]) -> WorldContext:
    return _samples(context, 0)


def _samples(context: WorldContext, n: int) -> WorldContext:
    def cut(tables: dict) -> dict:
        return {
            t: {k: v[:n] if k == "sample" else v for k, v in d.items() if k != "sample" or n}
            for t, d in tables.items()
        }

    schema = dict(context.state_schema)
    if "mcp" in schema:
        schema["mcp"] = {app: cut(tables) for app, tables in schema["mcp"].items()}
    if "tables" in schema:
        schema["tables"] = cut(schema["tables"])
    return context.model_copy(update={"state_schema": schema})


def _fewer_files(context: WorldContext, used: set[str]) -> WorldContext:
    return context.model_copy(update={"files": context.files[:40]})


def _web_used_only(context: WorldContext, used: set[str]) -> WorldContext:
    web = context.state_schema.get("web")
    if not web:
        return context
    slim = {s: v if s in used else {"db": v["db"], "tables": sorted(v["tables"])} for s, v in web.items()}
    return context.model_copy(update={"state_schema": {**context.state_schema, "web": slim}})


_SHRINK_STEPS = (_fewer_examples, _one_sample, _fewer_files, _no_samples, _web_used_only)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
