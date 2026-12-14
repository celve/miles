"""Harbor worlds as a synthesis substrate: WildAWM persona-day worlds and WebHarbor site mirrors.

Every gate check is one Harbor trial with Harbor's oracle agent on a task dir made from a prepared upstream
task of the world (``prepare_web_tasks.py`` output): ``solution/`` holds the check's script and ``tests/`` the
record's verifier, which Harbor uploads only after the script has run. The sandbox comes from the world's
prebuilt template, since the environment dir is hard-linked unchanged. Worlds and their generator context
come from an index ``harbor_worlds_index.py`` builds.

    python -m examples.experimental.cua_synth.runner --substrate harbor_worlds \
        --substrate-kwargs '{"index": "/data/harbor_worlds.json", "tasks_dir": "/data/harbor_tasks"}' ...
"""

import ast
import asyncio
import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal

import tomllib
from examples.experimental.cua_synth.record import Script, TaskRecord, Verdict
from examples.experimental.cua_synth.substrate import CandidateError, InfraError, ScriptResult, World, WorldContext
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

Kind = Literal["wildawm", "webharbor"]
KINDS: tuple[Kind, ...] = ("wildawm", "webharbor")

# Harbor's EnvironmentConfig.kwargs per kind, as the Harbor example's README gives them.
ENV_KWARGS: dict[str, dict[str, Any]] = {
    "wildawm": {"run_entrypoint": True},
    "webharbor": {"run_entrypoint": True, "entrypoint_env": ["WH_SITE", "WH_PORT", "WH_DB_NAME"]},
}
# The binding a native row names, as the Harbor example's README runs each kind.
AGENT_NAMES: dict[str, str] = {"wildawm": "opencode", "webharbor": "openwebrl"}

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

WILDAWM_SDK_FILES = frozenset({"_verify_sdk.py", "verify_wrapper.py", "__init__.py"})
WILDAWM_CHECK = "check.py"
WILDAWM_GOLDEN_RUN = (
    "python3 /solution/golden.py --workspace /workspace --data-dir /world/data "
    "--webharbor-dir /world/webharbor --baseline-dir /baseline\n"
    "bash /opt/wildawm-harbor/restore_webharbor.sh\n"
)
_KIT = Path(__file__).with_name("harbor_worlds_kit")
WEBHARBOR_ORACLE_KIT = _KIT / "wh_oracle.py"
WEBHARBOR_VERIFY_KIT = _KIT / "wh_verify.py"
NO_OP = "#!/bin/bash\ntrue\n"

_SCRIPT_FAILURES = {"NonZeroAgentExitCodeError", "AgentTimeoutError"}
_VERIFIER_FAILURES = {
    "RewardFileNotFoundError",
    "RewardFileEmptyError",
    "VerifierOutputParseError",
    "VerifierTimeoutError",
}

# Lines added to WebHarbor-Tasks' test.sh (one script for all 3,518 tasks): setup stops at its first failing command,
# a record that every input it produced exists is written before any verifier code runs, and the verifier's raw
# stdout is kept, which test.sh would otherwise reparse.
_WH_SETUP_START = "set -uo pipefail\n"
_WH_VERIFIER_RUN = 'VERDICT_JSON=$(cd "$SITE_DIR/verify" && PATH="$SHIM_DIR:$PATH" timeout '
_WH_RECORD_PREPARED = (
    "mkdir -p /logs/verifier; missing=''\n"
    'for f in "$RUN_DIR/trajectory.json" "$RUN_DIR/initial.db" "$RUN_DIR/after.db" "$RUN_DIR/initial_state.db" '
    '"$RUN_DIR/after_state.db" "$RUN_DIR/initial_state/$WH_DB_NAME" "$RUN_DIR/after_state/$WH_DB_NAME" '
    '"$SITE_DIR/verify/$WH_VERIFY_MODULE.py"; do [ -s "$f" ] || missing="$missing $f"; done\n'
    'for f in "$SITE_DIR/tasks.jsonl" "$SHIM_DIR/docker"; do [ -f "$f" ] || missing="$missing $f"; done\n'
    'printf \'{"missing": "%s"}\\n\' "${missing# }" > /logs/verifier/prepared.json\n'
    "set +e\n"
)
_WH_STDOUT_AFTER = "VERDICT_JSON=$(cat /tmp/verdict_stdout.txt 2>/dev/null || true)\n"
_WH_KEEP_STDOUT = "cp /tmp/verdict_stdout.txt /logs/verifier/verifier_stdout.txt 2>/dev/null || true\n"

WILDAWM_SCRIPT_API = """Scripts run as root in the world's sandbox, after it booted. State lives in three places:
  /world/data/<app>.db            SQLite of each MCP app (email, slack, calendar, ...), as served to the agent
  /world/webharbor/<site db>      SQLite of each web site (state_schema.web names the files), synced into the served sites
  /workspace                      the user's files (the CLI interface)
/baseline/data, /baseline/webharbor and /baseline/workspace hold the untouched start of all three.

Oracle and probe scripts:
  lang "wildawm-golden": a Python 3 script (stdlib only) run as
      python3 golden.py --workspace /workspace --data-dir /world/data --webharbor-dir /world/webharbor --baseline-dir /baseline
    that writes the end state directly (INSERT/UPDATE the SQLite files, write workspace files). The sandbox then syncs
    /world/webharbor into the served sites. Resolve ids by natural keys (names, emails), never hardcoded integer ids,
    and give a new row an explicit id of MAX(id)+1 where the table has no autoincrement.
  lang "bash": a bash script.
  A script that exits non-zero fails the candidate.

Verifier: lang "wildawm-check", a Python 3 check script on WildAWM's verification SDK (stdlib only):
  from _verify_sdk import World, Result, parse_common_args, mentions, same_date
  a = parse_common_args(); w = World(a); r = Result("<short task name>")
  r.check("<check id>", lambda: <primitive returning rows>, "<evidence column>", ...)   # passes iff rows are non-empty
  r.add("<check id>", <bool>, "<evidence text>")
  r.finish()
  World primitives compare the end state against /baseline (rows or files that are new since the start):
    w.new_rows(app, table, where="1=1", params=())        w.web_new_rows(site, table, where="1=1", params=())
    w.email_sent(to_contains=None, subject_mentions=None, body_mentions=None, thread_id=None)
    w.slack_posted(channel_name_contains=..., text_mentions=None)    w.dm_sent(participant_contains=..., body_mentions=None)
    w.calendar_events(on_date="YYYY-MM-DD", title_mentions=None, start_hhmm=None, desc_mentions=None)
    w.tickets_created(subject_mentions=None, body_mentions=None)
    w.file_new(under=".", suffix=None, name_contains=None, content_mentions=None)    (workspace-relative paths)
    w.file_changed(relpath, now_mentions=None)    w.file_changed_delta(relpath, delta_mentions=None, now_mentions=None)
    w.read(relpath)    w.after.q(app, sql, params) / w.after.web(site, sql, params) for raw SQL on the end state,
    w.baseline.q / w.baseline.web on the start state. web sites are named by state_schema.web's keys.
  mentions(text, terms): case- and punctuation-insensitive; a nested list in terms means any one of those.
  Reward is 1 only when every check passes. A check that raises or reads a missing table breaks the verifier.
  (Upstream WildAWM tasks with several check scripts use lang "wildawm-checks": a JSON object of file name to source.)
  A verifier also checks that nothing else changed, so a wrong or overreaching run fails: it counts the new rows or
  files the task makes exactly (the number the instruction implies, not "at least one"), compares the values the
  instruction fixes (ids, dates, amounts, names) with ==, keeping mentions() for free text, and compares every other
  row of each table the task writes with /baseline by its id, so another row added, edited or deleted fails
  (w.after.q against w.baseline.q, w.after.web against w.baseline.web), and likewise the other files it could touch.

reset must be {}: every task starts from the world's frozen boot state.

The user the task acts as (state_schema.acting_user):
  Each MCP app acts as one fixed user, acting_user.mcp.<app>, and stamps it on every row the agent writes there, in
  these columns: <MCP_COLUMNS>; email sends every message with messages.sender acting_user.mcp.email.
  On a web site the agent acts as whichever account it signs in with. acting_user.web.<site> is the persona's own
  account, whose password is in the workspace files acting_user.sign_in lists. On the sites in acting_user.no_account
  no row the vault names takes one of its passwords, and on those in acting_user.ambiguous several do, so the task has
  no one account to act as there. A web table is user-owned when it has a user_id column or a foreign key to the site's
  user table (a trimmed site lists such a table as name(user_id)). A task that writes user-owned rows on a site says to
  sign in to the persona's account there; its oracle writes them under that account's id (resolve it with
  acting_user.web.<site>.lookup), and every w.web_new_rows query of such a table filters on the owner column for that
  id, so another user's row does not pass. The gate rejects a verifier whose new-row queries on a user-owned table
  never name its owner column, and any new-row query of such a table on a no_account or ambiguous site, even one that
  only asserts no row was added: leave that assertion out there.""".replace(
    "<MCP_COLUMNS>", "; ".join(f"{app} {', '.join(cols)}" for app, (_, cols) in MCP_ACTING_USER.items())
)

WEBHARBOR_SCRIPT_API = """The world is one web site mirror at the URL in state_schema.url, backed by one SQLite DB (state_schema.tables).
Scripts run as the agent's user, who reaches only the site and cannot read the DB: every write goes through the
site's own pages and forms, as an agent's would.

Oracle and probe scripts: lang "webharbor-oracle", a Python 3 script on the oracle kit (stdlib only):
  from wh_oracle import Site
  site = Site()                              # starts at the site's root; keeps cookies, so a login holds
  text = site.get("/path", key="value")      # open a page (keyword args become the query string); returns its visible text
  site.submit("/login", {"email": "...", "password": "..."})   # open the page, fill the form holding these fields, send it
  site.post("/path", {"field": "value"})     # a raw form POST
  site.page.forms                            # the last page's forms: action, method and fields with their defaults
  site.answer("the final answer text")       # finish: the answer the agent reports, and a finished-run record
  Open every page the task needs the agent to visit (the verifier sees each request in the site's access log), and
  always end with site.answer(...), even for a pure write task. A script that raises fails the candidate.

Verifier: lang "webharbor-verify", a Python 3 module on the verifier kit (stdlib only):
  from wh_verify import guard
  def main(run):
      run.check("<check id>", <bool>, "<evidence text>")
  guard(main)
  run.final_answer; run.answer_has("term", ("synonym", "other synonym"))   # case- and punctuation-insensitive tokens
  run.visited("/exact/path"); run.visited_prefix("/file/"); run.query_values("/search", "q"); run.urls(); run.paths()
  run.query(sql, params) on the DB after the run, run.query(sql, params, initial=True) on the untouched seed
  run.added_rows(table, where="1=1", params=()); run.changed_rows(table) -> [(before, after)]; run.unchanged(*tables)
  Reward is 1 only when the run finished with site.answer(...) and every check passed. A verifier that raises is broken.
  A verifier also checks that nothing else changed, so a wrong or overreaching run fails: run.added_rows counts exactly
  the rows the task adds, the values the instruction fixes are compared with ==, every other row of each table the
  task writes is compared with the seed by its id (run.query(sql) against run.query(sql, initial=True)), so another
  row added, edited or deleted fails, and run.unchanged(...) covers the other tables a wrong run could write.

reset must be {}: every task starts from the site's seed state."""


class WorldEntry(BaseModel):
    """One world of the index: its kind, the prepared upstream task dirs on it, and its generator context."""

    kind: Kind
    context: WorldContext
    base_task: str
    tasks: list[str]
    instructions: dict[str, str] = Field(default_factory=dict)
    user_owned: dict[str, dict[str, list[str]]] = Field(default_factory=dict)  # site -> table -> owner columns


class WorldIndex(BaseModel):
    version: int = 1
    worlds: list[WorldEntry]
    wildawm_contract: str | None = None
    excluded: dict[str, str] = Field(default_factory=dict)


class TrialOutcome(BaseModel):
    """One check's trial, read back: did the script run, and what did the verifier say."""

    script_ok: bool = True
    script_details: dict[str, Any] = Field(default_factory=dict)
    verdict: Verdict | None = None
    infra: str | None = None


class _Session:
    def __init__(self, entry: WorldEntry):
        self.entry = entry
        self.record: TaskRecord | None = None
        self.outcome: TrialOutcome | None = None


class HarborWorlds:
    name = "harbor_worlds"

    def __init__(
        self,
        index: str,
        tasks_dir: str,
        *,
        work_dir: str = "/tmp/cua_synth_harbor",
        env_type: str = "agentenv",
        timeout_multiplier: float = 1.0,
        trial_timeout_s: float = 3600.0,
    ):
        self.index = WorldIndex.model_validate_json(Path(index).read_text())
        self.tasks_dir = Path(tasks_dir)
        self.work_dir = Path(work_dir)
        self.env_type = env_type
        self.timeout_multiplier = timeout_multiplier
        self.trial_timeout_s = trial_timeout_s
        self._worlds = {w.context.world.id: w for w in self.index.worlds}
        if stale := [
            w for w in self.index.worlds if w.kind == "wildawm" and "acting_user" not in w.context.state_schema
        ]:
            raise ValueError(
                f"{len(stale)} WildAWM worlds have no acting_user; rebuild the index with harbor_worlds_index"
            )

    def list_worlds(self) -> list[World]:
        return [w.context.world for w in self.index.worlds]

    def world_context(self, world_id: str) -> WorldContext:
        entry = self._worlds[world_id]
        api = WILDAWM_SCRIPT_API + "\n\n" + accounts_note(entry) if entry.kind == "wildawm" else WEBHARBOR_SCRIPT_API
        return entry.context.model_copy(update={"script_api": api})

    def open(self, world_id: str) -> _Session:
        return _Session(self._worlds[world_id])

    def reset(self, session: _Session, record: TaskRecord) -> None:
        if record.reset:
            raise CandidateError("Harbor worlds start from their frozen boot state; record.reset must be {}")
        session.record, session.outcome = record, None

    def run_script(self, session: _Session, script: Script) -> ScriptResult:
        session.outcome = self._check(session.entry, session.record, script)
        return ScriptResult(ok=session.outcome.script_ok, details=session.outcome.script_details)

    def verify(self, session: _Session, record: TaskRecord) -> Verdict:
        if session.outcome is None:
            session.outcome = self._check(session.entry, record, None)
            if not session.outcome.script_ok:
                raise InfraError(f"the no-op start script failed: {session.outcome.script_details}")
        if session.outcome.verdict is None:
            raise InfraError(f"no verdict after a script that ran: {session.outcome.script_details}")
        return session.outcome.verdict

    def close(self, session: _Session) -> None:
        session.outcome = None

    def to_native(self, record: TaskRecord) -> dict[str, Any]:
        """The prompt row Miles's Harbor agent function reads, and the files that make the task dir from its base."""
        entry = self._worlds[record.world_id]
        base = self._base_task(entry, record)
        files, drop = task_files(
            entry.kind, base_dir=self.tasks_dir / base, record=record, script=record.oracle, index=self.index
        )
        return {
            "row": {
                "prompt": files["instruction.md"],
                "metadata": {"instance_id": record.id, "agent_name": AGENT_NAMES[entry.kind]},
            },
            "kind": entry.kind,
            "base_task": base,
            "files": files,
            "drop": sorted(drop),
        }

    def _base_task(self, entry: WorldEntry, record: TaskRecord) -> str:
        parent = record.provenance.parent_task
        return parent if parent in entry.tasks else entry.base_task

    def _check(self, entry: WorldEntry, record: TaskRecord, script: Script | None) -> TrialOutcome:
        if entry.kind == "wildawm" and not _imported(record):
            acting = entry.context.state_schema["acting_user"]
            unscoped = unscoped_writes(wildawm_checks(record.verifier), acting, entry.user_owned)
            if unscoped:
                return TrialOutcome(
                    verdict=Verdict(error="verifier does not scope to the acting user: " + "; ".join(unscoped))
                )
        base = self._base_task(entry, record)
        files, drop = task_files(
            entry.kind, base_dir=self.tasks_dir / base, record=record, script=script, index=self.index
        )
        task_dir = self.work_dir / "tasks" / f"{record.id}.{uuid.uuid4().hex[:8]}"
        materialize(self.tasks_dir / base, task_dir, files=files, drop=drop)
        try:
            return self._trial(entry.kind, task_dir)
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

    def _trial(self, kind: str, task_dir: Path) -> TrialOutcome:
        from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
        from harbor.trial.trial import Trial

        config = TrialConfig(
            task=TaskConfig(path=task_dir),
            agent=AgentConfig(name="oracle"),
            environment=EnvironmentConfig(type=self.env_type, delete=True, kwargs=ENV_KWARGS[kind]),
            trials_dir=self.work_dir / "trials",
            timeout_multiplier=self.timeout_multiplier,
        )

        async def go():
            trial = await Trial.create(config)
            return trial, await asyncio.wait_for(trial.run(), timeout=self.trial_timeout_s)

        try:
            trial, result = asyncio.run(go())
        except Exception as e:
            raise InfraError(f"Harbor trial did not complete: {type(e).__name__}: {e}") from e
        exc = result.exception_info
        rewards = result.verifier_result.rewards if result.verifier_result is not None else None
        outcome = classify(
            kind,
            exception_type=exc.exception_type if exc else None,
            exception_message=exc.exception_message if exc else "",
            rewards=rewards,
            verifier_dir=trial.paths.verifier_dir,
            agent_dir=trial.paths.agent_dir,
        )
        outcome.script_details["trial_dir"] = str(trial.paths.trial_dir)
        if outcome.infra is not None:
            raise InfraError(outcome.infra)
        return outcome


def _imported(record: TaskRecord) -> bool:
    """An upstream task or a corrupted copy of one (``corrupt:<kind>:upstream``), whose instruction lets the agent
    sign in with any account."""
    strategy = record.provenance.strategy
    return strategy == "upstream" or (strategy.startswith("corrupt:") and strategy.rsplit(":", 1)[1] == "upstream")


def accounts_note(entry: WorldEntry) -> str:
    """Where this world's persona can write web rows, said outright: the acting_user block alone left generators aiming
    tasks at user-owned tables on sites the persona has no account on, which the gate then rejects."""
    acting = entry.context.state_schema["acting_user"]
    own = sorted(acting["web"])
    other = sorted({*acting.get("no_account", []), *acting.get("ambiguous", [])})
    lines = ["In this world:"]
    if own:
        lines.append(
            f"  The persona has its own account on {', '.join(own)}. A task that writes rows on a web site writes them"
            " on one of these, signed in as the persona."
        )
    else:
        lines.append(
            "  The persona has no account on any web site, so a task writes only to the MCP apps and the workspace,"
            " and uses the web sites only to read."
        )
    if other:
        owned = [f"{site}.{table}" for site in other for table in sorted(entry.user_owned.get(site, {}))]
        lines.append(
            f"  It has no one account to act as on {', '.join(other)}: a task writes nothing there, and its verifier"
            f" makes no new-row query of their user-owned tables ({', '.join(owned) or 'none'})."
        )
    return "\n".join(lines)


def unscoped_writes(
    checks: dict[str, str], acting: dict[str, Any], user_owned: dict[str, dict[str, list[str]]]
) -> list[str]:
    """Each user-owned web table the checks' ``web_new_rows`` queries reach without ever naming its owner column, or
    on a site where the task has no account to act as; a query whose site, table or filter is not literal is skipped.
    Tables and columns compare case-insensitively, as SQLite resolves them."""
    owned = {site: {t.lower(): (t, cols) for t, cols in tables.items()} for site, tables in user_owned.items()}
    scoped: dict[tuple[str, str], bool] = {}
    for source in checks.values():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue  # the trial reports a check that does not run
        names = _string_names(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr != "web_new_rows":
                continue
            site, table = (_literal(_arg(node, i, k), names) for i, k in ((0, "site"), (1, "table")))
            if table is None or (found := owned.get(site, {}).get(table.strip('"`[] ').lower())) is None:
                continue
            table, owners = found
            where_node = _arg(node, 2, "where")
            where = "" if where_node is None else _literal(where_node, names)
            ok = site in acting["web"] and (
                where is None or any(re.search(rf"\b{re.escape(c)}\b", where, re.I) for c in owners)
            )
            scoped[(site, table)] = scoped.get((site, table), False) or ok
    problems = []
    for (site, table), ok in sorted(scoped.items()):
        if ok:
            continue
        if site in acting.get("ambiguous", []):
            problems.append(f"{site}.{table} rows belong to a user, and the vault signs in to several {site} accounts")
        elif site not in acting["web"]:
            problems.append(f"{site}.{table} rows belong to a user, and the persona has no {site} account to act as")
        else:
            cols = "/".join(user_owned[site][table])
            problems.append(
                f"no new-row query on {site}.{table} filters on {cols} (the persona's: {acting['web'][site]['lookup']})"
            )
    return problems


def _arg(call: ast.Call, i: int, name: str) -> ast.expr | None:
    if len(call.args) > i:
        return call.args[i]
    return next((k.value for k in call.keywords if k.arg == name), None)


def _string_names(tree: ast.AST) -> dict[str, str]:
    """Names bound to one string literal and never rebound."""
    seen: dict[str, list] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    seen.setdefault(t.id, []).append(node.value)
    return {
        n: v[0].value
        for n, v in seen.items()
        if len(v) == 1 and isinstance(v[0], ast.Constant) and isinstance(v[0].value, str)
    }


def _literal(node: ast.expr | None, names: dict[str, str]) -> str | None:
    """A string expression's text when it is literal: constants, names bound to one string, + and f-strings."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left, names), _literal(node.right, names)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):  # an interpolated value stands in as {}: it fills a value, not a column
        parts = [_literal(v.value, names) if isinstance(v, ast.FormattedValue) else v.value for v in node.values]
        return "".join("{}" if p is None else p for p in parts)
    return None


def classify(
    kind: str,
    *,
    exception_type: str | None,
    exception_message: str,
    rewards: dict[str, float] | None,
    verifier_dir: Path,
    agent_dir: Path,
) -> TrialOutcome:
    """Map a finished trial to the gate's terms: script failure, verifier verdict or error, or infra."""
    if exception_type in _SCRIPT_FAILURES:
        tail = _tail(agent_dir / "oracle.txt")
        return TrialOutcome(
            script_ok=False, script_details={"error": f"{exception_type}: {exception_message}", "log": tail}
        )
    graded = exception_type is None or exception_type in _VERIFIER_FAILURES
    if kind == "webharbor" and graded and (unprepared := _webharbor_unprepared(verifier_dir)):
        return TrialOutcome(infra=unprepared)
    if exception_type in _VERIFIER_FAILURES:
        return TrialOutcome(verdict=Verdict(error=f"{exception_type}: {_verifier_error_detail(kind, verifier_dir)}"))
    if exception_type is not None:
        return TrialOutcome(infra=f"{exception_type}: {exception_message}")
    if not rewards or "reward" not in rewards:
        return TrialOutcome(infra=f"the verifier ran but wrote no reward: {rewards!r}")
    if kind == "webharbor" and (broken := _webharbor_fault(verifier_dir, float(rewards["reward"]))):
        return TrialOutcome(verdict=Verdict(error=broken))
    score = float(rewards["reward"])
    checks = {k: v for k, v in rewards.items() if k != "reward"}
    return TrialOutcome(verdict=Verdict(score=score, success=score == 1.0, details={"checks": checks}))


def _tail(path: Path, n: int = 2000) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except OSError:
        return ""


def _verifier_error_detail(kind: str, verifier_dir: Path) -> str:
    """Why the verifier wrote no reward, from the evidence it left."""
    if kind == "wildawm":
        try:
            l1 = json.loads((verifier_dir / "l1_verdict.json").read_text())
        except (OSError, json.JSONDecodeError):
            return _tail(verifier_dir / "test-stdout.txt", 600)
        errors = {
            s["name"]: s.get("errors") or s["verdict"] for s in l1.get("scripts", []) if s["verdict"] != "failed"
        }
        return f"verdict {l1.get('verdict')}: {json.dumps(errors)[:600]}"
    return _tail(verifier_dir / "test-stderr.txt", 600)


def _webharbor_unprepared(verifier_dir: Path) -> str | None:
    """Why the patched test.sh's setup did not produce every input, or None when it did."""
    try:
        missing = json.loads((verifier_dir / "prepared.json").read_text())["missing"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return "test.sh recorded no preparation"
    return f"test.sh could not prepare the run: {missing} missing" if missing else None


def _webharbor_fault(verifier_dir: Path, reward: float) -> str | None:
    """Why a prepared WebHarbor run's verdict is unusable, or None for a valid verdict."""
    stderr = _tail(verifier_dir / "test-stderr.txt", 600)
    if "verifier_exit=124" in stderr:
        return f"verifier timed out: {stderr}"
    verdict = _last_json_object(_tail(verifier_dir / "verifier_stdout.txt", 10**6))
    if not isinstance(verdict, dict) or not isinstance(verdict.get("pass"), bool):
        return f"verifier printed no verdict with a boolean pass: {stderr}"
    if verdict.get("infra_error"):
        return f"{verdict.get('reason')}: {(verdict.get('evidence') or [''])[0]}"[:600]
    if reward != float(verdict["pass"]):
        return f"test.sh's reward {reward} disagrees with the verdict's pass {verdict['pass']}"
    return None


def _last_json_object(text: str) -> Any:
    """The verdict as test.sh's parse_verdict reads it: the whole stdout, else the last block opened by a lone `{`."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    lines = text.splitlines()
    for i in reversed([i for i, line in enumerate(lines) if line.strip() == "{"]):
        try:
            return json.loads("\n".join(lines[i:]))
        except json.JSONDecodeError:
            continue
    return None


def webharbor_test_sh(upstream: str) -> str:
    """WebHarbor's test.sh with the preparation record and the raw stdout kept; refuses a test.sh it does not know."""
    for anchor in (_WH_SETUP_START, _WH_VERIFIER_RUN, _WH_STDOUT_AFTER):
        if upstream.count(anchor) != 1:
            raise ValueError(f"WebHarbor test.sh no longer holds {anchor.strip()!r} exactly once")
    return (
        upstream.replace(_WH_SETUP_START, "set -euo pipefail\n")
        .replace(_WH_VERIFIER_RUN, _WH_RECORD_PREPARED + _WH_VERIFIER_RUN)
        .replace(_WH_STDOUT_AFTER, _WH_STDOUT_AFTER + _WH_KEEP_STDOUT)
    )


def task_files(
    kind: str, *, base_dir: Path, record: TaskRecord, script: Script | None, index: WorldIndex
) -> tuple[dict[str, str], set[str]]:
    """The files that turn the base task into this record's task, and the base files to leave out."""
    base_toml = (base_dir / "task.toml").read_text()
    instruction = record.instruction
    toml_values: dict[tuple[str, ...], str] = {
        ("task", "name"): f"cua-synth/{record.id}",
        ("task", "description"): instruction.splitlines()[0][:200],
    }
    if kind == "wildawm":
        if index.wildawm_contract:
            instruction = instruction.rstrip("\n") + "\n\n" + index.wildawm_contract.strip() + "\n"
        drop = {f"tests/{p.name}" for p in (base_dir / "tests").glob("*.py") if p.name not in WILDAWM_SDK_FILES}
        files = {f"tests/{name}": source for name, source in wildawm_checks(record.verifier).items()}
    else:
        module = tomllib.loads(base_toml)["environment"]["env"]["WH_VERIFY_MODULE"]
        drop = {f"tests/{module}.py"}
        files = {
            f"tests/{module}.py": _expect(record.verifier, "webharbor-verify").source,
            "tests/wh_verify.py": WEBHARBOR_VERIFY_KIT.read_text(),
            "tests/test.sh": webharbor_test_sh((base_dir / "tests/test.sh").read_text()),
        }
        if instruction.strip() != (base_dir / "instruction.md").read_text().strip():
            # A new task's question; an upstream task keeps its own, which some verifiers compare word for word.
            toml_values[("verifier", "env", "WH_TASK_QUES")] = record.instruction
    files["instruction.md"] = instruction
    files["task.toml"] = set_toml_values(base_toml, toml_values)
    files.update(solution_files(kind, script))
    drop |= {str(p.relative_to(base_dir)) for p in (base_dir / "solution").rglob("*") if p.is_file()}
    return files, drop


def wildawm_checks(verifier: Script) -> dict[str, str]:
    """A WildAWM verifier's check scripts by file name: one ``wildawm-check``, or a ``wildawm-checks`` JSON object
    of several (upstream tasks with more than one); WildAWM's wrapper passes a run only when every script passes."""
    if verifier.lang == "wildawm-check":
        return {WILDAWM_CHECK: verifier.source}
    if verifier.lang == "wildawm-checks":
        try:
            scripts = json.loads(verifier.source)
        except ValueError as e:
            raise CandidateError(f"wildawm-checks is not JSON: {e}") from e
        if not isinstance(scripts, dict) or not all(isinstance(v, str) for v in scripts.values()):
            raise CandidateError("wildawm-checks is a JSON object of check script sources by file name")
        bad = [n for n in scripts if not re.fullmatch(r"[A-Za-z0-9_]+\.py", n) or n in WILDAWM_SDK_FILES]
        if not scripts or bad:
            raise CandidateError(f"wildawm-checks needs one or more check script names, not {bad or 'none'}")
        return scripts
    raise CandidateError(f"expected a wildawm-check verifier, got {verifier.lang!r}")


def solution_files(kind: str, script: Script | None) -> dict[str, str]:
    if script is None:
        return {"solution/solve.sh": NO_OP}
    if script.lang == "bash":
        source = script.source if script.source.startswith("#!") else "#!/bin/bash\n" + script.source
        return {"solution/solve.sh": source}
    if kind == "wildawm" and script.lang == "wildawm-golden":
        return {
            "solution/golden.py": script.source,
            "solution/solve.sh": "#!/bin/bash\nset -euo pipefail\n" + WILDAWM_GOLDEN_RUN,
        }
    if kind == "webharbor" and script.lang == "webharbor-oracle":
        return {
            "solution/oracle.py": script.source,
            "solution/wh_oracle.py": WEBHARBOR_ORACLE_KIT.read_text(),
            "solution/solve.sh": "#!/bin/bash\nset -euo pipefail\ncd /solution\npython3 oracle.py\n",
        }
    raise CandidateError(f"a {kind} world runs no {script.lang!r} script")


def _expect(script: Script, lang: str) -> Script:
    if script.lang != lang:
        raise CandidateError(f"expected a {lang!r} verifier, got {script.lang!r}")
    return script


_TABLE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$")
_KEY = re.compile(r"^\s*([A-Za-z0-9_\-]+)\s*=")


def set_toml_values(text: str, values: dict[tuple[str, ...], str]) -> str:
    """Replace existing string keys in place, keeping the rest of the file byte for byte; refuse anything else."""
    lines, table, seen = text.splitlines(keepends=True), (), set()
    for i, line in enumerate(lines):
        if m := _TABLE.match(line):
            table = tuple(part.strip() for part in m.group(1).split("."))
        elif (m := _KEY.match(line)) and (key := (*table, m.group(1))) in values:
            if key in seen:
                raise ValueError(f"task.toml sets {'.'.join(key)} twice")
            lines[i] = f"{m.group(1)} = {_toml_string(values[key])}\n"
            seen.add(key)
    if missing := set(values) - seen:
        raise ValueError(f"task.toml has no {sorted('.'.join(k) for k in missing)}")
    out = "".join(lines)
    expected = tomllib.loads(text)
    for key, value in values.items():
        node = expected
        for part in key[:-1]:
            node = node[part]
        node[key[-1]] = value
    if tomllib.loads(out) != expected:
        raise ValueError("rewriting task.toml changed more than the keys it set")
    return out


def _toml_string(value: str) -> str:
    # JSON escapes every control character TOML forbids raw except DEL.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def materialize(base_dir: Path, dst: Path, *, files: dict[str, str], drop: set[str]) -> Path:
    """Write a task dir: the base's environment hard-linked (same content hash, so the same template), the rest copied."""
    dst.mkdir(parents=True)
    for src in sorted(base_dir.rglob("*")):
        rel = src.relative_to(base_dir)
        if src.is_dir() or str(rel) in drop or str(rel) in files:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.parts[0] == "environment":
            _link_or_copy(src, target)
        else:
            shutil.copy2(src, target)
    for rel, text in files.items():
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        if rel.endswith(".sh"):
            target.chmod(0o755)
    return dst


def _link_or_copy(src: Path, target: Path) -> None:
    try:
        os.link(src, target)
    except OSError:  # another filesystem
        shutil.copy2(src, target)


def emit_native(native: dict[str, Any], tasks_dir: Path, out_dir: Path) -> Path:
    """Write one emitted record's task dir under ``out_dir`` (a HARBOR_TASKS_DIR)."""
    instance_id = native["row"]["metadata"]["instance_id"]
    return materialize(
        tasks_dir / native["base_task"], out_dir / instance_id, files=native["files"], drop=set(native["drop"])
    )
