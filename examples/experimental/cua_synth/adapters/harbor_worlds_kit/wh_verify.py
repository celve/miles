"""Verifier kit for generated WebHarbor tasks, the same on every site (stdlib only).

Copied into ``tests/`` beside a ``webharbor-verify`` module. The task's ``test.sh`` (root, after the agent finished)
rebuilds the run from evidence the agent cannot write: the site's access log, the agent's final answer and
termination record, and copies of the seed DB (``initial.db``) and the served DB (``after.db``). It then runs
``python3 <module>.py --run_dir <dir>`` and reads one JSON object from stdout: ``pass`` gives the reward, and
``infra_error`` marks the verdict unusable (the verifier broken, or an input missing), never a 0.

    from wh_verify import Run
    run = Run.load()
    run.check("visited_detail", run.visited("/file/mountain-stream"))
    run.check("answer_names_file", run.answer_has("Mountain Stream in Late Summer.mp3"))
    run.check("one_favorite_added", len(run.added_rows("favorites", "user_id = ?", (1,))) == 1)
    run.check("files_unchanged", run.unchanged("files"))
    run.finish()
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def _norm(text) -> str:
    """Case-folded letters, digits and combining marks, every other run of characters one space."""
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    kept = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text)
    return " ".join(kept.split())


# Scripts written without spaces between words, where a term may sit anywhere inside the answer.
_UNSPACED = ("CJK", "HIRAGANA", "KATAKANA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN")


def _unspaced(char: str) -> bool:
    return unicodedata.name(char, "").startswith(_UNSPACED)


class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.traj = json.loads((run_dir / "trajectory.json").read_text(encoding="utf-8"))
        self.task_id = os.environ.get("WH_TASK_ID", "")
        self.checks: dict[str, bool] = {}
        self.evidence: list[str] = []

    @classmethod
    def load(cls) -> "Run":
        p = argparse.ArgumentParser()
        p.add_argument("--run_dir", required=True)
        args, _ = p.parse_known_args()
        run_dir = Path(args.run_dir)
        missing = [n for n in ("trajectory.json", "initial.db", "after.db") if not (run_dir / n).is_file()]
        if missing:
            _fail("input_missing", f"{run_dir} lacks {', '.join(missing)}")
        try:
            return cls(run_dir)
        except (OSError, ValueError) as e:
            _fail("trajectory_unreadable", str(e))

    # ---- what the agent did
    @property
    def final_answer(self) -> str:
        return str(self.traj.get("final_answer") or "").strip()

    @property
    def finished(self) -> bool:
        return self.traj.get("terminated") is True and self.traj.get("termination_reason") == "agent_done"

    def urls(self) -> list[str]:
        """Every site URL the agent opened, in order (from the site's own access log)."""
        return [str(s.get("url")) for s in self.traj.get("steps") or [] if s.get("url")]

    def paths(self) -> list[str]:
        return [urlsplit(u).path.rstrip("/") or "/" for u in self.urls()]

    def visited(self, path: str) -> bool:
        """Whether the agent opened exactly this path (query ignored)."""
        return (path.rstrip("/") or "/") in self.paths()

    def visited_prefix(self, prefix: str) -> bool:
        return any(p.startswith(prefix) for p in self.paths())

    def query_values(self, path: str, key: str) -> list[str]:
        """The values of query parameter ``key`` on every visit to ``path`` (e.g. a search's ``q``)."""
        out = []
        for u in self.urls():
            parts = urlsplit(u)
            if (parts.path.rstrip("/") or "/") == (path.rstrip("/") or "/"):
                out += parse_qs(parts.query).get(key, [])
        return out

    def answer_has(self, *terms) -> bool:
        """Every term appears in the final answer, ignoring case and punctuation; a tuple or list means any of them.

        A term stands as whole words, except at an end in a script written without spaces (Chinese, Japanese, Thai)."""
        answer = _norm(self.final_answer)

        def flat(term):
            return [x for t in term for x in flat(t)] if isinstance(term, (list, tuple)) else [term]

        if empty := [t for t in flat(terms) if not any(unicodedata.category(c)[0] in "LN" for c in _norm(t))]:
            raise ValueError(f"answer terms {empty!r} have no letters or digits")

        def hit(term) -> bool:
            if isinstance(term, (list, tuple)):
                return any(hit(t) for t in term)
            t = _norm(term)
            start = "" if _unspaced(t[0]) else r"(?<!\S)"
            end = "" if _unspaced(t[-1]) else r"(?!\S)"
            return re.search(start + re.escape(t) + end, answer) is not None

        return bool(answer) and all(hit(t) for t in terms)

    # ---- the site's state
    def query(self, sql: str, params=(), *, initial: bool = False) -> list[dict]:
        """Rows of ``sql`` on the served DB after the run, or on the untouched seed with ``initial=True``."""
        db = self.dir / ("initial.db" if initial else "after.db")
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def added_rows(self, table: str, where: str = "1=1", params=()) -> list[dict]:
        """Rows of ``table`` matching ``where`` after the run whose primary key the seed does not hold."""
        key = self._key(table)
        before = {r["_k"] for r in self.query(f'SELECT {key} AS _k FROM "{table}"', initial=True)}
        rows = self.query(f'SELECT *, {key} AS _k FROM "{table}" WHERE {where}', params)
        return [{k: v for k, v in r.items() if k != "_k"} for r in rows if r["_k"] not in before]

    def changed_rows(self, table: str) -> list[tuple[dict, dict]]:
        """(before, after) for every row of ``table`` present in both whose values differ."""
        key = self._key(table)
        before = {r["_k"]: r for r in self.query(f'SELECT *, {key} AS _k FROM "{table}"', initial=True)}
        out = []
        for r in self.query(f'SELECT *, {key} AS _k FROM "{table}"'):
            if r["_k"] in before and before[r["_k"]] != r:
                out.append(
                    (
                        {k: v for k, v in before[r["_k"]].items() if k != "_k"},
                        {k: v for k, v in r.items() if k != "_k"},
                    )
                )
        return out

    def unchanged(self, *tables: str) -> bool:
        """Whether each table (every table when none is named) holds exactly its seed rows."""
        names = tables or [
            r["name"]
            for r in self.query("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        ]
        return all(
            sorted(map(repr, self.query(f'SELECT * FROM "{t}"', initial=True)))
            == sorted(map(repr, self.query(f'SELECT * FROM "{t}"')))
            for t in names
        )

    def _key(self, table: str) -> str:
        cols = [r["name"] for r in self.query(f'PRAGMA table_info("{table}")')]
        if not cols:
            raise ValueError(f"no table {table!r}")
        return "id" if "id" in cols else "rowid"

    # ---- the verdict
    def check(self, name: str, ok, evidence: str = "") -> bool:
        self.checks[name] = bool(ok)
        self.evidence.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {evidence}"[:400])
        return bool(ok)

    def finish(self) -> None:
        """Print the verdict: pass only when the run finished with an answer or a write and every check passed."""
        self.check("run_finished", self.finished, f"termination={self.traj.get('termination_reason')!r}")
        ok = bool(self.checks) and all(self.checks.values())
        _emit({"task_id": self.task_id, "pass": ok, "evidence": self.evidence})
        raise SystemExit(0 if ok else 1)


def _emit(verdict: dict) -> None:
    print(json.dumps(verdict, ensure_ascii=False, indent=1))


def _fail(reason: str, detail: str) -> None:
    _emit(
        {
            "task_id": os.environ.get("WH_TASK_ID", ""),
            "pass": False,
            "infra_error": True,
            "reason": reason,
            "evidence": [f"[FAIL] {reason}: {detail}"],
        }
    )
    raise SystemExit(1)


def guard(main) -> None:
    """Run ``main(run)``; a verifier that raises reports itself broken instead of failing the agent."""
    run = Run.load()
    try:
        main(run)
    except Exception as e:  # noqa: BLE001 — any error in the verifier's own code is the verifier's
        _emit(
            {
                "task_id": run.task_id,
                "pass": False,
                "infra_error": True,
                "reason": "verifier_error",
                "evidence": [f"[FAIL] {type(e).__name__}: {e}"],
            }
        )
        sys.exit(1)
    run.finish()
