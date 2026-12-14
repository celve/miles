"""The Harbor-worlds adapter on CPU: index, task dirs, result mapping, the gate through it, upstream import and emit."""

import ast
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import tomllib
from examples.experimental.cua_synth.adapters import harbor_worlds_index as hwi
from examples.experimental.cua_synth.adapters.harbor_worlds import (
    WILDAWM_SCRIPT_API,
    HarborWorlds,
    TrialOutcome,
    accounts_note,
    classify,
    emit_native,
    materialize,
    set_toml_values,
    task_files,
    unscoped_writes,
)
from examples.experimental.cua_synth.adapters.harbor_worlds_tools import (
    corruptions,
    golden_minus,
    golden_writes,
    import_task,
    value_swap,
)
from examples.experimental.cua_synth.gate import run_gate
from examples.experimental.cua_synth.record import Probe, Provenance, Script, TaskRecord, Verdict
from examples.experimental.cua_synth.runner import SUBSTRATES, load
from examples.experimental.cua_synth.substrate import CandidateError, InfraError

from .harbor_fixtures import (
    CHECK,
    CONTRACT,
    CREDENTIALS,
    GOLDEN,
    _db,
    fake_signs_in,
    webharbor_seeds,
    webharbor_task,
    wildawm_task,
    wildawm_world,
)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    wildawm_task(tasks, "abc123-d3-h1")
    wildawm_task(tasks, "abc123-d3-m2")
    wildawm_task(tasks, "def456-d5-h1", persona="def456-kim", day=5, blob="b2")
    webharbor_task(tasks, 0)
    webharbor_task(tasks, 1, llm=True)
    webharbor_task(tasks, 2)
    world = wildawm_world(tmp_path / "unpacked")
    monkeypatch.setattr(hwi, "extract_world", lambda archive, dst: shutil.copytree(world, dst / "world"))
    monkeypatch.setattr(hwi, "signs_in", fake_signs_in)
    index = hwi.build_index(tasks, webharbor_seeds=webharbor_seeds(tmp_path), contract=CONTRACT)
    (tmp_path / "index.json").write_text(index.model_dump_json())
    return tmp_path, tasks, index


def _record(world_id, verifier, oracle, *, parent=None, family="f", probes=None) -> TaskRecord:
    return TaskRecord(
        id=f"harbor_worlds-{world_id}-x",
        substrate="harbor_worlds",
        world_id=world_id,
        world_family=family,
        split="train",
        instruction="Save the hotel and email Elena.",
        verifier=verifier,
        oracle=oracle,
        probes=probes or [Probe(name="p", kind="partial", script=Script(lang="bash", source="exit 0"))],
        provenance=Provenance(strategy="test", parent_task=parent),
    )


def test_index_groups_worlds_and_keeps_llm_verifiers_out(pool):
    _, _, index = pool
    by_id = {w.context.world.id: w for w in index.worlds}
    assert sorted(by_id) == ["webharbor.shop", "wildawm.abc123-d3", "wildawm.def456-d5"]
    assert by_id["wildawm.abc123-d3"].tasks == ["abc123-d3-h1", "abc123-d3-m2"]
    assert by_id["wildawm.abc123-d3"].context.world.family == "wildawm.abc123-sam-lee"
    assert by_id["webharbor.shop"].tasks == ["shop--0", "shop--2"]
    assert index.excluded == {"shop--1": "verifier calls an LLM (judge_answer)"}
    assert by_id["wildawm.abc123-d3"].instructions["abc123-d3-h1"] == "Plan the visit for abc123-d3-h1."


def test_wildawm_context_lists_each_app_and_real_records(pool):
    _, _, index = pool
    ctx = next(w.context for w in index.worlds if w.kind == "wildawm")
    assert ctx.apps == ["email", "slack", "web:google_map", "web:espn", "files"]
    email = ctx.state_schema["mcp"]["email"]["messages"]
    assert email["columns"] == ["id INTEGER", "to_recipients TEXT", "body TEXT"] and email["rows"] == 2
    assert email["sample"][0] == {"id": 1, "to_recipients": "elena@vela.com", "body": "hello"}
    assert email["sample"][1]["body"] == "x" * 60 + "…"
    assert "canvas_lms" not in ctx.state_schema["mcp"]
    assert ctx.state_schema["web"]["google_map"]["db"] == "gmaps.db"
    assert ctx.files == ["Documents/accounts.md", "Documents/credentials.md"]


def test_wildawm_context_names_the_user_each_app_acts_as(pool):
    _, _, index = pool
    world = next(w for w in index.worlds if w.kind == "wildawm")
    assert world.context.state_schema["acting_user"] == {
        "sign_in": ["Documents/credentials.md"],
        "mcp": {"slack": 2, "email": "user@example.com"},
        "web": {
            "google_map": {
                "id": 2,
                "email": "Sam.Lee@vela.com",
                "name": "Sam Lee",
                "lookup": "SELECT id FROM user WHERE email = 'Sam.Lee@vela.com'",
            }
        },
        "no_account": ["espn"],
    }
    assert world.user_owned == {"google_map": {"saved_list": ["user_id"]}, "espn": {"favorite": ["fan"]}}
    assert "slack messages.user_id, reactions.user_id" in WILDAWM_SCRIPT_API


def test_context_sheds_detail_to_fit_the_budget(pool):
    root, tasks, _ = pool

    def wildawm(budget):
        index = hwi.build_index(tasks, webharbor_seeds=root / "seeds", contract=CONTRACT, budget=budget)
        return next(w.context for w in index.worlds if w.kind == "wildawm")

    full = wildawm(10**6)
    assert full.state_schema["web"]["google_map"] == {
        "db": "gmaps.db",
        "tables": {
            "place": "id, name (1 rows)",
            "saved_list": "id, user_id, name (1 rows)",
            "user": "id, email, name, password_hash (2 rows)",
        },
    }
    first = wildawm(len(full.model_dump_json()) - 1)
    assert (
        first.state_schema["web"] == full.state_schema["web"]
        and "sample" in first.state_schema["mcp"]["email"]["messages"]
    )
    last = wildawm(100)
    assert last.state_schema["web"]["espn"] == {"db": "espn.db", "tables": ["favorite", "team", "users"]}
    assert last.state_schema["acting_user"] == full.state_schema["acting_user"]
    assert last.state_schema["web"]["google_map"] == full.state_schema["web"]["google_map"]
    assert "sample" not in last.state_schema["mcp"]["email"]["messages"] and last.apps == full.apps


def test_catalog_maps_upstream_tasks_to_worlds(pool):
    rows = hwi.catalog(pool[2])
    assert {
        "task_id": "shop--2",
        "world_id": "webharbor.shop",
        "instruction": "Find the kettle 2.",
        "app": "web:shop",
    } in rows
    assert {r["task_id"] for r in rows} == {"abc123-d3-h1", "abc123-d3-m2", "def456-d5-h1", "shop--0", "shop--2"}
    splits = {"wildawm.abc123-d3": "train", "wildawm.def456-d5": "held_out", "webharbor.shop": "train"}
    assert {r["task_id"] for r in hwi.catalog(pool[2], splits)} == {
        "abc123-d3-h1",
        "abc123-d3-m2",
        "shop--0",
        "shop--2",
    }


def test_llm_calls_follow_helpers_beside_the_module(tmp_path):
    d = webharbor_task(tmp_path, 1, llm=True)
    assert hwi.llm_calls(d / "tests", "verify_1") == {"judge_answer"}
    assert hwi.llm_calls(webharbor_task(tmp_path, 0) / "tests", "verify_0") == set()


def test_wildawm_task_dir_swaps_the_check_and_links_the_environment(pool, tmp_path):
    _, tasks, index = pool
    base = tasks / "abc123-d3-h1"
    record = _record(
        "wildawm.abc123-d3", Script(lang="wildawm-check", source="NEW CHECK"), Script(lang="bash", source="x")
    )
    oracle = Script(lang="wildawm-golden", source="print('golden')")
    files, drop = task_files("wildawm", base_dir=base, record=record, script=oracle, index=index)
    dst = materialize(base, tmp_path / "out", files=files, drop=drop)
    assert sorted(p.name for p in (dst / "tests").iterdir()) == [
        "_verify_sdk.py",
        "check.py",
        "test.sh",
        "verify_wrapper.py",
    ]
    assert (dst / "tests/check.py").read_text() == "NEW CHECK"
    assert (dst / "solution/golden.py").read_text() == "print('golden')"
    assert "restore_webharbor.sh" in (dst / "solution/solve.sh").read_text()
    assert (dst / "environment/world.tar.zst").stat().st_ino == (base / "environment/world.tar.zst").stat().st_ino
    assert (dst / "instruction.md").read_text().endswith(CONTRACT + "\n")
    before, after = tomllib.loads((base / "task.toml").read_text()), tomllib.loads((dst / "task.toml").read_text())
    assert after["task"]["name"] == f"cua-synth/{record.id}"
    del before["task"], after["task"]
    assert before == after


def test_untouched_check_runs_a_no_op_and_webharbor_gets_both_kits(pool, tmp_path):
    _, tasks, index = pool
    base = tasks / "shop--0"
    record = _record(
        "webharbor.shop", Script(lang="webharbor-verify", source="V"), Script(lang="webharbor-oracle", source="O")
    )
    files, drop = task_files("webharbor", base_dir=base, record=record, script=None, index=index)
    dst = materialize(base, tmp_path / "out", files=files, drop=drop)
    assert (dst / "solution/solve.sh").read_text() == "#!/bin/bash\ntrue\n"
    assert (dst / "tests/verify_0.py").read_text() == "V" and (dst / "tests/wh_verify.py").is_file()
    assert (dst / "tests/verify_lib.py").is_file()
    assert tomllib.loads((dst / "task.toml").read_text())["verifier"]["env"]["WH_TASK_QUES"] == record.instruction
    upstream = record.model_copy(update={"instruction": "Find the kettle 0.\n"})
    files, _ = task_files("webharbor", base_dir=base, record=upstream, script=None, index=index)
    assert tomllib.loads(files["task.toml"])["verifier"]["env"]["WH_TASK_QUES"] == "Find the <kettle>"
    files, _ = task_files("webharbor", base_dir=base, record=record, script=record.oracle, index=index)
    assert files["solution/oracle.py"] == "O" and "class Site" in files["solution/wh_oracle.py"]
    with pytest.raises(CandidateError, match="runs no 'wildawm-golden'"):
        task_files(
            "webharbor", base_dir=base, record=record, script=Script(lang="wildawm-golden", source=""), index=index
        )


def test_set_toml_values_changes_only_the_named_keys():
    text = '[task]\nname = "a"  \n# keep me\n[environment.env]\nX = "1"\nY = \'2\'\n'
    out = set_toml_values(text, {("task", "name"): 'b "q"', ("environment", "env", "Y"): "<3>"})
    assert out == '[task]\nname = "b \\"q\\""\n# keep me\n[environment.env]\nX = "1"\nY = "<3>"\n'
    with pytest.raises(ValueError, match="has no"):
        set_toml_values(text, {("task", "missing"): "x"})


def test_classify_maps_trials_to_gate_terms(tmp_path):
    v, a = tmp_path / "verifier", tmp_path / "agent"
    v.mkdir(), a.mkdir()
    (a / "oracle.txt").write_text("Traceback: boom")
    kw = dict(verifier_dir=v, agent_dir=a)
    failed = classify(
        "wildawm", exception_type="NonZeroAgentExitCodeError", exception_message="code 1", rewards=None, **kw
    )
    assert not failed.script_ok and "boom" in failed.script_details["log"]
    (v / "l1_verdict.json").write_text(
        json.dumps(
            {
                "verdict": "world_imperfect",
                "scripts": [{"name": "check.py", "verdict": "world_imperfect", "errors": {"c": "missing db"}}],
            }
        )
    )
    broken = classify("wildawm", exception_type="RewardFileNotFoundError", exception_message="", rewards=None, **kw)
    assert broken.script_ok and "missing db" in broken.verdict.error
    assert classify(
        "wildawm", exception_type="EnvironmentStartTimeoutError", exception_message="slow", rewards=None, **kw
    ).infra
    scored = classify(
        "wildawm", exception_type=None, exception_message="", rewards={"reward": 1, "check.py:a": 1}, **kw
    )
    assert scored.verdict == Verdict(score=1.0, success=True, details={"checks": {"check.py:a": 1}})
    assert (
        "recorded no preparation"
        in classify("webharbor", exception_type=None, exception_message="", rewards={"reward": 0}, **kw).infra
    )
    (v / "prepared.json").write_text(json.dumps({"missing": "/tmp/webharbor_run_dir/after_state.db"}))
    unprepared = classify(
        "webharbor", exception_type="RewardFileNotFoundError", exception_message="", rewards=None, **kw
    )
    assert "after_state.db missing" in unprepared.infra


class _ScriptedTrials(HarborWorlds):
    """Trials answer from the solve.sh each check's task dir holds, so the gate runs through the real session code."""

    def __init__(self, *a, outcomes, **kw):
        super().__init__(*a, **kw)
        self.outcomes, self.seen = outcomes, []

    def _trial(self, kind, task_dir):
        solve = (task_dir / "solution/solve.sh").read_text()
        self.seen.append(solve)
        outcome = self.outcomes(solve)
        if outcome.infra:
            raise InfraError(outcome.infra)
        return outcome


def _verdict(score):
    return TrialOutcome(verdict=Verdict(score=score, success=score == 1))


def test_gate_through_the_adapter_admits_rejects_and_aborts(pool):
    root, tasks, _ = pool
    record = _record(
        "wildawm.abc123-d3",
        Script(lang="wildawm-check", source="C"),
        Script(lang="bash", source="echo oracle"),
        probes=[Probe(name="wrong", kind="wrong_value", script=Script(lang="bash", source="echo wrong"))],
    )

    def substrate(rule):
        return _ScriptedTrials(str(root / "index.json"), str(tasks), work_dir=str(root / "work"), outcomes=rule)

    good = substrate(lambda s: _verdict(1 if "oracle" in s else 0))
    assert run_gate(good, record).status == "admitted"
    assert ["true" in good.seen[0], "oracle" in good.seen[1], "wrong" in good.seen[2]] == [True, True, True]
    assert not list((root / "work/tasks").iterdir())
    blind = substrate(lambda s: _verdict(0 if "true" in s else 1))
    assert run_gate(blind, record).reason == "probe_not_zero:wrong"
    crash = substrate(
        lambda s: TrialOutcome(script_ok=False, script_details={"error": "x"}) if "oracle" in s else _verdict(0)
    )
    assert run_gate(crash, record).reason == "oracle_error"
    down = substrate(lambda s: TrialOutcome(infra="sandbox gone"))
    result = run_gate(down, record, attempts=2)
    assert result.status == "aborted" and len(down.seen) == 2
    with pytest.raises(CandidateError, match="reset must be"):
        good.reset(good.open("wildawm.abc123-d3"), record.model_copy(update={"reset": {"x": 1}}))
    seeded = substrate(lambda s: _verdict(0))
    result = run_gate(seeded, record.model_copy(update={"reset": {"x": 1}}), attempts=3)
    assert result.status == "rejected" and result.reason.startswith("candidate_error:untouched: Harbor worlds")
    assert result.checks[0].attempts == 1 and not seeded.seen
    unparsable = record.model_copy(update={"verifier": Script(lang="wildawm-checks", source="{")})
    result = run_gate(seeded, unparsable, attempts=3)
    assert result.reason.startswith("candidate_error:untouched: wildawm-checks is not JSON") and not seeded.seen


SAVE = 'r.check("saved", lambda: w.web_new_rows({site!r}, {table!r}, where={where}, params=P), "id")\n'


@pytest.mark.parametrize(
    ("site", "table", "where", "rejected"),
    [
        ("google_map", "saved_list", "'name = ?'", "no new-row query on google_map.saved_list filters on user_id"),
        ("espn", "favorite", "'fan = ? AND team_id = ?'", "the persona has no espn account to act as"),
        ("google_map", "SAVED_LIST", "'name = ?'", "no new-row query on google_map.saved_list filters on user_id"),
        ("google_map", "Saved_List", "'name = ? AND USER_ID = ?'", None),
        ("google_map", "saved_list", "'name = ? AND USER_ID = ?'", None),
        ("google_map", "saved_list", "'name = ? AND user_id = (SELECT id FROM user WHERE email = ?)'", None),
        ("google_map", "saved_list", "LIST + ' AND user_id = ?'", None),
        ("google_map", "saved_list", "f'name = {N!r} AND user_id = ?'", None),
        ("google_map", "place", "'name = ?'", None),
    ],
)
def test_gate_rejects_a_verifier_that_leaves_user_owned_rows_unscoped(pool, site, table, where, rejected):
    root, tasks, _ = pool
    check = 'LIST = "name = ?"\nN = "Miami"\n' + SAVE.format(site=site, table=table, where=where)
    record = _record(
        "wildawm.abc123-d3", Script(lang="wildawm-check", source=check), Script(lang="bash", source="echo oracle")
    )
    substrate = _ScriptedTrials(
        str(root / "index.json"),
        str(tasks),
        work_dir=str(root / "work"),
        outcomes=lambda s: _verdict(int("oracle" in s)),
    )
    result = run_gate(substrate, record)
    if rejected is None:
        assert result.status == "admitted"
    else:
        assert result.reason == "verifier_error:untouched" and substrate.seen == []
        assert rejected in result.checks[0].details["error"]
        upstream = record.model_copy(
            update={"provenance": Provenance(strategy="upstream", parent_task="abc123-d3-h1")}
        )
        assert run_gate(substrate, upstream).status == "admitted"
        assert corruptions(upstream)["always_pass"].provenance.strategy == "corrupt:always_pass:upstream"
        generated_copy = corruptions(record)["always_pass"].model_copy(update={"verifier": record.verifier})
        assert generated_copy.provenance.strategy == "corrupt:always_pass:test"
        assert run_gate(substrate, generated_copy).reason == "verifier_error:untouched"


def test_vault_passwords_sign_in_against_bcrypt_hashes():
    bcrypt = pytest.importorskip("bcrypt")
    stored = bcrypt.hashpw(b"Maps!2027", bcrypt.gensalt(4)).decode()
    assert hwi.signs_in(stored, frozenset({"other", "Maps!2027"}))
    assert not hwi.signs_in(stored, frozenset({"other"})) and not hwi.signs_in("pbkdf2:x", frozenset({"other"}))
    vault = ["user,password\nsam,Pw1\n", "- **Password:** `Pw2`\nUsername: Sam\nsam@x.io"]
    assert hwi.vault_keys(vault, ["a.csv", "b.md"]) == ({"sam@x.io"}, {"sam"}, frozenset({"Pw1", "Pw2"}))


def test_a_site_where_the_vault_signs_in_to_two_accounts_is_ambiguous(tmp_path, monkeypatch):
    monkeypatch.setattr(hwi, "signs_in", fake_signs_in)
    world = wildawm_world(tmp_path)
    (world / "workspace/Documents/credentials.md").write_text(
        CREDENTIALS + "### work\n- sam@corp.com\n- Password: Corp1\n"
    )
    _db(
        world / "webharbor/booking.db",
        "CREATE TABLE user (id INTEGER PRIMARY KEY, email TEXT, password_hash TEXT)",
        [(1, "sam.lee@vela.com", "hash:Maps!2027"), (2, "sam@corp.com", "hash:Corp1")],
    )
    _db(world / "webharbor/booking.db", "CREATE TABLE saved (id INTEGER PRIMARY KEY, user_id INTEGER)", [(1, 1)])
    acting, owned = hwi.acting_user(world, {"booking": "booking.db"})
    assert acting["web"] == {} and acting["no_account"] == [] and acting["ambiguous"] == ["booking"]
    check = {"check.py": 'w.web_new_rows("booking", "saved", where="user_id = ?")'}
    assert unscoped_writes(check, acting, owned) == [
        "booking.saved rows belong to a user, and the vault signs in to several booking accounts"
    ]


def test_trimmed_sites_keep_the_owner_column_of_user_owned_tables():
    lines = {"saved_list": "id, user_id, name (1 rows)", "place": "id, name (1 rows)", "u": "id, user_ids (2 rows)"}
    assert hwi._table_names(lines) == ["place", "saved_list(user_id)", "u"]


def test_an_index_without_acting_users_is_refused(pool):
    root, tasks, index = pool
    for w in index.worlds:
        w.context.state_schema.pop("acting_user", None)
    (root / "old.json").write_text(index.model_dump_json())
    with pytest.raises(ValueError, match="rebuild the index"):
        HarborWorlds(str(root / "old.json"), str(tasks))


class _Overlapping(_ScriptedTrials):
    """Holds every gate's untouched trial until all have started, so the gates run their trials side by side."""

    def __init__(self, *a, gates, **kw):
        super().__init__(*a, **kw)
        self.started = threading.Barrier(gates, timeout=30)

    def _trial(self, kind, task_dir):
        solve = (task_dir / "solution/solve.sh").read_text()
        if solve.endswith("true\n"):
            self.started.wait()
        self.seen.append((threading.get_ident(), solve))
        return self.outcomes(solve)


def test_concurrent_gates_through_one_adapter_keep_their_sessions_apart(pool):
    root, tasks, _ = pool
    records = [
        _record(
            world,
            Script(lang="wildawm-check", source="C"),
            Script(lang="bash", source=f"echo oracle {name}"),
            probes=[Probe(name="wrong", kind="wrong_value", script=Script(lang="bash", source=f"echo wrong {name}"))],
        ).model_copy(update={"id": name})
        for world, name in (
            ("wildawm.abc123-d3", "good"),
            ("wildawm.abc123-d3", "bad"),
            ("wildawm.def456-d5", "other"),
        )
    ]
    substrate = _Overlapping(
        str(root / "index.json"),
        str(tasks),
        work_dir=str(root / "work"),
        gates=len(records),
        outcomes=lambda s: _verdict(1 if "oracle good" in s or "oracle other" in s else 0),
    )
    with ThreadPoolExecutor(len(records)) as threads:
        results = list(threads.map(lambda r: run_gate(substrate, r, attempts=1), records))
    assert [(g.status, g.reason) for g in results] == [
        ("admitted", None),
        ("rejected", "oracle_not_one"),
        ("admitted", None),
    ]
    by_thread = {}
    for thread, solve in substrate.seen:
        by_thread.setdefault(thread, []).append(solve)
    assert len(by_thread) == 3
    for solves in by_thread.values():
        names = {w for s in solves for w in ("good", "bad", "other") if w in s}
        assert len(names) == 1
    assert not list((root / "work/tasks").iterdir())


def test_wildawm_context_says_where_the_persona_can_write_web_rows(pool):
    root, tasks, index = pool
    api = HarborWorlds(str(root / "index.json"), str(tasks)).world_context("wildawm.abc123-d3").script_api
    assert "The persona has its own account on google_map." in api
    assert "no one account to act as on espn" in api and "(espn.favorite)" in api
    world = next(w for w in index.worlds if w.kind == "wildawm")
    acting = {**world.context.state_schema["acting_user"], "web": {}, "ambiguous": ["google_map"]}
    bare = world.model_copy(
        update={"context": world.context.model_copy(update={"state_schema": {"acting_user": acting}})}
    )
    note = accounts_note(bare)
    assert "has no account on any web site" in note and "espn, google_map:" in note
    assert "(espn.favorite, google_map.saved_list)" in note


def test_harbor_script_apis_ask_verifiers_to_check_that_nothing_else_changed(pool):
    root, tasks, _ = pool
    substrate = HarborWorlds(str(root / "index.json"), str(tasks))
    for world in ("wildawm.abc123-d3", "webharbor.shop"):
        assert "nothing else changed" in (api := substrate.world_context(world).script_api)
        assert "added, edited or deleted fails" in api
    assert "(w.after.q against w.baseline.q" in substrate.world_context("wildawm.abc123-d3").script_api
    assert "run.query(sql, initial=True)" in substrate.world_context("webharbor.shop").script_api


def test_runner_loads_the_substrate_and_context_carries_the_script_api(pool):
    root, tasks, _ = pool
    substrate = load("harbor_worlds", SUBSTRATES)(index=str(root / "index.json"), tasks_dir=str(tasks))
    assert len(substrate.list_worlds()) == 3
    assert "wildawm-golden" in substrate.world_context("wildawm.abc123-d3").script_api
    assert "wh_oracle" in substrate.world_context("webharbor.shop").script_api


def test_upstream_wildawm_import_makes_one_partial_probe_per_interface(pool):
    _, tasks, index = pool
    world = next(w for w in index.worlds if w.context.world.id == "wildawm.abc123-d3")
    record = import_task(tasks / "abc123-d3-h1", world, split="train", oracles=None)
    assert record.oracle == Script(lang="wildawm-golden", source=GOLDEN)
    assert [p.name for p in record.probes] == ["no_web", "no_mcp", "no_cli"]
    meta = {"sites": ["google_map"], "mcp_domains": ["email"], "interface_flow": "cli: x -> mcp: y -> web: z"}
    read_only_web = GOLDEN.replace("gmaps.db", "elsewhere")
    assert golden_writes(read_only_web, meta) == ["mcp", "cli"]
    assert golden_writes(GOLDEN, {**meta, "interface_flow": "mcp: y -> web: z"}) == ["web", "mcp"]
    assert record.provenance.parent_task == "abc123-d3-h1" and record.instruction == "Plan the visit for abc123-d3-h1."
    probe = golden_minus(GOLDEN, "mcp")
    assert (
        GOLDEN.rstrip() in probe
        and "cp -a /baseline/data/. /world/data/" in probe
        and probe.index("golden.py --work") < probe.index("cp -a")
    )
    assert json.loads(record.verifier.source) == {"check.py": CHECK}
    (tasks / "abc123-d3-h1/tests/check_more.py").write_text("MORE")
    two = import_task(tasks / "abc123-d3-h1", world, split="train", oracles=None)
    files, drop = task_files("wildawm", base_dir=tasks / "abc123-d3-h1", record=two, script=None, index=index)
    assert files["tests/check.py"] == CHECK and files["tests/check_more.py"] == "MORE"
    assert {"tests/check.py", "tests/check_more.py"} <= drop


def test_upstream_webharbor_import_needs_a_hand_written_oracle(pool, tmp_path):
    _, tasks, index = pool
    world = next(w for w in index.worlds if w.kind == "webharbor")
    with pytest.raises(ValueError, match="no hand-written oracle"):
        import_task(tasks / "shop--0", world, split="train", oracles=tmp_path)
    (tmp_path / "shop--0.json").write_text(
        json.dumps({"oracle": "O", "probes": [{"name": "wrong", "kind": "wrong_value", "source": "W"}]})
    )
    record = import_task(tasks / "shop--0", world, split="train", oracles=tmp_path)
    assert record.verifier.source.startswith("from verify_lib import check") and record.probes[0].script.source == "W"


def test_corruptions_always_pass_and_swap_every_checked_value_the_oracle_writes():
    bundle = Script(lang="wildawm-checks", source=json.dumps({"a.py": "x = 'not written'\n", "check.py": CHECK}))
    record = _record("wildawm.abc123-d3", bundle, Script(lang="wildawm-golden", source=GOLDEN))
    copies = corruptions(record)
    assert "RESULT_JSON" in copies["always_pass"].verifier.source and copies["always_pass"].id.endswith("-always_pass")
    scripts = json.loads(copies["value_swap"].verifier.source)
    assert scripts["a.py"] == "x = 'not written'\n"
    swapped = scripts["check.py"]
    ast.parse(swapped)
    assert "'The Standard Spa Miami Beach swapped'" in swapped and "'March 9 swapped'" in swapped
    assert '"The Standard Spa Miami Beach"' not in swapped and '"elena"' in swapped
    assert value_swap("x = 'only in the verifier 1'\n", "nothing shared") is None
    # A value in a branch the oracle does not take is swapped along with the one it does take.
    two_paths = "card = 'Blue Kettle 2L by Acme'\nanswer = 'Blue Kettle 2L'\n"
    oracle = Script(lang="webharbor-oracle", source="site.answer('Blue Kettle 2L by Acme, so Blue Kettle 2L')")
    webharbor = _record("webharbor.shop", Script(lang="webharbor-verify", source=two_paths), oracle)
    assert corruptions(webharbor)["value_swap"].verifier.source == (
        "card = 'Blue Kettle 2L by Acme swapped'\nanswer = 'Blue Kettle 2L swapped'\n"
    )
    accented = "note = 'Elena Vásquez — CFO'; to = 'elena@vela.com'\n"
    assert value_swap(accented, "Elena Vásquez — CFO wrote elena@vela.com") == (
        "note = 'Elena Vásquez — CFO swapped'; to = 'elena@vela.com swapped'\n",
        2,
    )


def test_native_row_and_emitted_dir_round_trip(pool, tmp_path):
    root, tasks, _ = pool
    substrate = HarborWorlds(str(root / "index.json"), str(tasks))
    record = _record(
        "webharbor.shop",
        Script(lang="webharbor-verify", source="V"),
        Script(lang="webharbor-oracle", source="O"),
        parent="shop--2",
    )
    native = json.loads(json.dumps(substrate.to_native(record)))
    assert native["row"] == {
        "prompt": record.instruction,
        "metadata": {"instance_id": record.id, "agent_name": "openwebrl"},
    }
    assert native["base_task"] == "shop--2"
    dst = emit_native(native, tasks, tmp_path / "emitted")
    assert dst.name == record.id and (dst / "tests/verify_2.py").read_text() == "V"
    assert (dst / "solution/oracle.py").read_text() == "O"
