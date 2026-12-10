#!/bin/bash
# WebHarbor verifier entrypoint. Runs in the agent's container (shared mode)
# as root, after Harbor uploaded tests/ to /tests.
set -uo pipefail
RUN_DIR=/tmp/webharbor_run_dir
rm -rf "$RUN_DIR"; mkdir -p "$RUN_DIR"

python3 /tests/build_trajectory.py --run_dir "$RUN_DIR"
cp /var/lib/webharbor/initial.db "$RUN_DIR/initial.db"
cp "/opt/WebSyn/${WH_SITE}/instance/${WH_DB_NAME}" "$RUN_DIR/after.db"
# Frozen-snapshot layouts some packaged verifiers expect in addition to the
# root copies: site-named DBs under initial_state/ and after_state/, and the
# flat initial_state.db / after_state.db pair.
mkdir -p "$RUN_DIR/initial_state" "$RUN_DIR/after_state"
cp /var/lib/webharbor/initial.db "$RUN_DIR/initial_state/${WH_DB_NAME}"
cp "/opt/WebSyn/${WH_SITE}/instance/${WH_DB_NAME}" "$RUN_DIR/after_state/${WH_DB_NAME}"
cp /var/lib/webharbor/initial.db "$RUN_DIR/initial_state.db"
cp "/opt/WebSyn/${WH_SITE}/instance/${WH_DB_NAME}" "$RUN_DIR/after_state.db"

# Verifiers are written for the repository layout, sites/<site>/verify/, and some
# read files next to it (../tasks.jsonl, site modules, instance_seed/). Rebuild
# that layout inside the site directory and run the verifier from there.
SITE_DIR="/opt/WebSyn/${WH_SITE}"
rm -rf "$SITE_DIR/verify" && mkdir -p "$SITE_DIR/verify"
cp -r /tests/. "$SITE_DIR/verify/"
cp /tests/tasks.jsonl "$SITE_DIR/tasks.jsonl"

# Some verifiers were written to run on a host next to the site container and read its
# databases with `docker cp <container>:<path> <dest>` or run `docker exec <container> <cmd>`.
# Here they already run inside that container, so a stand-in docker CLI maps both to
# local commands, whatever the container name.
SHIM_DIR=/tmp/webharbor_bin
mkdir -p "$SHIM_DIR"
cat > "$SHIM_DIR/docker" <<'SHIM'
#!/bin/bash
local_path() { case "$1" in /*|.*) printf '%s' "$1" ;; *:*) printf '%s' "${1#*:}" ;; *) printf '%s' "$1" ;; esac; }
case "${1:-}" in
  cp) exec cp -a "$(local_path "$2")" "$(local_path "$3")" ;;
  exec) shift; while [ "${1:-}" = "-i" ] || [ "${1:-}" = "-t" ] || [ "${1:-}" = "-it" ]; do shift; done; shift; exec "$@" ;;
  *) echo "webharbor docker stand-in: unsupported command: $*" >&2; exit 1 ;;
esac
SHIM
chmod 755 "$SHIM_DIR/docker"

VERDICT_JSON=$(cd "$SITE_DIR/verify" && PATH="$SHIM_DIR:$PATH" timeout 240 python3 "$SITE_DIR/verify/${WH_VERIFY_MODULE}.py" \
  --run_dir "$RUN_DIR" > /tmp/verdict_stdout.txt 2> /tmp/verifier_stderr.txt; \
  echo "verifier_exit=$?" >> /tmp/verifier_stderr.txt) || true
VERDICT_JSON=$(cat /tmp/verdict_stdout.txt 2>/dev/null || true)

mkdir -p /logs/verifier
cp /tmp/verifier_stderr.txt /logs/verifier/test-stderr.txt 2>/dev/null || true
printf '%s\n' "$VERDICT_JSON" > /logs/verifier/verifier_verdict.json
cp /var/log/site_access.jsonl /logs/verifier/site_access.jsonl 2>/dev/null || true
REWARD=$(python3 - <<'PY'
import json

def parse_verdict(raw):
    try:
        v = json.loads(raw)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    lines = raw.splitlines()
    starts = [i for i, l in enumerate(lines) if l.strip() == "{"]
    for i in reversed(starts):
        try:
            return json.loads("\n".join(lines[i:]))
        except Exception:
            continue
    return {"pass": False}

verdict = parse_verdict(open("/logs/verifier/verifier_verdict.json").read())
evidence = verdict.get("evidence") or []
n_pass = 0
n_fail = 0
for e in evidence:
    if isinstance(e, dict):
        if e.get("pass"):
            n_pass += 1
        else:
            n_fail += 1
    else:
        s = str(e)
        if s.startswith("PASS") or s.lstrip("[").startswith("PASS"):
            n_pass += 1
        elif s.startswith("FAIL") or s.lstrip("[").startswith("FAIL"):
            n_fail += 1
# Harbor reward.json must be a numeric key-value object.
reward = {
    "reward": 1 if verdict.get("pass") else 0,
    "checks_total": n_pass + n_fail,
    "checks_passed": n_pass,
    "checks_failed": n_fail,
}
json.dump(reward, open("/logs/verifier/reward.json", "w"), indent=1)
json.dump(verdict, open("/logs/verifier/verifier_verdict.json", "w"), indent=1)
print(reward["reward"])
PY
)
echo "webharbor verifier reward: $REWARD"
[ "$REWARD" = "1" ]
