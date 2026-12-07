#!/bin/bash
# Restore the world's WebHarbor DBs into the served sites and verify what each site serves.
# WildAWM's restore_webharbor.sh, requiring each restart to succeed, plus one case: a site whose app
# rewrites derived fields of its seed on every start (DERIVED below) is accepted once the rewrite settles.
set -euo pipefail

WORLD=${WILDAWM_WORLD_DIR:-/world}
WEBHARBOR_ROOT=${WILDAWM_WEBHARBOR_ROOT:-/opt/WebSyn}
SITES_JSON=${WILDAWM_WEBHARBOR_SITES:-/opt/webharbor-config/sites.json}
CONTROL_URL=${WILDAWM_CONTROL_URL:-http://127.0.0.1:8101}
SETTLE_SEC=${WILDAWM_RESTORE_SETTLE_SEC:-2}
LOG_DIR=/tmp/wildawm-logs
mkdir -p "$LOG_DIR"

# Mirrors DB_FILE_BY_SITE in wildawm/webharbor/lib.py.
python3 -I - "$SITES_JSON" > /tmp/wildawm-harbor-sites.txt <<'PY'
import json, sys
DB_FILE_BY_SITE = {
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
config = json.loads(open(sys.argv[1]).read())
for site in config["sites"]:
    print(f"{site['id']} {DB_FILE_BY_SITE[site['id']]}")
PY

# POST /restart/<site> answers 200 only once the respawned site serves (WebHarbor control_server.py).
restart() {
    [ "$(curl -s -X POST "$CONTROL_URL/restart/$1" -o "/tmp/restart-$1.json" -w '%{http_code}' || true)" = 200 ]
}

# Exit 0 iff the served DB is the seed except for cells its app's startup derives: arxiv's
# backfill_affiliations() fills empty affiliations, github's post_seed_tweaks() recounts topic repos.
only_derived_changes() {
    python3 -I - "$1" "$2" "$3" <<'PY'
import sqlite3, sys
site, seed_path, served_path = sys.argv[1:]
DERIVED = {
    ("arxiv", "papers", "author_affiliations_json"): lambda seed: seed in (None, "", "[]"),
    ("github", "topic", "repos_count"): lambda seed: True,
}
def open_ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)
seed, served = open_ro(seed_path), open_ro(served_path)
schema = "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
if seed.execute(schema).fetchall() != served.execute(schema).fetchall():
    sys.exit(1)
for (table,) in seed.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
    columns = [c[1] for c in seed.execute(f'PRAGMA table_info("{table}")')]
    query = f'SELECT rowid, * FROM "{table}" ORDER BY rowid'
    before, after = seed.execute(query).fetchall(), served.execute(query).fetchall()
    if [r[0] for r in before] != [r[0] for r in after]:
        sys.exit(1)
    for old, new in zip(before, after):
        for column, a, b in zip(columns, old[1:], new[1:]):
            allowed = DERIVED.get((site, table, column))
            if a != b and not (allowed and allowed(a)):
                sys.exit(1)
PY
}

while read -r SITE DBFILE; do
    SOURCE="$WORLD/webharbor/$DBFILE"
    if [ ! -f "$SOURCE" ]; then
        echo "[restore_webharbor] FATAL: world is missing $SOURCE" >&2
        exit 1
    fi
    for SUBDIR in instance_seed instance; do
        TARGET="$WEBHARBOR_ROOT/$SITE/$SUBDIR/$DBFILE"
        mkdir -p "$(dirname "$TARGET")"
        cp -f "$SOURCE" "$TARGET"
    done
    if restart "$SITE"; then RESTARTED=1; else RESTARTED=0; fi
    EXPECTED=$(sha256sum "$SOURCE" | cut -d' ' -f1)
    SERVED="$WEBHARBOR_ROOT/$SITE/instance/$DBFILE"
    for ATTEMPT in $(seq 1 8); do
        sleep "$SETTLE_SEC"
        if [ "$RESTARTED" = 1 ] && [ -f "$SERVED" ]; then
            ACTUAL=$(sha256sum "$SERVED" | cut -d' ' -f1)
            if [ "$ACTUAL" = "$EXPECTED" ]; then
                echo "[restore_webharbor] $SITE: served sha256 matches world seed (attempt $ATTEMPT)"
                continue 2
            fi
            # A second start without a fresh copy shows whether the startup rewrite has settled.
            if restart "$SITE" && [ "$(sha256sum "$SERVED" | cut -d' ' -f1)" = "$ACTUAL" ] \
                && only_derived_changes "$SITE" "$SOURCE" "$SERVED"; then
                cp -f "$SERVED" "$SOURCE"
                echo "[restore_webharbor] $SITE: serves the world seed with the fields its app derives on start, stable across a restart (attempt $ATTEMPT); world copy updated"
                continue 2
            fi
        fi
        echo "[restore_webharbor] $SITE: served bytes mismatch or failed restart (attempt $ATTEMPT); restarting" >&2
        cp -f "$SOURCE" "$SERVED"
        if restart "$SITE"; then RESTARTED=1; else RESTARTED=0; fi
    done
    echo "[restore_webharbor] FATAL: $SITE never served the world seed bytes" >&2
    exit 1
done < /tmp/wildawm-harbor-sites.txt
echo "[restore_webharbor] all sites restored and verified" | tee -a "$LOG_DIR/restore.log"
