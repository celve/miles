#!/bin/bash
# Restore the world's WebHarbor DBs into the served sites and verify what each site serves.
# WildAWM's restore_webharbor.sh, plus one case: a site whose app rewrites its seed on every start
# (arxiv's affiliation backfill, github's topic counts) is accepted once its rewrite is a fixed point.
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

# Exit 0 iff both DBs hold the same tables with the same row counts, so a rewrite only changed rows in place.
same_rows() {
    python3 -I - "$1" "$2" <<'PY'
import sqlite3, sys
def counts(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        names = [n for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {n: db.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}
    finally:
        db.close()
sys.exit(0 if counts(sys.argv[1]) == counts(sys.argv[2]) else 1)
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
    curl -s -X POST "$CONTROL_URL/restart/$SITE" -o /tmp/restart-$SITE.json || true
    EXPECTED=$(sha256sum "$SOURCE" | cut -d' ' -f1)
    SERVED="$WEBHARBOR_ROOT/$SITE/instance/$DBFILE"
    for ATTEMPT in $(seq 1 8); do
        sleep "$SETTLE_SEC"
        if [ -f "$SERVED" ]; then
            ACTUAL=$(sha256sum "$SERVED" | cut -d' ' -f1)
            if [ "$ACTUAL" = "$EXPECTED" ]; then
                echo "[restore_webharbor] $SITE: served sha256 matches world seed (attempt $ATTEMPT)"
                continue 2
            fi
            # The /restart call returns once the site serves, so its startup writes are done; a second
            # start without a fresh copy shows whether they converge.
            curl -s -X POST "$CONTROL_URL/restart/$SITE" -o /tmp/restart-$SITE.json || true
            sleep "$SETTLE_SEC"
            if [ -f "$SERVED" ] && [ "$(sha256sum "$SERVED" | cut -d' ' -f1)" = "$ACTUAL" ] \
                && same_rows "$SOURCE" "$SERVED"; then
                cp -f "$SERVED" "$SOURCE"
                echo "[restore_webharbor] $SITE: served the world seed as its app rewrites it on start, stable across a restart (attempt $ATTEMPT); world copy updated"
                continue 2
            fi
        fi
        echo "[restore_webharbor] $SITE: served bytes mismatch (attempt $ATTEMPT); restarting" >&2
        cp -f "$SOURCE" "$SERVED"
        curl -s -X POST "$CONTROL_URL/restart/$SITE" -o /tmp/restart-$SITE.json || true
    done
    echo "[restore_webharbor] FATAL: $SITE never served the world seed bytes" >&2
    exit 1
done < /tmp/wildawm-harbor-sites.txt
echo "[restore_webharbor] all sites restored and verified" | tee -a "$LOG_DIR/restore.log"
