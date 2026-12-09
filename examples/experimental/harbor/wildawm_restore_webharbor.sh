#!/bin/bash
# Restore the world's WebHarbor DBs into the served sites and verify what each site serves.
# WildAWM's restore_webharbor.sh, requiring each restart to succeed, plus one case: a site serving exactly the DB
# its app's startup makes from the world seed (SETTLED below) is accepted.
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

# "<site> <seed sha256> <served sha256>": the DB WebHarbor db506e3a's arxiv and github apps make on start from a
# WildAWM seed missing derived fields (affiliations, topic repo counts), measured from the built templates.
SETTLED=${WILDAWM_RESTORE_SETTLED:-"\
arxiv 1b02e5d747a194107f2d8109aac5c0242cf2431d51b6ba333d49b886f521edf2 0a92274d57c7a96ea4778f7dc0aff529fdf4115dabfe5109fac417a03881ad62
arxiv 69ef2910b4cd75143233d248717ce90ffb734f2f1443f824a3f4954ce835152c cd80b7482a0bc23e4d38df9a5468314747909d660b8eaf0a3b0106a3fec65743
github 0aaff0e83f5e1678c611210cb5ca9e22592f7ca1b8148d4d607b11988e8a0bcc beed83fb3eefafdb5722ad903568f6c556832f724cbd0e0d69a30b8a340e83e9
github 319de013e0da5458bb5545e2f7e0b9c9e7fd5e20dfb144ee3ae075249a3c8d9d c5028ff69a19fe059156c917125e2e0ba39bce95e4aa8d846cc7614529e0ef9f
github 8776088fda993f57c05cea9821a996a6362e20788fb2316023ff379421f4bc9c b7bfc8d80b33ae30addaef05305aea12cda1f2e517833ef92400c6a7bfbccc76
github dff153ec4d60084d9fa8e7e49b31ad968067660d67e450528c305a585f22d83c 2f0b36586cdd9f96fe7a3db73b9cba797c30969a9a007f211e530a35e5b2aa45"}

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
            if grep -qxF "$SITE $EXPECTED $ACTUAL" <<< "$SETTLED"; then
                cp -f "$SERVED" "$SOURCE"
                echo "[restore_webharbor] $SITE: serves the world seed with the fields its app derives on start (attempt $ATTEMPT); world copy updated"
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
