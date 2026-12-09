#!/bin/bash
# @file    deploy.sh
#          Deploys the novamac launcher to people (public_html/novamac/): index.html, app.js, favicon.svg and
#          work.js (a copy of js/dcp-work.js). The people server sends no Cache-Control, so browsers keep old
#          scripts; index.html is stamped with ?v=<content hash> on each script so a changed file gets a new URL.
#          Previous live files are backed up on people in ~/backups/novamac-<date-time>/. rsync, no --delete.
#          Usage: bash app/deploy.sh      (from the repo root)
# @author  Dan Desjardins, with Claude
# @date    2026-12-09
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
cp app/app.js app/favicon.svg "$OUT/"
cp js/dcp-work.js "$OUT/work.js"
hash() { md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -c1-32; }
HA=$(hash "$OUT/app.js" | cut -c1-10)
HW=$(hash "$OUT/work.js" | cut -c1-10)
sed -e "s#<script src=\"work.js[^\"]*\"></script>#<script src=\"work.js?v=$HW\"></script>#" \
    -e "s#<script src=\"app.js[^\"]*\"></script>#<script src=\"app.js?v=$HA\"></script>#" app/index.html > "$OUT/index.html"
grep -q "work.js?v=$HW" "$OUT/index.html" && grep -q "app.js?v=$HA" "$OUT/index.html"
STAMP=$(date +%Y-%m-%d-%H%M)
ssh people "mkdir -p ~/backups/novamac-$STAMP && cd public_html/novamac && cp index.html app.js work.js favicon.svg ~/backups/novamac-$STAMP/ 2>/dev/null || true"
rsync -a "$OUT/index.html" "$OUT/app.js" "$OUT/work.js" "$OUT/favicon.svg" people:public_html/novamac/
echo "deployed: app.js?v=$HA work.js?v=$HW (backup ~/backups/novamac-$STAMP on people)"
