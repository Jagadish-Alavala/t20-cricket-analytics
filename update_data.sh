#!/bin/bash
# Refresh the app's data from the local database: player-season tables and the per-ball explorer table.
# Run it after the daily scrape and t20_metrics.py (bcci_commentary/daily.sh calls it). The running app
# picks the new files up on its own; no restart needed.
#   CRICKET_DB=/path/to/cricket.db ./update_data.sh
set -eo pipefail
cd "$(dirname "$0")"
export CRICKET_DB="${CRICKET_DB:-$HOME/Cric_analytics/bcci_commentary/cricket.db}"
echo "=== app data update $(date)"
.venv/bin/python metrics/refresh.py
echo "app data up to date"
# batter, bowler and ground cheat sheets (non-fatal: the page keeps the last good file)
.venv/bin/python metrics/cheat_sheets.py 2>/dev/null || echo "cheat sheets FAILED: the page keeps the last build"

# sync Gold Parquet + Star Dimensions in cricket_warehouse (strictly read-only on CRICKET_DB, ~5s; non-fatal)
WAREHOUSE_ETL="${WAREHOUSE_ETL:-$HOME/Cric_analytics/cricket_warehouse/build_warehouse.py}"
if [ "${SYNC_WAREHOUSE:-1}" = "1" ] && [ -f "$WAREHOUSE_ETL" ]; then
  .venv/bin/python "$WAREHOUSE_ETL" --source-db "$CRICKET_DB" --skip-commentary \
    && echo "cricket_warehouse Gold + Dimensions synced (read-only)" \
    || echo "warehouse sync skipped/failed (non-fatal)"
fi

# publish the refreshed season tables to GitHub (and the per-ball file, as a release file); PUSH=0 skips this.
# Only these data files are committed, so other work in progress in this folder is never swept in.
# Pushes use a deploy key for this repo only (~/.ssh/t20_deploy, set in git config core.sshCommand), not the
# macOS keychain, which a background job can't unlock. Revoke it on GitHub: repo Settings > Deploy keys.
SEASONS="app/data/batting_seasons.csv app/data/bowling_seasons.csv app/data/summary.json"
# the cheat sheets join them once that file has been committed by hand; an untracked path would fail the commit below
git ls-files --error-unmatch app/data/cheat_sheets.json >/dev/null 2>&1 && SEASONS="$SEASONS app/data/cheat_sheets.json"
if [ "${PUSH:-1}" = "1" ] && ! git diff --quiet -- $SEASONS; then
  export GIT_TERMINAL_PROMPT=0  # never wait for a password in the background job
  git commit -q -m "Daily data refresh: season tables, $(date +%F)" -- $SEASONS
  git push -q 2>/dev/null || { git pull -q --rebase --autostash && git push -q; } \
    && echo "season tables pushed to GitHub" || echo "push FAILED: committed locally, will go out with the next push"
else
  echo "season tables unchanged or PUSH=0: nothing to push"
fi

# replace the per-ball file on the "data" release; the hosted Batter and Bowler explorers download it daily.
# A background job can't unlock the keychain, so gh uses a fine-grained token (Contents: write on this repo only)
# kept in a file only you can read. launchd's PATH has no /opt/homebrew/bin, hence the fallback path for gh.
TOKEN_FILE="$HOME/.config/t20-analytics/gh_token"
GH="$(command -v gh || echo /opt/homebrew/bin/gh)"
if [ "${PUSH:-1}" = "1" ]; then
  [ -z "$GH_TOKEN" ] && [ -r "$TOKEN_FILE" ] && GH_TOKEN="$(cat "$TOKEN_FILE")" && export GH_TOKEN
  out=$("$GH" release upload data app/data/balls.parquet --clobber -R Jagadish-Alavala/t20-cricket-analytics 2>&1) \
    && echo "per-ball file published" \
    || { echo "per-ball upload FAILED (token missing or expired? $TOKEN_FILE): the hosted explorers keep the last upload"
         echo "$out" | sed 's/^/  gh: /'; }
fi
