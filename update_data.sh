#!/bin/bash
# Refresh the app's data from the local database: player-season tables and the per-ball explorer table.
# Run it after the daily scrape and t20_metrics.py (bcci_commentary/daily.sh calls it). The running app
# picks the new files up on its own; no restart needed.
#   CRICKET_DB=/path/to/cricket.db ./update_data.sh
set -e
cd "$(dirname "$0")"
export CRICKET_DB="${CRICKET_DB:-$HOME/Cric_analytics/bcci_commentary/cricket.db}"
echo "=== app data update $(date)"
.venv/bin/python metrics/export_seasons.py
.venv/bin/python metrics/ball_tags.py | grep -E "wrote|check"
echo "app data up to date"

# publish the refreshed season tables to GitHub (and the per-ball file, as a release file); PUSH=0 skips this.
# Only these data files are committed, so other work in progress in this folder is never swept in.
# Pushes use a deploy key for this repo only (~/.ssh/t20_deploy, set in git config core.sshCommand), not the
# macOS keychain, which a background job can't unlock. Revoke it on GitHub: repo Settings > Deploy keys.
SEASONS="app/data/batting_seasons.csv app/data/bowling_seasons.csv app/data/summary.json"
if [ "${PUSH:-1}" = "1" ] && ! git diff --quiet -- $SEASONS; then
  export GIT_TERMINAL_PROMPT=0  # never wait for a password in the background job
  git commit -q -m "Daily data refresh: season tables, $(date +%F)" -- $SEASONS
  git push -q 2>/dev/null || { git pull -q --rebase --autostash && git push -q; } \
    && echo "season tables pushed to GitHub" || echo "push FAILED: committed locally, will go out with the next push"
else
  echo "season tables unchanged or PUSH=0: nothing to push"
fi

# replace the per-ball file on the "data" release; the hosted Batter and Bowler explorers download it daily.
# gh needs a token a background job can read: set GH_TOKEN (fine-grained, Contents: write on this repo only).
if [ "${PUSH:-1}" = "1" ]; then
  gh release upload data app/data/balls.parquet --clobber -R Jagadish-Alavala/t20-cricket-analytics 2>/dev/null \
    && echo "per-ball file published" || echo "per-ball upload FAILED: the hosted explorers keep yesterday's data"
fi
