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
