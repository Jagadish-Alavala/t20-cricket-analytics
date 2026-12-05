"""Player-season tables for the app's Player value and Compare pages (app/data/*_seasons.csv).

Reads the t20_batting and t20_bowling views that t20_metrics.py builds, keeping player-seasons with 30+ balls.

  CRICKET_DB=/path/to/cricket.db python metrics/export_seasons.py
"""
import json, os, sqlite3
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "app" / "data"
COLS = "league, year, {who} AS player, inns, balls, {runs}, {rate}, {outs}, ROUND(impact, 1) impact, ROUND(raa, 1) raa, " \
       "ROUND(waa, 2) waa, ROUND(raa_100, 1) raa_100, ROUND(wpa, 2) wpa, ROUND(wpa_100, 2) wpa_100"


def main(db):
    con = sqlite3.connect(db)
    bat = pd.read_sql(f"SELECT {COLS.format(who='batter', runs='runs', rate='sr', outs='outs')} "
                      "FROM t20_batting WHERE balls >= 30 AND batter <> ''", con)
    bowl = pd.read_sql(f"SELECT {COLS.format(who='bowler', runs='runs_conceded runs', rate='econ', outs='wkts')} "
                       "FROM t20_bowling WHERE balls >= 30 AND bowler <> ''", con)
    assert len(bat) > 1000 and len(bowl) > 1000, "season tables look empty: has t20_metrics.py run?"
    for df, name in ((bat, "batting_seasons.csv"), (bowl, "bowling_seasons.csv")):
        df = df.sort_values(["league", "year", "player"], kind="stable")  # fixed order: daily diffs show only real changes
        df.to_csv(OUT / f"{name}.tmp", index=False)
        os.replace(OUT / f"{name}.tmp", OUT / name)  # swap in whole, so the running app never reads half a file
    m, n, last = con.execute("SELECT COUNT(DISTINCT match_id), COUNT(*), MAX(start_date) FROM t20_ball_metrics").fetchone()
    summary = {"matches": m, "deliveries": n, "first_year": int(bat.year.min()), "last_year": int(bat.year.max()),
               "latest_match": str(last)[:10]}
    (OUT / "summary.json.tmp").write_text(json.dumps(summary, indent=1))
    os.replace(OUT / "summary.json.tmp", OUT / "summary.json")
    print(f"seasons: {len(bat):,} batting, {len(bowl):,} bowling; {m:,} matches up to {summary['latest_match']}")


if __name__ == "__main__":
    main(os.environ.get("CRICKET_DB", "cricket.db"))
