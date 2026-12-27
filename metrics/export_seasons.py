"""Player-season tables for the app's Player value and Compare pages (app/data/*_seasons.csv).

Reads the t20_batting and t20_bowling views that t20_metrics.py builds, keeping all seasons for career totals.

  CRICKET_DB=/path/to/cricket.db python metrics/export_seasons.py
"""
import json, os, sqlite3
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "app" / "data"
COLS = "league, year, {who}_key AS player_key, {who} AS player, inns, balls, wp_balls, {runs}, {rate}, {outs}, ROUND(impact, 1) impact, ROUND(raa, 1) raa, " \
       "ROUND(waa, 2) waa, ROUND(raa_100, 1) raa_100, ROUND(wpa, 2) wpa, ROUND(wpa_100, 2) wpa_100, " \
       "ROUND(impact_rate, 1) impact_100, ROUND(adj_impact_rate, 1) adj_impact_100, ROUND(avg_leverage, 3) avg_leverage"


def main(db):
    con = sqlite3.connect(db)
    bat = pd.read_sql(f"SELECT {COLS.format(who='batter', runs='runs', rate='sr', outs='outs')} "
                      "FROM t20_batting WHERE batter <> ''", con)
    bowl = pd.read_sql(f"SELECT {COLS.format(who='bowler', runs='runs_conceded runs', rate='econ', outs='wkts')}, legal_balls "
                       "FROM t20_bowling WHERE bowler <> ''", con)
    assert len(bat) > 1000 and len(bowl) > 1000, "season tables look empty: has t20_metrics.py run?"
    for df, name in ((bat, "batting_seasons.csv"), (bowl, "bowling_seasons.csv")):
        if df.duplicated(["league","year","player_key"]).any():
            raise ValueError(f"Duplicate player IDs in {name}")
        df = df.sort_values(["league", "year", "player"], kind="stable")  # fixed order: daily diffs show only real changes
        df.to_csv(OUT / f"{name}.tmp", index=False)
        os.replace(OUT / f"{name}.tmp", OUT / name)  # swap in whole, so the running app never reads half a file
    m, n, last = con.execute("SELECT COUNT(DISTINCT match_id), COUNT(*), MAX(start_date) FROM t20_ball_metrics").fetchone()
    summary = {"matches": m, "deliveries": n, "first_year": int(bat.year.min()), "last_year": int(bat.year.max()),
               "latest_match": str(last)[:10]}
    summary["wides"] = con.execute("SELECT COUNT(*) FROM t20_wides").fetchone()[0]
    summary["sparse_ca"] = con.execute("SELECT SUM(sparse_ca) FROM t20_ball_metrics").fetchone()[0] + con.execute("SELECT SUM(sparse_ca) FROM t20_wides").fetchone()[0]
    cur = con.execute("SELECT * FROM t20_parameters")
    summary["parameters"] = dict(zip([c[0] for c in cur.description],cur.fetchone()))
    con.close()
    (OUT / "summary.json.tmp").write_text(json.dumps(summary, indent=1))
    os.replace(OUT / "summary.json.tmp", OUT / "summary.json")
    print(f"seasons: {len(bat):,} batting, {len(bowl):,} bowling; {m:,} matches up to {summary['latest_match']}")


if __name__ == "__main__":
    main(os.environ.get("CRICKET_DB", "cricket.db"))
