"""Independent score conservation and metric checks against the local derived tables."""
import argparse
import json
import sqlite3
from pathlib import Path
import pandas as pd


def audit(db, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True) as c:
        c.execute("PRAGMA temp_store=FILE")
        summary = pd.read_sql("""
        SELECT count(*) events,sum(wide) wides,
          sum(case when not wide and (exp_bat is null or exp_bat<0 or exp_runs is null or exp_runs<exp_bat
              or exp_wkts not between 0 and 1 or exp_bowler_wkt not between 0 and exp_wkts
              or exp_wkts is null or exp_bowler_wkt is null or adj_bat is null or adj_bowl is null) then 1 else 0 end) invalid_expected,
          sum(case when wp_valid then wp_before is null or wp_after is null or wpa is null
              or wp_before not between 0 and 1 or wp_after not between 0 and 1 or leverage not between -1e-9 and 1.000000001
              else wp_before is not null or wp_after is not null or wpa is not null end) invalid_wp,
          sum(wicket_value < -1e-9 or remaining_after > remaining_before+1e-9 or remaining_after < 0) invalid_resources,
          max(abs(raa+exp_bat-bat_runs)) raa_error, max(abs(raa_runs+exp_runs-conceded)) charge_error,
          max(abs(waa+is_wicket-exp_wkts)) waa_error,
          max(abs(impact-runs-remaining_after+remaining_before)) impact_error,
          max(abs(bowl_impact-impact-(is_wicket-bowler_wkt)*wicket_value)) bowling_credit_error,
          max(abs(wpa+wp_before-wp_after)) wpa_error,
          max(abs(wpa+bowler_wpa)) filter(where is_wicket=bowler_wkt) bowler_wpa_error,
          max(abs(wkt_impact+wicket_value)) filter(where is_wicket and out_key<>batter_key) nonstriker_error,
          sum(adj_bat-impact+wkt_impact) adjusted_bat_error,
          sum(adj_bowl+bowl_impact) adjusted_bowl_error,
          sum(wide and wp_valid and abs(wpa)>1e-9) wides_moving_wp,
          sum(is_wicket>bowler_wkt and abs(wpa+bowler_wpa)>1e-9) field_adjusted_events,
          sum(wide and innings=2 and wp_valid and score_before+runs>=target) winning_wides
        FROM t20_events""",c).to_dict("records")[0]
        # Continuity is expected inside a stable target/overs segment. A rain
        # revision is a new state, whose jump cannot be credited to a player.
        segments = pd.read_sql("""
        WITH groups AS (
        SELECT e.match_id,e.innings,e.league,e.year,e.target,e.balls_left+e.balls_before schedule,
               e.wp_valid, min(seq) first_seq,max(seq) last_seq, sum(runs) runs,
               sum(is_wicket) wkts,sum(legal) legal,sum(impact) impact,sum(wpa) wpa
          FROM t20_events e GROUP BY 1,2,5,6)
        SELECT g.*,a.remaining_before,b.remaining_after,a.wp_before,b.wp_after,
          b.score_before+b.runs-a.score_before-g.runs AS score_error,
          b.wkts_before+b.is_wicket-a.wkts_before-g.wkts AS wicket_error,
          b.balls_before+b.legal-a.balls_before-g.legal AS balls_error,
          g.impact-g.runs-b.remaining_after+a.remaining_before AS impact_error,
          g.wpa-b.wp_after+a.wp_before AS wpa_error,
          CASE WHEN p.clean AND g.innings=2 THEN abs(b.wp_after-(1-p.won_batting_first)) END AS terminal_error
        FROM groups g JOIN t20_events a ON a.match_id=g.match_id AND a.innings=g.innings AND a.seq=g.first_seq
        JOIN t20_events b ON b.match_id=g.match_id AND b.innings=g.innings AND b.seq=g.last_seq
        JOIN t20_par p ON p.match_id=g.match_id""",c)
        summary["clean_matches"]=c.execute("select count(*) from t20_par where clean").fetchone()[0]
        summary["validated_chases"]=int(segments.terminal_error.count())
        segments.to_csv(folder/"innings_checks.csv",index=False)
        for col in segments.filter(regex="_error$"):
            summary["segment_"+col] = float(segments[col].abs().max())
        summary["suppressed_innings"]=len(segments[segments.wp_valid.eq(0)].drop_duplicates(["match_id","innings"]))
        (folder/"checks.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        print(summary)
        errors = [k for k,v in summary.items() if (k.startswith('invalid_') or k.endswith('_error')) and (v is None or abs(v)>1e-6)]
        if errors or summary["clean_matches"]!=summary["validated_chases"]:
            raise ValueError(f"Inspect checks.json before refresh: {errors}")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db")
    parser.add_argument("folder",type=Path)
    a=parser.parse_args()
    audit(a.db,a.folder)
