"""Build current scorecards locally. Validate before replacing the visible exports."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import ball_tags, export_seasons
    from .reconcile import reconcile
    from .audit_metrics import audit as audit_metrics
else:
    import ball_tags
    import export_seasons
    from reconcile import reconcile
    from audit_metrics import audit as audit_metrics

FILES = ("batting_seasons.csv", "bowling_seasons.csv", "balls.parquet", "summary.json")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def audit(folder):
    summary = json.loads((folder / "summary.json").read_text())
    d = pd.read_parquet(folder / "balls.parquet", columns=[
        "match_id","innings","seq","league","year","batter_key","bowler_key",
        "runs","bat_runs","conceded","wide","legal","out","team_wkt","bowler_wkt",
        "event_kind","out_key","model_out","team_wpa","impact","wpa","b_impact","b_wpa","unfaced_impact","unfaced_wpa","balls_before","waa","raa","b_raa","b_waa"])
    require(d.team_wpa.dropna().between(-1,1).all(),"Invalid team WPA")
    missing_wp = d.team_wpa.isna().groupby([d.match_id,d.innings],observed=True)
    require(missing_wp.any().eq(missing_wp.all()).all(),"Partially missing innings WPA")
    require(len(d) == summary["deliveries"] + summary["wides"], "Export size mismatch")
    require(d.match_id.nunique() == summary["matches"], "Match count mismatch")
    require(not d.duplicated(["match_id","innings","seq"]).any(), "Duplicate delivery")
    require((d.wide.sum() == summary["wides"]) and not ((d.wide==1) & ((d.runs<1)|(d.legal!=0)|(d.bat_runs!=0))).any(), "Invalid wide")
    require(((d.runs>=d.conceded)&(d.conceded>=d.bat_runs)&(d.bat_runs>=0)).all(), "Invalid scoring components")
    require((d.bowler_wkt<=d.team_wkt).all(), "Wicket assigned without team dismissal")
    require(not ((d.legal==0)&(d.wide==0)&(d.bowler_wkt==1)).any(), "Bowler wicket on no-ball")
    require(not ((d.event_kind=="retired hurt")&(d.team_wkt==1)).any(), "Retired hurt counted as out")
    team_only = d.event_kind.isin(["retired out", "run out", "timed out", "hit the ball twice", "obstructing the field"])
    require(not (team_only & d.bowler_wkt.eq(1)).any(), "Bowler credited for a team-only wicket")
    innings = d.groupby(["match_id","innings"],observed=True,sort=False)
    require((innings.legal.cumsum()-d.legal==d.balls_before).all(), "Wrong ball state")
    totals = innings.agg(balls=("legal","sum"),outs=("team_wkt","sum"))
    flags = (totals.balls>120)|(totals.outs>10)
    quality = {"Innings":len(totals), "Innings with conflicting limits or targets, WP suppressed":int(missing_wp.all().sum()),"Innings above 120 legal balls or 10 wickets":int(flags.sum()),
               "Retired hurt events excluded":int(d.event_kind.eq("retired hurt").sum())}
    for side in ["batting","bowling"]:
        bat = side=="batting"
        key = "batter_key" if bat else "bowler_key"
        keys = ["league","year",key]
        seasons = pd.read_csv(folder / f"{side}_seasons.csv").rename(columns={"player_key":key})
        group = (d[d.wide==0] if bat else d).groupby(keys,observed=True)
        agg = group.agg(total=("bat_runs" if bat else "conceded","sum"),valid=("legal","sum"),
                        dismissals=("out" if bat else "bowler_wkt","sum"),attempts=("seq","size"),
                        wides=("wide","sum"), wicket_delta=("waa" if bat else "b_waa","sum"), above=("raa" if bat else "b_raa","sum"))
        for name in ("impact","wpa"):
            agg[name+"_sum"] = group[name if bat else "b_"+name].sum()
        agg["wp_count"] = group["wpa" if bat else "b_wpa"].count()
        participation = d[keys+["match_id"]]
        if bat:
            victims = d.loc[d.team_wkt.eq(1),keys+["match_id","innings","out_key"]].copy()
            victims[key] = victims.out_key.astype("string").fillna(victims[key].astype("string"))
            require(not victims.duplicated(["match_id","innings",key]).any(), "Player dismissed twice in the same innings")
            participation = pd.concat([participation, victims.drop(columns=["innings","out_key"])])
            actual = victims.groupby(keys,observed=True).size().rename("actual")
            counted = victims.loc[d.loc[victims.index,"wide"].eq(0)].groupby(keys,observed=True).size()
            allocated = d.groupby(keys,observed=True).model_out.sum()
        appearances = participation.groupby(keys,observed=True).match_id.nunique().rename("observed_inns")
        agg = agg.reindex(appearances.index,fill_value=0)
        agg["observed_inns"] = appearances
        if bat:
            agg["counted"] = counted.reindex(agg.index,fill_value=0)
            agg["allocated"] = allocated.reindex(agg.index,fill_value=0)
            agg["actual"] = actual.reindex(agg.index,fill_value=0)
            for metric in ("impact","wpa"):
                loss = d.loc[victims.index,"unfaced_"+metric].groupby(
                    [victims[k] for k in keys],observed=True).sum()
                agg[metric+"_sum"] += loss.reindex(agg.index,fill_value=0)
        merged = seasons.merge(agg,on=keys,how="outer",validate="1:1",indicator=True)
        missing = merged._merge.ne("both")
        quality[f"{side.title()} unmatched seasons"] = int(missing.sum())
        m = merged[~missing]
        require(len(m)>1000, f"Insufficient {side} data")
        require((m.runs==m.total).all() and (m.balls==m.attempts-m.wides).all(), f"Wrong {side} runs or workload")
        require((m.inns==m.observed_inns).all(), f"{side} innings disagree")
        if not bat:
            require((m.legal_balls==m.valid).all() and (m.wkts==m.dismissals).all(), "Bowling totals disagree")
            rate = 6*m.total / m.valid.replace(0,np.nan)
            require(np.allclose(m.econ,rate,atol=.00501,equal_nan=True), "Economy mismatch")
        else:
            require(m.outs.eq(m.actual).all(), "Batting victim totals disagree")
            require(np.allclose(m.sr,100*m.runs/m.balls.replace(0,np.nan),atol=.00501,equal_nan=True), "Strike rate mismatch")
            quality["Batting seasons requiring event-level dismissals"] = int(m.outs.ne(m.dismissals).sum())
            require((m.outs <= m.inns).all(), "Dismissals exceed innings")
            quality["Seasons with more dismissals than innings"] = int(m.outs.gt(m.inns).sum())
        require(np.allclose(m.impact,m.impact_sum,atol=.0551), f"{side} Impact mismatch")
        require(m.wp_balls.eq(m.wp_count).all(), f"{side} WPA support mismatch")
        require(np.allclose(m.wpa.fillna(0),m.wpa_sum,atol=.00551), f"{side} WPA mismatch")
        waa = m.wicket_delta + m.allocated - m.counted if bat else m.wicket_delta
        require(np.allclose(m.waa,waa,atol=.0051), f"{side} WAA mismatch")
        require(np.allclose(m.raa,m.above,atol=.056), f"{side} RAA mismatch")
    quality["Wide wickets with uncertain bowler credit"] = int(((d.wide == 1) & (d.team_wkt == 1) & d.event_kind.isna()).sum())
    root = Path(__file__).resolve().parents[2]
    reference = root/"stage2_reconciliation"/"innings.csv"
    if reference.is_file():
        quality.update(reconcile(folder/"balls.parquet",reference,root/"scorecard_repair"))
    summary["quality"] = quality
    print(quality)
    (folder/"summary.json").write_text(json.dumps(summary,indent=1))
    return totals[flags]


def promote(folder, destination):
    for name in FILES:
        os.replace(folder/name,destination/name)


def main(db):
    dest = export_seasons.OUT
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        try:
            export_seasons.OUT = folder
            ball_tags.OUT = folder/"balls.parquet"
            ball_tags.check()
            export_seasons.main(db)
            ball_tags.build(db)
            audit_metrics(db,Path(__file__).resolve().parents[2]/"stage2_metrics")
            audit(folder)
            promote(folder,dest)
        finally:
            export_seasons.OUT = dest
            ball_tags.OUT = dest/"balls.parquet"


if __name__ == "__main__":
    main(os.environ["CRICKET_DB"])
