"""Repeat the Stage 2 Impact ranking experiment at a single Jan 2025 cutoff."""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

if __package__:
    from . import t20_metrics as tm, player_skill as ps
else:
    import t20_metrics as tm
    import player_skill as ps


def validate_impact(data, db, out):
    with sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True) as con:
        m=pd.read_sql("""SELECT match_id,start_date,league,year,ground,first_total
           FROM t20_par WHERE clean=1 AND balls1=120 AND balls2=120""",con).set_index("match_id")
    start=pd.Timestamp("2025-01-01")
    history=pd.to_datetime(m.start_date.str[:10])<start
    n=data.date.searchsorted(start)
    assert data.date.is_monotonic_increasing
    d=data[["match_id","season","innings","before","balls_before","down","legal","team_wkt",
            "bowler_wkt","out_key","batter_key","bowler_key","runs"]].copy()
    d=d.rename(columns={"before":"score_before","down":"wkts_before"})
    for key in ("out_key","batter_key","bowler_key"):
        d[key]=d[key].astype(object)
    d["legal"]=d.legal.astype(bool)
    d["first_total"]=d.match_id.map(m.first_total)
    par=tm.nested_par(m.assign(first_total=m.first_total.where(history))).par
    p=tm.fit_dl(d.iloc[:n].query('innings==1'))
    scale=tm.solve_lam(p,par.to_numpy(),p[8])
    lam=d.match_id.map(pd.Series(scale,index=m.index)).to_numpy()
    b=120-d.balls_before.to_numpy()
    w=d.wkts_before.to_numpy()
    after=b-d.legal.to_numpy()
    base=tm.R(p,b,w,lam)
    remaining=tm.R(p,after,w+d.team_wkt.to_numpy(),lam)
    safe=tm.R(p,after,w,lam)
    d["impact"]=d.runs+remaining-base
    other=d.team_wkt.eq(1)&d.out_key.notna()&d.out_key.ne(d.batter_key)
    d["wkt_impact"]=np.where(other,remaining-safe,0.)
    d["bowl_impact"]=np.where(d.team_wkt.gt(d.bowler_wkt),d.runs+safe-base,d.impact)
    d["bat"]=d.impact-d.wkt_impact
    d["bowl"]=-d.bowl_impact
    train=d.iloc[:n].copy()
    train["adj_bat"],train["adj_bowl"]=tm.adjusted_impact(train)
    codes=ps.encode(data)
    w=2.**(-((start-data.date.iloc[:n]).dt.days.to_numpy()/730))
    results=[]
    for role,key,player,sign in [("bat","batter_key","striker",1),("bowl","bowler_key","bowling_player",-1)]:
        g=train.groupby(key)
        past=pd.DataFrame({"past":g.size(),"raw":g[role].mean(),"adjusted":g["adj_"+role].mean()})
        # Centre the run-scoring trend on its training average, in Impact units.
        tempo=data.tempo.to_numpy()
        offset=sign*(tempo-np.average(tempo[:n],weights=w))
        for label,block in [("without_opponent",{player:ps.PLAYERS[player]}),("joint",ps.PLAYERS)]:
            model=ps.fit(codes,train[role],w,offset,{**ps.CONTEXT,**block})
            past[label]=pd.Series(model[1][player][codes[player][:n]],index=train[key]).groupby(level=0).first()
        for year,f in d.iloc[n:].groupby("season"):
            future=f.groupby(key)[role].agg(["size","mean"])
            comp=past.join(future,how="inner")
            comp=comp[(comp.past>=100)&(comp["size"]>=100)&~comp.index.str.startswith("?:")]
            if len(comp)<2:
                continue
            row=dict(year=year,role=role,players=len(comp))
            for label in ["raw","adjusted","without_opponent","joint"]:
                row[label]=comp[label].corr(comp["mean"],method="spearman")
            results.append(row)
    results=pd.DataFrame(results)
    results.to_csv(out/"impact_validation.csv",index=False)
    print(results.round(4))
