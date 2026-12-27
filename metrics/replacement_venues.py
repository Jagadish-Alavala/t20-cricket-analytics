"""Test venue weighting on the same players, at the same venue, in later games."""
import pandas as pd
import numpy as np
from metrics.replacements import OUT, read_balls, performance, bootstrap
from app.replacement_math import distances


def ground_rates(d,role):
    bat = role=="batting"
    name = "batter" if bat else "bowler"
    den = "bf" if bat else "legal"
    field = "bat_runs" if bat else "conceded"
    x = d[d.site.notna()&d[name+"_ok"]].copy()
    x["pp"] = x[den]*x.balls_before.lt(36)
    x["death"] = x[den]*x.balls_before.ge(90)
    x["four_six"] = x.bat_runs.isin([4,6]).astype(int)
    x["dot"] = x[field].eq(0)*x[den]
    g = x.groupby(["league","edition","site",name+"_key"],observed=True)
    t = g.agg(balls=(den,"sum"),runs=(field,"sum"),credit=("bowler_wkt","sum"),
              pp_share=("pp","sum"),death_share=("death","sum"),four_six=("four_six","sum"),dot=("dot","sum"))
    t = t[t.balls>=30].copy()
    for k in ["credit","four_six","dot","pp_share","death_share"]:
        t[k] = t[k]*(1 if k.endswith("_share") else 100)/t.balls
    t["rate"] = t.runs*(100 if bat else 6)/t.balls
    t["wk_rate"] = np.nan if bat else t.credit
    t = t.reset_index().rename(columns={"league":"destination","edition":"season",name+"_key":"player_key"})
    t["season"] = t.season.astype(int)
    t["role"] = role
    return t


def evaluate_venues():
    p = pd.read_parquet(OUT/"profiles.parquet")
    sites = pd.read_csv(OUT/"conditions.csv")
    sites = sites[sites.season.ne(0)]
    mixes = sites[sites.site.eq("League mix")].set_index(["destination","season"])
    d,_ = read_balls()
    d = d[d.league.isin(p.destination.unique())]
    actual = pd.concat([ground_rates(d,r) for r in ("batting","bowling")])
    join = ["destination","season","role","player_key"]
    # Eligibility is retrospective. The score uses only the historical player vector.
    z = actual[join+["site"]].merge(p,on=join,validate="m:1").merge(
        sites[["destination","season","site"]],on=["destination","season","site"],validate="m:1")
    ref = actual.set_index(["destination","season","role","site","player_key"]).sort_index()
    out = []
    for (dest,year,role,site,usage,family),g in z.groupby(["destination","season","role","site","usage","family"]):
        if len(g)<4:
            continue
        g = g.sort_values("player_key").reset_index(drop=True)
        ground = sites[(sites.destination==dest)&(sites.season==year)&(sites.site==site)].iloc[0]
        assert pd.Timestamp(ground.through)<g.cutoff.min()
        q = g[["destination","season","role","player_key","site","player","usage","family","cutoff"]].copy()
        metrics = performance(ref.loc[(dest,year,role,site)].loc[g.player_key])
        for label,setting in [("default",mixes.loc[(dest,year)]),("ground",ground)]:
            choice = distances(g,setting)["replacement"].argmin(axis=1)
            q[label+"_pick"] = g.player_key.to_numpy()[choice]
            q[label+"_loss"] = metrics["loss"][np.arange(len(g)),choice]
            q[label+"_gap"] = metrics["rate_gap"][np.arange(len(g)),choice]
        q["changed"] = q.default_pick.ne(q.ground_pick)
        out.append(q)
    f = pd.concat(out,ignore_index=True)
    rows = []
    for role,g in f.groupby("role"):
        for year,t in [("Pooled",g),*g.groupby("season")]:
            low,high = bootstrap(t,"loss","ground","default")
            rows.append(dict(role=role,season=year,n=len(t),editions=t.groupby(["destination","season"]).ngroups,
                       venues=t.site.nunique(),changed=t.changed.sum(),default_loss=t.default_loss.mean(),
                       ground_loss=t.ground_loss.mean(),low=low,high=high))
    f.to_csv(OUT/"venue_cases.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"venue_validation.csv",index=False)


if __name__=="__main__":
    evaluate_venues()
