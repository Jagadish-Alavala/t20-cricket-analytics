"""Stage 7. Contextual T20 rate translation with within-player league contrasts."""
from pathlib import Path
import json
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
from scipy.stats import norm
from metrics.ipl_translation import reviewed_ipl, ROOT
from metrics.bayesian_translation import classify

OUT = ROOT.parent/"stage7_global"
MAJOR = ["IPL","BBL","T20 Blast","CPL","MLC","GT20 Canada"]
SUPPORT = ["SMAT","T20I","ILT20","TNPL","GSL","DPL","T20 Mumbai","Maharaja Trophy"]
ROLES = dict(batting=["Top order","Middle order","Finisher"],bowling=["Powerplay","Middle overs","Death"])
# discipline, scale, orientation, ball noise, edition noise, league, role,
# persistent player and player-by-role prior SD, future environment SD
PARAMS = {"strike_rate":("batting",100,1,161,9,9,8,14,6,6),
          "economy":("bowling",6,-1,9.7,.47,.55,.45,.72,.35,.35),
          "wickets_100":("bowling",100,1,23,.65,.60,.55,.93,.45,.28)}
KEY = ["league","edition"]
Z = norm.ppf(.9)


def load_events():
    with closing(sqlite3.connect((ROOT.parent/"bcci_commentary/cricket.db").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        meta = pd.read_sql("""SELECT match_id,start_date,competition FROM match_info
        WHERE gender='Men' AND age_group='Senior' AND format='T20'""",db)
    cols = ["match_id","league","innings","seq","team_wkt","balls_before","wide","legal",
            "bat_runs","conceded","bowler_wkt","batter_key","bowler_key","batter","bowler","venue","sparse_ca"]
    d = pd.read_parquet(ROOT/"app/data/balls.parquet",columns=cols)
    d = d.merge(meta,on="match_id",validate="m:1",how="left")
    d["date"] = pd.to_datetime(d.start_date.str[:10])
    if d.date.isna().any() or d.duplicated(["match_id","innings","seq"]).any():
        raise ValueError("Check dates and unique event IDs")
    for c in ["league","batter_key","bowler_key","bowler","batter"]:
        d[c] = d[c].astype("string")
    d = reviewed_ipl(d)
    d.loc[d.competition.eq("MLC 2023"),"league"] = "MLC"
    d.loc[d.competition.str.startswith("Global T20 Canada",na=False),"league"] = "GT20 Canada"
    d = d[d.league.isin(MAJOR+SUPPORT)&d.date.ge("2019-01-01")].copy()
    d["edition"] = d.date.dt.year.astype(str)
    for lg,unit in [("BBL","Y-JUN"),("SMAT","Y-JUN"),("T20I","Q")]:
        select = d.league.eq(lg)
        d.loc[select,"edition"] = d.date[select].dt.to_period(unit).astype(str)
    # BBL 08 begins before our window. BBL 16 is ongoing in this frozen export.
    d = d[~(d.league.eq("BBL")&d.edition.isin(["2019","2027"]))].copy()
    d = d.sort_values(["match_id","innings","seq"]).reset_index(drop=True)
    d["down"] = (d.groupby(["match_id","innings"],observed=True).team_wkt.cumsum()-d.team_wkt).clip(0,9)
    d["state"] = (d.innings*100 + np.select([d.balls_before<36,d.balls_before<90],[0,10],default=20)
                  +np.minimum(d.down//2,3))
    d["ground"] = d.venue.astype("string").fillna("Unknown")
    d["bf"] = 1-d.wide
    for name in ["batter","bowler"]:
        d[name+"_ok"] = d[name+"_key"].str.startswith(("B:","CA:"),na=False).fillna(False)
    return d


def panel(d):
    # Context calculated wholly inside each edition, and used only after that
    # edition has finished. No future-season fitted context columns are loaded.
    games = d.groupby(KEY,observed=True)
    cal = games.agg(start=("date","min"),end=("date","max"),matches=("match_id","nunique"),
          events=("seq","size"),sparse=("sparse_ca","sum"),batter_id=("batter_ok","mean"),
          bowler_id=("bowler_ok","mean"),known_venue=("venue","count")).reset_index()
    cal["available"] = cal.end
    q = cal.league.eq("T20I")
    cal.loc[q,"available"] = pd.PeriodIndex(cal.loc[q,"edition"],freq="Q").end_time.normalize()
    by_state = d.groupby(KEY+["state"],observed=True)
    venue = d.groupby(KEY+["ground"],observed=True)
    for target,field,den in [("strike_rate","bat_runs","bf"),("economy","conceded","legal"),
                             ("wickets_100","bowler_wkt","legal")]:
        unit = PARAMS[target][1]
        par = unit*games[field].transform("sum")/games[den].transform("sum")
        state = (unit*by_state[field].transform("sum")+180*par)/(by_state[den].transform("sum")+180)
        d["_err"] = unit*d[field]-state*d[den]
        shift = venue["_err"].transform("sum")/(venue[den].transform("sum")+500)
        ctx = state+shift.where(d.venue.notna(),0)
        d["_err"] = (ctx-par)*d[den]
        # Recenter the opportunity mix so the edition has mean context zero.
        d[target+"_ctx"] = d["_err"]-d[den]*games["_err"].transform("sum")/games[den].transform("sum")
        cal[target] = (unit*games[field].sum()/games[den].sum()).to_numpy()
    rows = []
    for discipline,who,den in [("batting","batter","bf"),("bowling","bowler","legal")]:
        part = d[d[who+"_ok"]].copy()
        part["pp"] = part[den]*part.balls_before.lt(36)
        part["death"] = part[den]*part.balls_before.ge(90)
        g = part.groupby(KEY+[who+"_key"],observed=True)
        t = g.agg(player=(who,"last"),balls=(den,"sum"),pp=("pp","sum"),death=("death","sum"),
                  last=("date","max"),runs=("bat_runs" if who=="batter" else "conceded","sum"),
                  wickets=("bowler_wkt","sum"))
        for target,(role,unit,*_) in PARAMS.items():
            if role==discipline:
                t[target] = unit*(t.wickets if target=="wickets_100" else t.runs)/t.balls
                t[target+"_mix"] = g[target+"_ctx"].sum()/t.balls
        t = t[t.balls>0].reset_index().rename(columns={who+"_key":"player_key"})
        t["role"] = discipline
        t["pp_share"],t["death_share"] = t.pp/t.balls,t.death/t.balls
        t["usage"] = classify(t)
        rows.append(t)
    p = pd.concat(rows,ignore_index=True).merge(cal.rename(columns={k:k+"_par" for k in PARAMS}),on=KEY,validate="m:1")
    return p,cal


def prepare():
    OUT.mkdir(exist_ok=True)
    p,c = panel(load_events())
    p.to_parquet(OUT/"panel.parquet",index=False)
    c.to_csv(OUT/"calendar.csv",index=False)
    return p,c


def eligible(p,cutoff):
    # Partial editions never contribute an observed player rate.
    h = p[(p.available<cutoff)&(p.start>=cutoff-pd.Timedelta(days=4*365))&
          (p.batter_id>=.8)&(p.bowler_id>=.8)].copy()
    if h.empty or h["last"].max()>=cutoff:
        raise ValueError("Invalid training window")
    h["age"] = (cutoff-h["last"]).dt.days
    return h


def sums(ix,values,n):
    a = np.zeros((n,)+values.shape[1:])
    np.add.at(a,ix,values)
    return a


def indicators(h,leagues,roles):
    return np.column_stack([-np.eye(len(leagues))[pd.Categorical(h.league,leagues).codes],
                           np.eye(len(roles))[pd.Categorical(h.usage,roles).codes]])


def response(h,k):
    return PARAMS[k][2]*(h[k]-h[k+"_par"]-h[k+"_mix"]).to_numpy()


def bridges(h,k):
    """Gaussian posterior after projecting out a separate intercept for each mover."""
    role,_,_,noise,jitter,lsd,rsd,*_ = PARAMS[k]
    roles = ROLES[role]
    leagues = sorted(h.league.unique())
    # At least 60 balls in each linked competition over the training window.
    totals = h.groupby(["player_key","league"]).balls.sum().unstack(fill_value=0)
    linked = totals.ge(60)
    shared = linked.astype(int).T @ linked.astype(int)
    ids = linked.index[linked.sum(axis=1)>1]
    b = h[h.player_key.isin(ids)&h.groupby(["player_key","league"]).balls.transform("sum").ge(60)].copy()
    x = indicators(b,leagues,roles)
    y = response(b,k)
    w = (np.exp2(-b.age/1095)/(noise**2/b.balls+jitter**2)).to_numpy()
    ix = pd.factorize(b.player_key)[0]
    sw = sums(ix,w,len(ids))
    xc = x-(sums(ix,w[:,None]*x,len(ids))/sw[:,None])[ix]
    yc = y-(sums(ix,w*y,len(ids))/sw)[ix]
    prior = np.array([lsd]*len(leagues)+[rsd]*len(roles))
    cov = np.linalg.inv(np.diag(prior**-2.) + (xc.T*w)@xc)
    mean = cov @ (xc.T@(w*yc))
    return dict(leagues=leagues,roles=roles,mean=mean,cov=cov,shared=shared,
                counts=linked.loc[ids].sum().to_dict(),players=len(ids))


def contrasts(fit,k,reference):
    """Positive means harder to outperform local par. Include covariance."""
    leagues = fit["leagues"]
    rows = []
    for i,league in enumerate(leagues):
        j = leagues.index(reference)
        a = np.eye(len(fit["mean"]))[i]-np.eye(len(fit["mean"]))[j]
        diff = a@fit["mean"]
        sd = np.sqrt(a@fit["cov"]@a)
        rows.append(dict(target=k,reference=reference,league=league,
            links=fit["counts"][league],direct=fit["shared"].loc[league,reference] if i!=j else 0,
            difficulty=diff,low=diff-Z*sd,high=diff+Z*sd))
    return pd.DataFrame(rows)


def profiles(h,dest):
    """Require a recent identifiable external competition, even for returners."""
    h = h[h.age<=730].copy()
    h["exposure"] = h.balls*np.exp2(-h.age/365)
    foreign = h[h.league.ne(dest)]
    g = foreign.groupby(["player_key","league"]).agg(source_balls=("balls","sum"),
          source_runs=("runs","sum"),source_wickets=("wickets","sum"),effective=("exposure","sum")).reset_index()
    g = g[g.source_balls>=60].sort_values(["effective","league"]).drop_duplicates("player_key",keep="last")
    h = h[h.player_key.isin(g.player_key)].copy().sort_values("last")
    t = h.groupby("player_key").agg(player=("player","last"),role=("role","last"),balls=("balls","sum"),
        pp=("pp","sum"),death=("death","sum"),last=("last","max"))
    t["pp_share"],t["death_share"] = t.pp/t.balls,t.death/t.balls
    t["usage"] = classify(t)
    t["prior_balls"] = h[h.league.eq(dest)].groupby("player_key").balls.sum().reindex(t.index,fill_value=0)
    t = t.join(g.set_index("player_key").rename(columns={"league":"source"})).reset_index()
    return h,t


def environment(h,dest,k):
    recent = h[h.league.eq(dest)]
    # Each edition contributes one league scoring level. Prefer recent seasons.
    editions = recent.sort_values("available").drop_duplicates("edition").tail(3)
    if editions.empty:
        raise ValueError("Destination has no completed edition")
    rate = np.average(editions[k+"_par"],weights=np.exp2(np.arange(len(editions))))
    part = recent[recent.edition.isin(editions.edition)]
    weights = part.balls*np.exp2(-part.age/550)
    mix = (weights*part[k+"_mix"]).groupby(part.usage).sum()/(weights.groupby(part.usage).sum()+400)
    typical = part[part.balls>=60].groupby("usage").balls.apply(lambda x:1/(1/x).mean())
    return rate,mix.to_dict(),typical.to_dict()


def translate(h,t,fit,dest,k,env,all_roles=False):
    """Normal-normal player intercept and player-by-role posterior, conditional
    on the upstream contrast model. Integrate its coefficient covariance."""
    role,unit,sign,noise,jitter,_,_,psd,usd,future = PARAMS[k]
    leagues,roles = fit["leagues"],fit["roles"]
    m,n = len(leagues),len(t)
    x = indicators(h,leagues,roles)
    y = response(h,k)
    ix = pd.Index(t.player_key).get_indexer(h.player_key)
    assert (ix>=0).all()
    w = (np.exp2(-h.age/550)/(noise**2/h.balls+jitter**2)).to_numpy()
    # Center the skill prior on a par player in his own weighted league mix.
    anchor = -sums(ix,x[:,:m]*w[:,None],n)/sums(ix,w,n)[:,None]
    x[:,:m] += anchor[ix]
    z = np.column_stack([np.ones(len(h)),x[:,m:]])
    precision = np.diag([1/psd**2]+[1/usd**2]*len(roles))
    cov = np.linalg.inv(precision+sums(ix,z[:,:,None]*z[:,None,:]*w[:,None,None],n))
    rhs = sums(ix,z*w[:,None]*y[:,None],n)
    sensitivity = sums(ix,z[:,:,None]*x[:,None,:]*w[:,None,None],n)
    par,mixes,typical = env
    out = []
    for usage in roles:
        take = np.ones(n,bool) if all_roles else t.usage.eq(usage).to_numpy()
        if not take.any():
            continue
        a = np.eye(len(roles))[roles.index(usage)]
        zz = np.r_[1.,a]
        xx = np.column_stack([anchor-np.eye(m)[leagues.index(dest)],np.tile(a,(n,1))])
        update = cov@zz
        base = (update*rhs).sum(axis=1)
        b = xx-np.einsum("ij,ijk->ik",update,sensitivity)
        skill = base + (b-xx)@fit["mean"]
        role_shift = xx[:,m:]@fit["mean"][m:]
        difficulty = xx[:,:m]@fit["mean"][:m]
        var = update@zz + np.einsum("ij,jk,ik->i",b,fit["cov"],b)
        spread = np.sqrt(var + jitter**2 + future**2 + noise**2/typical.get(usage,120))
        mix = mixes.get(usage,0.)
        u = t.copy()
        u["target"],u["destination"],u["planned"] = k,dest,usage
        u["raw"] = unit*(u.source_wickets if k=="wickets_100" else u.source_runs)/u.source_balls
        u["par"],u["context"],u["role_effect"] = par,mix,sign*role_shift
        u["skill"],u["league_shift"] = sign*skill,sign*difficulty
        u["role_only"] = par+mix+sign*role_shift
        u["no_leagues"] = np.maximum(0,par+mix+sign*(base+b[:,m:]@fit["mean"][m:]))
        u["forecast"] = np.maximum(0,u.role_only+u.skill+u.league_shift)
        u["skill_sd"] = np.sqrt(var)
        u["assumed_balls"] = typical.get(usage,120)
        u["low80"],u["high80"] = np.maximum(0,u.forecast-Z*spread),u.forecast+Z*spread
        u["direct"] = u.source.map(fit["shared"][dest])
        out.append(u[take])
    return pd.concat(out,ignore_index=True)


def predict(history,dest,k,scenarios=False):
    h = history[history.role.eq(PARAMS[k][0])]
    fit = bridges(h,k)
    data,t = profiles(h,dest)
    return translate(data,t,fit,dest,k,environment(h,dest,k),scenarios),fit


def backtest(p,c):
    predictions,ability = [],[]
    schedule = c[c.league.isin(MAJOR)]
    for game in schedule.sort_values("start").itertuples():
        dest,year,cutoff = game.league,int(game.edition),game.start
        if year<2021:
            continue
        h = eligible(p,cutoff)
        if not h.league.eq(dest).any():
            continue
        print("Testing",dest,year,flush=True)
        for k,(role,*_) in PARAMS.items():
            pred,fit = predict(h,dest,k)
            obs = p[p.role.eq(role)&p.league.eq(dest)&p.edition.eq(game.edition)&p.balls.ge(60)]
            # Test performances never enter fitting or planned role selection.
            held = obs[["player_key","balls","usage",k]].rename(columns={
                 "balls":"actual_balls","usage":"actual_usage",k:"actual"})
            scored = pred.merge(held,on="player_key",validate="1:1")
            if not scored.empty:
                predictions.append(scored.assign(season=year,cutoff=cutoff,training_end=h.available.max(),finished=game.end))
            ability.append(contrasts(fit,k,dest).assign(season=year,cutoff=cutoff))
    return pd.concat(predictions,ignore_index=True),pd.concat(ability,ignore_index=True)


def calibrate(query,archive):
    """Sequential adjustment based only on residuals from finished backtests."""
    out = []
    for (k,dest,cutoff),part in query.groupby(["target","destination","cutoff"]):
        g = part.copy()
        h = archive[(archive.finished<cutoff)&archive.target.eq(k)]
        w = np.exp2((h.finished-cutoff).dt.days/550)
        local = w*h.destination.eq(dest)
        for model in ["par","no_leagues","forecast"]:
            e = h.actual-h[model]
            mu = (w*e).sum()/(w.sum()+100)
            adjustment = ((local*e).sum()+50*mu)/(local.sum()+50)
            extra = (w*(e-mu)).groupby(h.planned).sum()/(w.groupby(h.planned).sum()+80)
            correction = adjustment+g.planned.map(extra).fillna(0.)
            g["cal_"+model] = np.maximum(0,g[model]+correction)
            if model=="forecast":
                g["correction"] = correction
                g["cal_low80"] = np.maximum(0,g.low80+correction)
                g["cal_high80"] = g.high80+correction
        g["calibration_n"] = len(h)
        g["calibration_end"] = h.finished.max()
        out.append(g)
    return pd.concat(out,ignore_index=True)


def pilot_comparison(f):
    pilot = pd.read_csv(ROOT.parent/"cricket_portfolio/global/paired_batters.csv")
    q = f[f.destination.eq("T20 Blast")&f.target.eq("strike_rate")]
    m = q.merge(pilot,left_on=["player_key","season"],right_on=["batter_key","season"],validate="1:1")
    if not np.allclose(m.actual,m.blast_sr,atol=.0001):
        raise ValueError("Pilot and global outcomes disagree")
    rows = []
    for year,g in [("Pooled",m),*m.groupby("season")]:
        row = dict(season=year,n=len(g),players=g.player_key.nunique())
        for col in ["bbl_sr","baseline","relative","forecast","cal_forecast"]:
            row[col+"_mae"] = (g[col]-g.actual).abs().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def check_gain(t,method):
    gain = (t[method]-t.actual).abs()-(t.cal_forecast-t.actual).abs()
    g = gain.groupby(t.player_key).agg(["sum","size"])
    rng = np.random.default_rng(701)
    ix = rng.integers(len(g),size=(2000,len(g)))
    change = g["sum"].to_numpy()[ix].sum(axis=1)/g["size"].to_numpy()[ix].sum(axis=1)
    return np.quantile(change,[.025,.975])


def evaluate(f):
    rows = []
    for target,t in f.groupby("target"):
        for dest,q in [("All",t),*t.groupby("destination")]:
            sets = [("All",q),("No recent destination balls",q[q.prior_balls.eq(0)]),
                    ("Returning",q[q.prior_balls.gt(0)]),*q.groupby("planned")]
            for cohort,r in sets:
                if r.empty:
                    continue
                for season,d in [("Pooled",r),*r.groupby("season")]:
                    row = dict(target=target,destination=dest,cohort=cohort,season=season,
                            n=len(d),players=d.player_key.nunique(),coverage=d.actual.between(d.cal_low80,d.cal_high80).mean(),
                            bias=(d.cal_forecast-d.actual).mean(),role_accuracy=(d.planned==d.actual_usage).mean())
                    for method in ["raw","par","role_only","no_leagues","forecast","cal_par","cal_no_leagues","cal_forecast"]:
                        errors = d[method]-d.actual
                        row[method+"_mae"] = errors.abs().mean()
                        row[method+"_rmse"] = np.sqrt((errors**2).mean())
                    if season=="Pooled" and cohort=="All":
                        for method in ["par","cal_par","cal_no_leagues"]:
                            row[method+"_low"],row[method+"_high"] = check_gain(d,method)
                    rows.append(row)
    return pd.DataFrame(rows)


def snapshot(p,cutoff):
    h = eligible(p,cutoff)
    future,league = [],[]
    for k,(role,*_) in PARAMS.items():
        hist = h[h.role.eq(role)]
        fit = bridges(hist,k)
        for dest in MAJOR:
            data,t = profiles(hist,dest)
            pred = translate(data,t,fit,dest,k,environment(hist,dest,k),True)
            future.append(pred.assign(cutoff=cutoff))
        for dest in fit["leagues"]:
            league.append(contrasts(fit,k,dest).assign(cutoff=cutoff))
    return pd.concat(future,ignore_index=True),pd.concat(league,ignore_index=True)


def build(p,c):
    f,history = backtest(p,c)
    assert (f.training_end<f.cutoff).all() and (f["last"]<f.cutoff).all()
    f = calibrate(f,f)
    v = evaluate(f)
    pilot_comparison(f).to_csv(OUT/"pilot_comparison.csv",index=False)
    cutoff = pd.Timestamp("2026-12-27")
    s,l = snapshot(p,cutoff)
    s = calibrate(s,f)
    f.to_csv(OUT/"forecasts.csv",index=False)
    v.to_csv(OUT/"validation.csv",index=False)
    l.to_csv(OUT/"league_strength.csv",index=False)
    history.to_csv(OUT/"historical_strength.csv",index=False)
    s.to_parquet(OUT/"scenarios.parquet",index=False)
    s[s.usage==s.planned].to_csv(OUT/"projections.csv",index=False)
    meta = dict(cutoff=str(cutoff.date()),destinations=MAJOR,cases=len(f),
        players=int(f.player_key.nunique()),matches=int(c.matches.sum()),events=int(c.events.sum()))
    (OUT/"summary.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    build(*prepare())
