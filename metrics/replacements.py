"""Stage 8. Find role-matched alternatives from pre-season evidence."""
import json
import numpy as np
import pandas as pd
from metrics import global_translation as gt
from metrics.player_skill import VENUE_ALIASES

OUT = gt.ROOT.parent/"stage8_replacements"
GROUP = ["league","edition","player_key","role"]
BY = ["destination","season","role","usage","family"]
CUT = pd.Timestamp("2026-12-27")
METHODS = ["source","stage7","neutral","similar","replacement"]
PHASE = {"Top order":"early","Middle order":"middle","Finisher":"late",
         "Powerplay":"early","Middle overs":"middle","Death":"late"}
SPLITS = ["early","middle","late","a","b","lower","higher"]


def read_balls():
    # Reuse Stage 7's calendar, reviewed key changes and scorecard conventions.
    d = gt.load_events()
    keys = ["match_id","innings","seq"]
    tags = pd.read_parquet(gt.ROOT/"app/data/balls.parquet",columns=keys+["kind","bat_hand","bowler_key"])
    tags = tags.rename(columns={"bowler_key":"original_key"})
    d = d.merge(tags,on=keys,validate="1:1")
    d.loc[d.original_key.ne(d.bowler_key).fillna(True),"kind"] = np.nan
    d["site"] = d.venue.astype("string").replace(VENUE_ALIASES).replace({
        "Edgbaston":"Edgbaston, Birmingham","Oakland Coliseum":"Oakland-Alameda County Coliseum",
        "Warner Park":"Warner Park, Basseterre","Brian Lara Cricket Academy":"Brian Lara Cricket Academy, Trinidad"})
    d.loc[d.site.isin(["County Ground","The County Ground","Unknown",""]),"site"] = pd.NA
    d["spin"] = d.kind.eq("spin").astype(int)*d.bf
    d["typed"] = d.kind.isin(["spin","pace"]).astype(int)*d.bf
    d["left"] = d.bat_hand.eq("Left").astype(int)*d.bf
    d["handed"] = d.bat_hand.isin(["Left","Right"]).astype(int)*d.bf
    match = d.groupby(["league","edition","match_id"],observed=True).agg(
        date=("date","max"),site=("site","first"),runs=("bat_runs","sum"),n=("bf","sum"),
        spin=("spin","sum"),typed=("typed","sum"),left=("left","sum"),handed=("handed","sum")).reset_index()
    # Categorise each game using the OTHER games at that ground in the same edition.
    edition = match.groupby(gt.KEY,observed=True)
    site = match.groupby(gt.KEY+["site"],observed=True)
    def leave_out(g,col):
        return g[col].transform("sum")-match[col]
    local = leave_out(site,"runs")/leave_out(site,"n").replace(0,np.nan)
    avg = leave_out(edition,"runs")/leave_out(edition,"n").replace(0,np.nan)
    match["side"] = np.where(leave_out(site,"n")>=360,np.sign(local-avg),np.nan)
    match["relative"] = match.runs-match.n*edition.runs.transform("sum")/edition.n.transform("sum")
    d["side"] = d.match_id.map(match.set_index("match_id").side)
    return d,match


def skill_panel(d,role):
    """Store feature numerators by player-edition. Shrink after time weighting."""
    bat = role=="batting"
    who = "batter" if bat else "bowler"
    den = "bf" if bat else "legal"
    field = "bat_runs" if bat else "conceded"
    unit = 100 if bat else 6
    # Leave unknown identities in the edition baseline, exclude them from player rows.
    n = d[den].astype(float)
    x = d[["league","edition"]].copy()
    x["player_key"] = d[who+"_key"]
    x["balls"] = n
    x["left_n"],x["known_hand"] = d.left,d.handed
    x["spin_n"],x["known_kind"] = d.spin,d.typed
    x["four_six"] = d.bat_runs.isin([4,6]).astype(float)
    x["six"] = d.bat_runs.eq(6).astype(float)
    x["dot"] = d[field].eq(0)*n
    x["credit"] = d.bowler_wkt
    x["single"] = d.bat_runs.eq(1)*n
    x["wide"] = d.wide
    base = x.groupby(gt.KEY,observed=True)
    total = base.balls.transform("sum")
    for col in ["four_six","six","dot","credit","single","wide"]:
        x[col+"_net"] = 100*(x[col]-n*base[col].transform("sum")/total)
    masks = dict(early=d.balls_before<36,middle=d.balls_before.between(36,89),late=d.balls_before>=90,
                 a=d.kind.eq("pace") if bat else d.bat_hand.eq("Right"),
                 b=d.kind.eq("spin") if bat else d.bat_hand.eq("Left"),
                 lower=d.side.lt(0),higher=d.side.gt(0))
    for tag,mask in masks.items():
        x[tag+"_n"] = n*mask
        x["_total"] = d[field]*mask
        norm = base["_total"].transform("sum")/base[tag+"_n"].transform("sum").replace(0,np.nan)
        x[tag+"_net"] = unit*(x["_total"]-norm.fillna(0)*x[tag+"_n"])
    x = x.drop(columns="_total")
    return x[d[who+"_ok"]].groupby(gt.KEY+["player_key"],observed=True).sum().reset_index().assign(role=role)


def prepare():
    OUT.mkdir(exist_ok=True)
    d,games = read_balls()
    skills = pd.concat([skill_panel(d,r) for r in gt.ROLES],ignore_index=True)
    panel = pd.read_parquet(gt.OUT/"panel.parquet")
    p = panel.merge(skills.rename(columns={"balls":"check_balls"}),on=GROUP,validate="1:1",how="left")
    if not p.balls.eq(p.check_balls).all():
        raise ValueError("Rebuild Stage 7 before using a changed event archive")
    p.to_parquet(OUT/"inputs.parquet",index=False)
    games.to_parquet(OUT/"grounds.parquet",index=False)


def conditions(games,h,dest):
    # Only games inside the history accepted by the translation model.
    editions = h[h.league.eq(dest)].drop_duplicates(gt.KEY)[gt.KEY+["age","available"]]
    m = games.merge(editions,on=gt.KEY,validate="m:1")
    rows = []
    spin = m.spin.sum()/max(1,m.typed.sum())
    left = m.left.sum()/max(1,m.handed.sum())
    for site,g in [("League mix",m),*m.groupby("site")]:
        if site!="League mix" and len(g)<5:
            continue
        diff = 100*g.relative.sum()/(g.n.sum()+1000)
        rows.append(dict(destination=dest,site=site,matches=len(g),through=g.date.max(),
                         spin_mix=(g.spin.sum()+500*spin)/(g.typed.sum()+500),
                         left_mix=(g.left.sum()+500*left)/(g.handed.sum()+500),
                         run_delta=diff,high_mix=np.clip(.5+diff/40,.1,.9)))
    return pd.DataFrame(rows)


def profiles(hist,dest,role):
    """Also retain domestic-only players inside the destination competition."""
    h = hist[hist.role.eq(role)]
    recent,t = gt.profiles(h,"__all__")
    # Main source is the most exposed recent league, possibly the destination.
    by = recent[recent.league.eq(dest)].groupby("player_key").balls.sum()
    t["prior_balls"] = t.player_key.map(by).fillna(0)
    t = t[t.balls>=120].reset_index(drop=True)
    recent = recent[recent.player_key.isin(t.player_key)]
    cols = [k for k in h if k.endswith(("_n","_net"))]+["balls","known_hand","known_kind"]
    rec = recent[cols].mul(np.exp2(-recent.age/550),axis=0).groupby(recent.player_key).sum()
    known = recent.groupby("player_key")[["left_n","known_hand","spin_n","known_kind"]].sum()
    bat = role=="batting"
    label,n = ("left_n","known_hand") if bat else ("spin_n","known_kind")
    frac = known[label]/known[n].clip(lower=1)
    style = pd.Series(np.select([known[n].lt(24),frac.ge(.90),frac.le(.10)],
                       ["Unknown","Left" if bat else "Spin","Right" if bat else "Pace"],
                       default="Unknown"),index=known.index)
    t["style"] = t.player_key.map(style)
    t["family"] = "Bat" if bat else t["style"]
    for col in ["four_six","six","dot","single","wide","credit"]:
        t[col] = t.player_key.map(rec[col+"_net"]/(rec.balls+100))
    for tag in SPLITS:
        t[tag] = t.player_key.map(rec[tag+"_net"]/(rec[tag+"_n"]+100))
        t[tag+"_evidence"] = t.player_key.map(rec[tag+"_n"])
    t["effective_balls"] = t.player_key.map(rec.balls)
    return h,recent,t


def project(hist,dest,role,cutoff,archive):
    h,recent,t = profiles(hist,dest,role)
    for k in (["strike_rate"] if role=="batting" else ["economy","wickets_100"]):
        fit = gt.bridges(h,k)
        pred = gt.translate(recent,t,fit,dest,k,gt.environment(h,dest,k))
        z = gt.calibrate(pred.assign(cutoff=cutoff),archive).set_index("player_key")
        for name,field in [("rate","cal_forecast"),("raw_rate","raw"),("low","cal_low80"),
                           ("high","cal_high80"),("shift","league_shift"),("sd","skill_sd")]:
            t[("wk_" if k=="wickets_100" else "")+name] = t.player_key.map(z[field])
    t["destination"],t["cutoff"] = dest,cutoff
    t["training_end"] = hist.available.max()
    return t[t.family.ne("Unknown")].reset_index(drop=True)


def outcomes(p,dest,year,role):
    d = p[(p.league==dest)&(p.edition==str(year))&(p.role==role)&(p.balls>=60)].copy()
    bat = role=="batting"
    d["rate"] = d.strike_rate if bat else d.economy
    d["wk_rate"] = d.wickets_100
    for k in ["four_six","dot","credit"]:
        d[k] = d[k]*100/d.balls
    return d.set_index("player_key")[["rate","wk_rate","balls","usage","four_six","dot","credit",
                                      "pp_share","death_share"]]


def performance(d):
    """Distances between subsequent destination seasons. Never used in ranking."""
    bat = d.wk_rate.isna().all()
    def diff(k):
        x = d[k].to_numpy()
        return x[:,None]-x[None,:]
    rate = diff("rate")/(20 if bat else 1.2)
    same = abs(rate)
    loss = np.maximum(rate if bat else -rate,0)
    if not bat:
        same = .65*same+.35*abs(diff("wk_rate"))/2
        loss = .65*loss+.35*np.maximum(0,diff("wk_rate"))/2
    deployment = .5*abs(diff("pp_share"))/.25+.5*abs(diff("death_share"))/.22
    skills = (abs(diff("four_six"))/4+abs(diff("dot"))/6+abs(diff("credit"))/1.5)/3
    return dict(profile=.45*same+.25*deployment+.30*skills,
                loss=.45*loss+.25*deployment+.30*skills,
                rate_gap=abs(diff("rate")),deploy=deployment,skill=skills)


def assess(g,setting,actual):
    from app.replacement_math import distances
    # Freeze top five against the FULL pre-season pool, before consulting outcomes.
    g = g.sort_values("player_key").reset_index(drop=True)
    keys = g.player_key.to_numpy()
    matrix = distances(g,setting)
    picks = np.argsort(matrix["replacement"],axis=1,kind="stable")[:,:min(5,len(g)-1)]
    rate_picks = np.argsort(matrix["stage7"],axis=1,kind="stable")[:,:min(5,len(g)-1)]
    observed = np.flatnonzero(g.player_key.isin(actual.index))
    q = g.iloc[observed]
    if q.empty:
        return pd.DataFrame(),pd.DataFrame()
    full = q[["player_key","player","usage","family","role","destination","cutoff"]].copy()
    full["pool_n"] = len(g)-1
    full["qualified_peers"] = len(q)-1
    full["top5"] = ["|".join(x) for x in keys[picks[observed]]]
    full["recorded"] = np.isin(keys[picks[observed]],actual.index).sum(axis=1)
    full["rate_recorded"] = np.isin(keys[rate_picks[observed]],actual.index).sum(axis=1)
    if len(q)<4:
        return full,pd.DataFrame()
    d = actual.loc[q.player_key]
    metrics = performance(d)
    report = full.copy()
    report["actual"],report["actual_balls"] = d.rate.to_numpy(),d.balls.to_numpy()
    report["actual_usage"] = d.usage.to_numpy()
    report["actual_wk"] = d.wk_rate.to_numpy()
    for name,m in metrics.items():
        report["average_"+name] = m.sum(axis=1)/(len(q)-1)
    for method in METHODS:
        choice = matrix[method][np.ix_(observed,observed)]
        idx = choice.argmin(axis=1)
        picked = d.iloc[idx]
        report[method+"_key"] = picked.index.to_numpy()
        report[method+"_name"] = q.player.to_numpy()[idx]
        report[method+"_actual"] = picked.rate.to_numpy()
        report[method+"_actual_wk"] = picked.wk_rate.to_numpy()
        report[method+"_usage"] = picked.usage.to_numpy()
        for name,m in metrics.items():
            report[method+"_"+name] = m[np.arange(len(q)),idx]
    return full,report


def run(p,games,archive):
    archive = archive.copy()
    archive["finished"] = pd.to_datetime(archive.finished)
    cal = pd.read_csv(gt.OUT/"calendar.csv",dtype={"edition":str},parse_dates=["start"])
    rounds = [(r.league,int(r.edition),r.start) for r in cal[cal.league.isin(gt.MAJOR)].itertuples()
              if int(r.edition)>=2021]
    snapshots,venues,shortlists,cases = [],[],[],[]
    for dest,year,cutoff in rounds+[(d,0,CUT) for d in gt.MAJOR]:
        h = gt.eligible(p,cutoff)
        if not h.league.eq(dest).any():
            continue
        print("Project",dest,year or "snapshot",flush=True)
        grounds = conditions(games,h,dest)
        venues.append(grounds.assign(season=year))
        for role in gt.ROLES:
            profiles = project(h,dest,role,cutoff,archive)
            snapshots.append(profiles.assign(season=year))
            if year==0:
                continue
            actual = outcomes(p,dest,year,role)
            for _,group in profiles.groupby(["usage","family"]):
                if len(group)<2:
                    continue
                frozen,test = assess(group,grounds.iloc[0],actual)
                if len(frozen):
                    shortlists.append(frozen.assign(season=year))
                if len(test):
                    cases.append(test.assign(season=year))
    return [pd.concat(rows,ignore_index=True) for rows in (snapshots,venues,shortlists,cases)]


def bootstrap(d,metric,winner,baseline):
    # Resample whole league editions to keep repeated pairings together.
    diff = d[baseline+"_"+metric]-d[winner+"_"+metric]
    groups = diff.groupby([d.destination,d.season]).agg(["sum","size"])
    if len(groups)<4:
        return np.nan,np.nan
    picks = np.random.default_rng(803).integers(len(groups),size=(3000,len(groups)))
    draws = groups["sum"].to_numpy()[picks].sum(axis=1)/groups["size"].to_numpy()[picks].sum(axis=1)
    return np.quantile(draws,[.025,.975])


def evaluate(cases,frozen):
    results = []
    for role,p in cases.groupby("role"):
        for dest,g in [("All",p),*p.groupby("destination")]:
            for job,t in [("All",g),*g.groupby("usage")]:
                for year,d in [("Pooled",t),*t.groupby("season")]:
                    row = dict(role=role,destination=dest,usage=job,season=year,n=len(d),
                        players=d.player_key.nunique(),editions=d.groupby(["destination","season"]).ngroups)
                    for method in METHODS+["average"]:
                        for metric in ["profile","loss","rate_gap","deploy","skill"]:
                            col = method+"_"+metric
                            row[col] = d[col].mean()
                    for method,metric in [("similar","profile"),("replacement","loss")]:
                        gain = d["stage7_"+metric]-d[method+"_"+metric]
                        row[metric+"_gain"] = gain.mean()
                        row[metric+"_wins"] = (gain>0).mean()
                        if year=="Pooled":
                            row[metric+"_low"],row[metric+"_high"] = bootstrap(d,metric,method,"stage7")
                    if year=="Pooled":
                        row["conditions_low"],row["conditions_high"] = bootstrap(d,"loss","replacement","neutral")
                    results.append(row)
    rows = []
    for role,p in frozen.groupby("role"):
        for dest,g in [("All",p),*p.groupby("destination")]:
            for year,d in [("Pooled",g),*g.groupby("season")]:
                rows.append(dict(role=role,destination=dest,season=year,queries=len(d),
                    any_rate=d.rate_recorded.gt(0).sum(),any_recorded=d.recorded.gt(0).sum(),fraction=d.recorded.gt(0).mean(),
                    recorded_picks=d.recorded.sum(),total_picks=d.pool_n.clip(upper=5).sum(),
                    conditional_cases=d.qualified_peers.ge(3).sum()))
    return pd.DataFrame(results),pd.DataFrame(rows)


def build():
    p = pd.read_parquet(OUT/"inputs.parquet")
    games = pd.read_parquet(OUT/"grounds.parquet")
    archive = pd.read_csv(gt.OUT/"forecasts.csv")
    data,conditions_table,frozen,cases = run(p,games,archive)
    validation,coverage = evaluate(cases,frozen)
    assert (data.training_end<data.cutoff).all() and (data["last"]<data.cutoff).all()
    assert not data.duplicated(["destination","season","role","player_key"]).any()
    data.to_parquet(OUT/"profiles.parquet",index=False)
    conditions_table.to_csv(OUT/"conditions.csv",index=False)
    frozen.to_csv(OUT/"frozen_shortlists.csv",index=False)
    cases.to_csv(OUT/"cases.csv",index=False)
    validation.to_csv(OUT/"validation.csv",index=False)
    coverage.to_csv(OUT/"coverage.csv",index=False)
    snap = data[data.season.eq(0)]
    snap.to_csv(OUT/"current_profiles.csv",index=False,float_format="%.5f")
    export_top(snap,conditions_table)
    (OUT/"summary.json").write_text(json.dumps(dict(before=str(CUT.date()),leagues=gt.MAJOR,
        profiles=len(snap),individuals=snap.player_key.nunique(),tested=len(cases),
        queries=len(frozen),player_count=cases.player_key.nunique()),indent=2))


def export_top(snap,venues):
    from app.replacement_math import distances
    rows = []
    for (dest,_,role,usage,family),g in snap.groupby(BY):
        setting = venues[venues.destination.eq(dest)&venues.season.eq(0)].iloc[0]
        g = g.sort_values("player_key").reset_index(drop=True)
        m = distances(g,setting)
        for method in ["similar","replacement"]:
            indices = np.argsort(m[method],axis=1,kind="stable")[:,:min(5,len(g)-1)]
            i = np.repeat(np.arange(len(g)),indices.shape[1])
            j = indices.ravel()
            target = g.iloc[i][["player","player_key","rate","wk_rate"]].reset_index(drop=True)
            alt = g.iloc[j][["player","player_key","style","rate","wk_rate","source","balls","prior_balls"]].reset_index(drop=True)
            x = pd.concat([target,alt.add_prefix("candidate_")],axis=1)
            x["rank"] = np.tile(np.arange(1,indices.shape[1]+1),len(g))
            x["distance"] = m[method][i,j]
            rows.append(x.assign(destination=dest,role=role,usage=usage,method=method))
    pd.concat(rows,ignore_index=True).to_csv(OUT/"top_five.csv",index=False,float_format="%.4f")


if __name__=="__main__":
    prepare()
    build()
