"""Stage 6. Forecast recorded IPL opportunities separately from conditional rates."""
import argparse
import json
import zlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from metrics import bayesian_translation as bt

ROOT = bt.ROOT
OUT = ROOT/"stage6_newcomers"
SOURCE = ROOT/"stage5_bayes"
BIDS = ROOT/"cricket_portfolio/translation/v3/features.csv"
IDENTITY = ["season","player_key","role"]
UNITS = {"strike_rate":100, "economy":6, "wickets_100":100}
K = 8
PRIOR_MASS = 8.


def load_inputs(source=SOURCE, bids=BIDS):
    data = pd.read_parquet(source/"inputs.parquet")
    ref = pd.read_csv(source/"forecasts.csv")
    ref = ref[~ref.seen_ipl].copy()
    if ref.duplicated(bt.KEY).any():
        raise ValueError("Non-unique forecasts")
    data = data[data.dom_balls.ge(60)].copy()
    data.loc[data.season.eq(2027) | ~data.bcci_key,"actual_balls"] = np.nan
    data["usage"] = bt.classify(data)
    data["deadline"] = data.cutoff
    # Only auction evidence moves forward for the unscored 2027 watchlist.
    data.loc[data.season.eq(2027),"deadline"] = pd.Timestamp("2026-12-17")
    if (data.dom_last>=data.cutoff).any() or (data.prior_last>=data.cutoff).any():
        raise ValueError("History overlaps IPL test")
    # Whitelist only purchase fields. Never use the portfolio's outcomes or forecasts.
    fields = ["id","name","year","linked","cutoff","team","role","paid","cap","source"]
    sales = pd.read_csv(bids,usecols=fields)
    sales = sales[sales.linked & sales.id.str.startswith("B:",na=False)].copy()
    sales["cutoff"] = pd.to_datetime(sales.cutoff)
    if sales.duplicated(["year","id"]).any():
        raise ValueError("Check purchase identities")
    table = sales.rename(columns={"id":"player_key","year":"bid_year","cutoff":"bid_date",
        "name":"bid_name","role":"listed_role"})
    valid = data[IDENTITY+["deadline"]].merge(table,on="player_key")
    valid = valid[(valid.bid_date<valid.deadline)&(valid.season-valid.bid_year).between(0,2)]
    latest = valid.sort_values("bid_date").drop_duplicates(IDENTITY,keep="last")
    data = data.merge(latest.drop(columns=["deadline","linked"]),on=IDENTITY,how="left",validate="1:1")
    data["market"] = np.select([~data.bcci_key,data.bid_year.eq(data.season),data.bid_year.notna()],
                     ["Unlinked","Current purchase","Prior purchase"],default="No linked purchase")
    data["bid_size"] = np.log1p(100*data.paid/data.cap).fillna(0.)
    data["per_game"] = data.dom_balls/data.dom_games
    data["specialist"] = np.where(data.role=="batting",data.listed_role.isin(["WK-Batter","Batter"]),
                                  data.listed_role.eq("Bowler")).astype(float)
    return data,ref


def weights(distance):
    # Normalise before averaging so denominators always describe the same pool.
    value = np.exp(-np.minimum(distance,50))
    return value/value.sum()


def opportunity(past, query):
    """Three outcomes: no recorded ball, 1-59, 60+. Train on newcomers only."""
    past = past[past.bcci_key & ~past.seen_ipl & past.season.ge(2020)]
    if past.season.max()>=query.season.min() or past.actual_last.max()>=query.cutoff.min():
        raise ValueError("Invalid opportunity split")
    results = []
    distributions = {}
    for role, group in query.groupby("role"):
        history = past[past.role.eq(role)]
        exposure = history.actual_balls.to_numpy(float)
        by_class = np.eye(3)[np.select([exposure==0,exposure<60],[0,1],default=2)]
        since = history.season.to_numpy()
        for r in group.itertuples():
            if not r.bcci_key:
                continue
            # A matched sale identifies a very different risk set. An absent link
            # cannot distinguish retentions, replacements, missing sales and inactivity.
            same = past[past.market.eq(r.market)]
            group_balls = same.actual_balls.to_numpy()
            indicators = np.eye(3)[np.select([group_balls==0,group_balls<60],[0,1],default=2)]
            basic = (indicators.sum(axis=0)+.5)/(len(same)+1.5)
            dist = (1.25*(same.role!=role).to_numpy(float)+
                    .45*(same.usage!=r.usage).to_numpy(float)+
                    .65*abs(same.bid_size.to_numpy()-r.bid_size)+
                    .55*abs(same.specialist.to_numpy()-r.specialist)+
                    .55*abs(same.volume.to_numpy()-r.volume)+
                    .05*abs(same.per_game.to_numpy()-r.per_game))
            if len(same):
                w = weights(dist)
                eff = 1/(w@w)
                prob = ((w@indicators)*eff + 10*basic)/(eff+10)
            else:
                # No sales history in this bucket yet. Borrow the prior cohort.
                prob = (by_class.sum(axis=0)+.5)/(len(history)+1.5)
                basic = prob
                eff = 0.
            # Use only earlier newcomer workloads inside each nonzero band.
            cost = (.85*(history.usage!=r.usage).to_numpy(float)+
                    .45*(history.market!=r.market).to_numpy(float)+
                    .5*abs(history.bid_size.to_numpy()-r.bid_size)+
                    .06*abs(history.per_game.to_numpy()-r.per_game)+
                    .3*abs(history.volume.to_numpy()-r.volume)+
                    .1*(r.season-1-since))
            workload = []
            for j in (1,2):
                take = by_class[:,j].astype(bool)
                if not take.any():
                    raise ValueError("Need earlier short and regular workloads")
                w = weights(cost[take])
                size = 1/(w@w)
                mass = (size*w+4/len(w))/(size+4)
                workload.append(mass@exposure[take])
                if j==2:
                    distributions[(role,r.player_key)] = (exposure[take],mass)
            results.append(dict(season=r.season,role=role,player_key=r.player_key,
                category_cases=len(same),effective_cases=eff,
                prior_any=(exposure>0).mean(),prior_regular=(exposure>=60).mean(),
                prior_balls_mean=exposure.mean(),market_any=1-basic[0],market_regular=basic[2],
                market_balls=basic[1]*exposure[(exposure>0)&(exposure<60)].mean()+basic[2]*exposure[exposure>=60].mean(),
                p_any=1-prob[0],p_short=prob[1],p_regular=prob[2],
                short_balls=workload[0],regular_balls=workload[1],
                expected_balls=prob[1]*workload[0]+prob[2]*workload[1]))
    return pd.DataFrame(results),distributions


def neighbours(past, query):
    """Eight unique earlier players, using only information entering each season."""
    if past.season.max()>=query.season.min() or past.actual_last.max()>=query.cutoff.min():
        raise ValueError("Invalid donor split")
    bat = query.role.iloc[0]=="batting"
    fields = ["volume","per_game","pp_share","death_share","skill_scoring","skill_boundary",
              "skill_six","skill_dot","skill_rotation","skill_credit"]
    scale = np.array([.5,.8,1.5,1.5,1.,.8,1.2,.6,.6,.35]) if bat else np.array(
                     [.5,.6,1.5,1.5,1.1,1.2,.6,.8,.5,.35])
    x = past[fields].to_numpy(float)
    y = query[fields].to_numpy(float)
    sd = np.maximum(x.std(axis=0),1e-6)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing profile")
    profiles = []
    for k,r in enumerate(query.itertuples()):
        delta = np.clip((x-y[k])/sd,-4,4)
        cost = (delta**2@scale)/scale.sum()
        cost += .90*(past.usage!=r.usage).to_numpy(float)
        if not bat and r.style!="Unknown":
            cost += 1.20*((past["style"]!=r.style)&(past["style"]!="Unknown")).to_numpy(float)
        # A historical key can contribute at most once and cannot match itself.
        order = np.argsort(cost,kind="stable")
        idx = []
        used = {r.player_key}
        keys = past.player_key.to_numpy()
        for i in order:
            if keys[i] in used:
                continue
            idx.append(i)
            used.add(keys[i])
            if len(idx)==K:
                break
        rows = past.iloc[idx]
        if len(idx)!=K:
            raise ValueError("Insufficient distinct peers")
        # Prefer earlier newcomer comparators without throwing away experienced cases.
        w = weights(cost[idx]+.45*rows.seen_ipl.to_numpy(float))
        profiles.append(pd.DataFrame(dict(season=r.season,player_key=r.player_key,role=r.role,
            rank=np.arange(1,K+1),peer=rows.dom_player.values,peer_key=rows.player_key.values,
            peer_season=rows.season.values,peer_usage=rows.usage.values,peer_style=rows["style"].values,
            peer_new=~rows.seen_ipl.values,distance=np.sqrt(cost[idx]),weight=w,
            peer_dom_balls=rows.dom_balls.values,peer_dom_scoring=rows.dom_scoring.values,
            peer_dom_six=rows.dom_six.values,peer_dom_boundary=rows.dom_boundary.values,
            peer_dom_credit=rows.dom_credit.values,peer_pp=rows.pp_share.values,peer_death=rows.death_share.values,
            peer_ipl_balls=rows.actual_balls.values,train_index=idx)))
    return pd.concat(profiles,ignore_index=True)


def transfer(past, test, peers, ref, target):
    """Translate earlier relative performance into today's environment."""
    key = "actual_"+target
    # Compare each donor against the paired cohort in that donor's completed year.
    centre = past.groupby("season")[key].transform("mean")
    residual = past[key]-centre
    role_sum = residual.groupby(past.usage).agg(["sum","size"])
    role_delta = role_sum["sum"]/(role_sum["size"]+20)
    shift = test.usage.map(role_delta).fillna(0.).to_numpy()
    target_base = ref.league_rate.to_numpy()
    neutral = residual - past.usage.map(role_delta)
    idx = peers.train_index.to_numpy()
    by = peers.assign(outcome=past[key].to_numpy()[idx],season_mean=centre.to_numpy()[idx],
        role_delta=past.usage.map(role_delta).to_numpy()[idx],residual=neutral.to_numpy()[idx])
    by["weighted"] = by.weight*by.residual
    by["weight_sq"] = by.weight**2
    summary = by.groupby("player_key").agg(change=("weighted","sum"),squares=("weight_sq","sum"),
                mean_distance=("distance","mean")).reindex(test.player_key)
    eff = 1/summary.squares.to_numpy()
    strength = eff/(eff+PRIOR_MASS)
    delta = summary.change.to_numpy()
    role_only = target_base+shift
    analog = role_only+delta
    result = ref.copy()
    result["role_base"] = role_only
    result["peer_shift"] = delta
    result["peer_rate"] = analog
    result["effective_peers"] = eff
    result["peer_weight"] = strength
    result["no_peers"] = result.stage5+strength*(role_only-result.stage5)
    result["stage6"] = np.maximum(0.,result.stage5+strength*(analog-result.stage5))
    by["target"] = target
    return result,by.drop(columns=["weight_sq","train_index"])


def run(data,ref):
    forecasts, links, pool = [],[],[]
    for year in sorted(ref.season.unique()):
        print("Testing",year,flush=True)
        history = data[data.season<year]
        future = data[data.season.eq(year)&~data.seen_ipl].copy()
        opp,distributions = opportunity(history,future)
        fields = IDENTITY+["dom_player","cutoff","deadline","usage","style","dom_balls","dom_games","sources",
            "pp_share","death_share","dom_six","dom_boundary","dom_credit","market","bid_date","team","paid",
            "bcci_key","actual_balls"]
        q = future[fields].merge(opp,on=IDENTITY,how="left",validate="1:1")
        pool.append(q)
        for role, test in future.groupby("role"):
            test = test.reset_index(drop=True)
            past = history[history.role.eq(role)&history.actual_balls.ge(60)].reset_index(drop=True)
            peers = neighbours(past,test)
            for target,discipline in bt.TARGETS.items():
                if role!=discipline:
                    continue
                previous = ref[ref.season.eq(year)&ref.target.eq(target)].set_index("player_key").loc[test.player_key].reset_index()
                if not np.allclose(previous.observed,test["actual_"+target],equal_nan=True):
                    raise ValueError("Changed Stage 5 outcomes")
                cols = ["player_key","season","role","target","stage5","status","domestic","observed",
                        "workload_median","league_rate","prior","low80","high80"]
                result,profile = transfer(past,test,peers,previous[cols],target)
                rates = history[(~history.seen_ipl)&history.role.eq(role)&history.bcci_key&
                                history.actual_balls.between(1,59)]
                # Sparse short appearances borrow 150 balls at the current IPL anchor.
                result["short_rate"] = ((rates["actual_"+target]*rates.actual_balls).sum()+
                    150*result.league_rate)/(150+rates.actual_balls.sum())
                result = intervals(past,test,target,result,distributions)
                forecasts.append(result)
                links.append(profile)
    opportunity_table = pd.concat(pool,ignore_index=True)
    predictions = pd.concat(forecasts,ignore_index=True).merge(opportunity_table,on=IDENTITY,validate="m:1")
    if len(predictions)!=len(ref) or predictions.duplicated(bt.KEY).any():
        raise ValueError("Stage 5 cohort mismatch")
    predictions.loc[~predictions.bcci_key & predictions.status.ne("projection"),"status"] = "unlinked"
    predictions["short_total"] = predictions.p_short*predictions.short_balls*predictions.short_rate/predictions.target.map(UNITS)
    for method in ["stage5","stage6"]:
        predictions[method+"_total"] = predictions.short_total + (predictions.p_regular*
            predictions.regular_balls*predictions[method]/predictions.target.map(UNITS))
    predictions["observed_total"] = predictions.observed.fillna(0)*predictions.actual_balls/predictions.target.map(UNITS)
    return predictions,pd.concat(links,ignore_index=True),opportunity_table


def intervals(train,test,target,result,distributions,draws=12000):
    """Conditional 80% ranges. Reuse Stage 5 posterior dispersion, with the
    Stage 6 mean and workload mix. Conditional on fixed peer estimates.
    """
    design,offset,extra,year_var,_,_ = bt.design(train,test,target)
    n = len(train)
    x = design.to_numpy(float)
    exposure = train.actual_balls.to_numpy(float)
    scale = bt.WIDTHS[target][0]
    count = target=="wickets_100"
    if count:
        fit = bt.poisson(x[:n],train.actual_wickets.to_numpy(float),offset[:n]+np.log(exposure/100))
    else:
        fit = bt.gaussian(x[:n],train["actual_"+target].to_numpy(float)-offset[:n],exposure,scale)
    beta,cov,mult,df = fit
    eta = offset[n:]+x[n:]@beta
    var = (x[n:]*(x[n:]@cov)).sum(axis=1)+extra+year_var
    check = np.exp(eta+var/2) if count else eta
    if not np.allclose(result.stage5,check):
        raise ValueError("Stage 5 refit differs from the saved projections")
    ranges = np.full((len(test),2),np.nan)
    for j,r in enumerate(test.itertuples()):
        if not r.bcci_key:
            continue
        rng = np.random.default_rng(zlib.crc32(f"stage6/{r.season}/{r.player_key}/{target}".encode()))
        balls,mass = distributions[(r.role,r.player_key)]
        workload = rng.choice(balls,draws,p=mass)
        rate = result.stage6.iloc[j]
        if count:
            sampled = rate*np.exp(np.sqrt(var[j])*rng.standard_normal(draws)-var[j]/2)
            outcomes = 100*rng.poisson(sampled*workload/100)/workload
        else:
            sd = np.sqrt(mult*(var[j]+scale**2*(.35+.65*180/workload)))
            outcomes = rate+sd*rng.standard_t(df,draws)
        ranges[j] = np.maximum(0,np.quantile(outcomes,[.1,.9]))
    result[["new_low80","new_high80"]] = ranges
    return result


def paired(values, ids):
    """Resample whole players, including repeated no-opportunity seasons."""
    pairs = pd.DataFrame({"diff":np.asarray(values),"id":np.asarray(ids)}).groupby("id")["diff"].agg(["sum","size"])
    rng = np.random.default_rng(622)
    draws = rng.integers(len(pairs),size=(4000,len(pairs)))
    gains = pairs["sum"].to_numpy()[draws].sum(axis=1)/pairs["size"].to_numpy()[draws].sum(axis=1)
    return np.quantile(gains,[.025,.975])


def summaries(f,op):
    rates,access,totals = [],[],[]
    for target,g in f[f.status=="evaluated"].groupby("target"):
        for cohort,d in [("All",g),*g.groupby("usage")]:
            for year,t in [("Pooled",d),*d.groupby("season")]:
                row = dict(target=target,usage=cohort,season=year,n=len(t))
                errors = {}
                for method in ["league_rate","stage5","no_peers","peer_rate","stage6"]:
                    error = t[method]-t.observed
                    errors[method] = error.abs()
                    row[method+"_mae"] = error.abs().mean()
                    row[method+"_rmse"] = np.sqrt((error**2).mean())
                for label,col in [("stage5","workload_median"),("stage6","regular_balls")]:
                    err = t[col]-t.actual_balls
                    row[label+"_workload_mae"] = err.abs().mean()
                    row[label+"_workload_rmse"] = np.sqrt((err**2).mean())
                diff = errors["stage5"]-errors["stage6"]
                row["gain"],row["improved"] = diff.mean(),(diff>0).sum()
                if year=="Pooled":
                    row["low"],row["high"] = paired(diff,t.player_key)
                    row["peer_low"],row["peer_high"] = paired(errors["no_peers"]-errors["stage6"],t.player_key)
                for prefix,model in [("","stage5"),("new_","stage6")]:
                    lo,hi = t[prefix+"low80"],t[prefix+"high80"]
                    row[model+"_coverage"] = t.observed.between(lo,hi).mean()
                    row[model+"_width"] = (hi-lo).mean()
                    row[model+"_score"] = ((hi-lo)+10*((lo-t.observed).clip(lower=0)+(t.observed-hi).clip(lower=0))).mean()
                rates.append(row)

    for role,g in op[op.bcci_key&op.actual_balls.notna()].groupby("role"):
        for market,d in [("All",g),*g.groupby("market")]:
            for season,t in [("Pooled",d),*d.groupby("season")]:
                balls = t.actual_balls
                row = dict(role=role,market=market,season=season,n=len(t),players=t.player_key.nunique(),
                           any_cases=balls.gt(0).sum(),regular_cases=balls.ge(60).sum(),actual_total=balls.sum(),
                           expected_any=t.p_any.sum(),expected_regular=t.p_regular.sum(),expected_total=t.expected_balls.sum())
                for label,col in [("prior","prior_balls_mean"),("market","market_balls"),("p","expected_balls")]:
                    row[label+"_rmse"] = np.sqrt(((t[col]-balls)**2).mean())
                    row[label+"_mae"] = (t[col]-balls).abs().mean()
                    for kind,observed in [("any",balls.gt(0)),("regular",balls.ge(60))]:
                        row[label+"_"+kind] = ((t[label+"_"+kind]-observed)**2).mean()
                if season=="Pooled":
                    obs = balls.ge(60)
                    gain = (t.market_regular-obs)**2-(t.p_regular-obs)**2
                    row["regular_gain_low"],row["regular_gain_high"] = paired(gain,t.player_key)
                access.append(row)
    for target,g in f[f.bcci_key&f.actual_balls.notna()].groupby("target"):
        for year,t in [("Pooled",g),*g.groupby("season")]:
            y = t.observed_total
            row = dict(target=target,season=year,n=len(t),actual=y.sum(),expected=t.stage6_total.sum())
            for name,pred in [("market",t.market_balls*t.league_rate/UNITS[target]),
                              ("same_opportunities_stage5",t.stage5_total),("stage6",t.stage6_total)]:
                row[name+"_mae"] = (pred-y).abs().mean()
                row[name+"_rmse"] = np.sqrt(((pred-y)**2).mean())
            totals.append(row)
    return pd.DataFrame(rates),pd.DataFrame(access),pd.DataFrame(totals)


def build(source,bids,out):
    data,ref = load_inputs(source,bids)
    f,peers,o = run(data,ref)
    rates,access,totals = summaries(f,o)
    old = pd.read_csv(source/"validation.csv").query('cohort=="new"')
    a = rates[rates.usage.eq("All")].copy()
    a["season"] = a.season.astype(str).str.lower()
    check = a.merge(old,on=["target","season"],validate="1:1")
    if len(check)!=len(old) or not np.allclose(check.stage5_mae_x,check.stage5_mae_y):
        raise ValueError("Newcomer cohort mismatch")
    if not (peers.peer_season<peers.season).all():
        raise ValueError("Future peer")
    meta = dict(first=int(f.season.min()),projection=int(f.season.max()),history_end=str(data.cutoff.max().date()),
        auction_before=str(data.deadline.max().date()),peers=K,prior_mass=PRIOR_MASS)
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        f.to_csv(stage/"forecasts.csv",index=False)
        future = f[f.status=="projection"]
        future.to_csv(stage/"projections.csv",index=False)
        watch = future[future.market=="Current purchase"]
        cols = ["season","player_key","dom_player","team","paid","role","usage","style","dom_balls",
                "p_any","p_regular","expected_balls","regular_balls"]
        wide = watch.drop_duplicates(IDENTITY)[cols].rename(columns={"paid":"price_lakh"})
        for target,total in zip(UNITS,["runs","runs_conceded","wickets"]):
            part = watch[watch.target.eq(target)][IDENTITY+["stage5","stage6","new_low80","new_high80","stage6_total"]]
            part.columns = IDENTITY+[target+"_"+x for x in ["stage5","stage6","low80","high80"]]+["expected_"+total]
            wide = wide.merge(part,on=IDENTITY,how="left",validate="1:1")
        wide.sort_values(["role","expected_balls"],ascending=[True,False]).to_csv(
            stage/"watchlist_2027.csv",index=False,float_format="%.5f")
        peers.to_parquet(stage/"peers.parquet",index=False)
        o.to_csv(stage/"opportunities.csv",index=False)
        rates.to_csv(stage/"validation.csv",index=False)
        access.to_csv(stage/"opportunity_validation.csv",index=False)
        totals.to_csv(stage/"total_validation.csv",index=False)
        data.to_parquet(stage/"inputs.parquet",index=False)
        (stage/"summary.json").write_text(json.dumps(meta,indent=2))
        for file in sorted(stage.iterdir(),key=lambda x:x.name=="summary.json"):
            file.replace(out/file.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--bids",type=Path,default=BIDS)
    parser.add_argument("--out",type=Path,default=OUT)
    options=parser.parse_args()
    build(options.source,options.bids,options.out)
