"""Conditional T20 projections. No Stage 2 fitted value is a feature."""
import argparse
import json
import tempfile
import sqlite3
from contextlib import closing
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / "stage3_skill"
# Ridge penalties in effective attempts (probability model uses log-odds units).
CONTEXT = {"league":400, "ground":700, "stage":100, "pressure":160,
           "resources":190, "position":300, "settled":160}
PLAYERS = {"striker":220, "bowling_player":360}
VENUE_ALIASES = {
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, New Delhi",
    "M Chinnaswamy Stadium": "M.Chinnaswamy Stadium, Bengaluru",
    "Wankhede Stadium": "Wankhede Stadium, Mumbai",
    "MCG": "Melbourne Cricket Ground, Melbourne",
    "Narendra Modi Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "IS Bindra Cricket Stadium, PCA, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "M Chinnaswamy Stadium, Bangalore": "M.Chinnaswamy Stadium, Bengaluru",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chepauk, Chennai",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, New Delhi",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Inderjit Singh Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
}
TARGETS = {"runs":"bat_runs","charge":"conceded","wicket":"bowler_wkt"}


def lagged_rates(d, field, prior, half_life=180, pool=1600):
    """Entering each date, blend previous league events with the global trend.
    The accumulator updates after ALL games on that calendar date.
    """
    daily = d.groupby(["day","league"],observed=True,sort=True)[field].agg(["size","sum"])
    hist = {}
    total = count = 0.
    prev = None
    estimates = {}
    for day,g in daily.groupby(level=0,sort=True):
        decay = 1 if prev is None else 2**(-(day-prev)/half_life)
        total *= decay
        count *= decay
        world = (total + prior*1000)/(count+1000)
        for (_,lg),n,z in g.itertuples(name=None):
            old,s,k = hist.get(lg,(day,0.,0.))
            age = 2**(-(day-old)/half_life)
            estimates[(day,lg)] = (s*age + pool*world)/(k*age+pool)
            hist[lg] = (day,s*age+z,k*age+n)
            total += z
            count += n
        prev = day
    idx = pd.MultiIndex.from_frame(d[["day","league"]])
    return pd.Series(estimates).reindex(idx).to_numpy()


def positions(d):
    # A non-striker run-out before facing still consumes a slot. Two openers
    # have equal position even when strike order differs from the scorecard.
    keys = ["match_id","innings"]
    seen = d[keys+["seq","batter_key"]].drop_duplicates(keys+["batter_key"]).copy()
    seen["order"] = 2*seen.seq.astype('int32')
    victims = d.loc[d.team_wkt.eq(1)&d.out_key.notna(),keys+["seq","out_key"]].rename(columns={"out_key":"batter_key"})
    victims["order"] = 2*victims.seq.astype('int32')+1
    entries=pd.concat([seen,victims]).sort_values("order").drop_duplicates(keys+["batter_key"])
    entries["slot"]=entries.groupby(keys,observed=True).cumcount()+1
    return d[keys+["batter_key"]].join(entries.set_index(keys+["batter_key"]).slot,on=keys+["batter_key"]).slot


def load(db, balls):
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)) as c:
        games = pd.read_sql("""SELECT p.match_id,p.start_date,p.first_total,i.competition
            FROM t20_par p JOIN match_info i USING(match_id)
            WHERE p.clean=1 AND p.balls1=120 AND p.balls2=120""",c).set_index("match_id")
    cols = ["match_id","innings","seq","league","venue","batting_team","runs","bat_runs","conceded","wide","legal",
            "batter_key","bowler_key","batter","bowler","team_wkt","out_key","bowler_wkt","balls_before","sparse_ca"]
    d=pd.read_parquet(balls,columns=cols)
    d=d[d.match_id.isin(games.index)].sort_values(["match_id","innings","seq"]).reset_index(drop=True)
    if d.match_id.nunique()!=len(games) or d.duplicated(["match_id","innings","seq"]).any():
        raise ValueError("Database and ball export disagree")
    d["slot"]=positions(d)
    g=d.groupby(["match_id","innings"],observed=True,sort=False)
    for out,field in [("before","runs"),("down","team_wkt")]:
        d[out]=g[field].cumsum()-d[field]
    first=d.match_id.map(games.first_total).astype(int)
    if not (d[d.innings.eq(1)].groupby("match_id",observed=True).runs.sum().reindex(games.index)==games.first_total).all():
        raise ValueError("First innings scores disagree")
    d["need"]=np.where(d.innings.eq(2),first+1-d.before,0)
    d=d[d.wide.eq(0)].copy()
    d["faced"]=d.groupby(["match_id","innings","batter_key"],observed=True).cumcount()
    d["date"]=pd.to_datetime(d.match_id.map(games.start_date).astype(str).str[:10])
    d["day"]=(d.date-pd.Timestamp("2000-01-01")).dt.days
    d["season"]=d.date.dt.year
    d=d.sort_values(["date","match_id","innings","seq"]).reset_index(drop=True)
    d["league"]=d.league.astype('string')
    d.loc[d.match_id.map(games.competition).eq("MLC 2023"),"league"]="MLC"
    d["league"]=d.league.astype('category')
    venue=d.venue.astype("string").str.strip().replace(VENUE_ALIASES)
    d["ground"]=venue.mask(venue.isin(["","County Ground","The County Ground"])).astype('category')
    b=d.balls_before.astype(int)
    phase=np.select([b<36,b<90],[0,1],default=2)
    d["stage"]=100*d.innings.astype(int)+b//6
    d["resources"]=10*phase+d.down.clip(upper=9)
    if (b>=120).any() or (d.down>=10).any() or (d.loc[d.innings.eq(2),"need"]<=0).any():
        raise ValueError("Invalid match state before delivery")
    d["rrr"]=6*d.need/(120-b)
    d["pressure"]=20*phase+np.digitize(d.rrr,[.01,5,7,8,9,10,11,12,14,16,20])
    d["position"]=np.digitize(d.slot,[3,4,6,8])
    d["settled"]=10*phase+np.digitize(d.faced,[1,4,10,20,35])
    for key,name,feature in [("batter_key","batter","striker"),("bowler_key","bowler","bowling_player")]:
        known=~d[key].str.startswith("?:") & d[name].notna() & ~d[name].str.startswith("Unidentified",na=False)
        d[feature]=d[key].where(known)
    d["tempo"]=lagged_rates(d,"bat_runs",1.22)
    d["hazard"]=lagged_rates(d,"bowler_wkt",.05)
    return d


def encode(d):
    codes={}
    for name in {**CONTEXT,**PLAYERS}:
        # Zero means missing or a player with no usable identity.
        codes[name]=pd.factorize(d[name],sort=False)[0]+1
    return codes


def fit(codes, y, weights, offset, params, logistic=False):
    """Solve the weighted ridge normal equations. Logistic uses Newton steps."""
    n=len(weights)
    if not n or not np.isfinite(weights).all() or weights.min()<=0:
        raise ValueError("Training data must have positive weights")
    y=np.asarray(y[:n],float)
    offset=np.asarray(offset[:n],float)
    # A zero code contributes no column. Unseen levels have zero exposure.
    columns=[np.zeros(n,dtype=np.int32)]
    penalty=[0.]
    blocks={}
    for name,scale in params.items():
        g=codes[name][:n]
        begin=len(penalty)
        columns.append(np.where(g>0,g+begin-1,-1).astype(np.int32))
        penalty.extend([scale]*int(codes[name].max()))
        blocks[name]=slice(begin,len(penalty))
    indices=np.column_stack(columns).ravel()
    valid=indices>=0
    X=csr_matrix((np.ones(valid.sum()),indices[valid],
        np.r_[0,valid.reshape(n,-1).sum(axis=1).cumsum()]),shape=(n,len(penalty)))
    reg=np.asarray(penalty)*(.055 if logistic else 1.)
    beta=np.zeros(len(reg))
    for _ in range(12 if logistic else 1):
        eta=offset+X@beta
        mu=expit(eta) if logistic else eta
        curvature=weights*mu*(1-mu) if logistic else weights
        grad=X.T@(weights*(y-mu))-reg*beta
        W=X.copy()
        W.data*=np.repeat(curvature,np.diff(X.indptr))
        gram=(X.T@W).tocsr()+diags(reg)
        step,status=cg(gram,grad,M=diags(1/gram.diagonal()),rtol=1e-9,atol=1e-9,maxiter=500)
        if status or not np.isfinite(step).all():
            raise RuntimeError("Ridge solve failed")
        beta+=step
        if np.max(np.abs(step))<1e-6:
            break
    final=offset+X@beta
    error=y-(expit(final) if logistic else final)
    residual=np.abs(X.T@(weights*error)-reg*beta).max()
    if residual>1e-4:
        raise RuntimeError(f"Model did not converge ({residual})")
    # Express fitted effects relative to the exposure-weighted training mix.
    # Known combinations retain the same fitted values. Debutants use average.
    bias=beta[0]
    effects={}
    for key,block in blocks.items():
        mass=np.bincount(codes[key][:n],weights,minlength=block.stop-block.start+1)[1:]
        v=beta[block]
        shift=np.average(v,weights=mass) if mass.sum() else 0.
        effects[key]=np.r_[0.,np.where(mass>0,v-shift,0.)]
        bias+=shift
    return bias,effects,residual


def predict(codes, model, offset, take):
    bias,effects,_=model
    out=offset[take].copy()+bias
    for key,v in effects.items():
        out+=v[codes[key][take]]
    return out


def transform(x,logistic):
    return expit(x) if logistic else np.maximum(x,0.)


def errors(y, pred):
    return np.mean((y-pred)**2)


def ratings(d, codes, effects, n, weights, role, baseline, year):
    bat=role=="striker"
    name="batter" if bat else "bowler"
    label="batting" if bat else "bowling"
    g=codes[role][:n]
    index=d.iloc[:n].dropna(subset=[role]).drop_duplicates(role,keep='last').index
    ids=g[index]
    scale=1 if bat else -1
    runs=effects["runs" if bat else "charge"][role]
    wickets=effects["wicket"][role]
    raw=np.bincount(g,d.bat_runs.to_numpy()[:n] if bat else d.conceded.to_numpy()[:n])
    balls=np.bincount(g)
    mass=np.bincount(g,weights)
    p0=baseline
    return pd.DataFrame(dict(as_of=year,role=label,player_key=d.loc[index,role].astype(str),player=d.loc[index,name].astype(str),
            off_bat_effect=effects["runs"][role][ids],
            league=d.loc[index,"league"].astype(str),last_date=d.loc[index,"date"].dt.date,balls=balls[ids],
            weighted_balls=mass[ids],raw_rate=100*raw[ids]/balls[ids],
            run_skill=100*scale*runs[ids],wicket_skill=-scale*100*(expit(logit(p0)+wickets[ids])-p0),
            wicket_reference=p0,shrink_weight=mass[ids]/(mass[ids]+PLAYERS[role])))


def diagnostics(hist,out):
    """Errors paired within a match. Positive improvements favour the joint model."""
    rows=[]
    leagues=[]
    for year,g in hist.groupby(hist.date.dt.year):
        for label,field in TARGETS.items():
            y=g[field]
            pred=g[label+"_prediction"]
            references=["context","no_era","without_opponent"]
            if label=="runs":
                references+=["no_ground","no_slot","no_state","no_both_players"]
            for name in references:
                other=g[label+"_"+name]
                diff=(y-other)**2-(y-pred)**2
                cluster=(diff-diff.mean()).groupby(g.match_id,observed=True).sum()
                m=len(cluster)
                se=np.sqrt((cluster**2).sum()*m/(m-1))/len(diff) if m>1 else np.nan
                rows.append(dict(year=year,target=label,reference=name,matches=m,
                                 gain=diff.mean(),low=diff.mean()-1.96*se,high=diff.mean()+1.96*se))
            for league,f in g.groupby("league",observed=True):
                err=f[field]-f[label+"_prediction"]
                leagues.append(dict(year=year,target=label,league=league,
                    matches=f.match_id.nunique(),events=len(f),bias_100=err.mean()*100,mse=(err**2).mean()))
    pd.DataFrame(rows).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(leagues).to_csv(out/"by_league.csv",index=False)


def evaluate(d,out):
    codes=encode(d)
    metrics=[]; ranks=[]; predictions=[]; profiles=[]; fit_log=[]
    last=int(d.season.max())
    for year in range(2024,last+2):
        start=pd.Timestamp(year,1,1)
        n=d.date.searchsorted(start)
        end=d.date.searchsorted(pd.Timestamp(year+1,1,1))
        take=slice(n,end)
        w=2.**(-((start-d.date.iloc[:n]).dt.days.to_numpy()/730))
        print('Fit',year,n,end-n,flush=True)
        effects={}
        test=d.iloc[take][["date","league","batting_team","ground","match_id","innings","seq","batter","bowler","batter_key","bowler_key","balls_before","before","down","slot","need","faced","bat_runs","conceded","bowler_wkt","sparse_ca"]].copy()
        for label,field in TARGETS.items():
            logistic=label=='wicket'
            y=d[field].to_numpy(dtype=float)
            offset=logit(d.hazard.to_numpy()) if logistic else d.tempo.to_numpy()
            params={**CONTEXT,**PLAYERS}
            full=fit(codes,y,w,offset,params,logistic)
            effects[label]=full[1]
            fit_log.append(dict(year=year,target=label,max_gradient=full[2]))
            if end==n:
                continue
            player="striker" if label=="runs" else "bowling_player"
            own=fit(codes,y,w,offset,{**CONTEXT,player:PLAYERS[player]},logistic)
            # Equal player exposure and penalties for the opposition ablation.
            static=fit(codes,y,w,np.full(len(d),np.average(offset[:n],weights=w)),params,logistic)
            eta=predict(codes,full,offset,take)
            pred=transform(eta,logistic)
            if year==2025:
                locked=predict(codes,full,offset,slice(n,len(d)))
                locked=transform(locked,logistic)
                if label=="runs":
                    locked_runs=locked
                elif label=="charge":
                    locked=np.maximum(locked,locked_runs)
                for season in range(year,last+1):
                    future=d.season.iloc[n:].to_numpy()==season
                    if not future.any():
                        continue
                    actual=y[n:][future]
                    v=locked[future]
                    metrics.append(dict(year=season,target=label,model="locked_2025",train_events=n,
                        matches=d.match_id.iloc[n:][future].nunique(),events=len(v),actual_100=actual.mean()*100,
                        forecast_100=v.mean()*100,bias_100=100*(actual-v).mean(),mse=errors(actual,v)))
            frozen=transform(predict(codes,static,np.full(len(d),np.average(offset[:n],weights=w)),take),logistic)
            context=eta.copy()
            for k in PLAYERS:
                context-=effects[label][k][codes[k][take]]
            estimates={"constant":np.full(end-n,np.mean(y[:n])),"no_era":frozen,"context":transform(context,logistic),
                       "without_opponent":transform(predict(codes,own,offset,take),logistic),"joint":pred}
            if label=="runs":
                floors=estimates.copy()
                # The charge ablation must have no batter information, including
                # in its lower bound. Use a bowler-only run model for that bound.
                bowling={**CONTEXT,"bowling_player":PLAYERS["bowling_player"]}
                floor_model=fit(codes,y,w,offset,bowling)
                floors["without_opponent"]=transform(predict(codes,floor_model,offset,take),False)
                test["runs_bowler_only"]=floors["without_opponent"]
                for group,remove in {
                    "ground":["ground"], "slot":["position"],
                    "state":["stage","pressure","resources","settled"],
                    "both_players":list(PLAYERS),
                }.items():
                    reduced=fit(codes,y,w,offset,{k:v for k,v in params.items() if k not in remove})
                    test["runs_no_"+group]=transform(predict(codes,reduced,offset,take),False)
            elif label=="charge":
                estimates={k:np.maximum(v,floors[k]) for k,v in estimates.items()}
            test[label+"_prediction"]=estimates["joint"]
            test[label+"_without_opponent"]=estimates["without_opponent"]
            test[label+"_context"]=estimates["context"]
            test[label+"_no_era"]=estimates["no_era"]
            if label=="runs":
                test["era_base"]=offset[take]+full[0]
                for key,v in effects[label].items():
                    test["effect_"+key]=v[codes[key][take]]
            actual=y[take]
            for model,v in estimates.items():
                metrics.append(dict(year=year,target=label,model=model,train_events=n,matches=test.match_id.nunique(),events=len(v),
                    actual_100=actual.mean()*100,forecast_100=v.mean()*100,bias_100=100*(actual-v).mean(),mse=errors(actual,v)))
            if not logistic:
                key=codes[player]
                count=np.bincount(key[:n],minlength=key.max()+1)
                old=np.bincount(key[:n],y[:n],minlength=len(count))/np.maximum(count,1)
                future=pd.DataFrame(dict(id=key[take],actual=actual,neutral=actual-estimates['context'])).groupby("id").agg(
                    events=("actual","size"),actual=("actual","mean"),neutral=("neutral","mean"))
                future=future.loc[(future.index!=0)&(future.events>=100)&(count[future.index]>=100)]
                for k,v in [("historical_rate",old),("without_opponent",own[1][player]),("joint",effects[label][player])]:
                    ranks.append(dict(year=year,role="batting" if player=="striker" else "bowling",metric=k,players=len(future),
                       raw_spearman=spearmanr(v[future.index],future.actual).statistic,
                       neutral_spearman=spearmanr(v[future.index],future.neutral).statistic))
        for role in PLAYERS:
            profiles.append(ratings(d,codes,effects,n,w,role,np.average(d.bowler_wkt.iloc[:n],weights=w),year))
        if end>n:
            predictions.append(test)
            pd.DataFrame(metrics).to_csv(out/'validation.csv',index=False)
            pd.DataFrame(ranks).to_csv(out/'ranking.csv',index=False)
        pd.DataFrame(fit_log).to_csv(out/'convergence.csv',index=False)
    pd.concat(profiles).to_csv(out/'ratings.csv',index=False)
    hist=pd.concat(predictions)
    diagnostics(hist,out)
    hist.to_parquet(out/'predictions.parquet',index=False)
    print(len(hist),'predictions')
    (out/"model_summary.json").write_text(json.dumps(dict(
        latest=str(d.date.max().date()), earliest=str(d.date.min().date()),matches=d.match_id.nunique(),
        events=len(d),test_events=len(hist),snapshot=last+1),indent=2))
    return hist


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=ROOT.parent/"bcci_commentary/cricket.db")
    parser.add_argument("--balls",type=Path,default=ROOT/"app/data/balls.parquet")
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=load(args.db,args.balls)
    if __package__:
        from .skill_impact import validate_impact
    else:
        from skill_impact import validate_impact
    # Keep last good outputs if any fit or validation fails.
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        staging=Path(temp)
        evaluate(data,staging)
        validate_impact(data,args.db,staging)
        for file in sorted(staging.iterdir(),key=lambda p:p.name=="model_summary.json"):
            file.replace(args.out/file.name)
