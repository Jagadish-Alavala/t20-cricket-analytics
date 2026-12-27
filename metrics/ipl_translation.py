"""Preseason domestic-to-IPL translation. Read only the local Stage 3 inputs."""
from pathlib import Path
from contextlib import closing
import argparse
import sqlite3
import tempfile
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import player_skill as ps
else:
    import player_skill as ps

ROOT = ps.ROOT
OUT = ROOT.parent / "stage4_translation"
DOM = ["SMAT", "TNPL", "Maharaja Trophy", "DPL", "T20 Mumbai"]
ROLES = {"batting": ("batter_key", "batter", "striker"),
         "bowling": ("bowler_key", "bowler", "bowling_player")}
TARGETS = {"batting": ["strike_rate"], "bowling": ["economy", "wickets_100"]}
COMPONENTS = ["scoring", "boundary", "six", "dot", "rotation", "credit"]
EXTRA = ["powerplay", "middle", "death"]
FIRST_TEST = 2022
MINIMUM = 60
LOOKBACK = 730


SUSPENDED = "8db7e229-146f-43c6-9d4c-818c81304a21"


def reviewed_ipl(raw):
    # Cricsheet ODC-By. Source IDs, evidence and sequence in translation_bowlers.csv.
    links = pd.read_csv(Path(__file__).with_name("translation_bowlers.csv"))
    keys = ["match_id","innings","seq"]
    raw = raw.merge(links[keys+["old","player_key","player"]],how="left",on=keys,validate="1:1")
    change = raw.old.notna() & raw.bowler_key.ne(raw.player_key)
    if (change & raw.bowler_key.ne(raw.old)).any() or raw.old.notna().sum()!=len(links):
        raise ValueError("Recheck IPL bowler alignment against Cricsheet")
    raw.loc[change,"bowler_key"] = raw.loc[change,"player_key"]
    raw.loc[change,"bowler"] = raw.loc[change,"player"]
    # 8 May 2025 suspended PBKS-DC fixture was replayed. Exclude only this ID.
    return raw.loc[raw.match_id.ne(SUSPENDED)].drop(columns=["old","player_key","player"])


def read(db, balls, out):
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro", uri=True)) as con:
        calendar = pd.read_sql("""SELECT i.match_id, i.start_date, i.competition, i.level, p.clean
        FROM match_info i LEFT JOIN t20_par p USING(match_id)
        WHERE i.format='T20' AND i.gender='Men' AND i.age_group='Senior'""", con)
    calendar["date"] = pd.to_datetime(calendar.start_date.str[:10], errors="coerce")
    calendar["year"] = calendar.date.dt.year
    calendar["league"] = ""
    for lg, pattern in zip(DOM+["IPL"], ["Mushtaq","Tamil Nadu Premier","Maharaja Trophy","Delhi Premier",
                                        "T20 Mumbai","Indian Premier"]):
        calendar.loc[calendar.competition.str.contains(pattern, na=False), "league"] = lg
    covered = calendar[calendar.league.ne("") & calendar.year.ge(2019)]
    covered.groupby(["league","year"]).agg(listed=("match_id","size"), with_events=("clean","count"),
        full_decided=("clean","sum")).to_csv(out/"coverage.csv")
    cols = ["match_id","innings","seq","league","runs","bat_runs","conceded","legal","wide","team_wkt",
            "bowler_wkt","balls_before","batter","bowler","batter_key","bowler_key","kind","batting_team"]
    raw = pd.read_parquet(balls, columns=cols)
    raw = raw[raw.league.isin(DOM+["IPL"]) & raw.innings.isin([1,2])].copy()
    raw["date"] = raw.match_id.map(calendar.set_index("match_id").date)
    if raw.date.isna().any() or raw.duplicated(["match_id","innings","seq"]).any():
        raise ValueError("Missing match date or duplicate event")
    raw["year"] = raw.date.dt.year
    for c in ["batter_key","bowler_key","batter","bowler","league"]:
        raw[c] = raw[c].astype("string")
    raw["bf"] = 1-raw.wide
    raw["pp"] = raw.balls_before.lt(36)
    raw["late"] = raw.balls_before.ge(90)
    raw["boundary"] = raw.bat_runs.isin([4,6]).astype(int)
    raw["six"] = raw.bat_runs.eq(6).astype(int)
    raw["rotation"] = raw.bat_runs.isin([1,2,3]).astype(int)
    raw["dot"] = raw.bat_runs.eq(0) & raw.wide.eq(0)
    raw["credit"] = raw.bowler_wkt
    raw["wd_runs"] = raw.runs*raw.wide
    raw = reviewed_ipl(raw)
    raw["known_bowler"] = raw.bowler_key.notna() & ~raw.bowler_key.str.startswith("?:")
    raw.groupby(["league","year"]).agg(events=("seq","size"), identifiable_bowler=("known_bowler","sum"),
        games=("match_id","nunique")).to_csv(out/"identity_coverage.csv")
    # Rebuild contexts using Stage 3 state functions. No archive-fit rating is used.
    state = ps.load(db, balls)
    state = state[state.league.isin(DOM)].copy()
    ids = ["match_id","innings","seq"]
    extras = ["boundary","six","rotation","dot","credit","kind"]
    state = state.merge(raw[ids+extras],on=ids,validate="1:1",how="left")
    assert state.credit.notna().all()
    state["tempo"] = ps.lagged_rates(state,"bat_runs",1.22)
    state["hazard"] = ps.lagged_rates(state,"credit",.05)
    domestic = raw[raw.match_id.isin(state.match_id)].copy()
    return state, domestic, raw[raw.league.eq("IPL")].copy(), calendar.date.max()


def adjusted(frame, cutoff):
    """Fit both player effects on domestic history only, before each split."""
    if frame.empty or frame.date.max() >= cutoff:
        raise ValueError("Missing or future domestic history")
    codes = ps.encode(frame)
    weights = 2.**(-((cutoff-frame.date).dt.days.to_numpy()/365))
    effects = {role:{} for role in ROLES}
    for metric in COMPONENTS+["charge"]:
        field = {"scoring":"bat_runs","charge":"conceded"}.get(metric,metric)
        y = frame[field].to_numpy(float)
        if metric in ("scoring","charge"):
            offset = frame.tempo.to_numpy()
        elif metric=="credit":
            offset = frame.hazard.to_numpy()
        else:
            offset = ps.lagged_rates(frame,field,{"boundary":.15,"six":.05,"rotation":.47,"dot":.38}[metric])
        # Linear probability effects are used as features, never as probabilities.
        model = ps.fit(codes,y,weights,offset,{**ps.CONTEXT,**ps.PLAYERS})
        residual = y-ps.predict(codes,model,offset,slice(None))
        for role, (key,_,player) in ROLES.items():
            if (role=="bowling" and metric=="scoring") or (role=="batting" and metric=="charge"):
                continue
            feature = "scoring" if metric=="charge" else metric
            term = model[1][player][codes[player]]
            x = pd.DataFrame(dict(key=frame[key].astype("string"),term=term))
            effects[role][feature] = x.groupby("key").term.first()*100
            if feature=="scoring":
                bands = np.select([frame.balls_before<36,frame.balls_before<90],["powerplay","middle"],"death")
                for tag in EXTRA + (["pace","spin"] if role=="batting" else []):
                    mask = frame.kind.eq(tag).fillna(False).to_numpy(bool) if tag in ("pace","spin") else bands==tag
                    sample = x.assign(err=weights*residual,w=weights)[mask].groupby("key")
                    effects[role][tag] = 100*sample.err.sum()/(sample.w.sum()+80)
    return {role:pd.DataFrame(values).fillna(0).add_prefix("skill_") for role,values in effects.items()}


def aggregate(d, role):
    key, name, _ = ROLES[role]
    bat = role=="batting"
    denom = "bf" if bat else "legal"
    f = d[d[key].notna() & ~d[key].str.startswith("?:")].sort_values(["date","match_id","innings","seq"]).copy()
    f["early"] = f[denom]*f.pp
    f["end"] = f[denom]*f.late
    f["state_league"] = f[denom]*f.league.ne("SMAT").astype(int)
    f["offered"] = f.bf
    f["result"] = f.bat_runs if bat else f.conceded
    f["dot"] = f["dot"] if bat else f.runs.eq(0)&f.legal.eq(1)
    groups = f.groupby(key)
    z = groups.agg(player=(name,"last"),balls=(denom,"sum"),runs=("result","sum"),
                   wickets=("credit","sum"),games=("match_id","nunique"),last=("date","max"),
                   early=("early","sum"),end=("end","sum"),state_league=("state_league","sum"),
                   attempts=("offered","sum"),wide_runs=("wd_runs","sum"))
    z.index.name = "player_key"
    n = z.balls.replace(0,np.nan)
    for field in ["boundary","six","dot","rotation"]:
        z[field] = groups[field].sum()*100/n
    z["credit"] = 100.0*z.wickets/n
    z["scoring"] = 100.0*z.runs/n
    z["wide_rate"] = 100.0*z.wide_runs/n
    if bat:
        z["strike_rate"] = z.scoring
    else:
        z["economy"] = 6.0*z.runs/n
        z["wickets_100"] = z.credit
    return z


def build_panel(state,domestic,ipl,cutoffs):
    result = []
    for year, cutoff in cutoffs.items():
        print("Building",year,cutoff.date(),flush=True)
        start = cutoff-pd.Timedelta(days=LOOKBACK)
        d = domestic[domestic.date.between(start,cutoff,inclusive="left")]
        hist = state[state.date.between(start,cutoff,inclusive="left")]
        skill = adjusted(hist,cutoff)
        before = ipl[ipl.date<cutoff]
        past = before[before.year>=year-2]
        now = ipl[ipl.year==year]
        if not now.empty and now.date.min()<cutoff:
            raise ValueError("IPL split overlaps its target")
        seen = set(before.batter_key) | set(before.bowler_key)
        for role,(key,_,_) in ROLES.items():
            bat = role=="batting"
            unit = "bf" if bat else "legal"
            z = aggregate(d,role).add_prefix("dom_")
            z = z[z.dom_balls>=30].join(skill[role])
            z["sources"] = d.loc[d[unit]>0].groupby(key).league.agg(lambda a:", ".join(sorted(set(a))))
            z["seen_ipl"] = z.index.isin(seen)
            z["prior_role"] = z.index.isin(before.loc[before[unit]>0,key])
            z["bcci_key"] = z.index.str.startswith("B:")
            z["season"],z["cutoff"],z["role"] = year,cutoff,role
            z["start"] = start
            z = z.join(aggregate(past,role).add_prefix("prior_"))
            z = z.join(aggregate(now,role).add_prefix("actual_"))
            z["prior_balls"] = z.prior_balls.fillna(0)
            z["actual_balls"] = z.actual_balls.fillna(0)
            z["volume"] = np.log1p(z.dom_balls)
            z["history"] = np.log1p(z.prior_balls)
            z["pp_share"] = z.dom_early/z.dom_balls
            z["death_share"] = z.dom_end/z.dom_balls
            z["regional_share"] = z.dom_state_league/z.dom_balls
            if not bat:
                z["skill_wides"] = 100.0*(z.dom_wide_runs-z.dom_balls*d.wd_runs.sum()/d.legal.sum())/(z.dom_balls+80)
            for target in TARGETS[role]:
                mult, field = {"strike_rate":(100,"bat_runs"),"economy":(6,"conceded"),
                               "wickets_100":(100,"bowler_wkt")}[target]
                par = mult*past[field].sum()/past[unit].sum()
                z["base_"+target] = par
                z["prior_delta_"+target] = (z["prior_"+target]-par).fillna(0)*z.prior_balls/(z.prior_balls+150)
            result.append(z.reset_index())
    panel = pd.concat(result,ignore_index=True)
    assert not panel.duplicated(["season","role","player_key"]).any()
    return panel


def match_records(domestic, ipl, out):
    """Match lines supporting each domestic sample and held-out result."""
    all_rows = pd.concat([domestic,ipl[ipl.year>=FIRST_TEST]],ignore_index=True)
    teams = all_rows.groupby("match_id",observed=True).batting_team.agg(
        lambda x:" v ".join(sorted(set(x.dropna()))))
    records = []
    for role,(key,name,_) in ROLES.items():
        d = all_rows[~all_rows[key].str.startswith("?:")].copy()
        unit = "bf" if role=="batting" else "legal"
        value = "bat_runs" if role=="batting" else "conceded"
        z = d.groupby([key,"match_id"],observed=True).agg(
            player=(name,"last"),date=("date","max"),league=("league","first"),
            balls=(unit,"sum"),runs=(value,"sum"),sixes=("six","sum"),boundaries=("boundary","sum"),
            credited_wickets=("credit","sum")).reset_index().rename(columns={key:"player_key"})
        z["fixture"] = z.match_id.map(teams)
        z["role"] = role
        records.append(z)
    pd.concat(records,ignore_index=True).sort_values("date").to_parquet(out/"matches.parquet",index=False)


def sources(db, balls, out):
    state,domestic,ipl,_ = read(db,balls,out)
    match_records(domestic,ipl,out)
    cutoffs = ipl[ipl.year>=2019].groupby("year").date.min().to_dict()
    latest = max(ipl.date.max(), domestic.date.max())
    cutoffs[max(cutoffs)+1] = latest+pd.Timedelta(days=1)
    panel = build_panel(state,domestic,ipl,cutoffs)
    panel.to_parquet(out/"panel.parquet",index=False)
    print(panel.query("dom_balls>=60").groupby(["role","season"]).agg(
        pool=("player_key","size"),eligible=("actual_balls",lambda x:(x>=60).sum())))
    return panel


def groups(role):
    return {"run_rate":["skill_scoring"], "boundaries":["skill_boundary","skill_six"],
            "dots_rotation":["skill_dot","skill_rotation"], "wicket":["skill_credit"],
            "phase":["skill_"+k for k in EXTRA],
            **({"pace_spin":["skill_pace","skill_spin"]} if role=="batting" else {"wides":["skill_wides"]})}


def predict(train, test, target, fields):
    """Predict deviation from the trailing IPL environment with one vote per player-season."""
    scale = StandardScaler()
    x = scale.fit_transform(train[fields].to_numpy(float))
    future = scale.transform(test[fields].to_numpy(float))
    baseline = "base_"+target
    y = train["actual_"+target]-train[baseline]
    model = Ridge(alpha=len(train)).fit(x,y)
    terms = pd.DataFrame(future*model.coef_,columns=fields,index=test.index)
    terms["intercept"] = model.intercept_
    terms["environment"] = test[baseline]
    return terms.sum(axis=1).clip(lower=0), terms


def forecast(panel, minimum=MINIMUM):
    forecasts, explanations = [], []
    for role, targets in TARGETS.items():
        eligible = panel[(panel.role==role)&(panel.dom_balls>=minimum)]
        blocks = groups(role)
        skill = sum(blocks.values(),[])
        history = ["history"]+["prior_delta_"+t for t in targets]
        controls = history+["volume","pp_share","death_share","regional_share"]
        for year, test in eligible[eligible.season>=FIRST_TEST].groupby("season"):
            train = eligible[(eligible.season<year)&(eligible.actual_balls>=minimum)]
            if train.empty or train.actual_last.max()>=test.cutoff.min():
                raise ValueError("Incomplete split")
            for target in targets:
                cols = ["role","player_key","dom_player","season","cutoff","sources","dom_balls",
                        "prior_balls","seen_ipl","actual_balls","dom_last","actual_last","bcci_key"]
                row = test[cols].copy()
                row["target"] = target
                row["training_rows"] = len(train)
                row["last_training_date"] = train.actual_last.max()
                row["domestic"] = test["dom_"+target]
                row["observed"] = test["actual_"+target]
                row["league"] = test["base_"+target]
                row["prior"] = test["base_"+target]+test["prior_delta_"+target]
                row["ipl_only"],_ = predict(train,test,target,history)
                row["role_model"],_ = predict(train,test,target,controls)
                row["full"],explain = predict(train,test,target,controls+skill)
                for label, features in blocks.items():
                    row["add_"+label],_ = predict(train,test,target,controls+features)
                row["status"] = np.select([test.season.eq(panel.season.max()),test.actual_balls.eq(0),
                    test.actual_balls.lt(minimum)],["projection","no recorded balls","below minimum"],"evaluated")
                forecasts.append(row)
                explain["target"] = target
                explanations.append(pd.concat([row[["player_key","season","role"]],explain],axis=1))
    return pd.concat(forecasts,ignore_index=True),pd.concat(explanations,ignore_index=True)


def resample(frame):
    # Keep all test seasons for a returning player together.
    idx = pd.factorize(frame.player_key)[0]
    n = idx.max()+1
    draws = np.random.default_rng(421).multinomial(n,np.ones(n)/n,size=2000)
    w = draws[:,idx].astype(float)
    return w/w.sum(axis=1,keepdims=True)


def interval(values, w):
    return np.quantile(w@np.asarray(values),[.025,.975])


def validate(forecasts, minimum):
    f = forecasts[forecasts.status=="evaluated"]
    results = []
    for target,z in f.groupby("target"):
        for sample,sub in [("all",z),("new",z[~z.seen_ipl]),("returning",z[z.seen_ipl])]:
            for season, frame in [("pooled",sub),*sub.groupby("season")]:
                if frame.empty:
                    continue
                obs = frame.observed
                row = dict(minimum=minimum,target=target,sample=sample,season=season,
                           n=len(obs),players=frame.player_key.nunique(),balls=int(frame.actual_balls.sum()))
                for name in ["domestic","league","prior","ipl_only","role_model","full"]:
                    error = frame[name]-obs
                    row[name+"_mae"] = error.abs().mean()
                    row[name+"_rmse"] = np.sqrt((error**2).mean())
                row["mean_error"] = (frame.full-obs).mean()
                if len(frame)>2:
                    row["rank"] = frame.full.corr(obs,method="spearman")
                if season=="pooled":
                    w = resample(frame)
                    for name in ["role_model","ipl_only","prior"]:
                        gain = (frame[name]-obs).abs()-(frame.full-obs).abs()
                        row[name+"_low"],row[name+"_high"] = interval(gain,w)
                results.append(row)
    return pd.DataFrame(results)


def skill_tests(panel,forecasts):
    improvements, carry = [], []
    f = forecasts[forecasts.status=="evaluated"]
    for target,frame in f.groupby("target"):
        w = resample(frame)
        base = (frame.role_model-frame.observed).abs()
        for label in groups(frame.role.iloc[0]):
            gain = base-(frame["add_"+label]-frame.observed).abs()
            low,high = interval(gain,w)
            years = gain.groupby(frame.season).mean()
            improvements.append(dict(target=target,group=label,mae_gain=gain.mean(),low=low,high=high,
                                     seasons_better=(years>0).sum(),**{str(i):x for i,x in years.items()}))
    matched = panel[(panel.season>=FIRST_TEST)&(panel.actual_balls>=MINIMUM)&(panel.dom_balls>=MINIMUM)]
    for role,frame in matched.groupby("role"):
        w = resample(frame)
        for skill in COMPONENTS + (["wide_rate"] if role=="bowling" else []):
            # Same definitions in both leagues. Rank within year before pooling.
            fields = ["dom_"+skill,"actual_"+skill]
            ranks = frame.groupby("season")[fields].rank(pct=True)
            ranks -= ranks.groupby(frame.season).transform("mean")
            x,y = ranks.to_numpy().T
            a,b = w@x,w@y
            corrs = (w@(x*y)-a*b)/np.sqrt((w@(x*x)-a*a)*(w@(y*y)-b*b))
            low,high = np.quantile(corrs,[.025,.975])
            years = {str(i):g[fields[0]].corr(g[fields[1]]) for i,g in ranks.groupby(frame.season)}
            carry.append(dict(role=role,skill=skill,n=len(frame),correlation=np.corrcoef(x,y)[0,1],
                              low=low,high=high,**years))
    return pd.DataFrame(improvements),pd.DataFrame(carry)


def direct_skill_test(panel, out):
    """Predict the same skill in the IPL, separately from forecasting overall success."""
    predictions = []
    for role, z in panel[panel.dom_balls.ge(MINIMUM)].groupby("role"):
        for metric in COMPONENTS + (["wide_rate"] if role=="bowling" else []):
            for year,test in z[z.season.ge(FIRST_TEST)].groupby("season"):
                train = z[(z.season<year)&(z.actual_balls>=MINIMUM)]
                # Shrink prior rates toward a training-only mean. No information
                # from the forecast cohort determines the centre or spread.
                def features(x):
                    a = x[["history","volume","death_share","pp_share","regional_share"]].copy()
                    for src in ("prior","dom"):
                        center = train[src+"_"+metric].mean()
                        n = x[src+"_balls"]
                        a[src] = (x[src+"_"+metric]-center).fillna(0)*n/(n+100)
                    return a
                a,b = features(train),features(test)
                y = train["actual_"+metric]
                pred = test[["player_key","dom_player","season","role","actual_balls","seen_ipl"]].copy()
                pred["skill"] = metric
                pred["domestic"] = test["dom_"+metric]
                pred["observed"] = test["actual_"+metric]
                for name,cols in [("control",a.columns[:-1]),("translated",a.columns)]:
                    scale = StandardScaler()
                    model = Ridge(alpha=len(train)).fit(scale.fit_transform(a[cols]),y)
                    pred[name] = np.maximum(0,model.predict(scale.transform(b[cols])))
                predictions.append(pred)
    d = pd.concat(predictions,ignore_index=True)
    d.to_csv(out/"component_forecasts.csv",index=False)
    scores = []
    for (role,metric),g in d[d.actual_balls>=MINIMUM].groupby(["role","skill"]):
        ctrl = (g.control-g.observed).abs()
        translated = (g.translated-g.observed).abs()
        gain = ctrl-translated
        years = gain.groupby(g.season).mean()
        low,high = interval(gain,resample(g))
        scores.append(dict(role=role,skill=metric,n=len(g),baseline=ctrl.mean(),mae=translated.mean(),
            gain=gain.mean(),low=low,high=high,better=(years>0).sum(),**{str(k):v for k,v in years.items()}))
    pd.DataFrame(scores).to_csv(out/"direct_skill.csv",index=False)


def report(panel,out):
    direct_skill_test(panel,out)
    results = []
    for n in [30,60,90]:
        f,explain = forecast(panel,n)
        results.append(validate(f,n))
        if n==MINIMUM:
            f.to_csv(out/"forecasts.csv",index=False)
            explain.to_csv(out/"contributions.csv",index=False)
            inc,carry = skill_tests(panel,f)
            inc.to_csv(out/"skill_gain.csv",index=False)
            carry.to_csv(out/"carryover.csv",index=False)
            f.drop_duplicates(["role","season","player_key"]).groupby(
                ["role","season","status"]).size().unstack(fill_value=0).to_csv(out/"opportunity.csv")
    scores = pd.concat(results,ignore_index=True)
    scores.to_csv(out/"validation.csv",index=False)
    summary = dict(cutoff=str(panel.cutoff.max().date()),season=int(panel.season.max()),minimum=MINIMUM,
                   window_days=LOOKBACK,first_test=FIRST_TEST)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(scores.query('minimum==60 and season=="pooled"').filter(regex="target|sample|^n$|mae").round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=ROOT.parent/"bcci_commentary/cricket.db")
    parser.add_argument("--balls",type=Path,default=ROOT/"app/data/balls.parquet")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        stage=Path(tmp)
        report(sources(args.db,args.balls,stage),stage)
        for file in sorted(stage.iterdir(),key=lambda p:p.name=="summary.json"):
            file.replace(args.out/file.name)
