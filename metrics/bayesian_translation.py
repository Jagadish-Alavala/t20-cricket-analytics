"""Stage 5. Hierarchical, preseason, player-season forecasts on Stage 4's frozen cohort."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1].parent
SOURCE = ROOT / "stage4_translation"
OUT = ROOT / "stage5_bayes"
TARGETS = {"strike_rate":"batting", "economy":"bowling", "wickets_100":"bowling"}
ROLES = {"batting":["Top order","Middle order","Finisher"],
         "bowling":["Powerplay","Middle overs","Death"]}
KEY = ["target","season","player_key"]
LEVELS = (50,80,95)
# SD of prior changes on the rate scale (log rate for the Poisson model).
# These are modelling choices, held fixed across folds.
WIDTHS = {
    #                  residual, intercept, player, year, role, global, slope, history weight
    "strike_rate": (20., 3., 5., 7., 3., 1.8, 1.6, .68),
    "economy":     (1.1, .19, .26, .34, .24, .085, .095, .50),
    "wickets_100": (1., .036, .069, .078, .042, .023, .018, .10),
}


def environments(panel, balls, source=SOURCE):
    """Compare equivalent units. The response gives a player one vote, so
    calculate the previous IPL's scoring environment per qualifying player.
    """
    from metrics.ipl_translation import reviewed_ipl
    raw = pd.read_parquet(balls,columns=["match_id","innings","seq","league","year","batter_key",
            "bowler_key","bowler","kind","legal","wide","conceded","bat_runs"])
    raw = raw[raw.innings.isin([1,2])].copy()
    for field in ["bowler","bowler_key","batter_key"]:
        raw[field] = raw[field].astype("string")
    ipl = reviewed_ipl(raw[raw.league.eq("IPL")])
    ipl["faced"] = 1-ipl.wide
    table = panel.copy()
    for role,key,unit,runs,mult in [("batting","batter_key","faced","bat_runs",100.),
                                    ("bowling","bowler_key","legal","conceded",6.)]:
        by = ipl.groupby(["year",key])[[unit,runs]].sum()
        by = by[by[unit]>=60]
        rates = (mult*by[runs]/by[unit]).groupby(level=0).mean()
        use = table.role.eq(role)
        table.loc[use,"recent"] = (table.loc[use,"season"]-1).map(rates)
    if table.recent.isna().any():
        raise ValueError("Missing previous IPL")
    # Style is used only when known in the player's domestic sample.
    matches = pd.read_parquet(source/"matches.parquet",columns=["match_id","league","date"])
    dates = matches[matches.league.ne("IPL")].drop_duplicates("match_id").set_index("match_id").date
    known = raw[raw.match_id.isin(dates.index)&raw.kind.isin(["pace","spin"])].copy()
    known["date"] = known.match_id.map(dates)
    known["spin"] = known.kind.eq("spin")
    table["style"] = "Unknown"
    for yr,g in table[table.role.eq("bowling")].groupby("season"):
        f = known[known.date.between(g.start.iloc[0],g.cutoff.iloc[0],inclusive="left")]
        source_style = f.groupby("bowler_key").spin.agg(["mean","size"])
        calc = source_style[source_style["size"]>=24]["mean"]
        labels = g.player_key.map(calc).astype(float)
        table.loc[g.index,"style"] = np.select([labels.ge(.9),labels.le(.1)],["Spin","Pace"],default="Unknown")
    return table


def classify(df):
    batting = np.select([df.pp_share>=.40,df.death_share>=.23],
                        ["Top order","Finisher"],default="Middle order")
    bowling = np.select([df.death_share>=.30,df.pp_share>=.40],
                        ["Death","Powerplay"],default="Middle overs")
    return np.where(df.role=="batting",batting,bowling)


def split(data, year, target):
    eligible = data[(data.dom_balls>=60)&(data.role==TARGETS[target])].copy()
    eligible["usage"] = classify(eligible)
    train = eligible[(eligible.season<year)&(eligible.actual_balls>=60)].reset_index(drop=True)
    test = eligible[eligible.season==year].reset_index(drop=True)
    if train.empty or test.empty or train.actual_last.max()>=test.cutoff.min():
        raise ValueError("Check calendar split")
    if (eligible.dom_last>=eligible.cutoff).any() or (eligible.prior_last>=eligible.cutoff).any():
        raise ValueError("History crosses cutoff")
    return train,test


def design(train, test, target, roles=True, skills=True):
    """All features available at cutoff. Columns include their prior SD.
    Random-effect columns for unseen people and years are handled analytically.
    """
    scale,intercept,player,season,role_sd,global_sd,slope,weight = WIDTHS[target]
    df = pd.concat([train,test],ignore_index=True)
    n = len(train)
    count = target=="wickets_100"
    base = df["base_"+target if count else "recent"].to_numpy(float)
    change = weight*df["prior_delta_"+target].to_numpy(float)
    offset = np.log(base+change) if count else base+change
    columns = {"intercept":np.full(len(df),intercept)}

    def standard(s):
        x = s.to_numpy(dtype=float)
        sd = x[:n].std()
        if sd<1e-7:
            return np.zeros(len(x))
        return np.clip((x-x[:n].mean())/sd,-3,3)

    for k in ("volume","history"):
        columns[k] = standard(df[k])*global_sd
    if target=="strike_rate":
        features = ["scoring","six","dot","credit"]
    elif target=="economy":
        features = ["scoring","boundary","dot","wides"]
    else:
        features = ["credit","dot","boundary"]
    if skills:
        for k in features:
            columns["skill_"+k] = standard(df["skill_"+k])*global_sd
    if roles:
        if target!="strike_rate":
            columns["group_spin"] = role_sd*np.select([df["style"].eq("Spin"),df["style"].eq("Pace")],[-1.,1.],default=0.)
        for r,phase in zip(ROLES[TARGETS[target]],["powerplay","middle","death"]):
            member = df.usage.eq(r).to_numpy(float)
            columns["group_"+r] = role_sd*member
            if skills:
                columns["slope_"+r] = member*standard(df["skill_"+features[0]])*slope
                columns["phase_"+r] = member*standard(df["skill_"+phase])*slope
    for k in train.player_key.unique():
        columns["player_"+k] = df.player_key.eq(k).to_numpy(float)*player
    for k in train.season.unique():
        columns["season_"+str(k)] = df.season.eq(k).to_numpy(float)*season
    design = pd.DataFrame(columns)
    unseen = ~test.player_key.isin(train.player_key).to_numpy()
    return design,offset,player**2*unseen,season**2,base,change


def gaussian(X, y, exposure, scale):
    """Normal / inverse-gamma posterior. Coefficient prior is N(0, s² I).
    Posterior predictive degrees of freedom are 2a + n.
    """
    a0,b0 = 4.,3.
    noise = scale**2*(.35+.65*180/exposure)
    precision = np.eye(X.shape[1]) + X.T@(X/noise[:,None])
    cf = cho_factor(precision)
    cov = cho_solve(cf,np.eye(len(precision)))
    beta = cho_solve(cf,X.T@(y/noise))
    a = a0+len(y)/2
    b = b0+.5*(np.sum((y-X@beta)**2/noise)+beta@beta)
    return beta,cov,b/a,2*a


def poisson(X, y, offset):
    """Laplace posterior for wicket counts. offset includes log(balls / 100)."""
    beta = np.zeros(X.shape[1])
    for _ in range(40):
        mu = np.exp(offset+X@beta)
        precision = np.eye(len(beta))+X.T@(X*mu[:,None])
        grad = X.T@(y-mu)-beta
        cf = cho_factor(precision)
        if np.max(np.abs(grad))<1e-7:
            return beta,cho_solve(cf,np.eye(len(beta))),1.,np.inf
        beta += cho_solve(cf,grad)
    raise ArithmeticError("Poisson mode did not converge")


def draw_workloads(train, row, rng, draws):
    # A preseason mixture over prior seasons with >=60 opportunities. Smooth
    # thin role/history cells toward the complete training workload distribution.
    same = train[train.usage.eq(row.usage)&train.seen_ipl.eq(row.seen_ipl)]
    grid = train.actual_balls.to_numpy(dtype=int)
    n = rng.choice(grid,draws)
    match = rng.random(draws)<len(same)/(len(same)+20)
    if len(same):
        n[match] = rng.choice(same.actual_balls.to_numpy(dtype=int),match.sum())
    return n


def predictive(train,test,target,eta,latent,year_var,mult,df,draws=16000):
    """Credible intervals omit new season and observation noise.
    Predictive draws integrate both plus a historical workload mixture.
    """
    import zlib
    scale = WIDTHS[target][0]
    count = target=="wickets_100"
    records = []
    for j,r in enumerate(test.itertuples()):
        seed = zlib.crc32(f"stage5/{r.season}/{r.player_key}/{target}".encode())
        rng = np.random.default_rng(seed)
        n = draw_workloads(train,r,rng,draws)
        if count:
            log_rate = eta[j]+np.sqrt(latent[j]+year_var)*rng.standard_normal(draws)
            outcome = 100*rng.poisson(np.exp(log_rate)*n/100)/n
        else:
            z = rng.standard_t(df,draws)
            spread = (latent[j]+year_var+scale**2*(.35+.65*180/n))*mult
            outcome = eta[j]+np.sqrt(spread)*z
        record = {"workload_median":np.median(n)}
        for level in LEVELS:
            tail = (100-level)/200
            critical = norm.ppf(1-tail) if count else t.ppf(1-tail,df)
            edges = eta[j]+np.array([-1,1])*critical*np.sqrt(mult*latent[j])
            if count:
                edges = np.exp(edges)
            record[f"skill_low{level}"],record[f"skill_high{level}"] = edges
            low,high = np.quantile(outcome,[tail,1-tail])
            record[f"low{level}"],record[f"high{level}"] = max(0.,low),high
        records.append(record)
    return pd.DataFrame(records)


def project(train,test,target,roles=True,skills=True,intervals=False):
    count = target=="wickets_100"
    scale = WIDTHS[target][0]
    features,offset,extra,year_var,base,change = design(train,test,target,roles,skills)
    size = len(train)
    X = features.to_numpy(float)
    exposure = train.actual_balls.to_numpy(float)
    if count:
        params = poisson(X[:size],train.actual_wickets.to_numpy(float),offset[:size]+np.log(exposure/100))
    else:
        params = gaussian(X[:size],train["actual_"+target].to_numpy(float)-offset[:size],exposure,scale)
    beta,cov,mult,df = params
    future = X[size:]
    eta = offset[size:]+future@beta
    var = (future*(future@cov)).sum(axis=1)+extra
    if not np.isfinite(eta).all() or (var<0).any():
        raise ValueError("Invalid player projection")
    # Median on the latent rate scale. The wicket predictive mean includes
    # lognormal variance. Use one predictive mean per outcome for MAE and RMSE.
    result = pd.DataFrame({"estimate":np.exp(eta+(var+year_var)/2) if count else eta})
    if not intervals:
        return result
    terms = pd.DataFrame(future*beta,columns=features.columns)
    result["league_rate"] = base[size:]
    result["history_shift"] = change[size:]
    result["offset"] = offset[size:]
    for label,prefix in [("common",("intercept","history","volume")),("skills","skill_"),
                         ("role_term",("group_","slope_","phase_")),("player_term","player_")]:
        result[label] = terms.loc[:,terms.columns.str.startswith(prefix)].sum(axis=1)
    result["latent_median"] = np.exp(eta) if count else eta
    result["log_adjustment"] = (var+year_var)/2 if count else 0.
    return pd.concat([result,predictive(train,test,target,eta,var,year_var,mult,df)],axis=1)


def run_folds(panel, previous):
    blocks = []
    if previous.duplicated(KEY).any():
        raise ValueError("Duplicate Stage 4 keys")
    for (target,year),ref in previous.groupby(["target","season"]):
        train,test = split(panel,year,target)
        ref = ref.set_index("player_key").loc[test.player_key].reset_index()
        if not (ref.training_rows.eq(len(train)).all() and
                np.allclose(ref.observed,test["actual_"+target],equal_nan=True) and
                np.allclose(ref.actual_balls,test.actual_balls)):
            raise ValueError("Stage 4 sample changed")
        print(year,target,len(train),len(test),flush=True)
        out = ref[KEY+["role","dom_player","cutoff","dom_balls","prior_balls","sources","seen_ipl","domestic",
                "actual_balls","observed","status","league","prior","role_model","full","training_rows"]].copy()
        out = out.rename(columns={"full":"stage4"})
        out["usage"] = test.usage
        out["style"] = test["style"]
        original_train,original_test = [x.assign(recent=x["base_"+target]) for x in (train,test)]
        out["old_environment"] = project(original_train,original_test,target).estimate
        out["pp_share"], out["death_share"] = test.pp_share,test.death_share
        out["group_rows"] = test.usage.map(train.usage.value_counts()).fillna(0)
        out["past_rows"] = test.player_key.map(train.player_key.value_counts()).fillna(0).astype(int)
        out["training_end"] = train.actual_last.max()
        out["pooled"] = project(train,test,target,roles=False).estimate
        out["no_skills"] = project(train,test,target,skills=False).estimate
        model = project(train,test,target,intervals=True).rename(columns={"estimate":"stage5"})
        blocks.append(pd.concat([out,model],axis=1))
    d = pd.concat(blocks,ignore_index=True)
    if len(d)!=len(previous) or d.duplicated(KEY).any():
        raise ValueError("Stage 4 cohort mismatch")
    return d


def calibrate(frame):
    """Optional sequential correction using only earlier out-of-sample errors."""
    out = frame.copy()
    for target, g in frame.groupby("target"):
        for yr, test in g.groupby("season"):
            past = g[(g.status=="evaluated")&(g.season<yr)]
            lo = hi = test.stage5
            for level in LEVELS:
                a,b = f"low{level}",f"high{level}"
                if len(past):
                    residual = past.observed-past.stage5
                    score = np.where(residual>=0,residual/(past[b]-past.stage5),
                                     -residual/(past.stage5-past[a]))
                    k = min(len(score),int(np.ceil((len(score)+1)*level/100)))
                    factor = np.sort(score)[k-1]
                else:
                    factor = 1.
                lo = np.minimum(lo, (test.stage5+factor*(test[a]-test.stage5)).clip(lower=0))
                hi = np.maximum(hi, test.stage5+factor*(test[b]-test.stage5))
                out.loc[test.index,"adj_"+a] = lo
                out.loc[test.index,"adj_"+b] = hi
                out.loc[test.index,"factor"+str(level)] = factor
    return out


def paired_gain(g, baseline):
    diff = (g[baseline]-g.observed).abs()-(g.stage5-g.observed).abs()
    by = diff.groupby(g.player_key).agg(["sum","size"])
    rng = np.random.default_rng(541)
    draw = rng.integers(0,len(by),size=(4000,len(by)))
    change = by["sum"].to_numpy()[draw].sum(1)/by["size"].to_numpy()[draw].sum(1)
    return diff.mean(),*np.quantile(change,[.025,.975])


def evaluate(projections):
    valid = projections[projections.status.eq("evaluated")]
    results,calibration = [],[]
    for target,d in valid.groupby("target"):
        sets = [("all",d),("new",d[~d.seen_ipl]),("returning",d[d.seen_ipl]),*d.groupby("usage")]
        for cohort,part in sets:
            for season,g in [("pooled",part),*part.groupby("season")]:
                if g.empty:
                    continue
                key = dict(target=target,cohort=cohort,season=season,n=len(g),players=g.player_key.nunique())
                row = key.copy()
                for method in ["stage4","stage5","league_rate","prior","role_model","pooled","no_skills","old_environment"]:
                    error = g[method]-g.observed
                    row[method+"_mae"] = error.abs().mean()
                    row[method+"_rmse"] = np.sqrt((error**2).mean())
                    row[method+"_bias"] = error.mean()
                if season=="pooled":
                    for ref in ["stage4","pooled","no_skills","league_rate"]:
                        row[ref+"_gain"],row[ref+"_low"],row[ref+"_high"] = paired_gain(g,ref)
                results.append(row)
                for level in LEVELS:
                    for marker in ["","adj_"]:
                        low,high = g[f"{marker}low{level}"],g[f"{marker}high{level}"]
                        width = high-low
                        penalty = (low-g.observed).clip(lower=0)+(g.observed-high).clip(lower=0)
                        hits = g.observed.between(low,high)
                        calibration.append(dict(**key,level=level,method="adjusted" if marker else "raw",
                            hits=hits.sum(),coverage=hits.mean(),mean_width=width.mean(),
                            interval_score=(width+2*penalty/(1-level/100)).mean()))
    return pd.DataFrame(results),pd.DataFrame(calibration)


def build(source, balls, out):
    panel = environments(pd.read_parquet(source/"panel.parquet"),balls,source)
    old = pd.read_csv(source/"forecasts.csv")
    data = calibrate(run_folds(panel,old))
    validation, coverage = evaluate(data)
    stage4 = pd.read_csv(source/"validation.csv")
    ref = stage4.query("minimum==60 and sample=='all'").set_index(["target","season"])
    scores = validation[validation.cohort.eq("all")].set_index(["target","season"])
    scores.index = pd.MultiIndex.from_tuples([(k,str(s)) for k,s in scores.index])
    if len(scores)!=len(ref) or not np.allclose(scores.stage4_mae.reindex(ref.index),ref.full_mae):
        raise ValueError("Cannot reproduce Stage 4 errors")
    reviewed = data[data.status=="evaluated"]
    for prefix in ("","adj_","skill_"):
        limits = [prefix+"low"+str(k) for k in reversed(LEVELS)]+[prefix+"high"+str(k) for k in LEVELS]
        if not (np.diff(data[limits].to_numpy(),axis=1)>=0).all():
            raise ValueError("Intervals crossed or missing")
    summary = dict(first=int(reviewed.season.min()),last=int(reviewed.season.max()),
        projection=int(data.season.max()),cutoff=data.cutoff.max(),draws=16000,
        minimum=60,inputs="Stage 4 local panel + reviewed IPL ball export")
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        panel.to_parquet(stage/"inputs.parquet",index=False)
        data.to_csv(stage/"forecasts.csv",index=False)
        data[data.status=="projection"].to_csv(stage/"projections.csv",index=False)
        validation.to_csv(stage/"validation.csv",index=False)
        coverage.to_csv(stage/"coverage.csv",index=False)
        (stage/"summary.json").write_text(json.dumps(summary,indent=2))
        for f in sorted(stage.iterdir(),key=lambda x:x.name=="summary.json"):
            f.replace(out/f.name)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--source",type=Path,default=SOURCE)
    arg.add_argument("--balls",type=Path,default=ROOT/"T20_Analytics_App/app/data/balls.parquet")
    arg.add_argument("--out",type=Path,default=OUT)
    args = arg.parse_args()
    build(args.source,args.balls,args.out)
