"""Frozen time split. Rebuild model inputs from outcomes, never archive-fit values."""
import argparse
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
if __package__:
    from . import t20_metrics as tm
else:
    import t20_metrics as tm


def evaluate(db, out, cutoff="2025-01-01"):
    out.mkdir(exist_ok=True,parents=True)
    with sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True) as con:
        m = pd.read_sql("""SELECT match_id, start_date, league, year, ground, first_total,
            won_batting_first FROM t20_par WHERE clean=1 AND balls1=120 AND balls2=120""",con).set_index("match_id")
        d = pd.read_sql("""SELECT match_id, innings, legal, score_before, balls_before, wkts_before,
             bat_runs, conceded, runs, is_wicket, bowler_wkt, batter_key, bowler_key, out_key
             FROM t20_ball_metrics WHERE match_id IN (SELECT match_id FROM t20_par WHERE clean=1
             AND balls1=120 AND balls2=120)""",con)
    d["legal"] = d.legal.astype(bool)
    d["first_total"] = d.match_id.map(m.first_total)
    dates = pd.to_datetime(m.start_date.str[:10])
    historical = dates < pd.Timestamp(cutoff)
    train = d.match_id.map(historical).to_numpy()
    if train.all() or not train.any():
        raise ValueError("Need both historical and future matches")
    print("Train/test matches", historical.sum(), (~historical).sum(),flush=True)
    # Mask future scores even for par shrinkage. Future season buckets inherit
    # parent estimates. A chase may use its own completed first innings score.
    par = tm.nested_par(m.assign(first_total=m.first_total.where(historical))).par
    p = tm.fit_dl(d[train & d.innings.eq(1)])
    scale = tm.solve_lam(p,par.to_numpy(),p[8])
    lam = d.match_id.map(pd.Series(scale,index=m.index)).to_numpy()
    b = 120 - d.balls_before.to_numpy()
    w = d.wkts_before.to_numpy()
    inn,score = d.innings.to_numpy(), d.score_before.to_numpy()
    resources = tm.R(p,b,w,lam)
    full = tm.R(p,120,0,lam)
    target = np.where(inn==1,d.match_id.map(par),d.first_total+1)
    actual = d.match_id.map(m.won_batting_first).astype(int).to_numpy()
    y = np.where(inn==1,actual,1-actual)
    lr = tm.log_ratio(inn,score,resources,full,target)
    n = tm.fit_exponent(lr[train],y[train])
    close = train & (inn==2) & (b>0) & (b<=18)
    finish = tm.fit_finish(resources[close],(target-score)[close],b[close],y[close])
    original_wp = tm.probability(n,inn,score,resources,full,target,b,w)
    wp = tm.probability(n,inn,score,resources,full,target,b,w,finish)
    X = np.c_[b,w,target,inn]
    t = d.loc[train].copy()
    bat,charged,loss,credit = tm.expected_values(X[train],t.bat_runs,t.conceded,t.is_wicket,t.bowler_wkt,X[~train])
    after = b-d.legal.to_numpy()
    remaining = tm.R(p,after,w+d.is_wicket.to_numpy(),lam)
    no_loss = tm.R(p,after,w,lam)
    d["impact"] = d.runs + remaining - resources
    d["wkt_impact"] = np.where(d.is_wicket.eq(1)&d.out_key.notna()&d.out_key.ne(d.batter_key),remaining-no_loss,0)
    d["bowl_impact"] = np.where(d.is_wicket.gt(d.bowler_wkt),d.runs+no_loss-resources,d.impact)
    t = d.loc[train].copy()
    t["adj_bat"],t["adj_bowl"] = tm.adjusted_impact(t)
    t["bat_value"] = t.impact - t.wkt_impact
    t["bowl_value"] = -t.bowl_impact
    # Evaluate future player performance against past ratings without
    # recalculating opponent adjustments or expected rates on the test set.
    after_score = score + d.runs.to_numpy()
    wp_next = tm.probability(n,inn,after_score,remaining,full,target,after,w+d.is_wicket.to_numpy(),finish)
    wp_safe = tm.probability(n,inn,after_score,no_loss,full,target,after,w,finish)
    hold = d.loc[~train].copy()
    hold["original_wp"] = original_wp[~train]
    hold["after_wp"] = wp_next[~train]
    hold["after_safe"] = wp_safe[~train]
    hold["wt_cost"] = (no_loss - tm.R(p,after,w+1,lam))[~train]
    hold["next_balls"] = after[~train]
    hold["simple_remaining"] = (b[~train]/120)*m.loc[historical,"first_total"].mean()
    hold["year"] = hold.match_id.map(dates.dt.year)
    hold["win"],hold["wp"] = y[~train],wp[~train]
    hold["remaining"] = resources[~train]
    hold["xbat"],hold["xcharge"],hold["xloss"],hold["xcredit"] = bat,charged,loss,credit
    # Both metrics use identical players, support, shrinkage and outcomes.
    # Test a specific use case: ordering boundary risk for known opponents.
    for role in ("bat","bowl"):
        key = "batter_key" if role=="bat" else "bowler_key"
        g = t.groupby(key)
        count = hold[key].map(g.size()).fillna(0)
        hold[role+"_count"] = count
        for col in (role+"_value","adj_"+role):
            hold[col] = hold[key].map(g[col].mean())
    hold = hold.assign(baseline=hold.innings.map(t.groupby("innings").is_wicket.mean()))
    results, bins, player_rows, cost_rows = [], [], [], []
    for year,f in hold.groupby("year"):
        a = f[f.innings.eq(1)].copy()
        # Compare future runs after a legal wicket or non-wicket at a
        # similar state. This is observational, not a causal estimate.
        a = a[a.legal & a.next_balls.gt(0)].copy()
        a["future"] = a.first_total - a.score_before - a.runs
        a["bucket"] = a.next_balls // 6
        a["stage"] = pd.cut(a.balls_before,[-1,35,89,119],labels=["1-6","7-15","16-20"])
        cell = a.groupby(["stage","bucket","wkts_before","is_wicket"],observed=True).agg(
            future=("future","mean"),cost=("wt_cost","mean"),n=("future","size")).unstack()
        cell = cell[(cell.n[0]>=20)&(cell.n[1]>=5)]
        for phase,h in cell.groupby(level=0,observed=True):
            cost_rows.append(dict(year=year,overs=phase,wickets=int(h.n[1].sum()),
              observed_gap=np.average(h.future[0]-h.future[1],weights=h.n[1]),
              estimated_cost=np.average(h.cost[1],weights=h.n[1])))
        a = f[f.innings.eq(1)]
        for role, key, future in [("bat","batter_key", f.impact-f.wkt_impact),
                                  ("bowl","bowler_key",-f.bowl_impact)]:
            group = f.assign(future=future).groupby(key)
            comp = pd.DataFrame({"past":group[role+"_count"].first(),"new":group.size(),
                   "raw":group[role+"_value"].first(),"adjusted":group["adj_"+role].first(),
                   "future":group.future.mean()})
            comp = comp[(comp.past>=100)&(comp.new>=100)&~comp.index.str.startswith("?:")]
            player_rows.append(dict(year=year,role=role,players=len(comp),
                prior_raw_spearman=comp.raw.corr(comp.future,method="spearman"),
                prior_adjusted_spearman=comp.adjusted.corr(comp.future,method="spearman")))
        known = f[(f.bat_count>=100)&(f.bowl_count>=100)&~f.bowler_key.str.startswith("?:")&~f.batter_key.str.startswith("?:")]
        boundary = known.bat_runs.isin([4,6])
        row = dict(year=int(year),train_matches=int(historical.sum()),matches=f.match_id.nunique(),
                   non_wides=len(f),exponent=n,wp_brier=((f.wp-f.win)**2).mean(),
                   wp_constant_brier=0.25,remaining_mae=(a.remaining-(a.first_total-a.score_before)).abs().mean(),
                   simple_remaining_mae=(a.simple_remaining-(a.first_total-a.score_before)).abs().mean(),
                   wp_after_brier=((f.after_wp-f.win)**2).mean(),
                   mean_wpa_pp=100*(f.after_wp-f.wp).mean(),
                   known_pairs=len(known),raw_boundary_auc=roc_auc_score(boundary,known.bat_value-known.bowl_value),
                   adj_boundary_auc=roc_auc_score(boundary,known.adj_bat-known.adj_bowl))
        for label,actual,pred in [("bat","bat_runs","xbat"),("charge","conceded","xcharge"),
                                  ("loss","is_wicket","xloss"),("credit","bowler_wkt","xcredit")]:
            row[label+"_mse"] = ((f[actual]-f[pred])**2).mean()
            row[label+"_constant_mse"] = ((f[actual]-t[actual].mean())**2).mean()
            row[label+"_actual_minus_expected_100"] = 100*(f[actual]-f[pred]).mean()
        row["wp_original_brier"] = ((f.original_wp-f.win)**2).mean()
        for limit in [1,6,18]:
            late = f[f.innings.eq(2)&f.balls_before.ge(120-limit)]
            row[f"n_last_{limit}"] = len(late)
            row[f"matches_last_{limit}"] = late.match_id.nunique()
            row[f"old_brier_last_{limit}"] = ((late.original_wp-late.win)**2).mean()
            row[f"new_brier_last_{limit}"] = ((late.wp-late.win)**2).mean()
        for i,g in f.groupby("innings"):
            row[f"wp_auc_inn{i}"] = roc_auc_score(g.win,g.wp)
            row[f"wp_brier_inn{i}"] = ((g.wp-g.win)**2).mean()
            group = g.groupby((g.wp*10).astype(int).clip(0,9)).agg(
                balls=("win","size"),matches=("match_id","nunique"),predicted=("wp","mean"),observed=("win","mean"))
            row[f"wp_ece_inn{i}"] = np.average((group.predicted-group.observed).abs(),weights=group.balls)
            bins.append(group.rename_axis("decile").reset_index().assign(year=year,innings=i))
        results.append(row)
    pd.DataFrame(player_rows).to_csv(out/"player_validation.csv",index=False)
    pd.DataFrame(cost_rows).to_csv(out/"wicket_validation.csv",index=False)
    pd.concat(bins).to_csv(out/"calibration.csv",index=False)
    pd.DataFrame(results).to_csv(out/"holdout.csv",index=False)
    print(pd.DataFrame(results).round(5).T)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db")
    parser.add_argument("output",type=Path)
    parser.add_argument("--cutoff",default="2025-01-01")
    a=parser.parse_args()
    evaluate(a.db,a.output,a.cutoff)
