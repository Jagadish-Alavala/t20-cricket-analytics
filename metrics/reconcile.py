"""Reconcile full innings with previously aligned Cricsheet records (ODC-By 1.0)."""
import argparse
from pathlib import Path
import pandas as pd

KEY = ["match_id", "innings"]


def totals(path):
    columns = KEY + ["league","year","batting_team","runs","team_wkt","legal","sparse_ca"]
    d = pd.read_parquet(path,columns=columns)
    return d.groupby(KEY,observed=True).agg(
        league=("league","first"), year=("year","first"), team=("batting_team","first"),
        team_runs=("runs","sum"), wickets=("team_wkt","sum"),
        legal=("legal","sum"), sparse=("sparse_ca","sum")).reset_index()


def reconcile(path, reference, output):
    scores = totals(path)
    events = pd.read_parquet(path,columns=KEY+[
        "seq","league","year","batter_key","bowler_key","batter","bowler","runs",
        "legal","wide","team_wkt","bowler_wkt","event_kind","out_key","sparse_ca"])
    missing = events.batter.isna() | events.bowler.isna()
    placeholder = (events.batter.str.startswith("Unidentified [",na=False)
                   | events.bowler.str.startswith("Unidentified [",na=False))
    unknown_wide = events.wide.eq(1) & events.team_wkt.eq(1) & events.event_kind.isna()
    off = events.team_wkt.eq(1) & events.out_key.notna() & events.out_key.astype("string").ne(events.batter_key.astype("string"))
    unknown_victim = off & ~events.out_key.isin(events.batter_key) & ~events.out_key.isin(events.bowler_key)
    review_events = events.assign(missing_player=missing, placeholder=placeholder,
        check_wide=unknown_wide, check_victim=unknown_victim, check_non_striker=off & events.event_kind.isna())
    rows = review_events.loc[missing | placeholder | unknown_wide | unknown_victim
                             | (off & events.event_kind.isna()) | events.sparse_ca.eq(1)]
    output.mkdir(exist_ok=True, parents=True)
    rows.to_csv(output/"event_review.csv",index=False)
    ref = pd.read_csv(reference)
    aligned = ref.loc[ref.status.eq("aligned"), KEY+["cricsheet_id","runs","reference_wkts","reference_legal"]]
    data = scores.merge(aligned,how="outer",on=KEY,validate="1:1",indicator=True)
    data["reference"] = data.pop("_merge").map({"left_only":"unmatched","right_only":"missing feed","both":"matched"}).astype("string")
    matched = data.reference.eq("matched")
    mismatch = matched & (data.team_runs.ne(data.runs) | data.wickets.ne(data.reference_wkts) | data.legal.ne(data.reference_legal))
    data.loc[mismatch,"reference"] = "mismatch"
    data["check_length"] = data.legal.gt(120) | data.wickets.gt(10)
    review = data.check_length | data["sparse"].gt(0) | data.reference.isin(["mismatch","missing feed"])
    for name, table in [("reconciliation",data),("needs_review",data[review])]:
        table.convert_dtypes().to_csv(output/f"{name}.csv",index=False)
    print(data.reference.value_counts().to_dict(), "flagged for review",int(review.sum()))
    if mismatch.any() or data.reference.eq("missing feed").any():
        raise ValueError("Reference discrepancy. Check needs_review.csv before accepting the build.")
    return {"Innings matched to Cricsheet":int(matched.sum()),"Innings without a reference":int((~matched).sum()),
            "Innings flagged for source review":int(review.sum()),"Events flagged for source review":len(rows)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balls",type=Path, default=root/"app/data/balls.parquet")
    parser.add_argument("--reference",type=Path,default=root.parent/"stage2_reconciliation/innings.csv")
    parser.add_argument("--output",type=Path,default=root.parent/"scorecard_repair")
    args = parser.parse_args()
    reconcile(args.balls,args.reference,args.output)
