"""Source reviews against Cricsheet (ODC-By 1.0). Never edit raw commentary."""
WIDE_MATCH = "ff35ae9d-2a74-4dea-94fa-793d45d09347"
# Match, innings, sequence of seventh legal ball, legal count before it, Cricsheet ID.
MISCOUNTS = [("CA:13970",2,93,90,1321465),("CS:419155",1,120,114,419155)]
# Complete chase delivery sequences agree. First innings commentary is incomplete.
# Match: (local first total, verified target, chase events, final score, reference ID)
CHASES = {"42b16e02-b49c-41ae-8525-1084c84513f1": (113,116,69,119,1304078),
          "84ced2ed-5baf-4b38-b32a-4e33bbe647d7": (125,147,113,147,1280272)}


def correct_wide(d):
    # Cricsheet 1527686 plus the provider's explicit "a wide is called" text.
    match = d.match_id.eq(WIDE_MATCH)
    if not match.any():
        return
    mask = match & d.innings.eq(2) & d.seq.eq(63)
    if mask.sum()!=1:
        raise ValueError("Recheck 1527686 after source revision")
    row = d[mask].iloc[0]
    if row.wide and row.runs==1:
        return
    if (row.batter_id!=27765 or row.runs!=0 or row.is_wicket or row.scoring!="0"
            or "a wide is called" not in str(row.commentary)):
        raise ValueError("Stale wide review for 1527686")
    d.loc[mask,["runs","bat_runs","conceded"]] = [1,0,1]
    d.loc[mask,"wide"], d.loc[mask,"legal"] = True,False


def reviewed_schedule(d):
    for mid,inn,seq,before,ref in MISCOUNTS:
        idx = d.match_id.eq(mid) & d.innings.eq(inn)
        if not idx.any():
            continue
        ball = d[idx & d.seq.eq(seq)]
        if len(ball)!=1 or not ball.legal.iloc[0] or ball.balls_before.iloc[0]!=before or d.loc[idx,"legal"].sum()!=121:
            raise ValueError(f"Recheck extra ball in {ref}")
        # Only at the extra delivery does the model know the over continued.
        d.loc[idx & d.seq.ge(seq),"sched"] = 121


def verified_target(d):
    for mid,(original,target,n,total,ref) in CHASES.items():
        mask = d.match_id.eq(mid) & d.innings.eq(2)
        if not mask.any():
            continue
        x=d[mask]
        if x.first_total.iloc[0]==target-1:
            continue
        if (len(x)!=n or x.first_total.iloc[0]!=original or x.runs.sum()!=total
                or x.score_before.max()>=target or x.sched.ne(120).any()):
            raise ValueError(f"Recheck target in {ref}")
        d.loc[mask,"target2"] = target
