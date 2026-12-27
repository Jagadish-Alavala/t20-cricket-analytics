"""The finder and its historical tests use exactly the same distance calculation."""
import numpy as np
import pandas as pd

PHASE = {"Top order":"early","Middle order":"middle","Finisher":"late",
         "Powerplay":"early","Middle overs":"middle","Death":"late"}


def distances(pool,setting,which=None):
    """Row = player to replace, column = alternative. Smaller is closer."""
    assert pool.player_key.is_unique and len(pool)>0
    assert pool.usage.nunique()==1 and pool.family.nunique()==1
    bat = pool.role.iloc[0]=="batting"
    scale = 20 if bat else 1.2
    phase = PHASE[pool.usage.iloc[0]]
    split = setting.spin_mix if bat else setting.left_mix
    high = setting.high_mix
    idx = np.arange(len(pool)) if which is None else np.atleast_1d(which)

    def delta(k,unit):
        x = pool[k].to_numpy(float)
        return (x[None,:]-x[idx,None])/unit

    def gap(k,unit):
        return abs(delta(k,unit))

    usage = .5*gap("pp_share",.25)+.5*gap("death_share",.22)
    shape = (.30*gap("four_six",4)+.20*gap("six",2.5)+.20*gap("dot",6)+
             .15*gap("credit",1.5)+.15*(gap("single",5) if bat else gap("wide",2)))
    match = (1-split)*gap("a",scale)+split*gap("b",scale)
    ground = (1-high)*gap("lower",scale)+high*gap("higher",scale)
    phase_gap = gap(phase,scale)
    raw = gap("raw_rate",scale)
    rates = gap("rate",scale)
    drop = np.maximum(0,delta("rate",scale)*(-1 if bat else 1))
    if not bat:
        raw = .65*raw+.35*gap("wk_raw_rate",2)
        rates = .65*rates+.35*gap("wk_rate",2)
        drop = .65*drop+.35*np.maximum(0,-delta("wk_rate",2))
    similar = .25*usage+.25*shape+.18*phase_gap+.12*match+.10*ground+.10*rates
    def thin(k):
        return 100/(100+pool[k].to_numpy(float)[None,:])
    # Evidence penalty belongs to the candidate only. Zero observations cannot
    # masquerade as high confidence in a league-average split.
    reliability = (.35*thin("effective_balls")+.25*thin(phase+"_evidence")+
                   .20*((1-split)*thin("a_evidence")+split*thin("b_evidence"))+
                   .20*((1-high)*thin("lower_evidence")+high*thin("higher_evidence")))
    replacement = .60*similar+.25*drop+.15*reliability
    neutral = .60*(.25*usage+.25*shape+.18*phase_gap+.10*rates)/.78+.25*drop
    neutral += .15*(.35*thin("effective_balls")+.25*thin(phase+"_evidence"))/.60
    for a in (raw,rates,similar,replacement,neutral):
        a[np.arange(len(idx)),idx] = np.inf
    return dict(source=raw,stage7=rates,neutral=neutral,similar=similar,replacement=replacement,
                deployment_gap=usage,skill_gap=shape,phase_gap=phase_gap,matchup_gap=match,
                ground_gap=ground,downside=drop,evidence_penalty=np.broadcast_to(reliability,similar.shape))


def rank(pool,player_key,setting,method="replacement"):
    p = pool.sort_values("player_key").reset_index(drop=True).copy()
    i = p.index[p.player_key.eq(player_key)].item()
    for k,a in distances(p,setting,i).items():
        p["distance_"+k] = a[0]
    q = p.drop(i).sort_values("distance_"+method,kind="stable").copy()
    q.insert(0,"rank",np.arange(1,len(q)+1))
    return q
