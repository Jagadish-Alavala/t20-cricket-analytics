"""Batter, bowler and ground cheat sheets: every stat, its rank, and whether it repeats. Writes app/data/cheat_sheets.json.

The page (app/views/cheat_sheets.py) only draws this file, so the hosted app needs no ball-by-ball data for it.

  CRICKET_DB=/path/to/cricket.db python metrics/cheat_sheets.py     # daily build, needs app/data/balls.parquet
  python metrics/cheat_sheets.py --sources ../EBI                   # once: bowling arms and false shots

False shots are not in the live feeds, and bowling arm only in part. Both come from the older t20_2015..2024.csv files
(to August 2024), saved here as two small tables. Cricket Australia's hand fields fill the gaps, once corrected: they were
recorded the wrong way round for years (see feed_arms, and ball_tags.py for batters).
"""
import json, os, re, sqlite3, sys, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "app" / "data"
OUT, ARMS, FALSE = DATA / "cheat_sheets.json", HERE / "bowler_arms.csv", HERE / "false_shots_2022_24.csv"

START = "2022-01-01"
SPLIT = "2024-07-01"           # repeat test: does a stat before this date predict the same stat after it?
EARLY_SPLIT = "2023-04-01"     # splits the years before SPLIT, so the plan-line replay never sees later matches
FALSE_SPLIT = "2023-05-01"     # false shots stop in August 2024, so their two halves meet earlier
LEAGUES = ["IPL", "T20I", "BBL", "CPL", "MLC", "ILT20", "T20 Blast", "GSL"]
RECLASSIFY = {"MLC 2023": "MLC", "Global T20 Canada 2023": "GT20 Canada", "Global T20 Canada 2024": "GT20 Canada"}
MIN_BALLS, MIN_BOWLED, MIN_GAMES = 1000, 600, 15   # to be ranked: balls faced, balls bowled, full matches at a ground
REPEATS = 0.30                    # a stat needs this correlation between the two halves to headline a card
MIN_TYPE, EDGE = 60, 5             # a plan needs this many balls, and this many runs per 100 balls after shrinking
TYPES = ["Right-arm pace", "Left-arm pace", "Off-spin", "Leg-spin", "Left-arm orthodox", "Left-arm wrist spin"]

# names spelled differently in the two sources (live name: older file's name)
ALIAS = {"Mohammad Shami": "Mohammed Shami", "Jimmy Neesham": "James Neesham", "Shaheen Afridi": "Shaheen Shah Afridi",
         "Patrick Brown": "Pat Brown", "Mitch Marsh": "Mitchell Marsh", "Rasikh Dar": "Rasikh Salam",
         "Fareed Ahmad Malik": "Fareed Ahmad", "Daniel Christian": "Dan Christian", "Matthew Quinn": "Matt Quinn",
         "Muhammad Hasnain": "Mohammad Hasnain", "Hassan Ali": "Hasan Ali", "Thangarasu Natarajan": "T Natarajan",
         "Zak Foulkes": "Zakary Foulkes", "Andrew Gorvin": "Andy Gorvin", "Muhammad Wasim": "Mohammad Wasim",
         "Matthew Salisbury": "Matt Salisbury", "Gulshan Jha": "Gulsan Jha", "Muhammad Abbas Afridi": "Abbas Afridi",
         "Mike Finan": "Michael Finan", "Raphy Weatherall": "Raphael Weatherall"}
# not in the older files under any spelling, or first seen after them
MANUAL_ARM = {n: "Left" for n in [
    "Saurabh Netravalkar", "Ashwani Kumar", "Kaleem Sana", "Gurjapneet Singh", "Bilal Khan", "Jediah Blades",
    "Newman Nyamhuri", "Dinesh Nakrani"]} | {n: "Right" for n in [
    "Prince Yadav", "Mitch Owen", "Dilon Heyliger", "Yudhvir Singh Charak", "Auqib Nabi", "Sakib Hussain", "Daryn Dupavillion",
    "Jack Edwards", "Shadley van Schalkwyk", "Eshan Malinga", "Jessy Singh", "Will O'Rourke", "Rushil Ugarkar", "Tinotenda Maposa",
    "James Anderson", "Mahli Beardman", "Ned Leonard", "Harry Manenti", "Fergus O'Neill", "Ashok Sharma", "Aizaz Khan",
    "Andile Simelane", "Janak Prakash", "Jeremy Gordon", "Daryl Mitchell"]}

# one ground, several spellings across the feeds. City-less names come from Cricket Australia's feed.
GROUNDS = {
    "Edgbaston": "Edgbaston, Birmingham", "Trent Bridge": "Trent Bridge, Nottingham", "The Oval": "The Oval, London",
    "The Rose Bowl": "The Rose Bowl, Southampton", "Headingley": "Headingley, Leeds", "Old Trafford": "Old Trafford, Manchester",
    "St Lawrence Ground": "St Lawrence Ground, Canterbury", "Grace Road": "Grace Road, Leicester",
    "Riverside Ground": "Riverside Ground, Durham", "New Roads": "New Road, Worcester", "Sophia Gardens": "Sophia Gardens, Cardiff",
    "The County Ground, Taunton": "County Ground, Taunton", "The County Ground, Hove": "County Ground, Hove",
    "The County Ground, Northampton": "County Ground, Northampton", "Bristol County Ground, Bristol": "County Ground, Bristol",
    "Seat Unique Stadium, Bristol": "County Ground, Bristol", "Lord's Cricket Ground": "Lord's, London",
    "Harare Sports Club": "Harare Sports Club, Harare", "Kensington Oval": "Kensington Oval, Bridgetown",
    "Guyana National Stadium": "Providence Stadium, Guyana", "Guyana National Stadium, Providence": "Providence Stadium, Guyana",
    "Daren Sammy National Cricket Stadium": "Daren Sammy National Cricket Stadium, Gros Islet",
    "Brian Lara Cricket Academy": "Brian Lara Cricket Academy, Tarouba", "Warner Park": "Warner Park, Basseterre",
    "Sir Vivian Richards Stadium": "Sir Vivian Richards Stadium, North Sound", "MCG": "Melbourne Cricket Ground, Melbourne",
    "SCG": "Sydney Cricket Ground, Sydney", "The Gabba": "The Gabba, Brisbane", "Brisbane Cricket Ground, Woolloongabba, Brisbane": "The Gabba, Brisbane",
    "Adelaide Oval": "Adelaide Oval, Adelaide", "Perth Stadium": "Perth Stadium, Perth", "Optus Stadium": "Perth Stadium, Perth",
    "Optus Stadium, Perth": "Perth Stadium, Perth", "GMHBA Stadium": "GMHBA Stadium, Geelong", "Marvel Stadium": "Marvel Stadium, Melbourne",
    "ENGIE Stadium": "ENGIE Stadium, Sydney", "Bellerive Oval": "Bellerive Oval, Hobart", "Blundstone Arena, Hobart": "Bellerive Oval, Hobart",
    "Ninja Stadium": "Bellerive Oval, Hobart", "Ninja Stadium (Bellerive)": "Bellerive Oval, Hobart", "Hagley Oval": "Hagley Oval, Christchurch",
    "Sharjah Cricket Association Stadium": "Sharjah Cricket Association Stadium, Sharjah", "Queens Sports Club": "Queens Sports Club, Bulawayo",
    "Rawalpindi Cricket Stadium": "Rawalpindi Cricket Stadium, Rawalpindi", "Al Amerat Cricket Ground": "Al Amerat Cricket Ground, Al Amerat",
    "Oakland Coliseum": "Oakland Coliseum, Oakland", "Oakland-Alameda County Coliseum": "Oakland Coliseum, Oakland",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana Cricket Stadium, Lucknow",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh": "Maharaja Yadavindra Singh Stadium, New Chandigarh",
    "M.Chinnaswamy Stadium, Bengaluru": "M Chinnaswamy Stadium, Bengaluru", "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium, Chennai",
    "Grand Prairie Stadium": "Grand Prairie Stadium, Dallas", "CAA Centre": "CAA Centre, Brampton"}
# that feed also calls six different grounds "County Ground" or "The County Ground": the home side tells them apart
COUNTY = {"Northamptonshire": "Northampton", "Sussex": "Hove", "Gloucestershire": "Bristol", "Somerset": "Taunton",
          "Essex": "Chelmsford", "Derbyshire": "Derby"}


def ground_names(venue, match):
    from lib import norm_venue_series
    v = norm_venue_series(venue).replace(GROUNDS)
    home = match.str.extract(r"^(\w+)")[0].map(COUNTY)
    return v.where(~v.isin(["County Ground", "The County Ground"]), "County Ground, " + home)


def plain(name):
    s = re.sub(r"\s*\[.*\]", "", str(name))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("-", " ")
    return re.sub(r"[^a-z ]", "", s).strip()


def arm_of(style):
    """'LFM' -> Left, 'RM/OB' -> Right, 'SLA' -> None (a spinner)."""
    m = re.fullmatch(r"([RL])(?:F|FM|MF|M)", str(style).split("/")[0])
    return {"R": "Right", "L": "Left"}[m[1]] if m else None


def build_sources(folder):
    cols = ["p_match", "date", "competition", "bat", "p_bat", "bowl", "p_bowl", "bowl_style", "ballfaced", "control"]
    old = pd.concat([pd.read_csv(Path(folder) / f"t20_{y}.csv", usecols=cols, low_memory=False)
                     for y in range(2015, 2025)], ignore_index=True)
    live = pd.read_parquet(DATA / "balls.parquet", columns=["year", "bowler_key", "bowler", "kind", "batter_key", "batter"])
    live = live[live.year >= 2022]
    look = lambda s: s.map(lambda x: plain(ALIAS.get(re.sub(r"\s*\[.*\]", "", str(x)), x)))

    o = old[old.bowl_style.ne("-")].assign(n=old.bowl.map(plain))
    o = o.groupby("n").agg(ids=("p_bowl", "nunique"), style=("bowl_style", lambda s: s.mode().iloc[0]))
    o = o[o.ids.eq(1)]["style"].map(arm_of).dropna()          # two bowlers sharing a name: leave the arm unknown
    b = live[live.kind == "pace"][["bowler_key", "bowler"]].astype(str).drop_duplicates("bowler_key")
    b["arm"], b["source"] = look(b.bowler).map(o), "t20 files 2015-24"
    hand = b.bowler.str.replace(r"\s*\[.*\]", "", regex=True).map(MANUAL_ARM)
    b.loc[b.arm.isna() & hand.notna(), "source"] = "manual"
    b["arm"] = b.arm.fillna(hand)
    b.dropna(subset=["arm"]).sort_values("bowler").to_csv(ARMS, index=False)

    f = old[(old.date >= START) & old.ballfaced.eq(1) & old.control.notna()]
    # matches where every ball reads "in control" were never recorded (all of the T20 Blast)
    f = f[f.groupby("p_match").control.transform("mean") < 1].assign(late=lambda x: x.date >= FALSE_SPLIT)
    out = []
    for role, col in (("batter", "bat"), ("bowler", "bowl")):
        x = f.assign(n=f[col].map(plain))
        x = x[x.groupby("n")["p_" + col].transform("nunique").eq(1)]
        g = x.groupby(["n", "late"]).control.agg(balls="size", false=lambda s: int((s == 0).sum())).reset_index()
        k = live[[role + "_key", role]].astype(str).drop_duplicates().set_axis(["key", "name"], axis=1)
        k["n"] = look(k.name)
        k = k[~k.n.duplicated(keep=False)].drop_duplicates("key")
        out.append(k.merge(g, on="n").drop(columns="n").assign(role=role).sort_values(["name", "late"]))
    pd.concat(out).to_csv(FALSE, index=False)
    print(f"arms for {b.arm.notna().sum():,} pace bowlers; false shots for", {r: x.key.nunique() for r, x in zip(("batters", "bowlers"), out)})


# ------------------------------------------------------------------------------------------------ shared maths
def rank_table(v, better):
    """Rank a stat across everyone who qualifies. better: 1 high is good, -1 low is good, 0 neither."""
    v = v.dropna()
    n = len(v)
    top = v.rank(ascending=(better == -1), method="min")        # 1 = best, or highest for a tendency
    low = v.rank(ascending=(better != -1), method="min")
    out = pd.DataFrame({"value": v, "avg": v.mean(), "n": n, "high": top <= low})
    out["rank"] = np.where(out.high, top, low).astype(int)
    out["pct"] = (100 * out["rank"] / n).round().clip(lower=1).astype(int)
    return out


def repeat_r(a, b, need=20):
    """Correlation between the two halves; None when too few qualify in both."""
    x = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(x) < need or x.iloc[:, 0].std() == 0 or x.iloc[:, 1].std() == 0:
        return None, len(x)
    return float(x.corr().iloc[0, 1]), len(x)


def ranker(pool):
    """(stats, add): add ranks one stat across the pool and runs its repeat test. g has k (player), late, b (balls) and counts."""
    stats = []

    def add(sid, label, group, better, fmt, g, need, value, test=None):
        """test: the form used for the repeat check (dismissal rate, not its inverse, which explodes at 0 outs)."""
        full = g.groupby("k").sum(numeric_only=True)
        halves = [h.groupby("k").sum(numeric_only=True) for h in (g[~g.late], g[g.late])]
        test = test or value
        r, pairs = repeat_r(*[test(h[h.b >= need / 2]) for h in halves])
        q = full[full.index.isin(pool) & (full.b >= need)]
        stats.append(dict(id=sid, label=label, group=group, better=better, fmt=fmt, table=rank_table(value(q), better),
                          balls=q.b, r=r, pairs=pairs))
    return stats, add


def phase_of(f):
    return np.minimum(np.digitize(f.balls_before // 6 + 1, [7, 16]), 2)      # 0 powerplay, 1 overs 7-15, 2 overs 16-20


def display_names(f, role, pool):
    """{key: name}, with the id in brackets dropped unless two players in the pool share the name."""
    n = f.dropna(subset=[role]).groupby(role + "_key")[role].agg(lambda s: s.mode().iloc[0])
    n = n[n.index.isin(pool)]
    short = n.str.replace(r"\s*\[.*\]", "", regex=True)
    return short.where(~short.duplicated(keep=False), n)


def duels(x, other):
    """The two opponents a player has done best and worst against, by impact per ball, over 25 or more balls."""
    v = x.groupby(other).agg(b=("bat_runs", "size"), r=("bat_runs", "sum"), o=("out", "sum"), i=("impact", "sum"))
    v = v[v.b >= 25]
    v = v.assign(e=v.i / v.b).sort_values("e")
    rows = lambda t: [{"name": re.sub(r"\s*\[.*\]", "", n), "r": int(q.r), "b": int(q.b), "o": int(q.o)} for n, q in t.iterrows()]
    return rows(v[v.e > 0].tail(2)[::-1]), rows(v[v.e < 0].head(2))      # batter on top, bowler on top


def false_shots(role):
    f = pd.read_csv(FALSE)
    return f[f.role == role].rename(columns={"key": "k", "balls": "b"})[["k", "late", "b", "false"]].astype({"late": bool})


def rows_for(stats, who):
    """{stat id: [value, rank, percentile, ranked from the top?, sample]}; labels and averages sit once in meta."""
    out = {}
    for s in stats:
        if who in s["table"].index:
            r = s["table"].loc[who]
            out[s["id"]] = [float(r.value), int(r["rank"]), int(r.pct), bool(r.high), int(s["balls"].get(who, 0))]
    return out


def describe(stats):
    return {s["id"]: {"label": s["label"], "group": s["group"], "better": s["better"], "fmt": s["fmt"], "avg": float(s["table"].avg.iloc[0]),
                      "of": len(s["table"]), "r": s["r"], "pairs": s["pairs"], "repeats": s["r"] is not None and s["r"] >= REPEATS}
            for s in stats}


def feed_arms(con):
    """Bowling hand from Cricket Australia's feed. Checked against the older files: it is reversed until early 2023, right since."""
    h = pd.read_sql("""SELECT b.bowler_key, json_extract(c.raw, '$.bowlingHandId') AS bowl
                       FROM match_info i JOIN t20_ball_metrics b USING (match_id) JOIN commentary c USING (match_id, innings, seq)
                       WHERE i.match_id LIKE 'CA:%' AND i.start_date >= '2023-05'""", con)
    return pd.crosstab(h.bowler_key, h.bowl[h.bowl.isin(["Left", "Right"])]).idxmax(axis=1)


def load(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    info = pd.read_sql("""SELECT i.match_id, i.start_date AS date, i.competition, i.name, m.toss, p.won_batting_first
                          FROM match_info i JOIN matches m USING (match_id) JOIN t20_par p USING (match_id)
                          WHERE i.start_date >= ?""", con, params=[START])
    bowl_hand = feed_arms(con)
    con.close()
    info["date"] = info.date.str[:10]
    d = pd.read_parquet(DATA / "balls.parquet", columns=[
        "match_id", "innings", "seq", "year", "league", "venue", "batting_team", "batter_key", "batter", "bat_hand", "bowler_key",
        "bowler", "kind", "style", "runs", "bat_runs", "conceded", "wide", "legal", "out", "team_wkt", "bowler_wkt",
        "dismissal", "balls_before", "ball_no", "length", "impact", "b_raa"])
    d = d[(d.year >= 2022) & (d.innings <= 2)].copy()
    for c in ["match_id", "league", "venue", "batting_team", "batter_key", "batter", "bowler_key", "bowler", "kind", "style",
              "dismissal", "length", "bat_hand"]:
        d[c] = d[c].astype(object)
    for c in ["runs", "bat_runs", "conceded", "wide", "legal"]:
        d[c] = d[c].astype("int32")
    d = d.merge(info, on="match_id", how="inner")
    d["league"] = d.competition.map(RECLASSIFY).fillna(d.league)
    d = d[d.league.isin(LEAGUES + ["GT20 Canada"])]
    arms = pd.read_csv(ARMS).set_index("bowler_key").arm
    arm = d.bowler_key.map(arms).fillna(d.bowler_key.map(bowl_hand))
    spin = {"OB": "Off-spin", "LB": "Leg-spin", "SLA": "Left-arm orthodox", "LWS": "Left-arm wrist spin"}
    d["btype"] = d["style"].map(spin).fillna((arm + "-arm pace").where(d.kind == "pace"))
    for role, traits in (("batter", ["batter", "bat_hand"]), ("bowler", ["bowler", "kind", "btype"])):
        for c in traits:                                     # one name, hand and type per player
            d[c] = d[role + "_key"].map(d.dropna(subset=[c]).groupby(role + "_key")[c].agg(lambda v: v.mode().iloc[0])).fillna(d[c])
    p = d[d.kind == "pace"]
    print(f"bowling arm known for {100 * p.btype.notna().mean():.1f}% of pace balls; biggest gaps:",
          p[p.btype.isna()].bowler.value_counts().head(6).to_dict())
    return d.sort_values(["date", "match_id", "innings", "seq"], ignore_index=True), p.btype.notna().mean()


# ------------------------------------------------------------------------------------------------ batters
def batter_stats(f):
    """f: balls faced (no wides). Returns the ranked stats, each with its repeat test."""
    over = f.balls_before // 6 + 1
    short, full = f.length.isin(["Short", "Back of length"]), f.length.isin(["Full", "Yorker"])
    pace, late = f.kind.eq("pace"), f.date.ge(SPLIT)
    everyone = pd.Series(True, index=f.index)
    splits = [("", "", everyone, 1000, "Overall"), ("pp", ", powerplay", over <= 6, 250, "Phase"),
              ("mid", ", overs 7–15", over.between(7, 15), 250, "Phase"), ("death", ", overs 16–20", over >= 16, 150, "Phase"),
              ("b1", ", balls 1–10", f.ball_no.between(1, 10), 250, "Pace of innings"),
              ("b11", ", balls 11–20", f.ball_no.between(11, 20), 200, "Pace of innings"),
              ("b21", ", balls 21+", f.ball_no >= 21, 200, "Pace of innings"),
              ("i1", ", batting first", f.innings == 1, 300, "Innings"), ("i2", ", chasing", f.innings == 2, 300, "Innings"),
              ("pace", " v pace", pace, 300, "Bowling"), ("spin", " v spin", f.kind.eq("spin"), 200, "Bowling"),
              ("short", " v short pace", pace & short, 100, "Length"),
              ("good", " v good-length pace", pace & f.length.eq("Good"), 100, "Length"),
              ("full", " v full pace", pace & full, 100, "Length")]
    splits += [(t, " v " + t.lower(), f.btype.eq(t), 60, "Bowling type")
               for t in TYPES]
    size = f.groupby("batter_key").size()
    pool = size[size >= MIN_BALLS].index
    credited = f.out.eq(1) & ~f.dismissal.isin(["Run out", "Retired out"])
    base = pd.DataFrame({"k": f.batter_key, "late": late, "b": 1, "r": f.bat_runs, "o": f.out, "c": credited.astype(int),
                         "bd": f.bat_runs.isin([4, 6]).astype(int), "six": f.bat_runs.eq(6).astype(int), "dot": f.bat_runs.eq(0).astype(int)})
    sr, bpd = (lambda g: 100 * g.r / g.b), (lambda g: g.b / g.o.replace(0, np.nan))
    stats, add = ranker(pool)
    for sid, tail, mask, need, group in splits:
        g = base[mask]
        add("sr" + sid, "Strike rate" + tail, group, 1, "0", g, need, sr)
        if sid not in ("b1", "b11", "b21", "short", "good", "full"):
            g = g.assign(o=g.c) if group in ("Bowling", "Bowling type") else g
            add("bpd" + sid, "Balls per dismissal" + tail, group, 1, "0", g, need, bpd, lambda x: x.o / x.b)
    for sid, label, col, better in [("bnd", "Balls hit for 4 or 6", "bd", 1), ("six", "Balls hit for 6", "six", 1), ("dot", "Dot balls", "dot", -1)]:
        add(sid, label, "Overall", better, "%", base, 1000, lambda g, c=col: 100 * g[c] / g.b)
    for how in ["Caught", "Bowled", "LBW", "Stumped", "Run out"]:
        g = base[f.out.eq(1)].assign(b=1, h=f.dismissal[f.out.eq(1)].eq(how).astype(int))
        add("how" + how, "Dismissals: " + (how if how == "LBW" else how.lower()), "Dismissals", 0, "%0", g, 30, lambda x: 100 * x.h / x.b)
    add("false", "False shots, 2022–24", "Control", -1, "%0", false_shots("batter"), 300, lambda g: 100 * g["false"] / g.b)
    return stats, pool


def type_edge(f, who="batter_key", by="btype", val="bat_runs", also=()):
    """Runs per 100 balls against each bowling type, beyond what the batter's usual scoring and the phase would give.
    Runs only: how often a batter gets out to one type rather than another does not repeat (see edge_test)."""
    f = f[f[[by, *also]].notna().all(axis=1)]
    over_par = f[val] - f[val].groupby([phase_of(f), f[by], *(f[c] for c in also)]).transform("mean")
    e = over_par - over_par.groupby(f[who]).transform("mean")
    g = (100 * e).groupby([f[who], f[by]]).agg(["size", "mean"])
    return g.rename(columns={"size": "balls", "mean": "raw"})


def paired_edges(a, b, edge=type_edge, need=MIN_TYPE):
    """Edges for the same player and split in two periods, with their correlation and the shrinkage it implies."""
    h = edge(a).join(edge(b), suffixes=("1", "2"), how="inner")
    h = h[(h.balls1 >= need) & (h.balls2 >= need)]
    r = float(h.raw1.corr(h.raw2))
    typical = 2 / (1 / h.balls1 + 1 / h.balls2).mean()
    return h, r, typical * (1 - r) / r                      # balls at which half of an edge is believed


def replayed(x):
    """How past picks turned out: forecast, result, and the share on the right side."""
    return {"picks": len(x), "expected": float(x.shrunk.mean()), "got": float(np.average(x.raw2, weights=x.balls2)),
            "right": round(100 * float((np.sign(x.raw2) == np.sign(x.shrunk)).mean()))}


def edge_test(f):
    """How far to trust a bowling-type edge. Replays the plan line: shrinkage and picks from before SPLIT only,
    scored on what came after. The cards themselves use the shrinkage fitted on everything."""
    early, late = f[f.date < SPLIT], f[f.date >= SPLIT]
    _, _, k_then = paired_edges(early[early.date < EARLY_SPLIT], early[early.date >= EARLY_SPLIT])
    h, r, k = paired_edges(early, late)
    h["shrunk"] = h.raw1 * h.balls1 / (h.balls1 + k_then)
    lo, hi = h.loc[h.groupby("batter_key").shrunk.idxmin()], h.loc[h.groupby("batter_key").shrunk.idxmax()]
    lo, hi = lo[lo.shrunk <= -EDGE], hi[hi.shrunk >= EDGE]
    outs = f.out.eq(1) & ~f.dismissal.isin(["Run out", "Retired out"])
    as_outs = f.assign(bat_runs=outs.astype(float))
    _, wicket_r, _ = paired_edges(as_outs[as_outs.date < SPLIT], as_outs[as_outs.date >= SPLIT])
    return {"r": r, "pairs": len(h), "wicket_r": wicket_r, "k": float(k), "bowl": replayed(lo), "hold": replayed(hi)}


def batter_plan(types, sr, came_true):
    """The bowling type that slows a batter most and the one to hold back, or a plain "nothing stands out".
    came_true: the share of the forecast saving that past picks went on to deliver."""
    ok = [t for t in types if t["balls"] >= MIN_TYPE]
    slow = min(ok, key=lambda t: t["edge"], default=None)
    fast = max(ok, key=lambda t: t["edge"], default=None)
    plan = {"do": "No bowling type slows this batter by enough to plan around. Set fields by phase instead.", "avoid": None, "note": None}
    if slow and slow["edge"] <= -EDGE:
        gap = f"{sr:.0f} overall" if slow["sr"] < 0.95 * sr else "low for the overs it was bowled in"
        plan["do"] = f"Bowl {slow['type'].lower()}: strike rate {slow['sr']:.0f} against it, {gap}."
        plan["note"] = f"{slow['balls']} balls. Likely saving: about {-slow['edge'] * came_true:.0f} runs per 100 balls."
    if fast and fast["edge"] >= EDGE:
        plan["avoid"] = f"Hold back {fast['type'].lower()}: strike rate {fast['sr']:.0f}, {fast['balls']} balls."
    return plan


def batters(d):
    f = d[d.wide == 0]
    stats, pool = batter_stats(f)
    by = {s["id"]: s for s in stats}
    proof = edge_test(f)
    val = type_edge(f)
    val["edge"] = val.raw * val.balls / (val.balls + proof["k"])
    wk = d.team_wkt.groupby([d.match_id, d.innings]).cumsum() - d.team_wkt
    f = f.assign(down=wk.reindex(f.index))
    names = display_names(f, "batter", pool)
    cards = {}
    for key, x in f[f.batter_key.isin(pool)].groupby("batter_key"):
        inn = x.groupby(["match_id", "innings"], sort=False).agg(r=("bat_runs", "sum"), date=("date", "first"), down=("down", "first"))
        down = inn.down.median()
        role = "Opener" if down == 0 else "No. 3" if down <= 1 else "Middle order" if down < 4 else "Lower order"
        hist = np.bincount(np.minimum(inn.r // 10, 10), minlength=11).tolist()
        types = []
        for t in TYPES:
            if (key, t) not in val.index:
                continue
            y = x[x.btype == t]
            outs = int((y.out.eq(1) & ~y.dismissal.isin(["Run out", "Retired out"])).sum())
            s, b = by["sr" + t]["table"], by["bpd" + t]["table"]
            row = {"type": t, "balls": len(y), "outs": outs, "sr": 100 * y.bat_runs.sum() / len(y), "bpd": len(y) / outs if outs else None,
                   "edge": float(val.loc[(key, t), "edge"]), "sr_avg": float(s.avg.iloc[0]), "bpd_avg": float(b.avg.iloc[0])}
            for n, tab in (("sr", s), ("bpd", b)):
                if key in tab.index:
                    q = tab.loc[key]
                    row |= {n + "_pct": int(q.pct), n + "_good": bool(q.high), n + "_rank": int(q["rank"]), n + "_of": int(q.n)}
            types.append(row)
        best, worst = duels(x, "bowler")
        hand = x.bat_hand.dropna()
        out = x[x.out == 1].dismissal.value_counts(normalize=True)
        cards[names[key]] = {
            "sub": f"{role}, {hand.iloc[0].lower()}-handed" if len(hand) else role, "innings": len(inn), "balls": len(x),
            "median": float(inn.r.median()), "hist": hist, "median_bin": int(min(inn.r.median() // 10, 10)),
            "reach": {str(k): round(100 * float((inn.r >= k).mean())) for k in (10, 20, 30, 50)},
            "last": inn.r.tail(10).astype(int).tolist(), "last_date": inn.date.iloc[-1],
            "leagues": x.groupby("league").match_id.nunique().sort_values(ascending=False).to_dict(),
            "stats": rows_for(stats, key), "types": types, "plan": batter_plan(types, 100 * x.bat_runs.sum() / len(x), min(1, proof["bowl"]["got"] / proof["bowl"]["expected"])),
            "best": best, "worst": worst, "id": key,
            "how": {k: round(100 * float(p)) for k, p in out.items() if round(100 * p) >= 1 and k != "Unknown"}}
    return cards, stats, proof


# ------------------------------------------------------------------------------------------------ bowlers
def bowler_level(f):
    """Runs conceded per 100 balls beyond the usual bowler in the same overs, competition and year (minus = harder to score off)."""
    over = f.conceded - f.conceded.groupby([phase_of(f), f.league, f.year]).transform("mean")
    return (100 * over).groupby(f.bowler_key).agg(["size", "mean"]).rename(columns={"size": "balls", "mean": "raw"})


def hand_gap(f):
    """{bowling type: extra runs per 100 balls left-handers score off it than right-handers, phase for phase}."""
    f = f[f.bat_hand.notna() & f.btype.notna()]
    over = f.conceded - f.conceded.groupby(phase_of(f)).transform("mean")
    m = (100 * over).groupby([f.btype, f.bat_hand]).mean().unstack()
    return (m.Left - m.Right).to_dict()


def bowler_test(f):
    """Replays both halves of the bowler plan: made on matches before SPLIT only, scored on what came after."""
    early, late = f[f.date < SPLIT], f[f.date >= SPLIT]
    _, _, k_then = paired_edges(early[early.date < EARLY_SPLIT], early[early.date >= EARLY_SPLIT], bowler_level, 300)
    h, r, k = paired_edges(early, late, bowler_level, 300)
    h["shrunk"] = h.raw1 * h.balls1 / (h.balls1 + k_then)
    # the type's left/right gap, checked bowler by bowler on later matches
    said = {t: g for t, g in hand_gap(early).items() if abs(g) >= EDGE}
    z = late[late.btype.isin(said) & late.bat_hand.notna()]
    over = (z.conceded - z.conceded.groupby(phase_of(z)).transform("mean")).groupby([z.bowler_key, z.btype, z.bat_hand]).agg(["size", "mean"]).unstack()
    over = over[(over["size"] >= 150).all(axis=1)]
    came = np.sign(over["mean"].Left - over["mean"].Right) == np.sign(over.index.get_level_values(1).map(said))
    own = lambda q: type_edge(q, "bowler_key", "bat_hand", "conceded", ["btype"])
    return {"r": r, "pairs": len(h), "k": float(k), "see": replayed(h[h.shrunk <= -EDGE]), "attack": replayed(h[h.shrunk >= EDGE]),
            "hand": {"picks": len(came), "right": round(100 * float(came.mean()))}, "own_hand_r": paired_edges(early, late, own, 100)[1]}


def bowler_plan(level, btype, gap):
    """For the side batting: see this bowler off or go after them, and which hand to send in. The hand line is the pattern
    for the bowling type, because one bowler's own left/right record does not repeat."""
    plan = {"do": "Play these overs normally: they cost about what the usual bowler's do.", "avoid": None, "note": None}
    if abs(level) >= EDGE:
        plan["do"] = "See these overs off and score elsewhere." if level < 0 else "Attack these overs."
        plan["note"] = f"Likely to cost about {abs(level):.0f} {'fewer' if level < 0 else 'more'} runs per 100 balls than the usual bowler in the same overs and league."
    if abs(gap) >= EDGE:
        hand, other = ("left", "right") if gap > 0 else ("right", "left")
        plan["avoid"] = f"Send in {hand}-handers: they score {abs(gap):.0f} more runs per 100 balls than {other}-handers off {btype.lower()}, as a rule."
    return plan


def bowlers(d, known):
    """known: {name: id} of the batter cards, so two players who share a name never share a page entry."""
    size = d.groupby("bowler_key").legal.sum()
    pool = size[size >= MIN_BOWLED].index
    over = d.balls_before // 6 + 1
    par = d.conceded.groupby([phase_of(d), d.league, d.year]).transform("mean")
    base = pd.DataFrame({"k": d.bowler_key, "late": d.date.ge(SPLIT), "b": d.legal, "n": 1, "r": d.conceded, "w": d.bowler_wkt, "over": d.conceded - par,
                         "dot": d.conceded.eq(0).astype(int), "bd": d.bat_runs.isin([4, 6]).astype(int), "six": d.bat_runs.eq(6).astype(int), "wide": d.wide})
    everyone, pace = pd.Series(True, index=d.index), d.kind.eq("pace")
    when = {"pp": ("powerplay", over <= 6, 180), "mid": ("overs 7–15", over.between(7, 15), 180), "death": ("overs 16–20", over >= 16, 120)}
    splits = [("", "", everyone, MIN_BOWLED, "Overall")] + [(k, ", " + w, m, need, "Phase") for k, (w, m, need) in when.items()]
    splits += [("left", " v left-handers", d.bat_hand.eq("Left"), 180, "Batter"), ("right", " v right-handers", d.bat_hand.eq("Right"), 180, "Batter"),
               ("i1", ", first innings", d.innings.eq(1), 250, "Innings"), ("i2", ", defending", d.innings.eq(2), 250, "Innings")]
    stats, add = ranker(pool)
    add("saved", "Runs saved per 100 balls, allowing for overs and league", "Overall", 1, "1", base, MIN_BOWLED, lambda g: -100 * g.over / g.n)
    for sid, tail, mask, need, group in splits:
        add("econ" + sid, "Economy" + tail, group, -1, "2", base[mask], need, lambda g: 6 * g.r / g.b)
        add("bpw" + sid, "Balls per wicket" + tail, group, -1, "0", base[mask], need, lambda g: g.b / g.w.replace(0, np.nan), lambda g: g.w / g.b)
    for sid, label, better in [("dot", "Dot balls", 1), ("bd", "Balls hit for 4 or 6", -1), ("six", "Balls hit for 6", -1), ("wide", "Wides", -1)]:
        add(sid, label, "Overall", better, "%", base, MIN_BOWLED, lambda g, c=sid: 100 * g[c] / g.n)
    for sid, word, names in [("short", "short", ["Short", "Back of length"]), ("good", "good-length", ["Good"]), ("full", "full", ["Full", "Yorker"])]:
        hit = d.length.isin(names)
        add("econ" + sid, f"Economy, {word} pace", "Length", -1, "2", base[pace & hit], 100, lambda g: 6 * g.r / g.b)
        add("len" + sid, f"Pace balls that are {word}", "Length", 0, "%0", base.assign(h=hit.astype(int))[pace & d.length.notna()], 400, lambda g: 100 * g.h / g.n)
    for k, (word, mask, _) in when.items():
        add("use" + k, f"Balls bowled in the {word}" if k == "pp" else f"Balls bowled in {word}", "Usage", 0, "%0", base.assign(h=mask.astype(int)), MIN_BOWLED, lambda g: 100 * g.h / g.n)
    add("false", "False shots drawn, 2022–24", "Control", 1, "%0", false_shots("bowler"), 300, lambda g: 100 * g["false"] / g.b)

    by, proof = {s["id"]: s for s in stats}, bowler_test(d)
    level, gaps = bowler_level(d), hand_gap(d)
    level = level.raw * level.balls / (level.balls + proof["k"])
    names = display_names(d, "bowler", pool)
    cards = {}
    for key, x in d[d.bowler_key.isin(pool)].groupby("bowler_key"):
        name = names[key] + (" (bowler)" if known.get(names[key], key) != key else "")
        m = x.groupby("match_id", sort=False).agg(c=("conceded", "sum"), l=("legal", "sum"), w=("bowler_wkt", "sum"), date=("date", "first"))
        spell = m[m.l >= 12]                                 # an over or less says nothing about a night's economy
        econ = 6 * spell.c / spell.l
        rows = []
        for sid, label, mask in [("pp", "Powerplay", over <= 6), ("mid", "Overs 7–15", when["mid"][1]), ("death", "Overs 16–20", over >= 16),
                                 ("left", "Left-handers", d.bat_hand.eq("Left")), ("right", "Right-handers", d.bat_hand.eq("Right"))]:
            y, tab = x[mask.loc[x.index]], by["econ" + sid]["table"]
            if (balls := int(y.legal.sum())) < 30:
                continue
            row = {"type": label, "balls": balls, "econ": 6 * y.conceded.sum() / balls, "avg": float(tab.avg.iloc[0]), "wkts": int(y.bowler_wkt.sum())}
            if key in tab.index:
                row |= {"pct": int(tab.loc[key].pct), "good": bool(tab.loc[key].high)}
            rows.append(row)
        worst, best = duels(x[x.wide == 0], "batter")
        btype = x.btype.iloc[0] if pd.notna(x.btype.iloc[0]) else "Pace" if x.kind.iloc[0] == "pace" else "Spin"
        out = x[x.bowler_wkt == 1].dismissal.value_counts(normalize=True)
        cards[name] = {
            "id": key, "sub": btype, "games": len(m), "balls": int(x.legal.sum()), "wkts": int(x.bowler_wkt.sum()), "econ": 6 * x.conceded.sum() / x.legal.sum(),
            "hist": np.bincount(np.clip(econ - 3, 0, 11).astype(int), minlength=12).tolist(), "median_bin": int(np.clip(econ.median() - 3, 0, 11)),
            "reach": {str(k): round(100 * float((m.w >= k).mean())) for k in (1, 2, 3, 4)},
            "last": econ.tail(10).round(1).tolist(), "last_date": spell.date.iloc[-1], "stats": rows_for(stats, key), "splits": rows,
            "plan": bowler_plan(float(level[key]), btype, gaps.get(btype, 0)), "best": best, "worst": worst,
            "how": {k: round(100 * float(p)) for k, p in out.items() if round(100 * p) >= 1}}
    return cards, stats, proof | {"gaps": gaps}


# ------------------------------------------------------------------------------------------------ grounds
def grounds(d):
    sys.path.insert(0, str(HERE.parent / "app"))
    d = d.assign(ground=ground_names(d.venue, d.name))
    d = d[d.ground.notna()]
    t = d.groupby(["match_id", "innings"]).agg(total=("runs", "sum"), legal=("legal", "sum"), wkts=("team_wkt", "sum"),
                                               team=("batting_team", "first")).unstack("innings")
    t.columns = [f"{a}{b}" for a, b in t.columns]
    m = d.drop_duplicates("match_id").set_index("match_id")[["ground", "date", "toss", "won_batting_first"]].join(t)
    m = m[(m.legal1 >= 120) | (m.wkts1 >= 10)]          # full first innings only
    m = m[m.legal2.fillna(0) > 0]                         # and a chase that started
    m = m.sort_values("date", kind="stable")
    x = d[d.match_id.isin(m.index)]
    g1, over = x.innings.eq(1), x.balls_before // 6 + 1
    fifty = x[x.wide == 0].groupby(["match_id", "innings", "batter_key"]).bat_runs.sum().ge(100).groupby("match_id").sum()
    per = pd.DataFrame({"death": x[g1 & (over >= 17)].groupby("match_id").runs.sum(), "pp": x[g1 & (over <= 6)].groupby("match_id").runs.sum(),
                        "wk": x.groupby("match_id").team_wkt.sum(), "six": x[x.bat_runs == 6].groupby("match_id").size(),
                        "four": x[x.bat_runs == 4].groupby("match_id").size(), "hund": fifty}).reindex(m.index).fillna(0)
    m = m.join(per)
    m["late"] = m.date >= SPLIT
    games = m.groupby("ground").size()
    pool = games[games >= MIN_GAMES].index
    stats = []

    def add(sid, label, group, better, fmt, value, frame=m):
        """frame rows carry ground, late; value maps grouped frame -> one number per ground."""
        half = [value(frame[(frame.late == k) & frame.ground.isin(n[n >= 8].index)]) for k, n in
                ((k, m[m.late == k].groupby("ground").size()) for k in (False, True))]
        r, pairs = repeat_r(*half, need=15)
        stats.append(dict(id=sid, label=label, group=group, better=better, fmt=fmt, r=r, pairs=pairs, balls=games,
                          table=rank_table(value(frame[frame.ground.isin(pool)]), better)))

    for sid, label, col, how, fmt in [("med", "Median first-innings score", "total1", "median", "0"), ("death", "Runs in the last 4 overs", "death", "mean", "1"),
                                      ("pp", "Runs in the powerplay", "pp", "mean", "1"), ("wk", "Wickets per match", "wk", "mean", "1"),
                                      ("six", "Sixes per match", "six", "mean", "1"), ("four", "Fours per match", "four", "mean", "1"),
                                      ("hund", "Hundreds per match", "hund", "mean", "2")]:
        add(sid, label, "Scoring", 0, fmt, lambda q, c=col, h=how: q.groupby("ground")[c].agg(h))
    add("chase", "Matches won by the chasing side", "Result", 0, "%0", lambda q: 100 * (1 - q.groupby("ground").won_batting_first.mean()))
    y = x.assign(late=x.date >= SPLIT)
    kinds = [("pace", "pace", y.kind.eq("pace")), ("spin", "spin", y.kind.eq("spin"))] + [(k, k.lower(), y.btype.eq(k)) for k in TYPES[:5]]
    for sid, word, mask in kinds:
        z = y[mask]
        add("econ" + sid, f"Economy, {word}", "Bowling", 0, "2", lambda q: 6 * q.groupby("ground").conceded.sum() / q.groupby("ground").legal.sum(), z)
        add("w4" + sid, f"Wickets per 4 overs, {word}", "Bowling", 0, "2", lambda q: 24 * q.groupby("ground").bowler_wkt.sum() / q.groupby("ground").legal.sum(), z)
    share = lambda q: 100 * q[q.kind == "spin"].groupby("ground").legal.sum() / q.groupby("ground").legal.sum()
    add("share", "Overs bowled by spin", "Bowling", 0, "%0", share, y[y.kind.notna()])
    saved = lambda q: 100 * (q[q.kind == "spin"].groupby("ground").b_raa.mean() - q[q.kind == "pace"].groupby("ground").b_raa.mean())
    add("edge", "Runs saved by spin over pace, per 100 balls", "Bowling", 0, "1", saved, y[y.kind.notna() & (y.wide == 0)])
    by = {s["id"]: s for s in stats}

    cards = {}
    bins = list(range(110, 260, 10))
    short = lambda n: re.sub(r"\s*\[.*\]", "", n)
    for name in pool:
        q, z = m[m.ground == name], x[x.match_id.isin(m.index[m.ground == name])]
        decided = q.won_batting_first.dropna()
        first, chase = int(decided.sum()), int((decided == 0).sum())
        chased = q[q.won_batting_first == 0]
        top = chased.loc[chased.total2.idxmax()] if len(chased) else None
        field = q.toss.dropna().str.contains(r"elected to (?:field|bowl)", regex=True)
        types = []
        for k in ["pace", "spin"] + TYPES:
            w = z[z.kind.eq(k) if k in ("pace", "spin") else z.btype.eq(k)]
            if w.legal.sum() >= 120:
                row = {"type": k.capitalize() if k in ("pace", "spin") else k, "balls": int(w.legal.sum()), "econ": 6 * w.conceded.sum() / w.legal.sum(),
                       "w4": 24 * w.bowler_wkt.sum() / w.legal.sum()}
                if "econ" + k in by:
                    s = by["econ" + k]["table"].loc[name]
                    row |= {"avg": float(s.avg), "pct": int(s.pct), "high": bool(s.high)}
                types.append(row)
        bat = z[z.wide == 0].groupby("batter").agg(r=("bat_runs", "sum"), b=("bat_runs", "size")).sort_values("r", ascending=False).head(3)
        bowl = z.groupby("bowler").agg(w=("bowler_wkt", "sum"), c=("conceded", "sum"), l=("legal", "sum")).sort_values(["w", "c"], ascending=[False, True]).head(3)
        wins = q[q.won_batting_first == 1].total1
        parts = name.rsplit(", ", 1)
        cards[name if parts[0] == "County Ground" else parts[0]] = {
            "sub": parts[-1] if len(parts) > 1 else "", "games": len(q), "median": float(q.total1.median()),
            "hist": np.bincount(np.clip((q.total1 - 100) // 10, 0, 15).astype(int), minlength=16).tolist(),
            "median_bin": int(np.clip((q.total1.median() - 100) // 10, 0, 15)),
            "reach": {str(k): round(100 * float((q.total1 >= k).mean())) for k in (140, 160, 180, 200)},
            "last": q.total1.tail(10).astype(int).tolist(), "last_date": q.date.iloc[-1],
            "leagues": z.groupby("league").match_id.nunique().sort_values(ascending=False).to_dict(),
            "stats": rows_for(stats, name), "types": types, "first": first, "chase": chase,
            "field": round(100 * float(field.mean())) if len(field) else None,
            "top_chase": {"runs": int(top.total2), "teams": f"{top.team2} v {top.team1}", "date": top.date} if top is not None else None,
            "win_score": float(wins.mean()) if len(wins) else None, "middle": [int(v) for v in q.total1.quantile([.25, .75])],
            "bat": [{"name": short(n), "r": int(r.r), "sr": 100 * r.r / r.b} for n, r in bat.iterrows()],
            "bowl": [{"name": short(n), "w": int(r.w), "econ": 6 * r.c / r.l} for n, r in bowl.iterrows()],
            "plan": ground_plan(float(q.total1.median()), float(wins.mean()) if len(wins) else None, first, chase,
                                {k: by[k]["table"].loc[name] for k in ("pp", "death")})}
    return cards, stats


def ground_plan(par, win_score, first, chase, phase):
    """Only what carries over from one period to the next at a ground: how much is scored, and when.
    Chasing records and a pace-or-spin edge do not (see the repeat test), so neither becomes advice."""
    do = f"Par batting first is {par:.0f}." + (f" Winning totals average {win_score:.0f}." if win_score else "")
    k = min(phase, key=lambda p: phase[p]["pct"])
    r, overs = phase[k], {"pp": "the powerplay", "death": "the last 4 overs"}[k]
    if r["pct"] > 20:
        extra = "Runs come at about the usual rate in the powerplay and at the death."
    elif r["high"]:
        extra = f"Keep your best bowlers for {overs}: it costs {r['value']:.0f} runs here (average {r['avg']:.0f})."
    else:
        extra = f"Runs are hard to get in {overs}: {r['value']:.0f} here (average {r['avg']:.0f})."
    return {"do": do, "avoid": extra, "note": f"Ignore the toss record ({first} wins batting first, {chase} chasing). These don't carry over."}


def build(db):
    d, arm_cover = load(db)
    bat, bs, proof = batters(d)
    bowl, ws, bowl_proof = bowlers(d, {n: c["id"] for n, c in bat.items()})
    gr, gs = grounds(d)
    out = {"meta": {"start": START, "latest": d.date.max(), "split": SPLIT, "min_balls": MIN_BALLS, "min_bowled": MIN_BOWLED, "min_games": MIN_GAMES, "repeats": REPEATS,
                    "leagues": d.groupby("league").match_id.nunique().sort_values(ascending=False).to_dict(), "arm_cover": round(100 * arm_cover),
                    "proof": proof, "bowl_proof": bowl_proof, "batter_stats": describe(bs), "bowler_stats": describe(ws), "ground_stats": describe(gs)},
           "batters": bat, "bowlers": bowl, "grounds": gr}
    if len(bat) < 100 or len(bowl) < 200 or len(gr) < 30:
        raise ValueError(f"Too few cards: {len(bat)} batters, {len(bowl)} bowlers, {len(gr)} grounds")
    clean = lambda v: ({k: clean(w) for k, w in v.items()} if isinstance(v, dict) else [clean(w) for w in v] if isinstance(v, list)
                       else None if isinstance(v, float) and np.isnan(v) else round(float(v), 3) if isinstance(v, (float, np.floating))
                       else int(v) if isinstance(v, np.integer) else v)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(out), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, OUT)
    print(f"wrote {OUT.name}: {len(bat)} batters, {len(bowl)} bowlers, {len(gr)} grounds, {OUT.stat().st_size / 1e6:.1f} MB, to {out['meta']['latest']}")
    return out


if __name__ == "__main__":
    if "--sources" in sys.argv:
        build_sources(sys.argv[sys.argv.index("--sources") + 1])
    else:
        build(os.environ.get("CRICKET_DB", str(HERE.parents[1] / "bcci_commentary" / "cricket.db")))
