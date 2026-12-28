"""Contextual T20 metrics (men's senior T20) from the ball-by-ball commentary in cricket.db.

Follows Himanish Ganjoo, "T20 Metrics: A Primer" (https://hganjoo.github.io/t20basics/), the method
behind Big Hit Cricket's Impact:
  par       expected 1st-innings total per match (§2): nested shrinkage global -> league -> year -> ground
            (T20Is: global -> year -> host country)
  R(b,w,λ)  Duckworth-Lewis "Pro" run-production curve (§4), fit to our data (n0 too); λ per match from its par, λ >= 1.
            Rain-shortened matches use the balls each innings actually had, and a DLS-revised target (S1 x R2/R1 + 1)
  Impact    change in projected final total caused by a ball (§5; runs added; batter +, bowler -)
  Adjusted  Impact adjusted for the quality of the opposing batter / bowler, iterated to convergence (§5.3)
  RAA/WAA   runs / wickets above the xgboost expectation for (balls left, wickets, par/target, innings) (§3)
  WP, WPA   win probability P = r^n / (1 + r^n) from the DL score ratio r (§6), and its change per ball
  Leverage  WP if the ball were a six minus WP if it were a wicket (§7)

Writes tables t20_par, t20_ball_metrics and the views t20_batting, t20_bowling to cricket.db.
Complete matches train the resource and WP curves. Pooled contextual baselines use all
non-wide attempts. Wides enter scorecards and match state. T10 is excluded.

  python t20_metrics.py
  SELECT * FROM t20_batting WHERE league='IPL' AND year=2026 AND balls>=100 ORDER BY impact DESC;
"""
import difflib, os, re, sqlite3, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar
import xgboost as xgb
if __package__:
    from .scoring import score_deliveries
    from . import reviewed_limits
else:
    from scoring import score_deliveries
    import reviewed_limits

DB, PYTH = os.environ.get("CRICKET_DB", "cricket.db"), 6  # the primer's best-fit Pythagorean power (n0 is fit to our data: the primer got 1.04)

# host country of each T20I city (primer §2.1 nests T20Is by country, not ground)
T20I_COUNTRY = {c: k for k, cs in {
    "India": "Ahmedabad Bengaluru Chennai Cuttack Dehradun Dharamshala Dharamsala Greater_Noida Guwahati Gwalior Hyderabad Indore Jaipur "
             "Kanpur Kolkata Lucknow Mohali Mohali,_Chandigarh Mumbai Nagpur Navi_Mumbai Naya_Raipur New_Chandigarh New_Delhi Pune Rajkot Ranchi "
             "Thiruvananthapuram Trivandrum Visakhapatnam Vizag",
    "Australia": "Adelaide Brisbane Cairns Canberra Carrara Darwin Geelong Hobart Melbourne Perth Sydney Townsville",
    "New Zealand": "Auckland Christchurch Dunedin Hamilton Napier Nelson Queenstown Tauranga Wellington",
    "South Africa": "Benoni Bloemfontein Cape_Town Centurion Durban East_London Gqeberha Johannesburg KuGompo_City Paarl Potchefstroom",
    "England": "Birmingham Bristol Cardiff Chester-le-Street Leeds London Manchester Nottingham Southampton Taunton",
    "West Indies": "Basseterre Bridgetown Coolidge Gros_Islet Kingston Kingstown North_Sound Port_of_Spain Providence Roseau St._George's St_George's Tarouba",
    "USA": "Dallas Grand_Prairie Houston Lauderhill New_York",
    "UAE": "Abu_Dhabi Dubai Sharjah The_Sevens_Stadium,_Dubai Sheikh_Zayed_Stadium_Nursery_2,_Abu_Dhabi ICC_Academy_Oval_1,_Dubai Nursery_Oval,_Abu_Dhabi",
    "Pakistan": "Karachi Lahore Rawalpindi",
    "Bangladesh": "Chattogram Cox's_Bazar Mirpur Sylhet Khan_Shaheb_Osman_Ali_Stadium,_Fatullah Sheikh_Abu_Naser_Stadium,_Khulna",
    "Sri Lanka": "Colombo Dambulla Hambantota Kandy", "Zimbabwe": "Bulawayo Harare", "Ireland": "Belfast Derry Dublin",
    "Scotland": "Edinburgh Glasgow", "Netherlands": "Amstelveen Rotterdam The_Hague Utrecht Voorburg",
    "Oman": "Al_Amarat Al_Amerat", "Namibia": "Windhoek", "Nepal": "Kirtipur Mulpani", "Canada": "King_City",
    "Qatar": "Doha", "Hong Kong": "Mong_Kok", "Singapore": "Singapore", "Kenya": "Nairobi Mombasa_Sports_Club_Ground,_Mombasa",
    "Cayman Islands": "West_Bay", "Bermuda": "Hog_Bay", "Thailand": "Bangkok",
    "Japan": "Nisshin Sano", "China": "Hangzhou Zhejiang_University_of_Technology_Cricket_Field,_Hangzhou",
}.items() for c in (x.replace("_", " ") for x in cs.split())}  # "_" stands for a space in a name


def league(level, comp):
    if level == "International":
        return "T20I"
    for pat, name in [("Indian Premier", "IPL"), ("Mushtaq", "SMAT"), ("Blast|England Domestic T20", "T20 Blast"),
                      ("BBL|Big Bash", "BBL"), ("Caribbean|CPL", "CPL"), ("Major League", "MLC"),
                      ("International League", "ILT20"), ("Tamil Nadu", "TNPL"), ("Global Super", "GSL"),
                      ("Delhi Premier", "DPL"), ("Maharaja", "Maharaja Trophy"), ("T20 Mumbai", "T20 Mumbai")]:
        if re.search(pat, comp):
            return name
    return "Other T20"


STATE_LEAGUES = {"DPL": "Delhi", "TNPL": "Tamil Nadu", "Maharaja Trophy": "Karnataka", "T20 Mumbai": "Mumbai"}
SAME_PLAYER = {"surya kumar ashok kumar yadav": "suryakumar yadav", "tejasvi": "tejasvi dahiya", "praveen dubey": "pravin dubey",
               "boopathi": "boopathi vaishna kumar", "shivank vashisth": "shivank vashisht",  # spellings no rule should guess
               "sujay s": "", "karthick manikandan v s": ""}  # "": a namesake exists or the name is all there is, so never link
# same person by career path (club to club, no shared season), where two players share the name
SAME_ID = {"SM:1775637526362863": "CA:8108",  # J Suresh Kumar: Kovai 2022-24, Trichy 2025-26
           "CA:2561": "B:68649", "CA:10941": "B:37001", "CA:7936": "B:74538"}  # Varun Chakravarthy, T Natarajan, Sai Sudharsan
# One player under two or more ids, because the feeds number players separately. Each pair was checked on name, team,
# batting hand and bowling type, and never plays in the same match (link_ids checks). Namesakes stay apart: two Tom Rogers,
# two Ollie Robinsons, two Daryl Mitchells, Mujeeb Ur Rahman of Afghanistan and of Qatar.
SAME_ID.update({
    "CA:10908": "B:17616", "CA:110": "B:17616", "CA:210": "B:16093", "CA:10911": "B:16093", "CA:13892": "B:15661", "CA:10982": "B:16096",
    "CA:10785": "B:76160", "CA:271": "B:66734", "CA:272": "B:25242", "CA:211": "B:14164", "CA:10965": "B:14164", "CA:7702": "B:12990",
    "CA:10872": "B:14771", "CA:2242": "B:18053", "CA:10923": "B:20227", "CA:14169": "B:81719", "CA:2689": "B:33718", "CA:10914": "B:17617",
    "CA:605": "B:11326", "CA:10915": "B:11326", "CA:277": "B:20861", "CA:10916": "B:20861", "CA:206": "B:13144", "CA:10917": "B:13144",
    "CA:3035": "B:11661", "CA:295": "B:10929", "CA:213": "B:11458", "CA:1027": "B:14334", "CA:575": "B:20393", "CA:833": "B:52964",
    "CA:637": "B:65380", "CA:3484": "B:67706", "CA:290": "B:10934", "CA:722": "B:12612", "CA:1386": "B:16143", "CA:545": "B:17806",
    "CA:46": "B:28502", "CA:3098": "B:53178", "CA:550": "B:17809", "CA:551": "B:20220", "CA:2930": "B:31681", "CA:1349": "B:46747",
    "CA:269": "B:47015", "CA:4012": "B:68441", "CA:2969": "B:68802", "CA:4049": "B:72122", "CA:8630": "B:76339", "CA:11536": "B:78390",
    "CA:1022": "B:11174", "CA:2661": "B:18757", "CA:13847": "B:81756", "CA:3210": "B:44778", "CA:404": "B:10917", "CA:509": "B:14771",
    "CA:546": "B:12990", "CA:622": "B:12378", "CA:13795": "B:12378", "CA:11198": "B:11661", "CA:4007": "B:71371", "CA:14544": "B:83745",
    "CA:8570": "B:76347", "CA:2728": "B:19401", "CA:7555": "B:15662", "CA:16507": "B:89623", "CA:228": "B:11656", "CA:560": "B:16089",
    "CA:7646": "B:16089", "CS:712179023": "B:13574", "CS:3244171667": "B:15309", "CS:2814519009": "B:12802", "CS:2595634811": "B:12984", "CS:1690520784": "B:12300",
    "CS:1691629864": "CA:1482", "CS:1098963095": "CA:400", "CS:230688066": "CA:7645", "CS:3111166015": "CA:356", "CS:3722224086": "B:12922", "CS:973234794": "B:16970",
    "CS:695936730": "B:18577", "CS:3618874400": "CA:7542", "CA:8050": "B:67559", "CA:8093": "B:28710", "CA:8062": "B:75725", "CA:8080": "B:69519",
    "CA:8055": "B:82996", "CA:13754": "B:82984", "CA:7933": "B:27214", "CA:7330": "B:27217", "CA:13768": "CA:8146", "CA:2464": "B:65375",
    "CA:1755": "B:54798", "CA:3393": "B:29950", "CA:4013": "B:71356", "CA:355": "B:66379", "CA:14098": "B:34010", "CA:1087": "B:21294",
    "CA:4009": "B:71388", "CA:10444": "B:77720", "CA:3905": "B:67505", "CA:2626": "B:15453", "CA:4405": "B:24577", "CA:7880": "B:74003",
    "CA:10216": "B:65624", "CA:15293": "B:85631", "CA:16802": "B:90485", "CA:8096": "B:65776", "CA:8497": "B:76200", "CA:284": "B:46372"})
SPELLING = {"B:68649": "Varun Chakravarthy"}  # bcci.tv misspells the name


# Verified CA identities across formats. Keep ambiguous IDs separate and
# use a placeholder for players with only malformed commentary names.
SPELLING.update({
    "CA:7846": "Binura Fernando [CA:7846]",
    "CA:3700": "Will Williams",
    "CA:10629": "Hamza Shaikh",
    "CA:10630": "Sheridon Gumbs",
    "CA:7132": "Ruan de Swardt",
    "CA:13940": "Jaydn Denly",
    "B:18757": "Ottniel Baartman",
    "CA:16968": "Dan Lategan",
    "CA:13941": "Ekansh Singh [CA:13941]",
    "CA:10130": "Daz Ahmed",
    "CA:9740": "Unidentified [CA:9740]",
    "CA:11914": "Unidentified [CA:11914]",
    "CA:21817": "Unidentified [CA:21817]",
    "CA:15432": "Unidentified [CA:15432]",
})

def link_names(a, b):
    """{key in a: key in b} for names that fit one player on each side. Tried in order: the same words; one name's
    words (two or more, initials ignored) inside the other's; and every part of the shorter name matching a part of the
    longer one, as the word, a near-identical spelling or an initial ("Smaran R" / "Ravichandran Smaran")."""
    full = lambda n: frozenset(w for w in re.findall(r"[a-z]+", n) if len(w) > 2)
    initials = lambda n: {p for p in parts(n) if len(p) == 1}
    clash = lambda x, y: initials(x) and initials(y) and not initials(x) & initials(y)  # "Arun Kumar S J" / "V Arun Kumar"

    def parts(n):  # words, and one- or two-letter tokens as separate initials
        return [p for w in re.findall(r"[a-z]+", n) for p in ([w] if len(w) > 2 else w)]

    def same(p, q):
        return p == q or min(len(p), len(q)) > 4 and difflib.SequenceMatcher(None, p, q).ratio() >= 0.9

    def fits_initials(x, y):
        x, y = sorted((parts(x), parts(y)), key=len)
        if len(x) < 2 or not any(len(p) > 3 and same(p, q) for p in x for q in y):
            return False
        by_initial = False
        for p in sorted(x, key=len, reverse=True):  # whole words claim their match before initials do
            q = next((q for q in y if same(p, q)), None) or next((q for q in y if 1 in (len(p), len(q)) and p[0] == q[0]), None)
            if q is None:
                return False
            by_initial |= 1 in (len(p), len(q)) and p != q
            y = y[:y.index(q)] + y[y.index(q) + 1:]
        return not (by_initial and any(len(q) > 1 for q in y))  # "Mathan Kumar S" is not Saravana Kumar

    a, b, out = {k: SAME_PLAYER.get(str(n).lower(), str(n).lower()) for k, n in a.items()}, {k: str(n).lower() for k, n in b.items()}, {}
    for fits in (lambda x, y: x and x == y or full(x) and sorted(parts(x)) == sorted(parts(y))
                 or full(x) == full(y) and len(full(x)) > 1 and not clash(x, y),
                 lambda x, y: min(len(full(x)), len(full(y))) > 1 and (full(x) <= full(y) or full(y) <= full(x)) and not clash(x, y),
                 fits_initials):
        used = set(out.values())
        pairs = [(i, j) for i, x in a.items() if i not in out for j, y in b.items() if j not in used and fits(x, y)]
        for i, j in pairs:
            if sum(p[0] == i for p in pairs) == 1 and sum(p[1] == j for p in pairs) == 1:
                out[i] = j
    return out


def link_ids(d):
    """Apply SAME_ID. A pair that turns up in one match can't be one person, so it is left apart and reported."""
    cols = ["batter_key", "bowler_key", "out_key"]
    played = pd.concat([d[["match_id", c]].set_axis(["m", "k"], axis=1) for c in cols]).dropna().drop_duplicates()
    met = set(played.k[played.assign(k=played.k.replace(SAME_ID)).duplicated(keep=False)])
    if met:
        print("WARNING: SAME_ID joins players who met in one match, left apart:", sorted(met))
    for c in cols:
        d[c] = d[c].replace({a: b for a, b in SAME_ID.items() if a not in met})


def load(con):
    d = pd.read_sql("""
        SELECT c.match_id, c.innings, c.seq, c.batting_team, c.runs, c.is_wicket, c.scoring, c.bowler,
               c.batter, c.batter_id, c.out_player_id, c.commentary, i.level,
               CASE WHEN c.match_id LIKE 'CS:%' THEN COALESCE(
                       (SELECT json_extract(value,'$.kind') FROM json_each(c.raw, '$.wickets')
                        WHERE json_extract(value,'$.kind') <> 'retired hurt' LIMIT 1),
                       json_extract(c.raw,'$.wickets[0].kind'))
                    WHEN c.match_id LIKE 'CA:%' OR c.match_id LIKE 'SM:%' THEN json_extract(c.raw,'$.dismissalTypeId')
               END AS provider_kind,
               CASE WHEN c.match_id LIKE 'CA:%' THEN json_extract(c.raw,'$.extras') END AS ca_extras,
               json_extract(c.raw, '$.noBallsCount') AS nb_runs,
               json_extract(c.raw, '$.runsScored') AS ca_bat, i.competition, i.year, i.venue, i.city, i.start_date, i.result,
               json_extract(c.raw, '$.isWide') AS ca_wide, json_extract(c.raw, '$.isNoBall') AS ca_nb,
               COALESCE(bb.bowler_id, json_extract(c.raw, '$.bowlerPlayerId')) AS bowler_id,
               COALESCE(pb.known_as, pc.known_as) AS bowler_known_as, pt.known_as AS batter_known_as
        FROM commentary c JOIN match_info i USING (match_id)
        LEFT JOIN ball_bowler bb USING (match_id, innings, seq)
        LEFT JOIN players pb ON pb.source = 'B' AND pb.player_id = bb.bowler_id
        LEFT JOIN players pc ON pc.source = 'CS' AND pc.player_id = json_extract(c.raw, '$.bowlerPlayerId') AND c.match_id LIKE 'CS:%'
        LEFT JOIN players pt ON pt.source = CASE WHEN c.match_id LIKE 'CS:%' THEN 'CS' ELSE 'B' END
                            AND pt.player_id = c.batter_id AND c.match_id NOT LIKE 'CA:%'
        WHERE i.format = 'T20' AND i.gender = 'Men' AND i.age_group = 'Senior' AND c.innings IN (1, 2)
          AND c.match_id NOT IN (SELECT match_id FROM duplicates)
          AND i.competition NOT LIKE '%T10%'
        ORDER BY c.match_id, c.innings, c.seq""", con)
    ca = d.match_id.str.startswith(("CA:", "CS:", "SM:"))  # Cricsheet and state-league balls are stored in the CA shape
    score_deliveries(d)
    reviewed_limits.correct_wide(d)
    d = d.drop(columns="provider_kind")
    d = d.drop(columns=["ca_extras","nb_runs"])
    d["league"] = [league(l, c) for l, c in zip(d.level, d.competition)]
    host = d.city.where(d.city.fillna("") != "", d.venue).map(T20I_COUNTRY)
    d["ground"] = np.where(d.league == "T20I", host.fillna(d.venue), d.venue)  # shrinkage's lowest level
    # Players are keyed by id; bcci.tv and CA ids are separate number spaces, so prefix them. Names: bcci.tv
    # scorecard name where known, else the player's most common name in the commentary.
    # Free-form CA sentences can contain "to" without naming either player.
    # Reject snippets before resolving names across the two roles.
    is_ca = d.match_id.str.startswith("CA:")
    for role in ("batter", "bowler"):
        names = d.loc[is_ca,role].fillna("")
        snippet = names.str.contains(r"(?:[0-9,!]|^L\.B\.W\.|\b(?:the|a|to|for|by|and|it|on|with|of|past|steps|delivers|plays|drives|swings|gets|takes|looks|sneak|picks|runs|hits)\b)") | names.str.len().gt(36)
        d.loc[snippet.index[snippet],role] = None
    src = np.where(ca, d.match_id.str[:3], "B:")
    d["batter_key"] = src + d.batter_id.astype("Int64").astype(str)
    d["batter_key"] = d.batter_key.fillna("?:" + d.match_id + ":" + d.batter.fillna("unknown"))
    d["batter_name"] = d.batter_known_as.fillna(d.groupby("batter_key").batter.transform(mode))
    d["out_key"] = np.where(d.out_player_id.notna(), src + d.out_player_id.astype("Int64").astype(str), None)  # who was out (run outs: maybe the non-striker)
    # a bcci.tv ball whose bowler couldn't be matched to the scorecard (~1%, or no scorecard yet) keeps its text name
    d["bowler_key"] = np.where(d.bowler_id.notna(), src + d.bowler_id.astype("Int64").astype(str), "?:" + d.bowler.fillna(""))
    d["bowler"] = d.bowler_known_as.fillna(d.groupby("bowler_key").bowler.transform(mode))
    # the same player in both sources (Buttler in the IPL and the T20 Blast): merge CA ids into the bcci.tv id
    # when the full name is the same and belongs to only one player on each side
    # ponytail: exact names only; "JC Buttler" vs "Jos Buttler" spellings stay split
    names = pd.concat([d[["batter_key", "batter_name"]].set_axis(["key", "name"], axis=1),
                       d[["bowler_key", "bowler"]].set_axis(["key", "name"], axis=1)]).dropna().drop_duplicates()
    names = names[~names.key.str.startswith("?:")]
    names["src"] = names.key.str[:2]
    once = names.groupby(["src", "name"]).key.transform("nunique") == 1
    side = {s: g.set_index("name").key for s, g in names[once].groupby("src")}
    if "B:" in side and "CA" in side:
        both = side["CA"].index.intersection(side["B:"].index)
        to_b = dict(zip(side["CA"][both], side["B:"][both]))
        for col in ("batter_key", "bowler_key", "out_key"):
            d[col] = d[col].replace(to_b)
        d["batter_name"] = d.groupby("batter_key").batter_name.transform("first")
        d["bowler"] = d.groupby("bowler_key").bowler.transform("first")
    # Cricsheet (IPL 2008-11): link each player to the one IPL player on bcci.tv with the same scorecard name
    # ("CH Gayle", both sources use it), else the same full name (Cricsheet's from Wikidata), else the same initial
    # and surname when one first name starts with the other ("Anirudha"/"Anirudh"; not Yashpal/Yuvraj Singh),
    # so careers run across 2012
    # ponytail: a name shared by two bcci.tv IPL players at every step stays split
    ipl_keys = set(d.loc[d.league == "IPL", "batter_key"]) | set(d.loc[d.league == "IPL", "bowler_key"])
    pl = pd.read_sql("SELECT source, player_id, known_as, name FROM players WHERE source IN ('B', 'CS')", con)
    pl["key"] = pl.source.map({"B": "B:", "CS": "CS:"}) + pl.player_id.astype(str)
    ipl_b = pl[(pl.source == "B") & pl.key.isin(ipl_keys)]
    short = lambda n: (n.split()[0][0] + " " + n.split()[-1]).lower() if isinstance(n, str) and n.split() else ""
    unique = lambda col: ipl_b.assign(c=col).drop_duplicates("c", keep=False).set_index("c").key
    by_card, by_full, by_init = unique(ipl_b.name), unique(ipl_b.known_as), unique(ipl_b.known_as.map(short))
    cs = pl[(pl.source == "CS") & pl.key.isin(ipl_keys)]
    first = lambda n: n.split()[0].rstrip(".").lower() if isinstance(n, str) and n.split() else ""
    b_name = ipl_b.set_index("key").known_as

    def init_link(f):
        k = by_init.get(short(f))
        a, b = first(f), first(b_name.get(k))
        return k if k and len(min(a, b, key=len)) >= 3 and (a.startswith(b) or b.startswith(a)) else None
    to_b = {k: by_card.get(c, by_full.get(f, init_link(f))) for k, c, f in zip(cs.key, cs.name, cs.known_as)}
    to_b = {k: v for k, v in to_b.items() if v is not None}
    for col in ("batter_key", "bowler_key", "out_key"):
        d[col] = d[col].replace(to_b)
    # State leagues ("SM:"): link each player to the bcci.tv player of that state's Syed Mushtaq Ali side with the same
    # name, or with one name's words inside the other's ("Sachin Madhukar Yadav" / "Sachin Yadav"), when only one fits.
    # Players without such a match stay separate. TNPL players left over are tried against the TNPL seasons that come
    # from cricket.com.au
    if d.match_id.str.startswith("SM:").any():
        teams = d.groupby("match_id").batting_team.agg(lambda s: sorted(set(s.dropna())))
        other = {(m, t): next((x for x in ts if x != t), None) for m, ts in teams.items() for t in ts}
        p = d[["match_id", "league", "batting_team"]].assign(
            bowling_team=[other.get(k) for k in zip(d.match_id, d.batting_team)])
        who = pd.concat([p[["league", "batting_team"]].set_axis(["league", "team"], axis=1).assign(key=d.batter_key, name=d.batter_name),
                         p[["league", "bowling_team"]].set_axis(["league", "team"], axis=1).assign(key=d.bowler_key, name=d.bowler)]
                        ).dropna(subset=["key", "name"]).drop_duplicates()
        before = who.copy()
        for lg, state in STATE_LEAGUES.items():
            taken = set()
            for pool in (who[(who.league == "SMAT") & (who.team == state) & who.key.str.startswith("B:")],
                         before[(before.league == lg) & before.key.str.startswith(("B:", "CA:"))]):
                pool = pool[~pool.key.isin(taken)]
                left = who[(who.league == lg) & who.key.str.startswith("SM:")]
                to_b = link_names(dict(zip(left.key, left.name)), dict(zip(pool.key, pool.name)))
                taken |= set(to_b.values())
                who["key"] = who.key.replace(to_b)
                for col in ("batter_key", "bowler_key", "out_key"):
                    d[col] = d[col].replace(to_b)
    link_ids(d)
    ours = ~d.match_id.str.startswith(("CS:", "SM:"))  # once linked, show the bcci.tv / CA name
    known = {key: d[ours].groupby(key)[name].first() for key, name in (("batter_key", "batter_name"), ("bowler_key", "bowler"))}
    for key, name in (("batter_key", "batter_name"), ("bowler_key", "bowler")):
        role2 = known["bowler_key" if key == "batter_key" else "batter_key"]  # a bowler who only batted there, or the reverse
        d[name] = d[key].map(known[key]).fillna(d[key].map(role2)).fillna(d[name])
        d[name] = d[key].map(SPELLING).fillna(d[name])
    # Every display name used by a selector must resolve to one source key.
    names = pd.concat([d[[role+"_key", name]].set_axis(["key","name"], axis=1)
                       for role,name in [("batter","batter_name"),("bowler","bowler")]])
    labels = names.dropna().drop_duplicates("key").set_index("key").name
    # Preserve known IDs even when no usable name was supplied.
    all_keys = pd.Index(names.key.dropna().unique())
    unnamed = all_keys[all_keys.str.startswith("CA:")].difference(labels.index)
    labels = pd.concat([labels, pd.Series("Unidentified [" + unnamed + "]", index=unnamed)])
    verified = labels[~labels.index.str.startswith("?:")]
    same = labels.index.str.startswith("?:") | labels.isin(verified[verified.duplicated(keep=False)])
    # Retain the familiar label for an unambiguous IPL identity. Qualify namesakes.
    ipl = labels[labels.index.isin(ipl_keys) & ~labels.index.str.startswith("?:")]
    unique_ipl = ipl[~ipl.duplicated(keep=False)].index
    same &= ~labels.index.isin(unique_ipl)
    labels = labels.where(~same, labels + " [" + labels.index.astype(str) + "]")
    for key,name in [("batter_key","batter_name"),("bowler_key","bowler")]:
        d[name] = d[key].map(labels).fillna(d[name])
    return d


def state(d):
    g = d.groupby(["match_id", "innings"])
    d["balls_before"] = g.legal.cumsum() - d.legal  # legal balls bowled before this one
    d["wkts_before"] = g.is_wicket.cumsum() - d.is_wicket
    d["score_before"] = g.runs.cumsum() - d.runs
    return d


def mode(s):
    return s.mode().iat[0] if s.notna().any() else None


def complete_matches(d):
    """Matches with a full-length 1st innings and a decided 2nd innings (no rain reduction, no tie)."""
    inn = d.groupby(["match_id", "innings"]).agg(runs=("runs", "sum"), balls=("legal", "sum"), wkts=("is_wicket", "sum")).unstack()
    s1, s2 = inn["runs"][1], inn["runs"][2]
    full1 = (inn["balls"][1] == 120) | ((inn["wkts"][1] >= 10) & (inn["balls"][1] <= 120))
    done2 = (s2 > s1) | (inn["wkts"][2] >= 10) | (inn["balls"][2] == 120)
    ok = full1 & done2 & (inn["balls"][2] <= 120) & (s1 != s2)
    return pd.DataFrame({"first_total": s1, "won_batting_first": s1 > s2})[ok.fillna(False)]


def innings_balls(d):
    """Balls each innings was scheduled for (DLS resources): 120, unless the innings shows it was cut by rain.
    The feeds don't carry revised overs, so they are read from how innings ended; an interruption during an innings
    is treated as if the reduced overs were known from its start."""
    inn = d.groupby(["match_id", "innings"]).agg(balls=("legal", "sum"), wkts=("is_wicket", "sum")).unstack()
    res = d.groupby("match_id").result.first().reindex(inn.index).fillna("")
    # nearest over (a stray uncounted no-ball shouldn't add one), but never two or more balls short of what was bowled
    over = lambda b: np.where(b - np.round(b / 6) * 6 > 1, np.ceil(b / 6) * 6, np.round(b / 6) * 6)
    nr = res.str.contains("no result|abandon", case=False)
    dls = res.str.contains("DLS|D/L|VJD", case=False)
    chased = res.str.contains(r"by \d+ wicket", case=False)  # the chase got there: its own length is unknown
    b1, w1, b2, w2 = inn.balls[1], inn.wkts[1], inn.balls.get(2), inn.wkts.get(2)
    # washed out before a chase, whatever the result line says ("advanced on net run rate", "won by super over")
    nr |= b2.isna() & ~res.str.contains(r"by \d+ (?:run|wicket)", case=False)
    # innings 1 stopped short of 20 overs with wickets in hand: its overs were cut
    l1 = pd.Series(np.where((b1 < 120) & (w1 < 10) & ~nr, over(b1), 120), index=inn.index)
    # a chase that ended short with wickets in hand without getting there ran out of overs: revised by DLS, or cut like
    # the first innings. Neither (a full first innings, no DLS) means the commentary is missing balls: 20 overs.
    short2 = (b2 < 120) & (w2 < 10) & ~nr & ~chased & (dls | (l1 < 120))
    l2 = pd.Series(np.where(short2, over(b2), l1), index=inn.index)
    return l1, l2


def _shrink_levels(m, levels):
    """Empirical Bayes shrinkage down `levels`: w = n / (n + σ²within / σ²between)."""
    m = m.copy()
    m["par"] = m.first_total.mean()
    for i in range(len(levels)):
        keys, parent = levels[: i + 1], levels[:i]
        sub = m.groupby(keys).first_total.agg(mean="mean", n="count", var="var").reset_index()
        sub = sub[sub.n > 0].copy()
        # σ²within: pooled within-bucket variance inside each parent (fall back to parent variance when buckets have n<2)
        sub_v = sub[sub.n >= 2]
        if parent:
            p_total = m.groupby(parent).first_total.var()
            if len(sub_v):
                pv = sub_v.assign(ss=(sub_v.n - 1) * sub_v["var"], df=sub_v.n - 1).groupby(parent).agg(ss=("ss", "sum"), df=("df", "sum"))
                p_within = (pv.ss / pv.df.clip(lower=1)).reindex(p_total.index).fillna(p_total)
            else:
                p_within = p_total
            within = m.set_index(parent).index.map(p_within).to_numpy()
            # σ²between: n-weighted spread of sub-bucket means inside each parent
            p_mu = sub.groupby(parent)["mean"].transform(lambda s: np.average(s, weights=sub.loc[s.index, "n"]))
            w_sq = ((sub["mean"] - p_mu) ** 2) * sub["n"]
            n_sum = sub.groupby(parent)["n"].transform("sum")
            k_cnt = sub.groupby(parent)["n"].transform("count")
            sub["between"] = np.where(k_cnt > 1, w_sq.groupby([sub[k] for k in parent]).transform("sum") / n_sum, np.nan)
        else:
            within = ((sub_v.n - 1) * sub_v["var"]).sum() / max((sub_v.n - 1).sum(), 1) if len(sub_v) else m.first_total.var()
            mu = np.average(sub["mean"], weights=sub["n"]) if len(sub) else np.nan
            sub["between"] = np.average((sub["mean"] - mu) ** 2, weights=sub["n"]) if len(sub) > 1 else np.nan
        s = m.join(sub.set_index(keys)[["mean", "n", "between"]], on=keys)
        s["within"] = within
        w = (s.n / (s.n + s.within / s.between)).where(s.between > 0).fillna(0)  # no spread / no bucket: keep parent
        m["par"] = w * s["mean"].fillna(0) + (1 - w) * m.par
    return m


def nested_par(m):
    """Primer §2.1: global -> league -> year -> ground for leagues; T20I global -> year -> host country for T20Is."""
    is_t20i = m.league == "T20I"
    return pd.concat([
        _shrink_levels(m[~is_t20i], ["league", "year", "ground"]),
        _shrink_levels(m[is_t20i], ["year", "ground"]),
    ]).reindex(m.index)


# --- Duckworth-Lewis run production: R_std(b, w) = R0 F(w) [1 - exp(-b / β(w))] ---------------------
def dl_parts(p, w):
    r0, f1, f2, f3, b0, b1, b2, b3 = p[:8]
    F = 1 + f1 * w + f2 * w**2 + f3 * w**3
    beta = b0 * (1 + b1 * w + b2 * w**2 + b3 * w**3)
    return r0, np.clip(F, 0, None), np.clip(beta, 1, None)


# Share the same resource and end-of-chase logic with the local simulator.
from pathlib import Path
if __package__:
    from app.metric_math import remaining as R, raw_runs, chase_probability, probability, log_ratio, finish_features
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    from metric_math import remaining as R, raw_runs, chase_probability, probability, log_ratio, finish_features


def fit_dl(d1):
    """Fit R_std to mean runs-still-to-come by (balls left, wickets down) in full first innings."""
    t = d1[d1.legal].assign(b=lambda x: 120 - x.balls_before, rest=lambda x: x.first_total - x.score_before)
    cell = t.groupby(["b", "wkts_before"]).rest.agg(["mean", "count"]).reset_index()
    cell = cell[cell["count"] >= 20]
    res = lambda p: (raw_runs([*p, 0], cell.b, cell.wkts_before) - cell["mean"]) * np.sqrt(cell["count"])
    p = [*least_squares(res, x0=[170, -0.05, -0.005, 0, 140, -0.05, 0, 0]).x, 0.0]
    p[8] = fit_n0(t, p)
    return p


def solve_lam(p, total, n0):
    """λ with R_pro(120, 0, λ) = total for an array of totals, by bisection; 1 for an average or lower total."""
    q, lo, hi = [*p[:8], n0], np.ones(len(total)), np.full(len(total), 3.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        big = R(q, 120, 0, mid) > total
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    return lo


def fit_n0(t, p):
    """§4.2 n0, the front-loading of high-scoring innings: fit on first innings that beat R_std(120, 0), each curve
    calibrated to its own total (§4.3), to the runs still to come from every ball."""
    hi = t[t.first_total > float(R(p, 120, 0))]
    totals = hi.groupby("match_id").first_total.first()

    def sse(n0):
        lam = hi.match_id.map(pd.Series(solve_lam(p, totals.values, n0), index=totals.index))
        return np.sum((raw_runs([*p[:8], n0], hi.b, hi.wkts_before, lam) - hi.rest) ** 2)
    return minimize_scalar(sse, bounds=(0, 4), method="bounded").x


def shrunk_mean(v, key, mask=None):
    """Per-player mean of v, shrunk toward 0 (the average player) with the §2.1 weight n / (n + σ²within/σ²between)."""
    if mask is not None:
        v, key = v[mask], key[mask]
    g = v.groupby(key).agg(["sum", "count", "mean"])
    big = g[g["count"] >= 100]["mean"]
    noise = (v.var() / g["count"][big.index]).mean()
    k = v.var() / max(big.var() - noise, 1e-9)  # spread of true means, noise removed
    return g["sum"] / (g["count"] + k)


def adjusted_impact(d, tol=1e-5):
    """§5.3: I_bat(t+1) = Impact + Ī_bowl(t), I_bowl(t+1) = -Impact + Ī_bat(t), player means shrunk; iterate to convergence.
    Batting against a bowler who usually concedes little earns credit, and vice versa. Excludes unmapped '?:...' bowlers
    from opponent quality and centers opponent adjustments by ball-weighted mean to avoid shrinkage gauge drift."""
    bat = pd.Series(0.0, index=d.batter_key.unique())
    bowl = pd.Series(0.0, index=d.bowler_key.unique())
    known_bowl = ~d.bowler_key.str.startswith("?:")
    bat_imp = (d.impact - d.wkt_impact).values  # striker's own impact (non-striker run-out loss belongs to out_key)
    bowl_imp = d.bowl_impact.values
    for _ in range(100):
        b_map = np.where(known_bowl, d.bowler_key.map(bowl).fillna(0.0).values, 0.0)
        b_map = np.where(known_bowl, b_map - b_map[known_bowl].mean(), 0.0)
        o_map = d.batter_key.map(bat).fillna(0.0).values
        o_map = o_map - o_map.mean()
        adj_bat = bat_imp + b_map
        adj_bowl = -bowl_imp + o_map
        # quality = shrunk mean relative to the average player, so the adjustment only moves players against each other
        nbat = shrunk_mean(pd.Series(adj_bat - adj_bat.mean(), index=d.index), d.batter_key)
        nbowl = shrunk_mean(pd.Series(adj_bowl - adj_bowl.mean(), index=d.index), d.bowler_key, known_bowl).reindex(bowl.index, fill_value=0.0)
        done = max((nbat - bat).abs().max(), (nbowl - bowl).abs().max()) < tol
        bat, bowl = nbat, nbowl
        if done:
            break
    else:
        raise RuntimeError("Adjusted Impact did not converge")
    return adj_bat, adj_bowl


def wicket_probabilities(features, team, credited, predict=None):
    """P(credited wicket) = P(team wicket) x P(credit | wicket)."""
    team = np.asarray(team, dtype=np.int8)
    credited = np.asarray(credited, dtype=np.int8)
    if (credited > team).any():
        raise ValueError("Credited wicket without a team dismissal")
    all_rows = xgb.DMatrix(features, label=team)
    params = {"objective":"binary:logistic", "max_depth":5, "eta":0.08, "min_child_weight":10}
    test = all_rows if predict is None else xgb.DMatrix(predict)
    p_wicket = xgb.train(params, all_rows, num_boost_round=160).predict(test)
    mask = team.astype(bool)
    dismissed = xgb.DMatrix(features[mask], label=credited[mask])
    p_credit = xgb.train({**params, "max_depth":3}, dismissed, num_boost_round=80).predict(test)
    return p_wicket, p_wicket * p_credit


def expected_values(X, bat, conceded, lost, credited, predict=None):
    """Non-wide scoring. Only the no-ball penalty separates bowler and bat runs.
    Pool this rare component by innings and six-ball resource bucket.
    """
    test = X if predict is None else predict
    dm = xgb.DMatrix(X,label=bat)
    model = xgb.train({"max_depth":6,"eta":0.1},dm,num_boost_round=300)
    off_bat = np.maximum(model.predict(dm if predict is None else xgb.DMatrix(test)),0)
    def bucket(x):
        return x[:,3]*100 + np.ceil(x[:,0]/6)
    penalty = pd.Series(np.asarray(conceded)-np.asarray(bat))
    if penalty.lt(0).any():
        raise ValueError("Bowler charge below bat runs")
    g = penalty.groupby(bucket(X)).agg(["sum","count"])
    pooled = (g["sum"]+100*penalty.mean())/(g["count"]+100)
    charge = off_bat + pooled.reindex(bucket(test)).fillna(penalty.mean()).to_numpy()
    team, bowler = wicket_probabilities(X,lost,credited,predict)
    return off_bat, charge, team, bowler


def fit_finish(resources,need,balls,won):
    x = np.asarray(finish_features(resources,need,balls))
    y = np.asarray(won)
    def loss(theta):
        z = theta[0] + theta[1]*x
        return np.mean(np.logaddexp(0,z)-y*z)
    fit = minimize(loss,[0.,1.],bounds=[(-5,5),(.01,5)])
    if not fit.success:
        raise ValueError("Endgame fit failed")
    return fit.x


def fit_exponent(lr, won):
    loss = lambda n: np.mean(np.logaddexp(0, -(2 * won - 1) * n * lr))
    return minimize_scalar(loss,bounds=(0.1,20),method="bounded").x


def main():
    con = sqlite3.connect(DB, timeout=120)
    d = load(con)
    # Only complete regulation matches train par, the resource curve and WP.
    # A match left out of the fits (rain, tie, no result, a commentary innings off by a ball) takes the par of its
    # league/year/ground bucket: nested_par skips its missing first_total.
    clean = complete_matches(d)  # winner and completeness from the real totals, wides included
    # rain-shortened matches are scored with the overs they actually had: published by the source (innings_limits)
    # where we have it, else read from how the innings ended
    lim = pd.read_sql("SELECT * FROM innings_limits", con).set_index(["match_id", "innings"])
    l1, l2 = innings_balls(d)
    for n, l in ((1, l1), (2, l2)):
        pub = lim.xs(n, level="innings").ball_limit if len(lim) else pd.Series(dtype=float)
        l.update(pub[pub.index.isin(l.index)])
    # Do not infer full-length labels from totals alone when limits disagree.
    result = d.groupby("match_id").result.first().fillna("")
    bad = result.str.contains(r"no result|abandon|DLS|D/L|VJD|super over|tied",case=False)
    # A regulation chase cannot continue after its winning delivery.
    first = d[d.innings == 1].groupby("match_id").runs.sum()
    chase = d[d.innings.eq(2)]
    early = chase.groupby("match_id").runs.cumsum().sub(chase.runs).gt(chase.match_id.map(first))
    early_ids = chase.loc[early,"match_id"].unique()
    official = lim.reset_index().query("innings == 2 and target > 0").set_index("match_id").target
    revised = official.ne(first.reindex(official.index)+1)
    eligible = l1.eq(120) & l2.eq(120) & ~bad & ~l1.index.isin(early_ids) & ~l1.index.isin(revised[revised].index)
    clean = clean.loc[clean.index.intersection(eligible[eligible].index)]
    d = state(d)
    # Keep all events for changes in team state. Player models use non-wides.
    nw = ~d.wide
    meta = d.drop_duplicates("match_id").set_index("match_id")[["league", "year", "venue", "ground", "start_date"]]
    m = nested_par(meta.join(clean))
    m["clean"] = m.index.isin(clean.index)
    m["first_total"] = first
    d = d.join(m[["first_total", "won_batting_first", "par", "clean"]], on="match_id")
    print(f"{len(m)} men's T20 matches ({m.clean.sum()} complete, used for the fits), {len(d)} balls")

    p = fit_dl(d[(d.innings == 1) & d.clean])
    print(f"DL fit: R(120,0) = {float(R(p, 120, 0)):.1f} runs, n0 = {p[8]:.2f} (primer 1.04)")
    short = (l1 < 120) | (l2 < 120)
    print(f"{short.sum()} rain-shortened matches scored with their reduced overs "
          f"({short[short].index.isin(lim.index.get_level_values(0)).sum()} with overs published by the source)")
    m["balls1"], m["balls2"] = l1, l2
    # §4.3: λ solves R_pro(120, 0, λ) = par for par > R_std (DL Pro front-loading);
    # for par <= R_std, scale proportionally via DL Standard (λ = par / R_std) so low-par matches aren't clamped up
    r_std = float(R(p, 120, 0))
    lam = {
        mid: brentq(lambda l: float(R(p, 120, 0, l)) - par, 1.0, 2.0) if par > r_std else max(0.5, par / r_std)
        for mid, par in m.par.items()
    }
    m["lam"] = pd.Series(lam)
    d["lam"] = d.match_id.map(m.lam)

    d["sched"] = np.where(d.innings == 1, d.match_id.map(m.balls1), d.match_id.map(m.balls2))
    # overs cut during an innings (bcci.tv stoppage records): the innings' starting limit applies until the cut
    cut = d.join(lim[["start_limit", "cut_at"]], on=["match_id", "innings"])
    before_cut = (cut.cut_at.fillna(0)>d.balls_before) & cut.start_limit.gt(d.sched)
    d["sched"] = np.where(before_cut, cut.start_limit, d.sched)
    reviewed_limits.reviewed_schedule(d)
    b0, w0 = np.maximum(d.sched - d.balls_before, 0), d.wkts_before
    b1, w1 = np.maximum(b0 - d.legal, 0), w0 + d.is_wicket
    r_before, r_after, r_nw = R(p, b0, w0, d.lam), R(p, b1, w1, d.lam), R(p, b1, w0, d.lam)
    ns_ro = d.is_wicket.astype(bool) & d.out_key.notna() & (d.out_key != d.batter_key)
    d["impact"] = d.runs + r_after - r_before  # batting side's projected final total moves by this much
    d["remaining_before"], d["remaining_after"] = r_before, r_after
    d["wicket_value"] = r_nw - R(p,b1,w0+1,d.lam)
    d["balls_left"] = b0
    # Team-only dismissals do not earn the bowler a wicket bonus.
    d["bowl_impact"] = np.where(d.is_wicket > d.bowler_wkt, d.runs + r_nw - r_before, d.impact)
    # non-striker run-out: wicket-loss delta belongs to out_key, while striker keeps runs + ball-used delta
    d["wkt_impact"] = np.where(ns_ro, r_after - r_nw, 0.0)
    # not centred, as in the primer (§5.4: an innings' Impact sums to its runs minus R(120, 0, λ)), so a season's
    # total isn't zero: wides' runs belong to no batter, and a high-scoring season sits above its par

    # RAA/WAA baselines (§3.1): xgboost as a smooth averaging table, deliberately fit to all the data, on the primer's
    # four features. Conditions (league, year, ground) enter through the par score.
    # DLS target when the chase had fewer resources than the first innings: S1 x R(chase) / R(first innings) + 1
    r1, r2 = (R(p, d.match_id.map(m[c]), 0, d.lam) for c in ("balls1", "balls2"))
    d["target2"] = np.where(r2 < r1, np.floor(d.first_total * r2 / r1) + 1, d.first_total + 1)
    official = d.join(lim.target.rename("official"), on=["match_id", "innings"]).official  # published (DLS) target
    d["target2"] = np.where(official.fillna(0) > 0, official, d.target2)
    # Never apply a revised chase target to balls before an identified cut.
    initial_resource = R(p,d.sched,0,d.lam)
    original = np.where(initial_resource < r1,np.floor(d.first_total*initial_resource/r1)+1,d.first_total+1)
    d["target2"] = np.where(before_cut & d.innings.eq(2),original,d.target2)
    reviewed_limits.verified_target(d)
    d["target"] = np.where(d.innings == 1, d.par, d.target2)
    # Conflicting limits or a retrospective DLS target can imply play after
    # the game is over. Suppress WP for that innings rather than fabricate odds.
    invalid = (b0<=0) | (w0>=10) | (d.innings.eq(2) & d.score_before.ge(d.target2))
    d["wp_valid"] = ~invalid.groupby([d.match_id,d.innings]).transform("any")
    X = np.c_[b0,w0,d.target,d.innings][nw]
    z = d.loc[nw]
    expected = expected_values(X,z.bat_runs,z.conceded,z.is_wicket,z.bowler_wkt)
    for key, value in zip(["exp_bat","exp_runs","exp_wkts","exp_bowler_wkt"],expected):
        d.loc[nw,key] = value
    d["raa"] = d.bat_runs - d.exp_bat
    d["raa_runs"] = d.conceded - d.exp_runs
    d["waa"] = d.exp_wkts - d.is_wicket

    # Team WPA includes wides. Player bowling credit excludes a wicket taken
    # by the field. Runs and legal-ball cost remain on that delivery.
    wbf = d.won_batting_first.fillna(False).astype(bool)
    won = np.where(d.innings == 1, wbf, ~wbf).astype(float)
    lr0 = log_ratio(d.innings,d.score_before,r_before,r1,d.target2)
    fit = d.clean & nw & d.wp_valid
    n = fit_exponent(lr0[fit],won[fit])
    print(f"Win probability exponent {n:.4f}")
    close = fit & d.innings.eq(2) & b0.between(1,18)
    finish = fit_finish(r_before[close],(d.target2-d.score_before)[close],b0[close],won[close])
    def wp(score, resources, b, w):
        return probability(n,d.innings,score,resources,r1,d.target2,b,w,finish)

    after = d.score_before + d.runs
    d["wp_before"] = wp(d.score_before,r_before,b0,w0)
    d["wp_after"] = wp(after,r_after,b1,w1)
    d["wpa"] = d.wp_after - d.wp_before
    wicket_delta = d.wp_after - wp(after,r_nw,b1,w0)
    d["wkt_wpa"] = np.where(ns_ro,wicket_delta,0.0)
    d["bowler_wpa"] = -d.wpa + np.where(d.is_wicket>d.bowler_wkt,wicket_delta,0.0)
    legal_left = np.maximum(b0-1,0)
    dot = R(p,legal_left,w0,d.lam)
    fall = R(p,legal_left,w0+1,d.lam)
    d["leverage"] = wp(d.score_before+6,dot,legal_left,w0) - wp(d.score_before,fall,legal_left,w0+1)
    if (d.wicket_value < -1e-9).any() or (d.exp_runs < d.exp_bat).any():
        raise ValueError("Impossible wicket cost or expected bowler charge")
    d.loc[~d.wp_valid,["wp_before","wp_after","wpa","wkt_wpa","bowler_wpa","leverage"]] = np.nan
    wide_events = d.loc[~nw].copy()
    d = d.loc[nw].copy()
    check = d.loc[d.wp_valid,["exp_bat","exp_runs","exp_wkts","exp_bowler_wkt","wp_before","wp_after"]]
    if (not np.isfinite(check).all().all() or check.lt(0).any().any()
            or check.iloc[:,2:].gt(1).any().any() or d.exp_bowler_wkt.gt(d.exp_wkts).any()):
        raise ValueError("Impossible expected runs or probabilities")
    d["adj_bat"], d["adj_bowl"] = adjusted_impact(d)

    cols = ["match_id", "innings", "seq", "league", "year", "start_date", "venue", "batting_team", "batter_key", "batter_name",
            "bowler_key", "bowler", "runs", "bat_runs", "conceded", "sparse_ca", "is_wicket", "out_key", "run_out", "bowler_wkt", "event_kind", "wide", "legal", "balls_before", "wkts_before", "score_before", "par",
            "lam", "impact", "bowl_impact", "wkt_impact", "adj_bat", "adj_bowl", "exp_bat", "exp_runs", "exp_wkts", "exp_bowler_wkt", "raa", "raa_runs", "waa",
            "wp_before", "wp_after", "wpa", "wkt_wpa", "leverage"]
    cols += ["wp_valid","target","balls_left","remaining_before","remaining_after","wicket_value","bowler_wpa"]
    wide_events["adj_bat"] = wide_events["adj_bowl"] = np.nan
    pd.DataFrame([{**{f"p{i}":float(v) for i,v in enumerate(p)}, "exponent":float(n), "close_intercept":float(finish[0]), "close_slope":float(finish[1])}]).to_sql(
        "t20_parameters", con, if_exists="replace", index=False)
    wide_events[cols].to_sql("t20_wides", con, if_exists="replace", index=False)
    d[cols].to_sql("t20_ball_metrics", con, if_exists="replace", index=False)
    m.reset_index().to_sql("t20_par", con, if_exists="replace", index=False)
    create_views(con)


def create_views(con):
    """Keep participation distinct from facing a ball or delivering a legal one."""
    con.executescript("""
    CREATE UNIQUE INDEX IF NOT EXISTS t20_wide_key ON t20_wides(match_id,innings,seq);
    CREATE UNIQUE INDEX IF NOT EXISTS t20_event_key ON t20_ball_metrics(match_id,innings,seq);
    CREATE INDEX IF NOT EXISTS t20_bm_batter ON t20_ball_metrics(batter_key);
    DROP VIEW IF EXISTS t20_events;
    CREATE VIEW t20_events AS SELECT * FROM t20_ball_metrics UNION ALL SELECT * FROM t20_wides;
    DROP VIEW IF EXISTS t20_batting; DROP VIEW IF EXISTS t20_bowling;
    -- Wides contribute to scorecards. Per-ball model rates use non-wide attempts.
    -- batting WAA, Impact and WPA credit a non-striker run out's wicket loss to out_key rather than the striker
    CREATE VIEW t20_batting AS
      WITH dismissals AS (
        SELECT league, year, out_key, batter_key, wkt_impact, wkt_wpa, 1 AS model_out FROM t20_ball_metrics WHERE is_wicket
        UNION ALL
        SELECT league, year, out_key, batter_key, 0, 0, 0 FROM t20_wides WHERE is_wicket
      ), outs AS (SELECT league, year, COALESCE(out_key, batter_key) AS batter_key, COUNT(*) AS outs, SUM(model_out) AS model_outs,
                           SUM(CASE WHEN out_key IS NOT NULL AND out_key <> batter_key THEN wkt_impact ELSE 0 END) AS ns_impact,
                           SUM(CASE WHEN out_key IS NOT NULL AND out_key <> batter_key THEN wkt_wpa ELSE 0 END) AS ns_wpa
                    FROM dismissals GROUP BY 1, 2, 3),
      entries AS (
        SELECT league, year, match_id, batter_key, batter_name, 1 AS faced, bat_runs,
               impact - wkt_impact AS value, raa, exp_wkts, adj_bat, wpa - wkt_wpa AS win_delta, leverage
          FROM t20_ball_metrics
        UNION ALL
        SELECT league, year, match_id, batter_key, batter_name, 0, 0, 0, 0, 0, 0, 0, NULL FROM t20_wides
        UNION ALL
        SELECT league, year, match_id, out_key, NULL, 0, 0, 0, 0, 0, 0, 0, NULL
          FROM t20_ball_metrics WHERE is_wicket AND out_key <> batter_key
        UNION ALL
        SELECT league, year, match_id, out_key, NULL, 0, 0, 0, 0, 0, 0, 0, NULL
          FROM t20_wides WHERE is_wicket AND out_key <> batter_key
      ),
      b AS (SELECT league, year, batter_key, MAX(batter_name) AS batter, COUNT(DISTINCT match_id) AS inns, SUM(faced) AS balls,
                   SUM(bat_runs) AS runs, SUM(value) AS impact, SUM(raa) AS raa, SUM(exp_wkts) AS exp_outs,
                   SUM(adj_bat) AS adj, SUM(win_delta) AS wpa, COUNT(leverage) AS wp_balls, AVG(leverage) AS avg_leverage
            FROM entries GROUP BY league, year, batter_key)
      SELECT b.league, b.year, b.batter_key, COALESCE(batter,
             (SELECT t.batter_name FROM t20_ball_metrics t WHERE t.batter_key=b.batter_key AND t.batter_name IS NOT NULL LIMIT 1),
             (SELECT t.bowler FROM t20_ball_metrics t WHERE t.bowler_key=b.batter_key AND t.bowler IS NOT NULL LIMIT 1)) AS batter, inns, balls, runs, ROUND(100.0 * runs / balls, 2) AS sr,
             COALESCE(outs, 0) AS outs, ROUND(b.impact + COALESCE(ns_impact, 0), 2) AS impact,
             ROUND(100 * (b.impact + COALESCE(ns_impact, 0)) / balls, 2) AS impact_rate,
             ROUND((b.impact + COALESCE(ns_impact, 0)) / inns, 2) AS impact_inns, ROUND(raa, 2) AS raa,
             ROUND(exp_outs - COALESCE(model_outs, 0), 2) AS waa,
             ROUND(100 * raa / balls, 2) AS raa_100, ROUND(100 * (exp_outs - COALESCE(model_outs, 0)) / balls, 2) AS waa_100,
             ROUND(raa / inns, 2) AS raa_inns, ROUND((exp_outs - COALESCE(model_outs, 0)) / inns, 2) AS waa_inns,
             ROUND(100 * (adj + COALESCE(ns_impact, 0)) / balls, 2) AS adj_impact_rate,
             wp_balls, CASE WHEN wp_balls > 0 OR ns_wpa <> 0 THEN ROUND(b.wpa + COALESCE(ns_wpa, 0), 3) END AS wpa,
             ROUND(100 * (b.wpa + COALESCE(ns_wpa, 0)) / wp_balls, 2) AS wpa_100,
             ROUND(avg_leverage, 4) AS avg_leverage
      FROM b LEFT JOIN outs USING (league, year, batter_key);
    CREATE VIEW t20_bowling AS
      WITH deliveries AS (
        SELECT league, year, match_id, bowler_key, bowler, legal, conceded, bowler_wkt, bowl_impact, raa_runs,
               bowler_wkt - exp_bowler_wkt AS waa_delta, adj_bowl, bowler_wpa, leverage, 1 AS attempt FROM t20_ball_metrics
        UNION ALL
        SELECT league, year, match_id, bowler_key, bowler, 0, runs, bowler_wkt, 0, 0, 0, 0, 0, NULL, 0 FROM t20_wides)
      SELECT league, year, bowler_key, MAX(bowler) AS bowler, COUNT(DISTINCT match_id) AS inns,
             SUM(attempt) AS balls, SUM(legal) AS legal_balls,
             SUM(conceded) AS runs_conceded,
             ROUND(6.0 * (SUM(conceded)) / NULLIF(SUM(legal),0), 2) AS econ,
             SUM(bowler_wkt) AS wkts,
             ROUND(-SUM(bowl_impact), 2) AS impact, ROUND(-100 * SUM(bowl_impact) / SUM(attempt), 2) AS impact_rate,
             ROUND(-SUM(bowl_impact) / COUNT(DISTINCT match_id), 2) AS impact_inns,
             ROUND(-SUM(raa_runs), 2) AS raa, ROUND(SUM(waa_delta), 2) AS waa,
             ROUND(-100 * SUM(raa_runs) / SUM(attempt), 2) AS raa_100, ROUND(100 * SUM(waa_delta) / SUM(attempt), 2) AS waa_100,
             ROUND(-SUM(raa_runs) / COUNT(DISTINCT match_id), 2) AS raa_inns, ROUND(SUM(waa_delta) / COUNT(DISTINCT match_id), 2) AS waa_inns,
             ROUND(100 * SUM(adj_bowl) / SUM(attempt), 2) AS adj_impact_rate,
             COUNT(leverage) AS wp_balls, CASE WHEN COUNT(leverage)>0 THEN ROUND(SUM(bowler_wpa), 3) END AS wpa,
             ROUND(100 * SUM(bowler_wpa) / COUNT(leverage), 2) AS wpa_100,
             ROUND(AVG(leverage), 4) AS avg_leverage
      FROM deliveries GROUP BY league, year, bowler_key;
    """)
    print("wrote t20_par, t20_ball_metrics, views t20_batting / t20_bowling")


if __name__ == "__main__":
    main()
