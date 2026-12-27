"""Normalize scoring before accumulating match state. Preserve raw provider records.

reviewed_events.csv records verified exceptions. Cricsheet (https://cricsheet.org,
ODC-By 1.0) file IDs identify the reference innings. Rows are keyed by source
match, innings and sequence. Validate the original payload before overriding it.
"""
from pathlib import Path
import numpy as np
import pandas as pd

EVENTS = Path(__file__).with_name("reviewed_events.csv")
KEY = ["match_id", "innings", "seq"]
NO_WICKET = {"retired hurt", "false flag"}
TEAM_ONLY = {"run out", "retired out", "obstructing the field", "timed out", "hit the ball twice"}
KINDS = NO_WICKET | TEAM_ONLY | {"caught", "bowled", "lbw", "stumped", "hit wicket"}


def apply_reviews(d, events):
    if events.duplicated(KEY).any() or not events.kind.isin(KINDS).all():
        raise ValueError("Duplicate or unknown reviewed event")
    if events.evidence.fillna("").str.strip().eq("").any():
        raise ValueError("Every correction needs supporting evidence")
    # A re-scrape can move a delivery. A stale exception must never silently
    # overwrite a different dismissal. Subset builds can omit whole matches.
    subset = d.loc[d.match_id.isin(events.match_id), KEY].copy()
    subset["row"] = subset.index
    expected = events[events.match_id.isin(subset.match_id)]
    selected = expected.merge(subset, on=KEY, how="left", validate="1:1")
    if selected.row.isna().any():
        raise ValueError("Reviewed delivery missing. Reconcile the re-scraped match.")
    if selected.empty:
        return
    e = selected.set_index("row")
    for raw, reviewed in [('batter_id','batter_id'),('out_player_id','raw_out_id'),
                          ('runs','runs'),('scoring','scoring')]:
        a, b = d.loc[e.index, raw], e[reviewed]
        equal = (a.isna() & b.isna()) | a.eq(b).fillna(False)
        if not equal.all():
            raise ValueError(f"Stale {raw} review: {e.loc[~equal,KEY].iloc[0].to_dict()}")
    out = ~e.kind.isin(NO_WICKET)
    if not out.eq(e.out_id.notna()).all():
        raise ValueError("Reviewed victim does not match dismissal type")
    d.loc[e.index, "event_kind"] = e.kind
    d.loc[e.index, "out_player_id"] = e.out_id
    d.loc[e.index, "is_wicket"] = out.astype(int)


def normalize(d, events=None):
    """Set legal-ball, team wicket and bowler credit independently in place."""
    # Reviews validate the provider payload before any run or ID reconstruction.
    reviewed = pd.read_csv(EVENTS) if events is None else events
    d["event_kind"] = pd.Series(index=d.index, dtype="str")
    apply_reviews(d, reviewed)
    reviewed_kind = d.loc[d.event_kind.notna(), "event_kind"].copy()
    if "ca_extras" in d:
        restore_ca(d)
    structured = d.match_id.str.startswith(("CA:", "CS:", "SM:"))
    code = d.scoring.fillna("")
    d["wide"] = np.where(structured, d.ca_wide.eq(1), code.str.contains("ʷᵈ"))
    nb = np.where(structured, d.ca_nb.eq(1), code.str.endswith(("ⁿᵇ", "ⁿ⁺ᵇ", "ⁿ⁺ˡ")))
    # Some BCCI no-balls carry a stale wicket code instead of a no-ball
    # suffix. A leading call in the delivery text corroborates these flags.
    called = d.commentary.fillna("").str.match(r"(?i)^no ball[.! ]")
    nb |= ~structured & code.eq("1,W") & called
    # Wicket codes can replace the usual extra suffix. Require an explicit
    # umpire call. "Wide outside off" alone only describes the line.
    wide_call = d.commentary.fillna("").str.contains(
        r"(?i)^wide[.!]|\bwide given\b|\bthat is a wide\b")
    d["wide"] = (d.wide | (~structured & code.eq("1,W") & wide_call)) & ~nb
    d["legal"] = ~d.wide & ~nb
    # In CS a delivery can contain both a genuine dismissal and a retirement.
    # Use the actual dismissal in that case. CA has its own structured type.
    d["event_kind"] = pd.Series(index=d.index, dtype="str")
    flagged = d.is_wicket.astype(bool)
    source = d.loc[flagged, "provider_kind"].fillna("").str.lower()
    mapping = {"runout":"run out", "runoutsub":"run out", "retiredhurt":"retired hurt",
               "retiredout":"retired out", "retirednotout":"retired hurt",
               "obstructingthefield":"obstructing the field", "timedout":"timed out",
               "caughtandbowled":"caught", "caught and bowled":"caught",
               "caughtsub":"caught", "legbeforewicket":"lbw", "caught&bowled":"caught", "stumpedsub":"stumped", "hitwicket":"hit wicket"}
    source = source.replace(mapping)
    d.loc[source.index, "event_kind"] = source.where(source.isin(KINDS))
    # Only explicit dismissal statements. Text like "run out attempt" or
    # "retired" alone is insufficient to assign a non-bowler dismissal.
    msg = d.loc[flagged & d.event_kind.isna(), "commentary"].fillna("")
    for kind,pattern in [
        ("run out", r"(?i)\brun[ -]?out\b(?! attempt| chance| appeal)"),
        ("retired hurt", r"(?i)\bretired[ -](?:hurt|not out)\b"),
        ("retired out", r"(?i)\bretired[ -]out\b"),
        ("obstructing the field", r"(?i)\bout (?:for )?obstructing the field\b"),
    ]:
        d.loc[msg.index[msg.str.contains(pattern)], "event_kind"] = kind
    d.loc[reviewed_kind.index, "event_kind"] = reviewed_kind
    d.loc[d.event_kind.isin(NO_WICKET), "is_wicket"] = 0
    # A catch on a confirmed no-ball cannot dismiss the batter.
    d.loc[nb & d.event_kind.isin(["caught", "bowled", "lbw", "stumped","hit wicket"]), "is_wicket"] = 0
    wicket = d.is_wicket.astype(bool)
    d.loc[~wicket, "out_player_id"] = np.nan
    # Only the striker can be caught, bowled, lbw, stumped or hit wicket.
    # Some CA records put the non-striker ID in dismissalPlayerId.
    striker_only = wicket & d.batter_id.notna() & d.event_kind.isin(
        ["caught", "bowled", "lbw", "stumped", "hit wicket"])
    d.loc[striker_only, "out_player_id"] = d.loc[striker_only, "batter_id"]
    off_strike = d.out_player_id.notna() & d.batter_id.ne(d.out_player_id)
    stumping = d.commentary.fillna("").str.contains(r"(?i)\bstumped\b")
    d.loc[wicket & d.wide & stumping & d.event_kind.isna(), "event_kind"] = "stumped"
    d["run_out"] = wicket & d.event_kind.eq("run out").fillna(False)
    d["bowler_wkt"] = (wicket & ~nb & ~d.event_kind.isin(TEAM_ONLY)).astype("int8")
    d.loc[off_strike & wicket & d.event_kind.isna(), "bowler_wkt"] = 0
    return d


def restore_ca(d):
    """Reconstruct CA totals from disjoint components, independent of importer vintage.

    For sparse records retain the provenance flag, use the delivery label and
    explicit runs in the description. Never apply CA field meanings to CS or SM.
    """
    ca = d.match_id.str.startswith("CA:")
    missing = ca & d.ca_bat.isna()
    d["sparse_ca"] = missing.astype("int8")
    code = d.loc[missing, "scoring"]
    msg = d.loc[missing, "commentary"].fillna("")
    stated = pd.to_numeric(msg.str.extract(r"(?i)\bfor (\d+) (?:runs?|wides?)\b", expand=False))
    bat = code.map({"One":1, "Two":2, "Three":3, "Four":4, "Six":6})
    bat = bat.mask(code.eq("RunOut"), stated).fillna(0)
    extras = stated.where(code.isin(["Wide","LegBye","Bye","NoBall"]), 0)
    d.loc[missing, "ca_bat"] = bat
    d.loc[missing, "ca_extras"] = extras.fillna(d.loc[missing, "ca_extras"])
    d.loc[missing, "ca_wide"] = code.eq("Wide").astype(int)
    d.loc[missing, "ca_nb"] = code.eq("NoBall").astype(int)
    d.loc[missing, "nb_runs"] = extras.where(code.eq("NoBall"))
    out = code.isin(["Wicket","RunOut","Catch"]) & msg.str.startswith("OUT!")
    d.loc[out.index[out], "is_wicket"] = 1
    # Only infer a missing player ID from an unambiguous name in this innings.
    for name in ("batter", "bowler"):
        key = name+"_id"
        cols = ["match_id", "innings", name]
        names = d.loc[ca, cols+[key]].dropna().drop_duplicates()
        lookup = names.drop_duplicates(cols, keep=False).set_index(cols)[key]
        rows = d.loc[missing & d[key].isna(), cols]
        d.loc[rows.index,key] = rows.join(lookup,on=cols)[key]
        # A sparse tail can contain a player's only appearance in the match.
        # Accept a full name only when it resolves to one ID across the CA feed.
        unique = names[[name,key]].drop_duplicates().drop_duplicates(name, keep=False)
        remaining = missing & d[key].isna() & d[name].str.fullmatch(r"[A-Z][a-zA-Z'-]+ [A-Z][a-zA-Z'-]+", na=False)
        d.loc[remaining,key] = d.loc[remaining,name].map(unique.set_index(name)[key])
    total = d.loc[ca,"ca_bat"] + d.loc[ca,"ca_extras"]
    d.loc[ca,"runs"] = total.fillna(d.loc[ca,"runs"]).astype(int)


def review_extras(d):
    """Checked wicket deliveries with ambiguous BCCI labels such as 1,W.
    Matched by competition, day, innings and the full ordered run sequence
    against Cricsheet (ODC-By 1.0). Keep the raw payload intact.
    """
    reviewed = pd.read_csv(EVENTS.with_name("reviewed_extras.csv"))
    subset = d.loc[d.match_id.isin(reviewed.match_id), KEY].copy()
    subset["row"] = subset.index
    r = reviewed[reviewed.match_id.isin(subset.match_id)].merge(
        subset, how="left", on=KEY, validate="1:1")
    if r.empty:
        return
    if r.row.isna().any() or r.evidence.isna().any():
        raise ValueError("Review changed delivery sequence before scoring")
    r = r.set_index("row")
    for col in ["batter_id", "scoring", "runs"]:
        if not d.loc[r.index, col].eq(r[col]).fillna(False).all():
            raise ValueError(f"Stale reviewed extra: {col}")
    if not d.loc[r.index,"is_wicket"].eq(1).all():
        raise ValueError("Reviewed wicket has changed")
    d.loc[r.index,"wide"] = r.wides.gt(0)
    d.loc[r.index,"legal"] = (r.wides + r.noballs).eq(0)
    d.loc[r.index,"bat_runs"] = r.runs - r.wides - r.noballs
    d.loc[r.index,"event_kind"] = r.kind
    d.loc[r.index,"run_out"] = r.kind.eq("run out")
    d.loc[r.index,"bowler_wkt"] = r.kind.eq("stumped").astype("int8")


def score_deliveries(d, events=None):
    """Resolve one row per event into scorecard components before any grouping."""
    ca = d.match_id.str.startswith(("CA:", "CS:", "SM:"))
    sc = d.scoring.fillna("")
    normalize(d, events)
    # runs off the bat. bcci.tv scoring: "4", "1ˡᵇ" leg bye, "5ⁿᵇ" no ball + 4 off the bat, "2ⁿ⁺ᵇ" no ball + byes
    n = sc.str.extract(r"^(\d+)")[0].astype(float).fillna(0)
    bcci_bat = np.where(sc.str.contains("ⁿᵇ"), n - 1, np.where(sc.str.contains("[ʷˡᵇⁿ]"), 0, n))
    d["bat_runs"] = np.where(ca, d.ca_bat.fillna(0), bcci_bat).astype(int)
    d.loc[d.wide, "bat_runs"] = 0
    # A BCCI no-ball with a stale wicket marker has no off-bat run.
    d.loc[~ca & ~d.legal & ~d.wide & sc.eq("1,W"), "bat_runs"] = 0
    review_extras(d)
    penalty = d.nb_runs.where(d.nb_runs.gt(0), 1).where(~d.legal & ~d.wide, 0)
    d["conceded"] = np.where(d.wide, d.runs, d.bat_runs + penalty).astype(int)
    return d
