import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (dismissal_events, attach_bowling_team, balls, build_dynamic_field_html, footer, GOOD, BAD, WARN, is_local, local_entry_wkts, local_match_dates,
                 non_boundary_sr, norm_team_series, norm_venue_series, section_head, tiles, rank_tiles, pitch_map, LEN_M, wheel, wagon, catch_map,
                 outcome_bars, header, signed, PACE_SPIN, BLUE, LENGTHS, LINES, VARIATIONS,
                 EXPLORER_PHASES as PHASE_LBL)
from matchup_profile import (
    BATTER_GRADE_NOTE, GRADE_COLORS, GRADE_ORDER, WEAPON_ORDER,
    attack_defence_matrix, contextual_form_signal, positional_entry_split, six_phase_pacing,
)

DEF = {
    "RAA": "Runs scored above average given overs left, wickets lost, ground par, and innings. Positive = better than average (+0.10/ball is strong, +0.20/ball is elite).",
    "WAA": "Wickets kept above average in those same match situations — positive means he gets out less often than expected.",
    "Impact": "Runs scored plus the change in projected total (including the cost of losing a wicket). Positive = added more runs than an average batter.",
    "WPA": "Win probability added: how much his batting raised the team's win odds (sum of probability changes).",
}
STYLES = ["Pace", "OB", "LB", "SLA", "LWS"]
CTRL_HELP = ("Share of balls the batter was in control of: not edged, beaten, mistimed or hit on the pad. Leaves count "
             "as control. Recorded ball by ball only in Cricket Australia's data for the T20 Blast and some T20Is; "
             "BCCI commentary doesn't record it, so it shows – for IPL and SMAT.")
MIN_FIELD = 40

header("Batter explorer", "Any batter, any filter: what he scores, how he gets out, and what that is worth in the "
       "match situation. Filters are in the sidebar; press Apply.", eyebrow="Explorers")
d = balls()
if d is None:
    st.info("This page needs the ball-by-ball table. Build it with `python metrics/ball_tags.py`, then reload.")
    st.stop()

# ---------------------------------------------------------------- filters
LOCAL_MODE = is_local()
vol = d.loc[d.wide == 0, "batter"].value_counts()  # a wide is not a ball faced
names = sorted(vol[vol >= (60 if LOCAL_MODE else 300)].index)
with st.sidebar.form("bat_filters"):
    bat = st.selectbox("Batter", names, index=names.index("Virat Kohli") if "Virat Kohli" in names else 0)
    lg = st.multiselect("League", sorted(d.league.cat.categories), placeholder="All leagues")
    y0, y1 = int(d.year.min()), int(d.year.max())
    yrs = st.slider("Years", y0, y1, (y0, y1))
    kind = st.pills("Pace / spin", ["pace", "spin"], selection_mode="multi", default=["pace", "spin"])
    style = st.pills("Bowler type", STYLES, selection_mode="multi",
                     help="Spin types come from the commentary. The pace bowler's arm isn't reliably recorded.")
    var = st.pills("Delivery", VARIATIONS, selection_mode="multi", help="Variation named in the commentary")
    length = st.pills("Length", LENGTHS, selection_mode="multi")
    line = st.pills("Line", LINES, selection_mode="multi")
    side = st.pills("Over / round the wicket", ["Over", "Round"], selection_mode="multi",
                    help="Recorded by Cricket Australia, not in BCCI commentary")
    inns = st.pills("Innings", [1, 2], selection_mode="multi", default=[1, 2], format_func=lambda i: ("1st", "2nd")[i - 1])
    phase = st.pills("Phase", list(PHASE_LBL), selection_mode="multi", default=list(PHASE_LBL))
    entry = st.slider("Came in during overs", 1, 20, (1, 20), help="Innings where he arrived in this over range")
    venue = st.multiselect("Venue", sorted(d.venue.dropna().cat.categories), placeholder="Any venue")
    st.form_submit_button("Apply filters", type="primary", width="stretch")

# Filters are masks over the shared table: copying all 1.2M rows per run is what ran the hosted app out of memory.
# Only the batter's own rows (me, p) and narrow column slices for the field-wide comparisons are materialised.
scope = d.year.between(*yrs) & (d.league.isin(lg) if lg else True)
mb = (d.wide == 0) & scope  # a wide is not a ball faced
mf = mb & d.innings.isin(inns or [1, 2]) & d.phase.isin(phase or list(PHASE_LBL))
if tuple(entry) != (1, 20):
    mf &= ((d.entry_ball - 1) // 6 + 1).between(*entry)
for col, sel in (("kind", kind), ("style", style), ("variation", var), ("length", length), ("line", line),
                 ("side", side), ("venue", venue)):
    if sel and not (col == "kind" and len(sel) == 2):
        mf &= d[col].isin(sel)
me = d[mf & (d.batter == bat)]
if me.empty:
    st.warning(f"No balls for {bat} with these filters.")
    st.stop()


# Full innings include victims on wides and run-outs before facing a ball.
full_innings = (not any((style,var,length,line,side)) and len(kind or []) != 1
                and len(phase or PHASE_LBL) == len(PHASE_LBL) and tuple(entry) == (1, 20))
dismissals = int(me.out.sum())
if full_innings:
    selected = scope & d.innings.isin(inns or [1, 2])
    if venue:
        selected &= d.venue.isin(venue)
    victims = dismissal_events(d, selected)
    victim_rows = victims[victims.victim.isin(me.batter_key.unique())]
    dismissals = len(victim_rows)
else:
    st.caption("Delivery splits allocate off-strike dismissals to the last ball faced. A zero-ball dismissal has no shot to analyse.")


def summary(x):
    b, r, o = len(x), int(x.bat_runs.sum()), dismissals
    fours, sixes = int((x.bat_runs == 4).sum()), int((x.bat_runs == 6).sum())
    c = x.ctrl.dropna()
    c = c if len(c) >= 0.5 * len(x) else c.iloc[:0]  # only when recorded for most balls in view
    return {"Runs": r, "Balls": b, "Strike rate": 100 * r / b, "Average": r / o if o else np.nan,
            "4 %": 100 * fours / b, "6 %": 100 * sixes / b, "4:6 ratio": fours / sixes if sixes else np.nan,
            "Dot %": 100 * (x.bat_runs == 0).mean(), "Control %": 100 * c.mean() if len(c) else np.nan,
            "Dismissals": o}


fmt = lambda v, p=1: "–" if pd.isna(v) else f"{v:,.{p}f}" if isinstance(v, (float, np.floating)) else f"{v:,}"
pos = signed
hand = me.bat_hand.dropna().mode()
lhb = bool(len(hand)) and hand.iloc[0] == "Left"
chosen = [", ".join(lg) or "All leagues", f"{yrs[0]}–{yrs[1]}"] + [", ".join(map(str, s)) for s in
                                                                    (style, var, length, line, side) if s]
chosen += [f"Pace/spin: {', '.join(kind) or 'all'}", f"Innings: {inns or 'both'}",
           f"Phase: {', '.join(phase) or 'all'}", f"Entry: {entry[0]}–{entry[1]}",
           f"Venue: {', '.join(venue) or 'all'}"]
st.markdown(f"**{bat}** · {(hand.iloc[0] + '-hand bat') if len(hand) else ''} · {' · '.join(chosen)} · "
            f"**{len(me):,} balls in view**")

nd = {"Runs": 0, "Balls": 0, "Dismissals": 0, "4:6 ratio": 2}
tiles([(k, fmt(v, nd.get(k, 1)), "", None, CTRL_HELP if k == "Control %" else None)
       for k, v in summary(me).items()], min_w=130, cols=5)
values = {k: me[k].sum() for k in ("raa", "waa", "impact", "wpa")}
if full_innings:
    for metric in ("impact","wpa"):
        values[metric] += d.loc[victim_rows.index,"unfaced_"+metric].sum()
    values["waa"] += int(me.model_out.sum()) - int(d.loc[victim_rows.index,"wide"].eq(0).sum())
def value_tile(name, col):
    n = me[col].count()
    value = values[col]
    return (f"{name} per ball", f"{value/n:+.3f}" if n else "–",
            f"{value:+.1f} total · {n:,} balls" if n else "No usable states", pos(value) if n else None, DEF[name])


tiles([value_tile(name,name.lower()) for name in ("RAA","WAA","Impact","WPA")], min_w=170)

if LOCAL_MODE:
    _r = int(me.bat_runs.sum())
    _b = len(me)
    _f4 = int((me.bat_runs == 4).sum())
    _s6 = int((me.bat_runs == 6).sum())
    _nbsr = float(non_boundary_sr(_r, _b, _f4, _s6))
    _bpb = _b / (_f4 + _s6) if (_f4 + _s6) else np.nan
    _bp6 = _b / _s6 if _s6 else np.nan
    _e10 = me[me.ball_no <= 10]
    _l16 = me[me.ball_no >= 16]
    _sr_early = 100.0 * float(_e10.bat_runs.sum()) / len(_e10) if len(_e10) >= 15 else np.nan
    _sr_late = 100.0 * float(_l16.bat_runs.sum()) / len(_l16) if len(_l16) >= 15 else np.nan
    _gear = _sr_late / _sr_early if (pd.notna(_sr_early) and _sr_early > 0 and pd.notna(_sr_late)) else np.nan
    tiles([
        ("Non-boundary SR", fmt(_nbsr, 1), "scoring rate between ropes", None, "Strike rate with 4s and 6s removed — shows strike rotation and dot pressure (85+ is strong)"),
        ("Balls / boundary", fmt(_bpb, 1), f"{_f4 + _s6:,} boundaries", None, "Average balls faced per 4 or 6 hit (lower is more explosive; ~5.0 is elite)"),
        ("Balls / six", fmt(_bp6, 1), f"{_s6:,} sixes", None, "Average balls faced per six hit (lower means more six-hitting power)"),
        ("Gear-shift index", fmt(_gear, 2) + ("×" if pd.notna(_gear) else ""),
         f"16+ balls SR {fmt(_sr_late, 0)} vs 1–10 SR {fmt(_sr_early, 0)}", None, "Strike rate after ball 15 divided by strike rate in balls 1–10 (1.25×+ shows sharp acceleration)"),
    ], min_w=170)

agg = d.loc[mf, ["batter", "raa", "waa", "impact", "wpa"]].groupby("batter", observed=True).agg(n=("raa", "size"), raa=("raa", "mean"), waa=("waa", "mean"),
                                             impact=("impact", "mean"), wpa=("wpa", "mean"))
if full_innings:
    labels = d[["batter_key","batter"]].drop_duplicates("batter_key").set_index("batter_key").batter
    actual = victims.loc[d.loc[victims.index,"wide"].eq(0),"victim"].map(labels).value_counts().reindex(agg.index, fill_value=0)
    allocated = d.loc[mf & d.model_out.eq(1),"batter"].value_counts().reindex(agg.index,fill_value=0)
    agg["waa"] += (allocated - actual) / agg.n
    for metric in ("impact","wpa"):
        extra = d.loc[victims.index,"unfaced_"+metric].groupby(victims.victim.map(labels),observed=True).sum()
        support = d.loc[mf,["batter",metric]].groupby("batter",observed=True)[metric].count()
        agg[metric] += extra.reindex(agg.index,fill_value=0) / support.replace(0,np.nan)
field = agg[agg.n >= MIN_FIELD]
if bat in field.index:
    with st.container(border=True):
        rank_tiles(field, bat, [("RAA", "raa"), ("WAA", "waa"), ("Impact", "impact"), ("WPA", "wpa")],
                   f"batters with {MIN_FIELD}+ balls")
else:
    st.caption(f"Rankings need {MIN_FIELD}+ balls under these filters.")


def zone_table(x, col, order=None):
    g = x.groupby(col, observed=True)
    t = pd.DataFrame({"Balls": g.size(), "Runs": g.bat_runs.sum(), "Outs": g.out.sum(), "Control %": 100 * g.ctrl.mean(),
                      "RAA/ball": g.raa.mean(), "4s": g.bat_runs.apply(lambda r: (r == 4).sum()),
                      "6s": g.bat_runs.apply(lambda r: (r == 6).sum())})
    t = (t.reindex(order) if order else t.sort_values("Balls", ascending=False)).dropna(subset=["Balls"])
    t = t[t.Balls > 0]
    t["% of balls"] = 100 * t.Balls / t.Balls.sum()
    t["SR"] = 100 * t.Runs / t.Balls
    t["Average"] = t.Runs / t.Outs.replace(0, np.nan)
    t["Balls/dis"] = t.Balls / t.Outs.replace(0, np.nan)
    cols = ["% of balls", "SR", "Average", "Balls/dis", "RAA/ball", "4s", "6s", "Outs", "Balls"]
    return t[(["Control %"] if x.ctrl.notna().mean() >= 0.5 else []) + cols].rename_axis(col.capitalize())


NUM = {c: st.column_config.NumberColumn(format="%.1f") for c in ["Control %", "SR", "Average", "Balls/dis", "% of balls"]}
NUM["RAA/ball"] = st.column_config.NumberColumn(format="%+.3f")
NUM["In the air %"] = st.column_config.NumberColumn(format="%.0f")

if LOCAL_MODE:
    tab_p, tab_ll, tab_s, tab_sh, tab_fld, tab_log, tab_bp, tab_h2h = st.tabs([
        "Profile", "Lines and lengths", "Shot areas", "Deliveries and dismissals",
        "Dynamic field plan", "Match log & consistency", "Self-scouting blueprint", "Head-to-head (guardrailed)",
    ])
else:
    tab_p, tab_ll, tab_s, tab_sh = st.tabs(["Profile", "Lines and lengths", "Shot areas", "Deliveries and dismissals"])

# ---------------------------------------------------------------- profile (filters except league and years)
with tab_p:
    p = d[mb & (d.batter == bat)]
    st.caption("Uses only the league and year filters, so it describes the batter as a whole.")
    first5 = p[p.ball_no <= 5].groupby("kind", observed=True).raa.mean()
    entry_over = (p.groupby(["match_id", "innings"], observed=True).entry_ball.first() - 1) // 6 + 1
    form_sig = contextual_form_signal(p, side="batter", window=10)
    form_col = GOOD if form_sig["status"] == "GREEN" else (BAD if form_sig["status"] == "RED" else WARN)
    tiles([("RAA per ball", f"{p.raa.mean():+.3f}", f"{p.raa.sum():+.1f} total · {len(p):,} balls", pos(p.raa.mean()), DEF["RAA"]),
           ("Contextual Form (Last 10)", form_sig["label"], form_sig["note"], form_col, "Spike-trimmed rolling match Impact vs career baseline"),
           ("First 5 balls · RAA vs pace", f"{first5.get('pace', np.nan):+.3f}", "mean per ball", signed(first5.get('pace', 0)), None),
           ("First 5 balls · RAA vs spin", f"{first5.get('spin', np.nan):+.3f}", "mean per ball", signed(first5.get('spin', 0)), None),
           ("Usual entry", f"Over {entry_over.median():.0f}", f"{len(entry_over):,} innings", None, None)], min_w=150)

    # ---------------- Attack vs. Defence Weapon Matrix ----------------
    section_head("Attack vs. Defence Matchup Matrix", "Color-coded qualitative grades (Poor → Excellent) across 11 bowling weapons")
    ad_df = attack_defence_matrix(p, batter_hand=("Left" if lhb else "Right"), min_balls=15)
    if not ad_df.empty:
        ad_valid = ad_df.dropna(subset=["Attack Score", "Defence Score"])
        if len(ad_valid):
            hm_ad = ad_valid.melt(
                id_vars=["Weapon", "Balls", "SR", "Avg", "Shrunk RAA/100", "Shrunk WAA/100", "Tactical Read"],
                value_vars=["Attack", "Defence"],
                var_name="Axis", value_name="Grade",
            )
            base_ad = alt.Chart(hm_ad).encode(
                x=alt.X("Axis:N", sort=["Attack", "Defence"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Weapon:N", sort=[w for w in WEAPON_ORDER if w in set(hm_ad["Weapon"])], title=None),
            )
            r_ad = base_ad.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
                color=alt.Color(
                    "Grade:N",
                    scale=alt.Scale(domain=GRADE_ORDER, range=GRADE_COLORS),
                    legend=alt.Legend(title="Grade", orient="top"),
                ),
                tooltip=["Weapon", "Axis", "Grade", "Balls", "SR", "Avg", "Shrunk RAA/100", "Shrunk WAA/100", "Tactical Read"],
            )
            t_ad = base_ad.mark_text(fontSize=12, fontWeight="bold", color="#0f172a").encode(text="Grade:N")
            st.altair_chart((r_ad + t_ad).properties(height=max(220, 32 * len(ad_valid))), width="stretch")

        N_ad = st.column_config.NumberColumn
        st.dataframe(
            ad_df[["Weapon", "Balls", "Runs", "Outs", "SR", "Avg", "Dot %", "Bnd %", "Shrunk RAA/100", "Shrunk WAA/100", "Attack", "Defence", "Tactical Read"]],
            hide_index=True, width="stretch",
            column_config={
                "Balls": N_ad("Balls", format="%d"), "Runs": N_ad("Runs", format="%d"),
                "Outs": N_ad("Outs", format="%d"), "SR": N_ad("SR", format="%.1f"),
                "Avg": N_ad("Avg", format="%.1f"), "Dot %": N_ad("Dot %", format="%.1f%%"),
                "Bnd %": N_ad("Bnd %", format="%.1f%%"),
                "Shrunk RAA/100": N_ad("Shrunk RAA/100", format="%+.1f"),
                "Shrunk WAA/100": N_ad("Shrunk WAA/100", format="%+.2f"),
            },
        )
        st.caption(BATTER_GRADE_NOTE)

    # ---------------- 6-Phase Pacing & 1st-Innings Isolation ----------------
    section_head("6-Phase Pacing & 1st-Innings Intent", "1st-innings isolation strips out chase scoreboard awareness; Overs 7–9 & 10–12 separate true middle-overs intent")
    pc1, pc2 = st.columns([2.2, 1.8], vertical_alignment="center")
    inns_mode = pc1.radio("Innings scope for pacing", ["1st innings only", "Both innings", "2nd innings (Chase)"], horizontal=True)
    nat_entry = pc2.checkbox("Natural entry filter (exclude early collapse rebuilds for middle-order batters)", value=False)
    ph6, ph6_meta = six_phase_pacing(p, innings_mode=inns_mode, natural_entry_only=nat_entry)
    if not ph6.empty:
        tiles([
            ("Balls in scope", f"{ph6_meta['balls_total']:,}", inns_mode, None, None),
            ("Balls 1–10 SR", fmt(ph6_meta["sr_1_10"], 1), f"{ph6_meta['b_1_10']:,} balls (settling speed)", None, None),
            ("Balls 11–20 SR", fmt(ph6_meta["sr_11_20"], 1), f"{ph6_meta['b_11_20']:,} balls (first gear-shift)", None, None),
            ("Balls 21+ SR", fmt(ph6_meta["sr_21_plus"], 1), f"{ph6_meta['b_21_plus']:,} balls (set-batter ceiling)", None, None),
        ], min_w=160)
        N_p = st.column_config.NumberColumn
        st.dataframe(
            ph6, hide_index=True, width="stretch",
            column_config={
                "Balls": N_p("Balls", format="%d"), "Share %": N_p("Share %", format="%.1f%%"),
                "Runs": N_p("Runs", format="%d"), "Outs": N_p("Outs", format="%d"),
                "SR": N_p("SR", format="%.1f"), "Avg": N_p("Avg", format="%.1f"),
                "Dot %": N_p("Dot %", format="%.1f%%"), "Bnd %": N_p("Bnd %", format="%.1f%%"),
                "RAA/100": N_p("RAA/100", format="%+.1f"), "WAA/100": N_p("WAA/100", format="%+.2f"),
            },
        )
    else:
        st.caption(f"No balls available for {bat} under '{inns_mode}'.")

    # ---------------- Positional Entry-Slot Split ----------------
    pos_df = positional_entry_split(p)
    if not pos_df.empty:
        section_head("Positional Entry-Slot Split", "Exposes role-slot deltas (e.g., Top-Order / No. 3–4 vs Nos. 5–7) across Avg, SR, and RAA/100")
        N_es = st.column_config.NumberColumn
        st.dataframe(
            pos_df, hide_index=True, width="stretch",
            column_config={
                "Inns": N_es("Inns", format="%d"), "Balls": N_es("Balls", format="%d"),
                "Runs": N_es("Runs", format="%d"), "Outs": N_es("Outs", format="%d"),
                "Avg": N_es("Avg", format="%.1f"), "SR": N_es("SR", format="%.1f"),
                "Dot %": N_es("Dot %", format="%.1f%%"), "Bnd %": N_es("Bnd %", format="%.1f%%"),
                "RAA/100": N_es("RAA/100", format="%+.1f"), "WAA/100": N_es("WAA/100", format="%+.2f"),
            },
        )

    a, b, e = st.columns(3)
    with a:
        st.markdown("**Getting started**: mean RAA by ball faced")
        g = p[p.ball_no <= 15].groupby(["ball_no", "kind"], observed=True).raa.agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= 10]
        st.altair_chart(alt.Chart(g).mark_line(point=True).encode(
            x=alt.X("ball_no:Q", title="Ball of his innings"), y=alt.Y("mean:Q", title="Mean RAA"),
            color=alt.Color("kind:N", scale=alt.Scale(**PACE_SPIN), title=None, legend=alt.Legend(orient="top")),
            tooltip=["ball_no", "kind", alt.Tooltip("mean:Q", format="+.3f"), alt.Tooltip("size:Q", title="balls")]),
            width="stretch")
    with b:
        st.markdown("**Entry points**: over he came in")
        eo = entry_over.value_counts().sort_index().rename_axis("over").reset_index(name="innings")
        st.altair_chart(alt.Chart(eo).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x=alt.X("over:O", title="Over"), y=alt.Y("innings:Q"), tooltip=["over", "innings"]), width="stretch")
    with e:
        st.markdown("**Impact trajectory**: impact after n balls")
        t = p[p.ball_no <= 60].groupby("ball_no").impact.agg(["mean", "size"])
        t = t[t["size"] >= 10].assign(cum=lambda x: x["mean"].cumsum()).reset_index()
        st.altair_chart(alt.Chart(t).mark_area(line={"color": BLUE, "strokeWidth": 2}, color=BLUE, opacity=.18).encode(
            x=alt.X("ball_no:Q", title="Balls faced"), y=alt.Y("cum:Q", title="Cumulative impact"),
            tooltip=["ball_no", alt.Tooltip("cum:Q", format="+.2f"), alt.Tooltip("size:Q", title="innings")]),
            width="stretch")

# ---------------------------------------------------------------- lines and lengths
with tab_ll:
    tagged = me.dropna(subset=["length", "line"])
    with_len = me.dropna(subset=["length"])
    if len(tagged) < 0.3 * len(with_len):  # line mostly not recorded (T20 Blast): fall back to length only
        tagged = with_len.assign(line="All lines")
        st.caption(f"Line is recorded for only {me.line.notna().mean():.0%} of these balls, so the pitch map shows "
                   f"length only ({len(with_len):,} of {len(me):,} balls).")
    else:
        st.caption(f"{len(tagged):,} of {len(me):,} balls in view have both line and length recorded in the commentary.")
    if len(tagged):
        has_ctrl = tagged.ctrl.notna().mean() >= 0.5
        metric = st.radio("Colour by", ["Strike rate", "RAA per ball"] + (["Control %"] if has_ctrl else []), horizontal=True)
        g = tagged.groupby(["length", "line"], observed=True).agg(balls=("bat_runs", "size"), runs=("bat_runs", "sum"),
                                                                 ctrl=("ctrl", "mean"), raa=("raa", "mean")).reset_index()
        g = g[g.balls >= 5]
        g["Strike rate"], g["Control %"], g["RAA per ball"] = 100 * g.runs / g.balls, 100 * g.ctrl, g.raa
        mid = {"Strike rate": float(100 * tagged.bat_runs.mean()), "RAA per ball": 0.0,
               "Control %": float(100 * tagged.ctrl.mean()) if has_ctrl else 0.0}[metric]
        a, b = st.columns([1.25, 1])
        with a:
            st.markdown("**Pitch map**: where the ball pitched, seen from the bowler's end")
            pitch_map(g.drop(columns=["ctrl", "raa"]), metric, ".2f" if metric == "RAA per ball" else ".0f", mid, left_handed=lhb)
            st.caption("Red = good for the batter, blue = good for the bowler, grey = his average. Bands sit at the usual "
                       "lengths and lines; commentary has no exact pitch position. Cells with fewer than 5 balls are hidden.")
        with b:
            st.markdown("**By length**")
            lt = me.dropna(subset=["length"]).groupby("length", observed=True).agg(
                n=("bat_runs", "size"), runs=("bat_runs", "sum"), raa=("raa", "mean"), outs=("out", "sum"))
            items = []
            for l in LENGTHS:
                if l in lt.index and lt.loc[l, "n"] > 0:
                    r = lt.loc[l]
                    where = "doesn't pitch" if l == "Full toss" else ("10 m+" if l == "Short" else f"{LEN_M[l][0]}–{LEN_M[l][1]} m")
                    items.append((f"{l} · {where}", f"{100 * r.runs / r.n:.0f} SR",
                                  f"{int(r.n):,} balls · {int(r.outs)} out · RAA {r.raa:+.2f}/ball", None, None))
            tiles(items, cols=1)
    if me.length.notna().any():
        st.markdown("**What happens by length**: share of balls ending in a dismissal, a dot, 1–3 runs, a four or a six")
        outcome_bars(me.dropna(subset=["length"]), "length", [l for l in LENGTHS if l in set(me.length.dropna())])
    st.markdown("**By length**")
    st.dataframe(zone_table(me, "length", LENGTHS), width="stretch", column_config=NUM)
    st.markdown("**By line**")
    st.dataframe(zone_table(me, "line", LINES), width="stretch", column_config=NUM)

# ---------------------------------------------------------------- shot areas (BatLens-style layout, our data)
def shot_quality(field_balls, x):
    """Intent: the strike rate an average batter scores on the shots he chose (selection).
    Efficacy: his runs / the average batter's on the same shots. Control index: same ratio for control.
    Baseline: every batter under the current filters, by shot and phase."""
    base = field_balls.dropna(subset=["shot"])
    ref = base.groupby(["shot", "phase"], observed=True).agg(e_runs=("bat_runs", "mean"), e_ctrl=("ctrl", "mean"))
    m = x.dropna(subset=["shot"]).join(ref, on=["shot", "phase"])
    rows = []
    for name, g in list(m.groupby("phase", observed=True)) + [("All", m)]:
        if len(g) < 10:
            continue
        c = g.dropna(subset=["ctrl", "e_ctrl"])
        rows.append({"Phase": PHASE_LBL.get(name, name), "Intent (SR)": 100 * g.e_runs.mean(),
                     "Efficacy": g.bat_runs.sum() / g.e_runs.sum() if g.e_runs.sum() else np.nan,
                     "Control index": c.ctrl.mean() / c.e_ctrl.mean() if len(c) >= 0.5 * len(g) and c.e_ctrl.mean() else np.nan,
                     "Balls": len(g)})
    t = pd.DataFrame(rows)
    order = [PHASE_LBL[p] for p in PHASE_LBL] + ["All"]
    return t.set_index("Phase").reindex([o for o in order if o in set(t.Phase)]) if len(t) else t


with tab_s:
    shots = sorted(me.shot.dropna().unique())
    pick = st.selectbox("Shot type", ["All shots"] + shots, key="shot_pick")
    sv = me if pick == "All shots" else me[me.shot == pick]
    has_xy = sv.ang.notna().mean() >= 0.5
    st.caption(f"{len(sv):,} balls shown. " + ("Wagon wheel and catch map use Cricket Australia's recorded shot end "
               "points." if has_xy else "This view is mostly BCCI commentary, which names the fielding position but "
               "has no shot coordinates, so the wagon wheel and catch map need CA-recorded matches (BBL, T20 Blast, "
               "CPL, most non-India T20Is)."))
    if has_xy:
        a, b = st.columns(2)
        with a:
            st.markdown("**Wagon wheel**: every scoring shot")
            n = wagon(sv)
            st.caption(f"{n:,} scoring shots. Seen from the bowler's end, keeper at the top; off side on the {'right' if lhb else 'left'}.")
        with b:
            st.markdown("**Catch map**: where he has been caught")
            n = catch_map(sv)
            st.caption(f"{n} catches with a recorded position.")
    z = sv.dropna(subset=["zone"])
    if len(z):
        a, b = st.columns([1.15, 1])
        with a:
            st.markdown("**Shot zones**: share of runs by 45° sector, with strike rate and balls")
            g = wheel(z, lhb)
            st.caption(f"Seen from the bowler's end, keeper at the top, off side on the {'right' if lhb else 'left'}. "
                       "Wedge area is proportional to the share of runs.")
        with b:
            st.markdown("**By shot**: ranked by balls faced")
            sh = me.dropna(subset=["shot"])
            t = zone_table(sh, "shot")
            if sh.aerial.notna().mean() >= 0.5:  # CA data only
                t.insert(0, "In the air %", 100 * sh.groupby("shot", observed=True).aerial.mean())
            cols = [c for c in ["Control %", "In the air %", "SR", "Balls/dis", "Balls", "% of balls"] if c in t.columns]
            st.dataframe(t[cols], width="stretch", height=380, column_config=NUM)
    sq = shot_quality(d.loc[mf, ["shot", "phase", "bat_runs", "ctrl"]], me)
    if len(sq):
        sq = sq.dropna(axis=1, how="all")  # control index only where control is recorded
        st.markdown("**Shot quality**: how his shot selection (intent) and execution (efficacy, control) compare with "
                    "the average batter on the same shots")
        st.dataframe(sq, width="stretch", column_config={
            "Intent (SR)": st.column_config.NumberColumn(format="%.1f", help="Strike rate an average batter scores on the shots he chose"),
            "Efficacy": st.column_config.NumberColumn(format="%.2f×", help="His runs ÷ the average batter's on the same shots (1.00 = average)"),
            "Control index": st.column_config.NumberColumn(format="%.2f×", help="His control ÷ the average batter's on the same shots (CA data only)"),
            "Balls": st.column_config.NumberColumn(format="%d")})
        st.caption("Baseline: every batter under the current filters, by shot and phase. Efficacy above 1.00 means he "
                   "scores faster than an average batter playing the same shots.")

# ---------------------------------------------------------------- deliveries, risk and dismissals
with tab_sh:
    sh = me.dropna(subset=["shot"])
    if len(sh):
        t = zone_table(sh, "shot")
        pts = t.reset_index().dropna(subset=["Balls/dis"])
        pts = pts[pts.Balls >= 10]
        if len(pts):
            st.markdown("**Risk against reward by shot**")
            st.altair_chart(alt.Chart(pts).mark_circle(opacity=.8, color=BLUE).encode(
                x=alt.X("SR:Q", title="Strike rate", scale=alt.Scale(padding=40)),
                y=alt.Y("Balls/dis:Q", title="Balls per dismissal (higher = safer)", scale=alt.Scale(padding=16)),
                size=alt.Size("Balls:Q", legend=None),
                tooltip=["Shot", "Balls", alt.Tooltip("SR:Q", format=".0f"), alt.Tooltip("Balls/dis:Q", format=".0f"),
                         alt.Tooltip("RAA/ball:Q", format="+.3f")])
                            + alt.Chart(pts).mark_text(dy=-12, color="#334155", fontSize=11).encode(
                                x="SR:Q", y="Balls/dis:Q", text="Shot:N"), width="stretch")
            st.caption("Right is faster scoring, up is safer. Shots with 10+ balls and at least one dismissal.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Against each delivery type**")
        v = me.dropna(subset=["variation"])
        if len(v):
            st.dataframe(zone_table(v, "variation")[["SR", "Balls/dis", "RAA/ball", "Balls"]], width="stretch", column_config=NUM)
        ft = me.dropna(subset=["foot"]).groupby("foot", observed=True).agg(
            Balls=("bat_runs", "size"), runs=("bat_runs", "sum"), ctrl=("ctrl", "mean"))
        if len(ft):
            ft["SR"], ft["Control %"] = 100 * ft.runs / ft.Balls, 100 * ft.ctrl
            st.markdown("**By footwork**")
            st.dataframe(ft[["SR"] + (["Control %"] if ft.ctrl.notna().any() else []) + ["Balls"]].rename_axis("Footwork"),
                         width="stretch", column_config=NUM)
    with b:
        st.markdown("**How he gets out**")
        dis = me[me.out == 1].dismissal.value_counts().rename_axis("How").reset_index(name="Dismissals")
        dis = dis[dis.Dismissals > 0]
        if len(dis):
            st.altair_chart(alt.Chart(dis).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                y=alt.Y("How:N", sort="-x", title=None), x="Dismissals:Q", tooltip=["How", "Dismissals"]), width="stretch")
        st.caption(f"{int(me.out.sum() - dis.Dismissals.sum())} dismissals without a recorded type.")
    if LOCAL_MODE:
        outs_df = me[(me.out == 1) & me.dismissal.notna()]
        if len(outs_df):
            x1, x2 = st.columns(2)
            with x1:
                st.markdown("**Dismissal mode: Pace vs Spin**")
                dk = pd.crosstab(outs_df["dismissal"], outs_df["kind"])
                st.dataframe(dk, width="stretch")
            with x2:
                st.markdown("**Dismissal mode by Length**")
                dl = pd.crosstab(outs_df["length"].astype(object).fillna("Unknown"), outs_df["dismissal"].astype(object))
                st.dataframe(dl, width="stretch")

if LOCAL_MODE:
    with tab_fld:
        st.caption("Select one phase for an illustrative field. Catch dots show sectors only.")
        fld_html = build_dynamic_field_html(bat, me, hand.iloc[0] if len(hand) else "Right")
        st.iframe(fld_html, height=760)
        from html import escape
        dossier_html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{escape(bat)} — Batter Dossier</title>
<style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:760px;margin:24px auto;padding:0 16px;color:#111827}}
h1{{margin:0 0 4px}} .sub{{color:#4b5563;font-size:13px;margin-bottom:14px}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:16px}}
.k{{border:1px solid #e5e7eb;border-radius:8px;padding:8px 10px}} .k b{{display:block;font-size:18px}} .k span{{font-size:11px;color:#6b7280}}
</style></head><body>
<h1>{escape(bat)} — Scouting Dossier</h1>
<div class="sub">{escape(' · '.join(chosen))} · {len(me):,} balls</div>
<div class="kpi">
<div class="k"><span>Runs / Balls</span><b>{_r:,} ({_b:,})</b></div>
<div class="k"><span>Strike Rate / NB SR</span><b>{100*_r/_b:.1f} / {fmt(_nbsr,1)}</b></div>
<div class="k"><span>RAA / 100 balls</span><b>{100*float(me.raa.sum())/_b:+.1f}</b></div>
<div class="k"><span>WPA / 100 balls</span><b>{100*float(me.wpa.sum())/_b:+.2f}</b></div>
</div>
{fld_html}
</body></html>"""
        st.download_button(
            "Download 1-page batter dossier (HTML)",
            data=dossier_html,
            file_name=f"batter_dossier_{bat.lower().replace(' ', '_')}.html",
            mime="text/html",
        )

    with tab_log:
        dates = local_match_dates()
        me_m = attach_bowling_team(me[["match_id", "innings", "league", "venue", "batting_team", "bat_runs", "out", "raa", "wpa"]].copy())
        me_m["venue_n"] = norm_venue_series(me_m["venue"])
        me_m["opp_n"] = norm_team_series(me_m["bowling_team"].fillna("–"))
        me_m["bat_runs"] = me_m["bat_runs"].astype("int64")
        g_log = me_m.groupby(["match_id", "innings"], observed=True).agg(
            League=("league", "first"), Opponent=("opp_n", "first"), Venue=("venue_n", "first"),
            Balls=("bat_runs", "size"), Runs=("bat_runs", "sum"), Outs=("out", "sum"),
            RAA=("raa", "sum"), WPA=("wpa", "sum"), WP_balls=("wpa","count"),
        ).reset_index()
        if full_innings:
            # Keep a zero-ball run-out visible, with undefined strike rate.
            missed = victim_rows[~victim_rows.match_id.isin(g_log.match_id)]
            if not missed.empty:
                extras = attach_bowling_team(d.loc[missed.index,["match_id","innings","league","venue","batting_team"]])
                extra = extras[["match_id","innings"]].assign(League=extras.league,
                    Opponent=norm_team_series(extras.bowling_team.fillna("–")), Venue=norm_venue_series(extras.venue),
                    Balls=0,Runs=0,Outs=1,RAA=0.0,WPA=d.loc[missed.index,"unfaced_wpa"])
                g_log = pd.concat([g_log,extra],ignore_index=True)
            g_log["Outs"] = g_log.match_id.isin(victim_rows.match_id).astype(int)
        g_log["Date"] = g_log["match_id"].astype(str).map(dates).fillna("")
        g_log["SR"] = 100.0 * g_log["Runs"] / g_log["Balls"].replace(0,np.nan)
        g_log = g_log.sort_values(["Date", "match_id"], ascending=[False, False]).reset_index(drop=True)
        n_inns = len(g_log)
        pos_wpa = 100.0 * (g_log["WPA"].dropna() > 0).mean() if n_inns else np.nan
        b15 = g_log[g_log["Balls"] >= 15]
        fast15 = 100.0 * (b15["SR"] >= 150).mean() if len(b15) else np.nan
        tiles([
            ("Innings in view", f"{n_inns:,}", "", None, None),
            ("+WPA innings %", fmt(pos_wpa, 1) + "%" if pd.notna(pos_wpa) else "–", "positive win-prob impact", None, None),
            ("150+ SR knocks %", fmt(fast15, 1) + "%" if pd.notna(fast15) else "–", f"of {len(b15)} innings with 15+ balls", None, None),
            ("30+ run knocks", f"{int((g_log['Runs'] >= 30).sum())}", f"{int((g_log['Runs'] >= 50).sum())} scores of 50+", None, None),
        ], min_w=160)
        if n_inns:
            st.markdown("**Recent 15 innings WPA**")
            r15 = g_log.head(15).copy()
            r15["Label"] = r15["Date"].str.slice(2) + " " + r15["Opponent"].astype(str).str.slice(0, 12)
            st.altair_chart(
                alt.Chart(r15).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("Label:N", sort=r15["Label"].tolist()[::-1], title=None),
                    y=alt.Y("WPA:Q", title="WPA"),
                    color=alt.condition(alt.datum.WPA > 0, alt.value("#0ca30c"), alt.value("#d03b3b")),
                    tooltip=["Date", "League", "Opponent", "Venue", "Runs", "Balls", alt.Tooltip("SR:Q", format=".1f"), alt.Tooltip("WPA:Q", format="+.3f")],
                ).properties(height=240),
                width="stretch",
            )
        N_L = st.column_config.NumberColumn
        st.dataframe(
            g_log[["Date", "League", "Opponent", "Venue", "Balls", "Runs", "Outs", "SR", "RAA", "WPA"]],
            hide_index=True, width="stretch", height=380,
            column_config={"SR": N_L(format="%.1f"), "RAA": N_L(format="%+.1f"), "WPA": N_L(format="%+.3f")},
        )

    with tab_bp:
        st.caption("Player & coach self-scouting splits over the current filters.")
        # 1st vs 2nd innings split
        def _split_tbl(df_in, grp_col, label_map=None):
            g = df_in.groupby(grp_col, observed=True).agg(
                Balls=("bat_runs", "size"), Runs=("bat_runs", lambda s: int(s.sum())),
                Outs=("out", "sum"), Dots=("bat_runs", lambda s: int((s == 0).sum())),
                Fours=("bat_runs", lambda s: int((s == 4).sum())),
                Sixes=("bat_runs", lambda s: int((s == 6).sum())),
                RAA=("raa", "sum"), WPA=("wpa", "sum"), WP_balls=("wpa","count"),
            )
            g = g[g.Balls > 0].copy()
            g["SR"] = 100.0 * g.Runs / g.Balls
            g["NB SR"] = non_boundary_sr(g.Runs, g.Balls, g.Fours, g.Sixes)
            g["Dot %"] = 100.0 * g.Dots / g.Balls
            g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Balls
            g["Balls/dis"] = g.Balls / g.Outs.replace(0, np.nan)
            g["RAA/100"] = 100.0 * g.RAA / g.Balls
            g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
            if label_map:
                g.index = g.index.map(lambda k: label_map.get(k, k))
            return g[["Balls", "Runs", "Outs", "SR", "NB SR", "Dot %", "Bnd %", "Balls/dis", "RAA/100", "WPA/100"]]

        N_BP = st.column_config.NumberColumn
        CFG_BP = {
            "SR": N_BP(format="%.1f"), "NB SR": N_BP("Non-Bnd SR", format="%.1f"),
            "Dot %": N_BP(format="%.1f"), "Bnd %": N_BP(format="%.1f"),
            "Balls/dis": N_BP(format="%.1f"), "RAA/100": N_BP(format="%+.1f"), "WPA/100": N_BP(format="%+.2f"),
        }
        c_i, c_v = st.columns(2)
        with c_i:
            st.markdown("**Setting (1st) vs Chasing (2nd)**")
            st.dataframe(_split_tbl(me, "innings", {1: "1st innings (Set)", 2: "2nd innings (Chase)"}),
                         width="stretch", column_config=CFG_BP)
        with c_v:
            st.markdown("**Pace-On vs Pace-Off (Slower ball / Cutter)**")
            pace_sub = me[me.kind == "pace"].copy()
            if len(pace_sub):
                pace_sub["pace_speed"] = np.where(pace_sub.variation.isin(["Slower ball", "Cutter"]), "Pace-off (Slower/Cutter)", "Pace-on / other")
                st.dataframe(_split_tbl(pace_sub, "pace_speed"), width="stretch", column_config=CFG_BP)
            else:
                st.caption("No pace balls in current view.")

        st.markdown("**Innings tempo by ball bucket**")
        me_b = me.assign(tempo=pd.cut(me.ball_no, [0, 5, 15, 30, 999], labels=["Balls 1–5", "Balls 6–15", "Balls 16–30", "Balls 31+"]))
        st.dataframe(_split_tbl(me_b.dropna(subset=["tempo"]), "tempo"), width="stretch", column_config=CFG_BP)

        ew_map = local_entry_wkts()
        if ew_map:
            ew_vals = [ew_map.get((str(m), int(i), str(bk))) for m, i, bk in zip(me.match_id, me.innings, me.batter_key)]
            me_w = me.assign(ew=ew_vals).dropna(subset=["ew"]).copy()
            if len(me_w):
                me_w["state"] = np.where(me_w.ew <= 1, "0–1 down (Platform)", np.where(me_w.ew == 2, "2 down", "3+ down (Collapse rescue)"))
                st.markdown("**Entry state (wickets down when he walked in)**")
                st.dataframe(_split_tbl(me_w, "state"), width="stretch", column_config=CFG_BP)

    with tab_h2h:
        st.caption("Dismissals include off-strike run-outs allocated to the last ball faced for batting totals. Minimum 12 balls shown. Pairs below 18 balls are flagged as small sample; always cross-check with the bowler's style baseline.")
        h = me.groupby("bowler", observed=True).agg(
            Style=("style", lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "–"),
            Balls=("bat_runs", "size"), Runs=("bat_runs", lambda s: int(s.sum())),
            Outs=("out", "sum"), Dots=("bat_runs", lambda s: int((s == 0).sum())),
            Fours=("bat_runs", lambda s: int((s == 4).sum())),
            Sixes=("bat_runs", lambda s: int((s == 6).sum())),
            RAA=("raa", "sum"),
        )
        h["SR"] = 100.0 * h.Runs / h.Balls
        h["Dot %"] = 100.0 * h.Dots / h.Balls
        h["Bnd %"] = 100.0 * (h.Fours + h.Sixes) / h.Balls
        h["RAA/100"] = 100.0 * h.RAA / h.Balls
        h["Sample"] = np.where(h.Balls >= 18, "18+ balls", "Small (12–17)")
        h_show = h[h.Balls >= 12].sort_values(["Balls", "RAA/100"], ascending=[False, True]).reset_index().rename(columns={"bowler": "Bowler"})
        N_H = st.column_config.NumberColumn
        st.dataframe(
            h_show[["Bowler", "Style", "Sample", "Balls", "Runs", "Outs", "SR", "Dot %", "Bnd %", "RAA/100"]],
            hide_index=True, width="stretch", height=360,
            column_config={"SR": N_H(format="%.1f"), "Dot %": N_H(format="%.1f"), "Bnd %": N_H(format="%.1f"), "RAA/100": N_H(format="%+.1f")},
        )
        if len(h):
            pick_bo = st.selectbox("Check specific bowler (with style fallback)", sorted(h.index.tolist()))
            r_bo = h.loc[pick_bo]
            st_base = me[me["style"] == r_bo.Style]
            st_r100 = 100.0 * float(st_base.raa.sum()) / len(st_base) if len(st_base) else np.nan
            tiles([
                (f"vs {pick_bo}", f"{int(r_bo.Balls)} balls", f"{int(r_bo.Runs)} runs · {int(r_bo.Outs)} outs · SR {r_bo.SR:.1f}", None, None),
                ("H2H RAA/100", f"{r_bo['RAA/100']:+.1f}", "18+ balls" if r_bo.Balls >= 18 else "Tiny sample — use style baseline", signed(r_bo["RAA/100"]), None),
                (f"Baseline vs {r_bo.Style}", f"{st_r100:+.1f}" if pd.notna(st_r100) else "–", f"{len(st_base):,} balls vs {r_bo.Style}", signed(st_r100) if pd.notna(st_r100) else None, None),
            ], min_w=190)

st.caption("Line, length, footwork, shot, delivery type and shot area are read from the ball-by-ball commentary "
           ", so coverage varies: IPL 2012 onward and "
           "the CA leagues are near complete, SMAT has almost none, IPL 2008–11 (Cricsheet) has none. Control %, "
           "over/round the wicket, 'in the air', the wagon wheel and the catch map come only from Cricket Australia's records. Speed, swing angle, "
           "bowling arm and exact pitch position are not in public commentary.")
st.page_link("views/glossary.py", label="Plain-English Metrics guide & good-number benchmarks", icon=":material/menu_book:")
footer()
