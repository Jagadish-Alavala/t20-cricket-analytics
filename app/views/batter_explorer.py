import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (balls, footer, tiles, rank_tiles, pitch_map, LEN_M, wheel, wagon, catch_map, outcome_bars, header, signed, PACE_SPIN, BLUE, LENGTHS, LINES, VARIATIONS,
                 EXPLORER_PHASES as PHASE_LBL)

DEF = {
    "RAA": "Runs scored above average, given the game state (over, wickets lost, ground par).",
    "WAA": "Same as RAA, but for wickets: the value of not getting out, given the state.",
    "Impact": "Runs added given the game state (balls left, wickets lost, ground par), including the cost of losing your wicket.",
    "WPA": "Win probability added: how much this batting changed the team's chance of winning.",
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
vol = d.loc[d.wide == 0, "batter"].value_counts()  # a wide is not a ball faced
names = sorted(vol[vol >= 300].index)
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
mb = (d.wide == 0) & d.year.between(*yrs) & (d.league.isin(lg) if lg else True)  # a wide is not a ball faced
mf = mb & d.innings.isin(inns or [1, 2]) & d.phase.isin(phase or list(PHASE_LBL)) \
    & ((d.entry_ball - 1) // 6 + 1).between(*entry)
for col, sel in (("kind", kind), ("style", style), ("variation", var), ("length", length), ("line", line),
                 ("side", side), ("venue", venue)):
    if sel:
        mf &= d[col].isin(sel)
me = d[mf & (d.batter == bat)]
if me.empty:
    st.warning(f"No balls for {bat} with these filters.")
    st.stop()


def summary(x):
    b, r, o = len(x), int(x.bat_runs.sum()), int(x.out.sum())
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
st.markdown(f"**{bat}** · {(hand.iloc[0] + '-hand bat') if len(hand) else ''} · {' · '.join(chosen)} · "
            f"**{len(me):,} balls in view**")

nd = {"Runs": 0, "Balls": 0, "Dismissals": 0, "4:6 ratio": 2}
tiles([(k, fmt(v, nd.get(k, 1)), "", None, CTRL_HELP if k == "Control %" else None)
       for k, v in summary(me).items()], min_w=130, cols=5)
tiles([(f"{k} per ball", f"{me[c].sum() / len(me):+.3f}", f"{me[c].sum():+.1f} total · {len(me):,} balls",
        pos(me[c].sum()), DEF[k]) for k, c in [("RAA", "raa"), ("WAA", "waa"), ("Impact", "impact"), ("WPA", "wpa")]],
      min_w=170)

agg = d.loc[mf, ["batter", "raa", "waa", "impact", "wpa"]].groupby("batter", observed=True).agg(n=("raa", "size"), raa=("raa", "mean"), waa=("waa", "mean"),
                                             impact=("impact", "mean"), wpa=("wpa", "mean"))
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

tab_p, tab_ll, tab_s, tab_sh = st.tabs(["Profile", "Lines and lengths", "Shot areas", "Deliveries and dismissals"])

# ---------------------------------------------------------------- profile (filters except league and years)
with tab_p:
    p = d[mb & (d.batter == bat)]
    st.caption("Uses only the league and year filters, so it describes the batter as a whole.")
    first5 = p[p.ball_no <= 5].groupby("kind", observed=True).raa.mean()
    entry_over = (p.groupby(["match_id", "innings"], observed=True).entry_ball.first() - 1) // 6 + 1
    tiles([("RAA per ball", f"{p.raa.mean():+.3f}", f"{p.raa.sum():+.1f} total · {len(p):,} balls", pos(p.raa.mean()), DEF["RAA"]),
           ("First 5 balls · RAA vs pace", f"{first5.get('pace', np.nan):+.3f}", "mean per ball", signed(first5.get('pace', 0)), None),
           ("First 5 balls · RAA vs spin", f"{first5.get('spin', np.nan):+.3f}", "mean per ball", signed(first5.get('spin', 0)), None),
           ("Usual entry", f"Over {entry_over.median():.0f}", "median", None, None),
           ("Innings", f"{len(entry_over):,}", "", None, None)], min_w=150)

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

    ph = p.groupby("phase", observed=True).agg(Balls=("bat_runs", "size"), runs=("bat_runs", "sum"),
                                                raa=("raa", "mean"), impact=("impact", "mean"))
    ph = ph.reindex(list(PHASE_LBL)).dropna(how="all")
    ph.index = ph.index.map(PHASE_LBL).rename("Phase")
    ph.insert(1, "SR", 100 * ph.runs / ph.Balls)
    st.markdown("**By phase**")
    st.dataframe(ph.drop(columns="runs").rename(columns={"raa": "RAA/ball", "impact": "Impact/ball"}), width="stretch",
                 column_config={"SR": st.column_config.NumberColumn(format="%.1f"),
                                "RAA/ball": st.column_config.NumberColumn(format="%+.3f"),
                                "Impact/ball": st.column_config.NumberColumn(format="%+.3f"),
                                "Balls": st.column_config.NumberColumn(format="%d")})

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
                            + alt.Chart(pts).mark_text(dy=-12, color="#c3c2b7", fontSize=11).encode(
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

st.caption("Line, length, footwork, shot, delivery type and shot area are read from the ball-by-ball commentary "
           "(checked against Cricket Australia's own fields: 99% agreement), so coverage varies: IPL 2012 onward and "
           "the CA leagues are near complete, SMAT has almost none, IPL 2008–11 (Cricsheet) has none. Control %, "
           "over/round the wicket, 'in the air', the wagon wheel and the catch map come only from Cricket Australia's records. Speed, swing angle, "
           "bowling arm and exact pitch position are not in public commentary.")
footer()
