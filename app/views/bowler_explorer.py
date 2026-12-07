import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (balls, footer, tiles, rank_tiles, pitch_map, LEN_M, wheel, wagon, catch_map, outcome_bars, header, signed, PACE_SPIN, BLUE, LENGTHS, LINES, VARIATIONS,
                 EXPLORER_PHASES as PHASE_LBL)

DEF = {
    "RAA": "Runs saved against an average bowler in the same game states (over, wickets, ground par). Positive is good.",
    "WAA": "Wickets taken above what an average bowler would expect in the same states.",
    "Impact": "Runs prevented given the game state, counting the value of the wickets he took.",
    "WPA": "Win probability added for his side: how much his bowling moved the batting team's chance of winning down.",
}
FS_HELP = ("Share of balls where the batter played a false shot: edged, beaten, mistimed or hit on the pad. Recorded "
           "ball by ball only in Cricket Australia's data (T20 Blast, some T20Is); shows – elsewhere.")
MIN_FIELD = 60

header("Bowler explorer", "Any bowler, any filter: where he lands it, what he mixes in, how he takes wickets, and "
       "what that is worth in the match situation. Filters are in the sidebar; press Apply.", eyebrow="Explorers")
d = balls()
if d is None:
    st.info("This page needs the ball-by-ball table. Build it with `python metrics/ball_tags.py`, then reload.")
    st.stop()

# ---------------------------------------------------------------- filters
vol = d.groupby("bowler", observed=True).size()
names = sorted(vol[vol >= 300].index)
with st.sidebar.form("bowl_filters"):
    bow = st.selectbox("Bowler", names, index=names.index("Jasprit Bumrah") if "Jasprit Bumrah" in names else 0)
    lg = st.multiselect("League", sorted(d.league.cat.categories), placeholder="All leagues")
    y0, y1 = int(d.year.min()), int(d.year.max())
    yrs = st.slider("Years", y0, y1, (y0, y1))
    hand = st.pills("Batter", ["Right", "Left"], selection_mode="multi", default=["Right", "Left"],
                    format_func=lambda h: f"{h}-hander")
    var = st.pills("Delivery", VARIATIONS, selection_mode="multi", help="Variation named in the commentary")
    length = st.pills("Length", LENGTHS, selection_mode="multi")
    line = st.pills("Line", LINES, selection_mode="multi")
    side = st.pills("Over / round the wicket", ["Over", "Round"], selection_mode="multi",
                    help="Recorded by Cricket Australia, not in BCCI commentary")
    inns = st.pills("Innings", [1, 2], selection_mode="multi", default=[1, 2], format_func=lambda i: ("1st", "2nd")[i - 1])
    phase = st.pills("Phase", list(PHASE_LBL), selection_mode="multi", default=list(PHASE_LBL))
    venue = st.multiselect("Venue", sorted(d.venue.dropna().cat.categories), placeholder="Any venue")
    st.form_submit_button("Apply filters", type="primary", width="stretch")

# Filters are masks over the shared table: copying all 1.2M rows per run is what ran the hosted app out of memory.
# Only the bowler's own rows (me, p) and narrow column slices for the field-wide comparisons are materialised.
mb = d.year.between(*yrs) & (d.league.isin(lg) if lg else True)  # super overs are dropped at load
mf = mb & d.innings.isin(inns or [1, 2]) & d.phase.isin(phase or list(PHASE_LBL))
if hand and len(hand) < 2:
    mf &= d.bat_hand.isin(hand)
for col, sel in (("variation", var), ("length", length), ("line", line), ("side", side), ("venue", venue)):
    if sel:
        mf &= d[col].isin(sel)
me = d[mf & (d.bowler == bow)]
if me.empty:
    st.warning(f"No balls for {bow} with these filters.")
    st.stop()
nw = me[me.wide == 0]  # metric rows: the season tables count balls without wides


def summary(x):
    legal, runs, w = int(x.legal.sum()), int(x.conceded.sum()), int(x.bowler_wkt.sum())
    lb = x[x.legal == 1]
    c = x.ctrl.dropna()
    c = c if len(c) >= 0.5 * len(x) else c.iloc[:0]
    return {"Overs": f"{legal // 6}.{legal % 6}", "Runs": runs, "Wickets": w, "Economy": 6 * runs / legal if legal else np.nan,
            "Average": runs / w if w else np.nan, "Strike rate": legal / w if w else np.nan,
            "Dot %": 100 * (lb.conceded == 0).mean() if len(lb) else np.nan,
            "Boundary %": 100 * lb.bat_runs.isin([4, 6]).mean() if len(lb) else np.nan,
            "Wides": int(x.wide.sum()), "False shot %": 100 * (1 - c.mean()) if len(c) else np.nan}


fmt = lambda v, p=1: v if isinstance(v, str) else "–" if pd.isna(v) else \
    f"{v:,.{p}f}" if isinstance(v, (float, np.floating)) else f"{v:,}"
pos = signed
kind = me.kind.dropna().mode()
style = me["style"].dropna().mode()
chosen = [", ".join(lg) or "All leagues", f"{yrs[0]}–{yrs[1]}"] + [", ".join(map(str, s)) for s in
                                                                    (var, length, line, side) if s]
if hand and len(hand) < 2:
    chosen.append(f"vs {hand[0].lower()}-handers")
st.markdown(f"**{bow}** · {style.iloc[0] if len(style) else ''} · {' · '.join(chosen)} · **{len(me):,} balls in view**")

nd = {"Runs": 0, "Wickets": 0, "Wides": 0, "Economy": 2, "Average": 1, "Strike rate": 1}
tiles([(k, fmt(v, nd.get(k, 1)), "", None, FS_HELP if k == "False shot %" else None)
       for k, v in summary(me).items()], min_w=130, cols=5)
tiles([(f"{k} per ball", f"{nw[c].sum() / max(len(nw), 1):+.3f}", f"{nw[c].sum():+.1f} total · {len(nw):,} balls",
        pos(nw[c].sum()), DEF[k]) for k, c in [("RAA", "b_raa"), ("WAA", "b_waa"), ("Impact", "b_impact"), ("WPA", "b_wpa")]],
      min_w=170)

fw = d.loc[mf & (d.wide == 0), ["bowler", "b_raa", "b_waa", "b_impact", "b_wpa"]]  # only what the rankings need
agg = fw.groupby("bowler", observed=True).agg(n=("b_raa", "size"), raa=("b_raa", "mean"), waa=("b_waa", "mean"),
                                              impact=("b_impact", "mean"), wpa=("b_wpa", "mean"))
field = agg[agg.n >= MIN_FIELD]
if bow in field.index:
    with st.container(border=True):
        rank_tiles(field, bow, [("RAA", "raa"), ("WAA", "waa"), ("Impact", "impact"), ("WPA", "wpa")],
                   f"bowlers with {MIN_FIELD}+ balls")
else:
    st.caption(f"Rankings need {MIN_FIELD}+ balls under these filters.")


def bowl_table(x, col, order=None):
    x = x.assign(dot=((x.legal == 1) & (x.conceded == 0)).astype(int), raa_nw=x.b_raa.where(x.wide == 0))
    g = x.groupby(col, observed=True)
    t = pd.DataFrame({"Balls": g.size(), "Runs": g.conceded.sum(), "Wkts": g.bowler_wkt.sum(), "legal": g.legal.sum(),
                      "dots": g.dot.sum(), "RAA saved/ball": g.raa_nw.mean()})
    t = (t.reindex(order) if order else t.sort_values("Balls", ascending=False)).dropna(subset=["Balls"])
    t = t[t.Balls > 0]
    t["% of balls"] = 100 * t.Balls / t.Balls.sum()
    t["Economy"] = 6 * t.Runs / t.legal.replace(0, np.nan)
    t["Dot %"] = 100 * t.dots / t.legal.replace(0, np.nan)
    t["Balls/wkt"] = t.legal / t.Wkts.replace(0, np.nan)
    return t[["% of balls", "Economy", "Dot %", "Wkts", "Balls/wkt", "RAA saved/ball", "Balls"]].rename_axis(
        {"bat_hand": "Batter", "phase": "Phase"}.get(col, col.capitalize()))


NUM = {c: st.column_config.NumberColumn(format="%.1f") for c in ["% of balls", "Dot %", "Balls/wkt"]}
NUM["Economy"] = st.column_config.NumberColumn(format="%.2f")
NUM["RAA saved/ball"] = st.column_config.NumberColumn(format="%+.3f")

tab_p, tab_ll, tab_s, tab_v = st.tabs(["Profile", "Lines and lengths", "Shot areas", "Variations and wickets"])

# ---------------------------------------------------------------- profile (league and year filters only)
with tab_p:
    p = d[mb & (d.bowler == bow)]
    pn = p[p.wide == 0]
    st.caption("Uses only the league and year filters, so it describes the bowler as a whole.")
    matches = p.groupby(["match_id", "innings"], observed=True).ngroups
    over = p.balls_before // 6 + 1
    tiles([("RAA saved per ball", f"{pn.b_raa.mean():+.3f}", f"{pn.b_raa.sum():+.1f} total · {len(pn):,} balls",
            pos(pn.b_raa.mean()), DEF["RAA"]),
           ("Economy", f"{6 * p.conceded.sum() / max(p.legal.sum(), 1):.2f}", f"{int(p.bowler_wkt.sum())} wickets", None, None),
           ("Overs per match", f"{p.legal.sum() / 6 / max(matches, 1):.1f}", f"{matches} innings", None, None),
           ("Usual first over", f"{p.groupby(['match_id', 'innings'], observed=True).balls_before.min().median() // 6 + 1:.0f}",
            "median", None, None)], min_w=150)

    a, b = st.columns(2)
    with a:
        st.markdown("**When he bowls**: share of his balls by over")
        u = (100 * over.value_counts(normalize=True)).sort_index().rename_axis("over").reset_index(name="pct")
        st.altair_chart(alt.Chart(u).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x=alt.X("over:O", title="Over"), y=alt.Y("pct:Q", title="% of balls"),
            tooltip=["over", alt.Tooltip("pct:Q", format=".1f")]), width="stretch")
    with b:
        st.markdown("**Economy by over** (overs with 30+ balls)")
        e = p.assign(over=over).groupby("over").agg(runs=("conceded", "sum"), legal=("legal", "sum"))
        e = e[e.legal >= 30].assign(econ=lambda x: 6 * x.runs / x.legal).reset_index()
        st.altair_chart(alt.Chart(e).mark_line(point=True, color=BLUE).encode(
            x=alt.X("over:O", title="Over"), y=alt.Y("econ:Q", title="Economy", scale=alt.Scale(zero=False)),
            tooltip=["over", alt.Tooltip("econ:Q", format=".2f"), "legal"]), width="stretch")

    bo = p.assign(ball=p.balls_before % 6 + 1).groupby("ball").agg(
        runs=("conceded", "sum"), legal=("legal", "sum"), wk=("bowler_wkt", "sum"),
        dots=("conceded", lambda r: int((r == 0).sum())))
    if len(bo):
        st.markdown("**Ball of the over**: does he start or finish overs better?")
        tiles([(f"Ball {int(b)}", f"{6 * r.runs / max(r.legal, 1):.2f}", f"econ · {int(r.wk)} wkts · {100 * r.dots / max(r.legal, 1):.0f}% dots",
                None, None) for b, r in bo.iterrows()], min_w=120, cols=6)
    st.markdown("**By phase**")
    ph = bowl_table(p, "phase", list(PHASE_LBL))
    ph.index = ph.index.map(PHASE_LBL).rename("Phase")
    st.dataframe(ph, width="stretch", column_config=NUM)
    st.markdown("**Against right- and left-handers**")
    st.dataframe(bowl_table(p.dropna(subset=["bat_hand"]), "bat_hand").rename(index=lambda h: f"{h}-handers"),
                 width="stretch", column_config=NUM)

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
        metric = st.radio("Colour by", ["% of his balls", "Economy", "Wicket %", "RAA saved per ball"], horizontal=True)
        g = tagged.groupby(["length", "line"], observed=True).agg(balls=("conceded", "size"), runs=("conceded", "sum"),
                                                                 legal=("legal", "sum"), wkts=("bowler_wkt", "sum"),
                                                                 raa=("b_raa", "mean")).reset_index()
        g["% of his balls"] = 100 * g.balls / g.balls.sum()
        g["Economy"] = 6 * g.runs / g.legal.replace(0, np.nan)
        g["Wicket %"] = 100 * g.wkts / g.legal.replace(0, np.nan)
        g["RAA saved per ball"] = g.raa
        if metric != "% of his balls":
            g = g[g.balls >= 5]
        cells = g.drop(columns=["runs", "legal", "raa"])
        left = bool(hand) and list(hand) == ["Left"]
        a, b = st.columns([1.25, 1])
        with a:
            st.markdown(f"**Pitch map**: where he lands it, seen from his end ({'left' if left else 'right'}-hander's view)")
            if metric == "% of his balls":
                pitch_map(cells, metric, ".1f", None, sequential=True, left_handed=left)
                st.caption("Darker means fewer of his deliveries, brighter means more.")
            else:
                mid = {"Economy": float(6 * tagged.conceded.sum() / max(tagged.legal.sum(), 1)), "Wicket %": float(
                    100 * tagged.bowler_wkt.sum() / max(tagged.legal.sum(), 1)), "RAA saved per ball": 0.0}[metric]
                pitch_map(cells, metric, ".2f" if metric != "Wicket %" else ".1f", mid, good_high=(metric == "Economy"),
                          left_handed=left)
                st.caption("Blue = good for the bowler, red = good for the batter, grey = his average. Cells with fewer "
                           "than 5 balls are hidden.")
            st.caption("Bands sit at the usual lengths and lines; commentary has no exact pitch position. Lines are "
                       "relative to the batter, so 'outside off' is always the batter's off side.")
        with b:
            st.markdown("**By length**")
            lt = me.dropna(subset=["length"]).groupby("length", observed=True).agg(
                n=("conceded", "size"), runs=("conceded", "sum"), legal=("legal", "sum"), wk=("bowler_wkt", "sum"))
            tot = lt.n.sum()
            items = []
            for l in LENGTHS:
                if l in lt.index and lt.loc[l, "n"] > 0:
                    r = lt.loc[l]
                    where = "doesn't pitch" if l == "Full toss" else ("10 m+" if l == "Short" else f"{LEN_M[l][0]}–{LEN_M[l][1]} m")
                    econ = 6 * r.runs / r.legal if r.legal else float("nan")
                    items.append((f"{l} · {where}", f"{100 * r.n / tot:.1f}%",
                                  f"economy {econ:.2f} · {int(r.wk)} wkts · {int(r.n):,} balls", None, None))
            tiles(items, cols=1)
    nwb = me[me.wide == 0].dropna(subset=["length"])
    if len(nwb):
        st.markdown("**What happens by length**: share of balls ending in a wicket, a dot, 1–3 runs, a four or a six")
        outcome_bars(nwb.assign(out=nwb.bowler_wkt), "length", [l for l in LENGTHS if l in set(nwb.length)])
    st.markdown("**By length**")
    st.dataframe(bowl_table(me, "length", LENGTHS), width="stretch", column_config=NUM)
    st.markdown("**By line**")
    st.dataframe(bowl_table(me, "line", LINES), width="stretch", column_config=NUM)

# ---------------------------------------------------------------- shot areas, from the bowler's side
def delivery_quality(field_balls, x):
    """Plan: the economy an average bowler concedes on his mix of length, line and phase (what he chose to bowl).
    Execution: that expected cost divided by what he actually conceded (above 1.00 = cheaper than average on the
    same deliveries). False-shot index: his false-shot rate over the average on the same deliveries (CA data).
    Baseline: every bowler under the current filters. Wides left out (they have no length or line)."""
    base = field_balls[field_balls.wide == 0].dropna(subset=["length", "line"])
    ref = base.groupby(["length", "line", "phase"], observed=True).agg(e_runs=("conceded", "mean"), e_ctrl=("ctrl", "mean"))
    m = x[x.wide == 0].dropna(subset=["length", "line"]).join(ref, on=["length", "line", "phase"])
    rows = []
    for name, g in list(m.groupby("phase", observed=True)) + [("All", m)]:
        if len(g) < 12:
            continue
        c = g.dropna(subset=["ctrl", "e_ctrl"])
        rows.append({"Phase": PHASE_LBL.get(name, name), "Plan (economy)": 6 * g.e_runs.mean(),
                     "Actual economy": 6 * g.conceded.mean(),
                     "Execution": g.e_runs.sum() / g.conceded.sum() if g.conceded.sum() else np.nan,
                     "False-shot index": (1 - c.ctrl.mean()) / (1 - c.e_ctrl.mean())
                     if len(c) >= 0.5 * len(g) and c.e_ctrl.mean() < 1 else np.nan,
                     "Balls": len(g)})
    t = pd.DataFrame(rows)
    order = [PHASE_LBL[k] for k in PHASE_LBL] + ["All"]
    return t.set_index("Phase").reindex([o for o in order if o in set(t.Phase)]).dropna(axis=1, how="all") if len(t) else t


with tab_s:
    c1, c2 = st.columns([1, 1.4])
    h = c1.radio("Against", ["Right", "Left"], horizontal=True, format_func=lambda x: f"{x}-handers", key="bs_hand")
    hv_all = me[(me.wide == 0) & (me.bat_hand == h)]
    shots = sorted(hv_all.shot.dropna().unique())
    pick = c2.selectbox("Shot type", ["All shots"] + shots, key="bs_shot")
    hv = hv_all if pick == "All shots" else hv_all[hv_all.shot == pick]
    has_xy = len(hv) and hv.ang.notna().mean() >= 0.5
    st.caption(f"{len(hv):,} balls to {h.lower()}-handers shown. " + (
        "Wagon wheel and catch map use Cricket Australia's recorded shot end points." if has_xy else
        "This view is mostly BCCI commentary, which names the fielding position but has no shot coordinates, so the "
        "wagon wheel and catch map need CA-recorded matches (BBL, T20 Blast, CPL, most non-India T20Is)."))
    if has_xy:
        a, b = st.columns(2)
        with a:
            st.markdown("**Wagon wheel**: every scoring shot off his bowling")
            n = wagon(hv)
            st.caption(f"{n:,} scoring shots. Seen from the bowler's end, keeper at the top; off side on the {'right' if h == 'Left' else 'left'}.")
        with b:
            st.markdown("**Catch map**: where his catches were taken")
            n = catch_map(hv)
            st.caption(f"{n} catches with a recorded position.")
    z = hv.dropna(subset=["zone"])
    if len(z) >= 20:
        a, b = st.columns([1.15, 1])
        with a:
            st.markdown("**Shot zones**: where batters score off him, by 45° sector")
            wheel(z, h == "Left")
            st.caption(f"Seen from the bowler's end, keeper at the top, off side on the {'right' if h == 'Left' else 'left'}. "
                       "Wedge area is proportional to the share of runs.")
        with b:
            st.markdown("**Shots played against him**")
            sh = hv_all.dropna(subset=["shot"])
            g = sh.groupby("shot", observed=True).agg(Balls=("bat_runs", "size"), Runs=("bat_runs", "sum"),
                                                      Wkts=("bowler_wkt", "sum"), ctrl=("ctrl", "mean"), air=("aerial", "mean"))
            g = g[g.Balls > 0].sort_values("Balls", ascending=False).rename_axis("Shot")
            g["% of balls"], g["SR"] = 100 * g.Balls / g.Balls.sum(), 100 * g.Runs / g.Balls
            g["Balls/wkt"] = g.Balls / g.Wkts.replace(0, np.nan)
            g["False shot %"], g["In the air %"] = 100 * (1 - g.ctrl), 100 * g.air
            cols = ["% of balls", "SR", "Balls/wkt"] + (["False shot %"] if sh.ctrl.notna().mean() >= 0.5 else []) + \
                   (["In the air %"] if sh.aerial.notna().mean() >= 0.5 else []) + ["Balls"]
            st.dataframe(g[cols], width="stretch", height=380, column_config={
                c: st.column_config.NumberColumn(format="%.1f") for c in cols if c != "Balls"})
    else:
        st.caption(f"Not enough balls against {h.lower()}-handers with a recorded shot area.")
    dq = delivery_quality(d.loc[mf, ["wide", "length", "line", "phase", "conceded", "ctrl"]], me)
    if len(dq):
        st.markdown("**Delivery quality**: what he chose to bowl (plan) and how well it went (execution), against the "
                    "average bowler on the same length, line and phase")
        N = st.column_config.NumberColumn
        st.dataframe(dq, width="stretch", column_config={
            "Plan (economy)": N(format="%.2f", help="Economy an average bowler concedes on his mix of length, line and phase"),
            "Actual economy": N(format="%.2f"),
            "Execution": N(format="%.2f×", help="Average bowler's runs on the same deliveries ÷ his (above 1.00 = cheaper)"),
            "False-shot index": N(format="%.2f×", help="His false-shot rate ÷ the average on the same deliveries (CA data only)"),
            "Balls": N(format="%d")})
        st.caption("Baseline: every bowler under the current filters. A low plan economy means he bowls the lengths "
                   "and lines that are hard to score from; execution above 1.00 means he concedes less than an "
                   "average bowler would with the same deliveries. Wides are left out.")

# ---------------------------------------------------------------- variations and wickets
with tab_v:
    v = me.dropna(subset=["variation"])
    st.caption(f"{len(v):,} of {len(me):,} balls in view name the delivery type.")
    if len(v):
        t = bowl_table(v, "variation")
        st.markdown("**His deliveries**")
        st.dataframe(t, width="stretch", column_config=NUM)
        pts = t.reset_index()
        if (pts.Balls >= 12).any():
            st.altair_chart(alt.Chart(pts[pts.Balls >= 12]).mark_circle(opacity=.85, color=BLUE).encode(
                x=alt.X("% of balls:Q", title="% of his balls", scale=alt.Scale(padding=30)),
                y=alt.Y("Economy:Q", scale=alt.Scale(zero=False, padding=16)), size=alt.Size("Wkts:Q", legend=None),
                tooltip=["Variation", alt.Tooltip("% of balls:Q", format=".1f"), alt.Tooltip("Economy:Q", format=".2f"),
                         "Wkts", alt.Tooltip("RAA saved/ball:Q", format="+.3f")])
                            + alt.Chart(pts[pts.Balls >= 12]).mark_text(dy=-12, color="#c3c2b7", fontSize=11).encode(
                                x="% of balls:Q", y="Economy:Q", text="Variation:N"), width="stretch")
            st.caption("How often he uses each delivery against what it costs. Bigger circle = more wickets.")
    a, b = st.columns(2)
    with a:
        st.markdown("**How he takes wickets**")
        dis = me[me.bowler_wkt == 1].dismissal.value_counts().rename_axis("How").reset_index(name="Wickets")
        dis = dis[dis.Wickets > 0]
        if len(dis):
            st.altair_chart(alt.Chart(dis).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                y=alt.Y("How:N", sort="-x", title=None), x="Wickets:Q", tooltip=["How", "Wickets"]), width="stretch")
        st.caption(f"{int(me.bowler_wkt.sum() - dis.Wickets.sum())} wickets without a recorded type.")
    with b:
        st.markdown("**Wickets by length**")
        wl = me[me.bowler_wkt == 1].length.value_counts().reindex(LENGTHS).fillna(0).rename_axis("Length").reset_index(name="Wickets")
        st.altair_chart(alt.Chart(wl).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            y=alt.Y("Length:N", sort=LENGTHS, title=None), x="Wickets:Q", tooltip=["Length", "Wickets"]), width="stretch")

st.caption("Economy, average and strike rate count legal balls; runs conceded include wides and no-balls but not byes or leg byes. RAA, WAA, "
           "Impact and WPA follow the season tables (wides left out). Line, length, delivery type, shot and shot area "
           "are read from the commentary; false shots, over/round the wicket, 'in the air', the wagon wheel and the catch map come only from Cricket "
           "Australia's records. Speed, swing angle and exact pitch position are not in public commentary.")
footer()
