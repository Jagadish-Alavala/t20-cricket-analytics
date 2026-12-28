import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from lib import (DATA, balls, footer, GOOD, BAD, WARN, is_local, local_match_dates, illegal_boundary_runs, non_boundary_econ, norm_team_series, norm_venue_series, pillar_csv, section_head, tiles,
                 rank_tiles, pitch_map, LEN_M, wheel, wagon, catch_map, outcome_bars, header, signed, PACE_SPIN, BLUE, LENGTHS, LINES, VARIATIONS,
                 EXPLORER_PHASES as PHASE_LBL)
from matchup_profile import (
    BOWL_CONTEXT_ORDER, BOWLER_GRADE_NOTE, GRADE_COLORS, GRADE_ORDER,
    bowler_attack_defence_matrix, bowler_six_phase_splits, contextual_form_signal,
)

DEF = {
    "RAA": "Runs saved against an average bowler in the exact same match states (overs left, wickets, ground par). Positive = cheaper than average (+0.10/ball is strong, +0.20/ball is elite).",
    "WAA": "Wickets taken above what an average bowler would expect in the same match states (excluding run-outs). Positive = more wickets than average.",
    "Impact": "Runs prevented plus the projected-score drop from taking wickets (excluding run-outs). Positive = better than average.",
    "WPA": "Win probability added for his side: how much his bowling pushed the batting team's win odds down (sum of probability changes).",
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
LOCAL_MODE = is_local()
vol = d.groupby("bowler", observed=True).size()
names = sorted(vol[vol >= (60 if LOCAL_MODE else 300)].index)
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
            "Boundaries": int(x.bat_runs.isin([4, 6]).sum()),
            "Legal boundary %": 100 * lb.bat_runs.isin([4, 6]).mean() if len(lb) else np.nan,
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
tiles([(f"{k} per ball", (f"{nw[c].mean():+.3f}" if nw[c].count() else "–"), f"{nw[c].sum():+.1f} total · {nw[c].count():,} balls",
        pos(nw[c].sum()), DEF[k]) for k, c in [("RAA", "b_raa"), ("WAA", "b_waa"), ("Impact", "b_impact"), ("WPA", "b_wpa")]],
      min_w=170)

if LOCAL_MODE:
    _lb = me[me.legal == 1]
    _leg = int(me.legal.sum())
    _con = int(me.conceded.sum())
    _f4 = int((_lb.bat_runs == 4).sum())
    _s6 = int((_lb.bat_runs == 6).sum())
    _nb = me.loc[me.legal.eq(0) & me.bat_runs.isin([4, 6]), "bat_runs"]
    _nbe = float(non_boundary_econ(_con, _leg, _f4, _s6, _nb.sum()))
    _f4 += int(_nb.eq(4).sum())
    _s6 += int(_nb.eq(6).sum())
    _bpb = _leg / (_f4 + _s6) if (_f4 + _s6) else np.nan
    _bp6 = _leg / _s6 if _s6 else np.nan
    _rh = me[me.bat_hand == "Right"]
    _lh = me[me.bat_hand == "Left"]
    _rhe = 6.0 * float(_rh.conceded.sum()) / max(int(_rh.legal.sum()), 1) if _rh.legal.sum() >= 12 else np.nan
    _lhe = 6.0 * float(_lh.conceded.sum()) / max(int(_lh.legal.sum()), 1) if _lh.legal.sum() >= 12 else np.nan
    tiles([
        ("Non-boundary econ", fmt(_nbe, 2), "control between ropes", None, "Economy with 4s and 6s removed — shows dot-ball squeeze between boundaries (<5.00 is strong)"),
        ("Balls / boundary", fmt(_bpb, 1), f"{_f4 + _s6:,} boundaries conceded", None, "Legal balls bowled per 4 or 6 conceded (higher means better boundary prevention)"),
        ("Balls / six", fmt(_bp6, 1), f"{_s6:,} sixes conceded", None, "Legal balls bowled per six conceded (higher is better)"),
        ("RHB vs LHB econ", f"{fmt(_rhe, 2)} / {fmt(_lhe, 2)}", "right vs left-handers", None, "Economy against right-handed batters vs left-handed batters (minimum 12 legal balls each)"),
    ], min_w=170)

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
    t = pd.DataFrame({"Balls": g.legal.sum(), "Runs": g.conceded.sum(), "Wkts": g.bowler_wkt.sum(), "legal": g.legal.sum(),
                      "dots": g.dot.sum(), "RAA saved/ball": g.raa_nw.mean()})
    t = (t.reindex(order) if order else t.sort_values("Balls", ascending=False)).dropna(subset=["Balls"])
    t["% of balls"] = 100 * t.Balls / t.Balls.sum() if t.Balls.sum() else np.nan
    t["Economy"] = 6 * t.Runs / t.legal.replace(0, np.nan)
    t["Dot %"] = 100 * t.dots / t.legal.replace(0, np.nan)
    t["Balls/wkt"] = t.legal / t.Wkts.replace(0, np.nan)
    return t[["% of balls", "Economy", "Dot %", "Wkts", "Balls/wkt", "RAA saved/ball", "Balls"]].rename_axis(
        {"bat_hand": "Batter", "phase": "Phase"}.get(col, col.capitalize()))


NUM = {c: st.column_config.NumberColumn(format="%.1f") for c in ["% of balls", "Dot %", "Balls/wkt"]}
NUM["Economy"] = st.column_config.NumberColumn(format="%.2f")
NUM["RAA saved/ball"] = st.column_config.NumberColumn(format="%+.3f")

if LOCAL_MODE:
    tab_p, tab_ll, tab_s, tab_v, tab_log, tab_bp, tab_h2h = st.tabs([
        "Profile", "Lines and lengths", "Shot areas", "Variations and wickets",
        "Match log & consistency", "Self-scouting blueprint", "Head-to-head (guardrailed)",
    ])
else:
    tab_p, tab_ll, tab_s, tab_v = st.tabs(["Profile", "Lines and lengths", "Shot areas", "Variations and wickets"])

# ---------------------------------------------------------------- profile (league and year filters only)
with tab_p:
    p = d[mb & (d.bowler == bow)]
    pn = p[p.wide == 0]
    st.caption("Uses only the league and year filters, so it describes the bowler as a whole.")
    matches = p.groupby(["match_id", "innings"], observed=True).ngroups
    over = p.balls_before // 6 + 1
    form_b = contextual_form_signal(p, side="bowler", window=10)
    form_b_col = GOOD if form_b["status"] == "GREEN" else (BAD if form_b["status"] == "RED" else WARN)
    # counts bcci.tv matches only, so the file is kept out of the repo: no tile on the hosted page
    wl_tiles = []
    if (DATA / "pillars" / "p1" / "bowler_multiformat_workload.csv").exists():
        wl_all = pillar_csv("p1", "bowler_multiformat_workload.csv")
        wl_hit = wl_all[wl_all["bowler"].str.lower() == str(bow).lower()]
        if not wl_hit.empty:
            wr = wl_hit.iloc[0]
            wl_tile = (
                "2025–26 Multi-Format Load",
                f"{wr['total_overs']:.0f} ov",
                f"Red {wr['red_ball_overs']:.0f} · ODI {wr['odi_overs']:.0f} · T20 {wr['t20_overs']:.0f} · {wr['workload_risk']}",
                BAD if "High" in str(wr["workload_risk"]) else (GOOD if "Low (" in str(wr["workload_risk"]) else None),
                "Cumulative legal overs bowled across Tests, Multi-day, ODIs, and T20s in 2025–2026",
            )
        else:
            wl_tile = ("2025–26 Multi-Format Load", "—", "Below 40-over 2025–26 threshold", None, None)
        wl_tiles = [wl_tile]
    tiles([("RAA saved per ball", f"{pn.b_raa.mean():+.3f}", f"{pn.b_raa.sum():+.1f} total · {len(pn):,} balls",
            pos(pn.b_raa.mean()), DEF["RAA"]),
           ("Contextual Form (Last 10)", form_b["label"], form_b["note"], form_b_col, "Spike-trimmed rolling match Impact vs career baseline"),
           ("Economy", fmt(summary(p)["Economy"], 2), f"{int(p.bowler_wkt.sum())} wkts · {p.legal.sum() / 6 / max(matches, 1):.1f} ov/m", None, None),
           *wl_tiles], min_w=170)

    # ---------------- Control vs. Wicket Threat Matrix ----------------
    section_head("Control vs. Wicket Threat Matrix", "Color-coded qualitative grades (Poor → Excellent) across 9 bowling situations")
    bw_mat = bowler_attack_defence_matrix(p, min_balls=15)
    if not bw_mat.empty:
        bw_v = bw_mat.dropna(subset=["Control Score", "Wicket Score"])
        if len(bw_v):
            hm_b = bw_v.melt(
                id_vars=["Situation", "Balls", "Econ", "Wkts", "Shrunk RAA/100", "Shrunk WAA/100", "Tactical Read"],
                value_vars=["Control", "Wicket Threat"],
                var_name="Axis", value_name="Grade",
            )
            base_b = alt.Chart(hm_b).encode(
                x=alt.X("Axis:N", sort=["Control", "Wicket Threat"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Situation:N", sort=[c for c in BOWL_CONTEXT_ORDER if c in set(hm_b["Situation"])], title=None),
            )
            r_b = base_b.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
                color=alt.Color(
                    "Grade:N",
                    scale=alt.Scale(domain=GRADE_ORDER, range=GRADE_COLORS),
                    legend=alt.Legend(title="Grade", orient="top"),
                ),
                tooltip=["Situation", "Axis", "Grade", "Balls", "Econ", "Wkts", "Shrunk RAA/100", "Shrunk WAA/100", "Tactical Read"],
            )
            t_b = base_b.mark_text(fontSize=12, fontWeight="bold", color="#0f172a").encode(text="Grade:N")
            st.altair_chart((r_b + t_b).properties(height=max(210, 32 * len(bw_v))), width="stretch")

        N_b = st.column_config.NumberColumn
        st.dataframe(
            bw_mat[["Situation", "Balls", "Runs", "Wkts", "Econ", "Dot %", "Bnd %", "Shrunk RAA/100", "Shrunk WAA/100", "Control", "Wicket Threat", "Tactical Read"]],
            hide_index=True, width="stretch",
            column_config={
                "Balls": N_b("Balls", format="%d"), "Runs": N_b("Runs", format="%d"),
                "Wkts": N_b("Wkts", format="%d"), "Econ": N_b("Econ", format="%.2f"),
                "Dot %": N_b("Dot %", format="%.1f%%"), "Bnd %": N_b("Bnd %", format="%.1f%%"),
                "Shrunk RAA/100": N_b("Shrunk RAA/100", format="%+.1f"),
                "Shrunk WAA/100": N_b("Shrunk WAA/100", format="%+.2f"),
            },
        )
        st.caption(BOWLER_GRADE_NOTE)

    # ---------------- 6-Phase Bowling Splits ----------------
    section_head("6-Phase Bowling Breakdown", "Splits Powerplay (1–4 vs 5–6) and Middle Overs (7–9, 10–12, 13–16) with 1st vs 2nd innings toggle")
    b_inns = st.radio("Innings scope", ["Both innings", "1st innings only", "2nd innings (Defending)"], horizontal=True, key="bow_6ph_inns")
    ph6_b = bowler_six_phase_splits(p, innings_mode=b_inns)
    if not ph6_b.empty:
        N_p = st.column_config.NumberColumn
        st.dataframe(
            ph6_b, hide_index=True, width="stretch",
            column_config={
                "Legal Balls": N_p("Balls", format="%d"), "Share %": N_p("Share %", format="%.1f%%"),
                "Runs": N_p("Runs", format="%d"), "Wkts": N_p("Wkts", format="%d"),
                "Econ": N_p("Econ", format="%.2f"), "Dot %": N_p("Dot %", format="%.1f%%"),
                "Bnd %": N_p("Bnd %", format="%.1f%%"),
                "RAA Saved/100": N_p("RAA Saved/100", format="%+.1f"),
                "WAA/100": N_p("WAA/100", format="%+.2f"),
            },
        )

    a, b = st.columns(2)
    with a:
        st.markdown("**When he bowls**: share of his legal balls by over")
        u = (100 * over[p.legal.eq(1)].value_counts(normalize=True)).sort_index().rename_axis("over").reset_index(name="pct")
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
    bo = bo[bo.legal > 0]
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
        rows.append({"Phase": PHASE_LBL.get(name, name), "Expected / 6 tagged attempts": 6 * g.e_runs.mean(),
                     "Cost / 6 tagged attempts": 6 * g.conceded.mean(),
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
            "Expected / 6 tagged attempts": N(format="%.2f", help="Economy an average bowler concedes on his mix of length, line and phase"),
            "Cost / 6 tagged attempts": N(format="%.2f"),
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
                            + alt.Chart(pts[pts.Balls >= 12]).mark_text(dy=-12, color="#334155", fontSize=11).encode(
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

if LOCAL_MODE:
    with tab_log:
        dates = local_match_dates()
        me_m = me[["match_id", "innings", "league", "venue", "batting_team", "conceded", "legal", "wide", "bowler_wkt", "b_raa", "b_wpa"]].copy()
        me_m["venue_n"] = norm_venue_series(me_m["venue"])
        me_m["opp_n"] = norm_team_series(me_m["batting_team"])
        for c in ("conceded", "legal", "wide"):
            me_m[c] = me_m[c].astype("int64")
        me_m["raa_nw"] = me_m["b_raa"].where(me_m["wide"] == 0, 0.0)
        me_m["wpa_nw"] = me_m["b_wpa"].where(me_m["wide"] == 0, 0.0)
        g_log = me_m.groupby(["match_id", "innings"], observed=True).agg(
            League=("league", "first"), Opponent=("opp_n", "first"), Venue=("venue_n", "first"),
            Legal=("legal", "sum"), Runs=("conceded", "sum"), Wkts=("bowler_wkt", "sum"),
            RAA=("raa_nw", "sum"), WPA=("wpa_nw", "sum"),
        ).reset_index()
        g_log["Date"] = g_log["match_id"].astype(str).map(dates).fillna("")
        g_log["Overs"] = g_log["Legal"].apply(lambda b: f"{int(b)//6}.{int(b)%6}")
        g_log["Econ"] = 6.0 * g_log["Runs"] / g_log["Legal"].replace(0, np.nan)
        g_log = g_log.sort_values(["Date", "match_id"], ascending=[False, False]).reset_index(drop=True)
        n_sp = len(g_log)
        pos_wpa = 100.0 * (g_log["WPA"] > 0).mean() if n_sp else np.nan
        tight = 100.0 * (g_log[g_log["Legal"] >= 12]["Econ"] <= 7.5).mean() if (g_log["Legal"] >= 12).any() else np.nan
        w2 = 100.0 * (g_log["Wkts"] >= 2).mean() if n_sp else np.nan
        tiles([
            ("Spells in view", f"{n_sp:,}", "", None, None),
            ("+WPA spells %", fmt(pos_wpa, 1) + "%" if pd.notna(pos_wpa) else "–", "positive win-prob impact", None, None),
            ("Econ ≤ 7.5 spells %", fmt(tight, 1) + "%" if pd.notna(tight) else "–", "of 2+ over spells", None, None),
            ("2+ wicket spells %", fmt(w2, 1) + "%" if pd.notna(w2) else "–", f"{int((g_log['Wkts'] >= 2).sum())} multi-wkt spells", None, None),
        ], min_w=160)
        if n_sp:
            st.markdown("**Recent 15 spells WPA**")
            r15 = g_log.head(15).copy()
            r15["Label"] = r15["Date"].str.slice(2) + " " + r15["Opponent"].astype(str).str.slice(0, 12)
            st.altair_chart(
                alt.Chart(r15).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("Label:N", sort=r15["Label"].tolist()[::-1], title=None),
                    y=alt.Y("WPA:Q", title="WPA"),
                    color=alt.condition(alt.datum.WPA > 0, alt.value("#0ca30c"), alt.value("#d03b3b")),
                    tooltip=["Date", "League", "Opponent", "Venue", "Overs", "Runs", "Wkts", alt.Tooltip("Econ:Q", format=".2f"), alt.Tooltip("WPA:Q", format="+.3f")],
                ).properties(height=240),
                width="stretch",
            )
        N_L = st.column_config.NumberColumn
        st.dataframe(
            g_log[["Date", "League", "Opponent", "Venue", "Overs", "Runs", "Wkts", "Econ", "RAA", "WPA"]],
            hide_index=True, width="stretch", height=380,
            column_config={"Econ": N_L(format="%.2f"), "RAA": N_L("RAA saved", format="%+.1f"), "WPA": N_L(format="%+.3f")},
        )
        from html import escape
        ph_tbl = bowl_table(me, "phase", list(PHASE_LBL)).round(2).to_html()
        dossier_html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{escape(bow)} — Bowler Dossier</title>
<style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:780px;margin:24px auto;padding:0 16px;color:#111827}}
h1{{margin:0 0 4px}} .sub{{color:#4b5563;font-size:13px;margin-bottom:14px}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:16px}}
.k{{border:1px solid #e5e7eb;border-radius:8px;padding:8px 10px}} .k b{{display:block;font-size:18px}} .k span{{font-size:11px;color:#6b7280}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{border:1px solid #e5e7eb;padding:6px 8px;text-align:left}} th{{background:#f3f4f6}}
</style></head><body>
<h1>{escape(bow)} — Bowler Scouting Dossier</h1>
<div class="sub">{escape(' · '.join(chosen))} · {_leg} legal balls</div>
<div class="kpi">
<div class="k"><span>Overs / Wkts</span><b>{_leg//6}.{_leg%6} / {int(me.bowler_wkt.sum())}</b></div>
<div class="k"><span>Economy / NB Econ</span><b>{6*_con/max(_leg,1):.2f} / {fmt(_nbe,2)}</b></div>
<div class="k"><span>RAA saved / 100</span><b>{100*float(nw.b_raa.sum())/max(len(nw),1):+.1f}</b></div>
<div class="k"><span>RHB vs LHB Econ</span><b>{fmt(_rhe,2)} / {fmt(_lhe,2)}</b></div>
</div>
<h3>Phase Breakdown</h3>
{ph_tbl}
</body></html>"""
        st.download_button(
            "Download 1-page bowler dossier (HTML)",
            data=dossier_html,
            file_name=f"bowler_dossier_{bow.lower().replace(' ', '_')}.html",
            mime="text/html",
        )

    with tab_bp:
        st.caption("Bowler & coach self-scouting splits over the current filters.")
        def _bsplit(df_in, grp_col, label_map=None):
            lb_i = df_in[df_in.legal == 1]
            lb_g = lb_i.groupby(grp_col, observed=True).agg(
                Dots=("conceded", lambda s: int((s == 0).sum())),
                Fours=("bat_runs", lambda s: int((s == 4).sum())),
                Sixes=("bat_runs", lambda s: int((s == 6).sum())),
            )
            nw_i = df_in[df_in.wide == 0].groupby(grp_col, observed=True).agg(
                NW=("legal", "size"), RAA=("b_raa", "sum"), WPA=("b_wpa", "sum"), WP_balls=("b_wpa","count")
            )
            g = df_in.groupby(grp_col, observed=True).agg(
                Legal=("legal", lambda s: int(s.sum())),
                Runs=("conceded", lambda s: int(s.sum())),
                Wkts=("bowler_wkt", "sum"),
            ).join(lb_g).join(nw_i)
            g = g[g.Legal > 0].copy()
            g["Econ"] = 6.0 * g.Runs / g.Legal
            g["NB Econ"] = non_boundary_econ(g.Runs, g.Legal, g.Fours, g.Sixes, illegal_boundary_runs(df_in, grp_col).reindex(g.index))
            g["Dot %"] = 100.0 * g.Dots / g.Legal
            g["Bnd %"] = 100.0 * (g.Fours + g.Sixes) / g.Legal
            g["Balls/wkt"] = g.Legal / g.Wkts.replace(0, np.nan)
            g["RAA saved/100"] = 100.0 * g.RAA / g.NW.clip(lower=1)
            g["WPA/100"] = 100 * g.WPA / g.WP_balls.replace(0,np.nan)
            if label_map:
                g.index = g.index.map(lambda k: label_map.get(k, k))
            return g[["Legal", "Runs", "Wkts", "Econ", "NB Econ", "Dot %", "Bnd %", "Balls/wkt", "RAA saved/100", "WPA/100"]]

        N_BP = st.column_config.NumberColumn
        CFG_BP = {
            "Legal": N_BP("Balls"), "Econ": N_BP(format="%.2f"), "NB Econ": N_BP("Non-Bnd Econ", format="%.2f"),
            "Dot %": N_BP(format="%.1f"), "Bnd %": N_BP(format="%.1f"), "Balls/wkt": N_BP(format="%.1f"),
            "RAA saved/100": N_BP(format="%+.1f"), "WPA/100": N_BP(format="%+.2f"),
        }
        c_i, c_o = st.columns(2)
        with c_i:
            st.markdown("**1st Innings (Setting target) vs 2nd Innings (Defending)**")
            st.dataframe(_bsplit(me, "innings", {1: "1st innings", 2: "2nd innings (Defend)"}),
                         width="stretch", column_config=CFG_BP)
        with c_o:
            st.markdown("**Over-the-wicket vs Round-the-wicket**")
            if me.side.notna().any():
                st.dataframe(_bsplit(me.dropna(subset=["side"]), "side"), width="stretch", column_config=CFG_BP)
            else:
                st.caption("Over/round the wicket is recorded only in Cricket Australia data.")

        st.markdown("**Stock vs Variations (Boundary vs Non-Boundary Control)**")
        if me.variation.notna().any():
            st.dataframe(_bsplit(me.dropna(subset=["variation"]), "variation"), width="stretch", column_config=CFG_BP)

    with tab_h2h:
        st.caption("Minimum 12 balls shown. Pairs below 18 balls are flagged as small sample; always cross-check with handedness baseline.")
        lb_m = me[me.legal == 1]
        lb_h = lb_m.groupby("batter", observed=True).agg(
            Dots=("conceded", lambda s: int((s == 0).sum())),
            Fours=("bat_runs", lambda s: int((s == 4).sum())),
            Sixes=("bat_runs", lambda s: int((s == 6).sum())),
        )
        nw_h = me[me.wide == 0].groupby("batter", observed=True).agg(NW=("legal", "size"), RAA=("b_raa", "sum"))
        h = me.groupby("batter", observed=True).agg(
            Hand=("bat_hand", lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else "–"),
            Balls=("legal", lambda s: int(s.sum())),
            Runs=("conceded", lambda s: int(s.sum())),
            Wkts=("bowler_wkt", "sum"),
        ).join(lb_h).join(nw_h)
        h["Econ"] = 6.0 * h.Runs / h.Balls.clip(lower=1)
        h["Dot %"] = 100.0 * h.Dots / h.Balls.clip(lower=1)
        h["Bnd %"] = 100.0 * (h.Fours + h.Sixes) / h.Balls.clip(lower=1)
        h["RAA saved/100"] = 100.0 * h.RAA / h.NW.clip(lower=1)
        h["Sample"] = np.where(h.Balls >= 18, "18+ balls", "Small (12–17)")
        h_show = h[h.Balls >= 12].sort_values(["Balls", "RAA saved/100"], ascending=[False, False]).reset_index().rename(columns={"batter": "Batter"})
        N_H = st.column_config.NumberColumn
        st.dataframe(
            h_show[["Batter", "Hand", "Sample", "Balls", "Runs", "Wkts", "Econ", "Dot %", "Bnd %", "RAA saved/100"]],
            hide_index=True, width="stretch", height=360,
            column_config={"Econ": N_H(format="%.2f"), "Dot %": N_H(format="%.1f"), "Bnd %": N_H(format="%.1f"), "RAA saved/100": N_H(format="%+.1f")},
        )
        if len(h):
            pick_bt = st.selectbox("Check specific batter (with handedness fallback)", sorted(h.index.tolist()))
            r_bt = h.loc[pick_bt]
            hb = nw[nw.bat_hand == r_bt.Hand]
            hb_r100 = 100.0 * float(hb.b_raa.sum()) / len(hb) if len(hb) else np.nan
            tiles([
                (f"vs {pick_bt}", f"{int(r_bt.Balls)} balls", f"{int(r_bt.Runs)} runs · {int(r_bt.Wkts)} wkts · Econ {r_bt.Econ:.2f}", None, None),
                ("H2H RAA saved/100", f"{r_bt['RAA saved/100']:+.1f}", "18+ balls" if r_bt.Balls >= 18 else "Tiny sample — use hand baseline", signed(r_bt["RAA saved/100"]), None),
                (f"Baseline vs {r_bt.Hand}-handers", f"{hb_r100:+.1f}" if pd.notna(hb_r100) else "–", f"{len(hb):,} balls vs {r_bt.Hand}", signed(hb_r100) if pd.notna(hb_r100) else None, None),
            ], min_w=190)

st.caption("Economy, average and strike rate count legal balls; runs conceded include wides and no-balls but not byes or leg byes. RAA, WAA, "
           "Impact and WPA follow the season tables (wides left out). Line, length, delivery type, shot and shot area "
           "are read from the commentary; false shots, over/round the wicket, 'in the air', the wagon wheel and the catch map come only from Cricket "
           "Australia's records. Speed, swing angle and exact pitch position are not in public commentary.")
st.page_link("views/glossary.py", label="Plain-English Metrics guide & good-number benchmarks", icon=":material/menu_book:")
footer()
