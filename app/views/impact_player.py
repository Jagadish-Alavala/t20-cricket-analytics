import altair as alt
import pandas as pd
import streamlit as st
from lib import data, story_html, footer, header, tiles, INK2

header("How IPL roles and scoring changed after 2023",
       "Historical 2019–26 research snapshot. The comparison leagues differ in playing conditions and player mix.",
       eyebrow="Research")
effect = data("impact_player_effect.csv")
effect = effect[effect.iloc[:,1] == "rule_ipl"]
tiles([("First-innings change", f"{r.effect:+.1f} runs", f"{r.iloc[0]} • 95% interval {r.lo95:+.1f} to {r.hi95:+.1f}", None, None)
       for _,r in effect.iterrows()], min_w=230, cols=2)
st.caption("First-innings intervals use HC1 robust errors. Role comparisons use match resampling. The narrower comparison includes zero in its interval, so interpret the effect cautiously. These archived estimates predate the scoring revisions.")

t1, t2, t3, t4 = st.tabs(["Totals", "Roles", "Leaders since 2023", "Full story"])
with t1:
    t = data("impact_player_totals.csv")
    lg = st.multiselect("Leagues", sorted(t.league.unique()), default=sorted(t.league.unique()))
    t = t[t.league.isin(lg)].assign(rule=lambda x: x.rule.astype(str).map({"True": "Yes", "False": "No"}))
    MEAS = {"total": "First-innings total", "boundary%": "Boundary %", "pp rpo": "Powerplay run rate",
            "mid rpo": "Middle-overs run rate", "death rpo": "Death-overs run rate", "wkts": "Wickets per innings"}
    metric = st.radio("Measure", list(MEAS), format_func=MEAS.get, horizontal=True)
    base = alt.Chart(t).encode(x=alt.X("year:O", title=None), y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=MEAS[metric]),
                               color=alt.Color("league:N", title=None, legend=alt.Legend(orient="top")))
    st.altair_chart((base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=70).encode(
        shape=alt.Shape("rule:N", title="Rule in force", legend=alt.Legend(orient="top")), tooltip=list(t.columns)))
                    .properties(height=380), width="stretch")
    st.caption("The point shape marks seasons with the rule in force (IPL from 2023, SMAT 2022–23).")
with t2:
    rc = data("impact_player_roles_change.csv")
    rc.columns = ["comparison", "order", "measure", "change", "lo95", "hi95"]
    d = rc[rc.comparison == "diff"].copy()
    d["batting order"] = d["order"].map({"1-3": "Top 3", "4-7": "4 to 7", "8-11": "8 to 11"})
    RM = {"sr": "Strike rate", "raa/100": "RAA per 100 balls", "impact/100": "Impact per 100 balls",
          "wpa/100": "WPA per 100 balls", "waa/100": "WAA per 100 balls", "balls/inns": "Balls per innings"}
    meas = st.radio("Measure", list(RM), format_func=RM.get, horizontal=True)
    x = d[d.measure == meas]
    bars = alt.Chart(x).mark_bar(cornerRadiusEnd=4, width={"band": 0.5}).encode(
        x=alt.X("batting order:N", sort=None, title=None), y=alt.Y("change:Q", title=f"{RM[meas]}: IPL change minus controls"),
        tooltip=["batting order", alt.Tooltip("change:Q", format="+.2f"), alt.Tooltip("lo95:Q", format="+.2f"),
                 alt.Tooltip("hi95:Q", format="+.2f")])
    err = alt.Chart(x).mark_errorbar(color=INK2, thickness=2, ticks=True).encode(
        x=alt.X("batting order:N", sort=None), y="lo95:Q", y2="hi95:Q")
    st.altair_chart((bars + err).properties(height=340), width="stretch")
    st.caption("2023–26 against 2019–22, IPL minus the Blast and CPL. Bars that cross zero are not distinguishable from no change.")
with t3:
    ld = data("impact_player_wpa_leaders.csv").drop(columns="batter_key")
    N = st.column_config.NumberColumn
    st.caption("IPL batters with the highest historical WPA since the rule came in (2023–2026).")
    st.dataframe(ld, hide_index=True, width="stretch", column_config={
        "name": "Batter", "balls": N("Balls"), "sr": N("SR", format="%.1f"), "wpa": N("WPA", format="%+.2f"),
        "raa/100": N("RAA/100", format="%+.1f"), "waa/100": N("WAA/100", format="%+.2f"),
        "impact/100": N("Impact/100", format="%+.1f")})
with t4:
    st.caption("Archived interpretation. See the uncertainty intervals above before drawing conclusions.")
    st.iframe(story_html(), height=1200)
footer()
