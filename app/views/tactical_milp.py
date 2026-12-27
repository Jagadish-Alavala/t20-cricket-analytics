"""Pillar 2 — Exact MILP Bowling Rotations, Entry Floating & Home-7 Squad Fit."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import BLUE, GOOD, ORANGE, build_printable_brief_html, footer, header, pillar_csv, tiles

header(
    "Tactical MILP & Home-7 fit",
    "Exact Mixed-Integer Linear Programming 20-over bowling rotations, dynamic entry-point floating, and match-clustered dew-shift / Home-7 squad alignment across IPL 2022–2026.",
    eyebrow="Match Day & Tactics · Pillar 2",
)

rot_sum = pillar_csv("p2", "bowling_rotation_case_studies.csv")
rot_plan = pillar_csv("p2", "bowling_rotation_over_plan.csv")
entry = pillar_csv("p2", "entry_order_decisions_2026.csv")
venues = pillar_csv("p2", "venue_dew_profiles_2022_2026.csv")
home7 = pillar_csv("p2", "home7_squad_fit_2026.csv")

tiles([
    ("IPL sample", "367 matches", "87,673 balls (2022–2026)", None, None),
    ("Avg MILP rotation gain", f"+{rot_sum['gain_vs_naive_runs'].mean():.2f} r", "runs saved vs naive template", None, None),
    ("Dynamic float calls", f"{int((entry['float_decision']=='FLOAT_UP').sum())} / {len(entry)}", f"{int(entry['handedness_switch'].sum())} include L/R switch", None, None),
    ("Venues profiled", f"{len(venues)}", "1,000-resample match bootstrap CIs", None, None),
], min_w=190)

t1, t2, t3 = st.tabs([
    "Exact MILP 20-over rotation",
    "Dynamic entry floating",
    "Dew shift & Home-7 fit",
])

with t1:
    m_list = rot_sum["matchup"].tolist()
    pick = st.selectbox("Select IPL 2026 marquee matchup", m_list, format_func=lambda s: s.replace("_", " "))
    row_m = rot_sum[rot_sum["matchup"] == pick].iloc[0]
    sub = rot_plan[rot_plan["matchup"] == pick].sort_values("over").copy()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Venue", str(row_m["venue_short"]))
    c2.metric("Optimal MILP value", f"{row_m['optimal_val_runs']:+.2f} r")
    c3.metric("Gain vs naive", f"+{row_m['gain_vs_naive_runs']:.2f} r")
    c4.metric("95% CI", f"[{row_m['gain_ci_low']:+.1f}, {row_m['gain_ci_high']:+.1f}]")

    sub["BowlerLabel"] = sub["opt_bowler"] + " (" + sub["opt_style"] + ")"
    heat = alt.Chart(sub).mark_rect(cornerRadius=4, stroke="#1a1a19", strokeWidth=1.5).encode(
        x=alt.X("over:O", title="Over (1–20)"),
        y=alt.Y("BowlerLabel:N", title=None),
        color=alt.Color("opt_exp_val:Q", title="Exp runs saved", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
        tooltip=["over", "phase", "opt_bowler", "opt_style", "opt_exp_val", "naive_bowler", "naive_exp_val", "over_delta", "opp_lhb_pct"],
    )
    txt = alt.Chart(sub).mark_text(fontSize=10, fontWeight="bold", color="#0b1220").encode(
        x="over:O", y="BowlerLabel:N", text=alt.Text("opt_exp_val:Q", format="+.1f"),
    )
    st.altair_chart((heat + txt).properties(height=280), width="stretch")
    st.caption("Hard rules enforced by scipy.optimize.milp: 1 bowler per over, max 4 overs per bowler, zero consecutive overs.")

    with st.expander("Over-by-over Optimal MILP vs Naive Template", expanded=False):
        st.dataframe(
            sub[["over", "phase", "opp_lhb_pct", "opt_bowler", "opt_style", "opt_exp_val", "naive_bowler", "naive_exp_val", "over_delta"]],
            hide_index=True, width="stretch",
        )

    plan_brief = build_printable_brief_html(
        title=f"Match-Day Tactical Plan: {pick.replace('_', ' ')}",
        subtitle=f"Venue: {row_m['venue_short']} · Exact MILP 20-Over Bowling Rotation & Entry-Point Rules",
        kpis=[
            ("Venue", str(row_m["venue_short"]), "IPL 2022–26 venue profile"),
            ("Optimal MILP value", f"{row_m['optimal_val_runs']:+.2f} r", "hard rules enforced"),
            ("Gain vs naive", f"+{row_m['gain_vs_naive_runs']:.2f} r", f"95% CI [{row_m['gain_ci_low']:+.1f}, {row_m['gain_ci_high']:+.1f}]"),
            ("Gain vs random", f"+{row_m['gain_vs_random_runs']:.2f} r", "expected runs saved"),
        ],
        sections=[
            ("Over-by-Over MILP Bowling Rotation", "1 bowler/over, max 4 overs, zero consecutive overs.", sub[["over", "phase", "opp_lhb_pct", "opt_bowler", "opt_style", "opt_exp_val", "naive_bowler", "over_delta"]].round(2)),
            ("Top Dynamic Entry-Point Float Calls", "Highest positive expected-value float recommendations across 2026 squads.", entry[entry["float_decision"] == "FLOAT_UP"][["team", "scenario_label", "template_batter", "recommended_batter", "exp_gain_runs"]].head(10).round(2)),
        ],
        footnote="Pillar 2 Tactical MILP & Home-7 Engine · Jagadish Alavala",
    )
    st.download_button(
        "Download 1-Page Match-Day Tactical Brief (Printable HTML)",
        plan_brief.encode("utf-8"),
        file_name=f"tactical_brief_{pick.lower()}.html",
        mime="text/html",
        icon=":material/print:",
    )

    st.subheader("All 6 marquee matchups summary")
    st.dataframe(
        rot_sum[["matchup", "venue_short", "optimal_val_runs", "naive_val_runs", "gain_vs_naive_runs", "gain_ci_low", "gain_ci_high", "gain_vs_random_runs"]],
        hide_index=True, width="stretch",
    )

with t2:
    c1, c2, c3 = st.columns(3)
    tm_f = c1.multiselect("Team", sorted(entry["team"].unique()), placeholder="All 10 teams")
    sc_f = c2.multiselect("Scenario", sorted(entry["scenario_id"].unique()), placeholder="All 4 nodes")
    dc_f = c3.selectbox("Decision", ["All", "FLOAT_UP", "HOLD_TEMPLATE"])

    es = entry.copy()
    if tm_f:
        es = es[es["team"].isin(tm_f)]
    if sc_f:
        es = es[es["scenario_id"].isin(sc_f)]
    if dc_f != "All":
        es = es[es["float_decision"] == dc_f]

    fl = es[es["float_decision"] == "FLOAT_UP"].head(12).copy()
    if len(fl):
        fl["Call"] = fl["team"] + " (" + fl["scenario_id"].str.replace("_", " ") + "): " + fl["recommended_batter"] + " > " + fl["template_batter"]
        fl["Switch"] = fl["handedness_switch"].map({1: "L/R switch", 0: "Same hand"})
        bar = alt.Chart(fl).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Call:N", sort="-x", title=None),
            x=alt.X("exp_gain_runs:Q", title="Expected runs+wicket gain over next 16–24 balls"),
            color=alt.Color("Switch:N", scale=alt.Scale(domain=["L/R switch", "Same hand"], range=[ORANGE, BLUE])),
            tooltip=["team", "scenario_label", "template_batter", "recommended_batter", "exp_gain_runs", "gain_ci_low", "gain_ci_high"],
        ).properties(height=340)
        st.altair_chart(bar, width="stretch")

    st.dataframe(
        es[["team", "scenario_label", "template_batter", "template_hand", "recommended_batter", "recommended_hand", "float_decision", "exp_gain_runs", "gain_ci_low", "gain_ci_high"]],
        hide_index=True, width="stretch",
    )

with t3:
    st.subheader("Venue dew shift (2nd − 1st inns RPO) & middle-overs spin advantage")
    vd = venues.sort_values("dew_shift_rpo", ascending=False).copy()
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="#898781").encode(x="x:Q")
    err = alt.Chart(vd).mark_errorbar().encode(
        y=alt.Y("venue_short:N", sort=vd["venue_short"].tolist(), title=None),
        x=alt.X("dew_ci_low:Q", title="2nd − 1st innings RPO (95% match-bootstrap CI)"),
        x2="dew_ci_high:Q",
    )
    pts = alt.Chart(vd).mark_point(filled=True, size=90).encode(
        y=alt.Y("venue_short:N", sort=vd["venue_short"].tolist()),
        x="dew_shift_rpo:Q",
        color=alt.Color("mid_spin_econ_adv:Q", title="Mid spin econ adv", scale=alt.Scale(scheme="goldorange")),
        tooltip=["venue_short", "matches", "par_1st_total", "dew_shift_rpo", "dew_ci_low", "dew_ci_high", "mid_spin_econ_adv", "chase_win_pct"],
    )
    st.altair_chart((rule + err + pts).properties(height=350), width="stretch")

    st.subheader("Home-7 squad fit audit (all 10 IPL 2026 franchises)")
    h_bar = alt.Chart(home7).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("team:N", sort="-x", title=None),
        x=alt.X("home7_fit_score:Q", title="Home-7 fit index (50 = neutral)"),
        color=alt.Color("venue_archetype:N", title="Home archetype"),
        tooltip=["team", "home_venue_short", "venue_archetype", "home_par", "home_mid_spin_adv", "home_dew_shift", "home7_fit_score", "home_recommendation"],
    ).properties(height=300)
    st.altair_chart(h_bar, width="stretch")
    st.dataframe(
        home7[["team", "home_venue_short", "venue_archetype", "home_par", "home_mid_spin_adv", "home_dew_shift", "home7_fit_score", "home_recommendation"]],
        hide_index=True, width="stretch",
    )

footer()
