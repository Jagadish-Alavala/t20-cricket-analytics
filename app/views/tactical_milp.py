"""Pillar 2 — Exact MILP Bowling Rotations, Entry Floating & Home-7 Fit (Open Full-Width Light Layout)."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import (
    BLUE, GOOD, MUTED, ORANGE, build_printable_brief_html,
    footer, header, pillar_csv, section_head, tiles,
)

header(
    "Tactical MILP & Home-7 fit",
    "Exact Mixed-Integer Linear Programming 20-over bowling rotations, dynamic entry-point floating, and match-clustered dew-shift / Home-7 squad alignment across IPL 2022–2026.",
    eyebrow="Match Day · Pillar 2",
)

rot_sum = pillar_csv("p2", "bowling_rotation_case_studies.csv")
rot_plan = pillar_csv("p2", "bowling_rotation_over_plan.csv")
entry = pillar_csv("p2", "entry_order_decisions_2026.csv")
venues = pillar_csv("p2", "venue_dew_profiles_2022_2026.csv")
home7 = pillar_csv("p2", "home7_squad_fit_2026.csv")
N = st.column_config.NumberColumn

tiles([
    ("IPL sample", "367 matches", "87,673 balls (2022–2026)", None, None),
    ("Avg MILP rotation gain", f"+{rot_sum['gain_vs_naive_runs'].mean():.2f} r", "runs saved vs naive template", GOOD, None),
    ("Dynamic float calls", f"{int((entry['float_decision']=='FLOAT_UP').sum())} / {len(entry)}", f"{int(entry['handedness_switch'].sum())} include L/R switch", None, None),
    ("Venues profiled", f"{len(venues)}", "1,000-resample match bootstrap CIs", None, None),
], min_w=190)

# ---------------------------------------------------------------- 1. Exact MILP 20-Over Bowling Rotation (Open)
section_head("1. Exact MILP 20-Over Bowling Rotation", "Hard T20 constraints enforced via scipy.optimize.milp: 1 bowler/over, max 4 overs, zero consecutive overs")

m_list = rot_sum["matchup"].tolist()
p1, p2, p3 = st.columns([1.8, 1.3, 1.1], vertical_alignment="bottom")
pick = p1.selectbox("Select IPL 2026 marquee matchup", m_list, format_func=lambda s: s.replace("_", " "))
row_m = rot_sum[rot_sum["matchup"] == pick].iloc[0]
sub = rot_plan[rot_plan["matchup"] == pick].sort_values("over").copy()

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
p2.download_button("Download 1-Page Match Brief (HTML)", plan_brief.encode("utf-8"), file_name=f"tactical_brief_{pick.lower()}.html", mime="text/html", icon=":material/print:")
p3.download_button("Download Over Plan (CSV)", sub.to_csv(index=False).encode("utf-8"), file_name=f"milp_plan_{pick.lower()}.csv", mime="text/csv", icon=":material/download:")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Venue", str(row_m["venue_short"]))
c2.metric("Optimal MILP value", f"{row_m['optimal_val_runs']:+.2f} r")
c3.metric("Gain vs naive template", f"+{row_m['gain_vs_naive_runs']:.2f} r")
c4.metric("95% Bootstrap CI", f"[{row_m['gain_ci_low']:+.1f}, {row_m['gain_ci_high']:+.1f}]")

sub["BowlerLabel"] = sub["opt_bowler"] + " (" + sub["opt_style"] + ")"
heat = alt.Chart(sub).mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
    x=alt.X("over:O", title="Over (1–20)"),
    y=alt.Y("BowlerLabel:N", title=None),
    color=alt.Color("opt_exp_val:Q", title="Exp runs saved", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
    tooltip=["over", "phase", "opt_bowler", "opt_style", "opt_exp_val", "naive_bowler", "naive_exp_val", "over_delta", "opp_lhb_pct"],
)
txt = alt.Chart(sub).mark_text(fontSize=10, fontWeight="bold", color="#0f172a").encode(
    x="over:O", y="BowlerLabel:N", text=alt.Text("opt_exp_val:Q", format="+.1f"),
)
st.altair_chart((heat + txt).properties(height=270), width="stretch")

st.markdown(f"**Over-by-Over Plan: {pick.replace('_', ' ')} (Optimal MILP vs Naive Template)**")
st.dataframe(
    sub[["over", "phase", "opp_lhb_pct", "opt_bowler", "opt_style", "opt_exp_val", "naive_bowler", "naive_exp_val", "over_delta"]],
    hide_index=True, width="stretch", height=360,
    column_config={
        "over": N("Over", format="%d"), "phase": "Phase",
        "opp_lhb_pct": N("Opp LHB %", format="%.0f%%"),
        "opt_bowler": "MILP Bowler", "opt_style": "Style",
        "opt_exp_val": N("MILP EV", format="%+.2f"),
        "naive_bowler": "Naive Bowler", "naive_exp_val": N("Naive EV", format="%+.2f"),
        "over_delta": N("Delta", format="%+.2f"),
    },
)

st.markdown("**All 6 Marquee IPL 2026 Matchups Summary**")
rs = rot_sum.copy()
rs["matchup"] = rs["matchup"].str.replace("_", " ")
st.dataframe(
    rs[["matchup", "venue_short", "optimal_val_runs", "naive_val_runs", "gain_vs_naive_runs", "gain_ci_low", "gain_ci_high", "gain_vs_random_runs"]],
    hide_index=True, width="stretch",
    column_config={
        "matchup": "Matchup", "venue_short": "Venue",
        "optimal_val_runs": N("MILP Value", format="%+.2f r"),
        "naive_val_runs": N("Naive Value", format="%+.2f r"),
        "gain_vs_naive_runs": N("Gain vs Naive", format="%+.2f r"),
        "gain_ci_low": N("95% CI Low", format="%+.1f"),
        "gain_ci_high": N("95% CI High", format="%+.1f"),
        "gain_vs_random_runs": N("Gain vs Random", format="%+.2f r"),
    },
)

# ---------------------------------------------------------------- 2. Dynamic Entry-Point Floating (Open)
section_head("2. Dynamic Entry-Point Floating (40 Tactical Nodes)", "When promoting a floater beats holding the pre-match batting template")

ef1, ef2, ef3 = st.columns(3)
tm_f = ef1.multiselect("Team", sorted(entry["team"].unique()), placeholder="All 10 teams")
sc_f = ef2.multiselect("Scenario", sorted(entry["scenario_id"].unique()), placeholder="All 4 nodes")
dc_f = ef3.selectbox("Decision", ["All", "FLOAT_UP", "HOLD_TEMPLATE"])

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
        x=alt.X("exp_gain_runs:Q", title="Expected runs + wicket gain over next 16–24 balls"),
        color=alt.Color("Switch:N", scale=alt.Scale(domain=["L/R switch", "Same hand"], range=[ORANGE, BLUE])),
        tooltip=["team", "scenario_label", "template_batter", "recommended_batter", "exp_gain_runs", "gain_ci_low", "gain_ci_high"],
    ).properties(height=300)
    st.altair_chart(bar, width="stretch")

st.dataframe(
    es[["team", "scenario_label", "template_batter", "template_hand", "recommended_batter", "recommended_hand", "float_decision", "exp_gain_runs", "gain_ci_low", "gain_ci_high"]],
    hide_index=True, width="stretch", height=320,
    column_config={
        "team": "Team", "scenario_label": "Game State", "template_batter": "Template", "template_hand": "Hand",
        "recommended_batter": "Recommended", "recommended_hand": "Rec Hand", "float_decision": "Call",
        "exp_gain_runs": N("Exp Gain", format="%+.2f r"),
        "gain_ci_low": N("CI Lo", format="%+.2f"), "gain_ci_high": N("CI Hi", format="%+.2f"),
    },
)

# ---------------------------------------------------------------- 3. Dew Shift & Home-7 Squad Fit (Open)
section_head("3. Venue Dew Shift & All-10 Home-7 Squad Fit Audit", "Match-clustered 95% bootstrap CIs (1,000 resamples) across 13 IPL venues")

v_l, v_r = st.columns(2)
with v_l:
    st.markdown("**2nd − 1st Innings Dew Shift (RPO) & Spin Economy Advantage**")
    vd = venues.sort_values("dew_shift_rpo", ascending=False).copy()
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(x="x:Q")
    err = alt.Chart(vd).mark_errorbar(color="#475569").encode(
        y=alt.Y("venue_short:N", sort=vd["venue_short"].tolist(), title=None),
        x=alt.X("dew_ci_low:Q", title="2nd − 1st innings RPO (95% match-bootstrap CI)"),
        x2="dew_ci_high:Q",
    )
    pts = alt.Chart(vd).mark_point(filled=True, size=95, stroke="#ffffff", strokeWidth=0.8).encode(
        y=alt.Y("venue_short:N", sort=vd["venue_short"].tolist()),
        x="dew_shift_rpo:Q",
        color=alt.Color("mid_spin_econ_adv:Q", title="Mid spin adv", scale=alt.Scale(scheme="goldorange")),
        tooltip=["venue_short", "matches", "par_1st_total", "dew_shift_rpo", "dew_ci_low", "dew_ci_high", "mid_spin_econ_adv", "chase_win_pct"],
    )
    st.altair_chart((rule + err + pts).properties(height=340), width="stretch")
with v_r:
    st.markdown("**Home-7 Squad Fit Index (50 = League Neutral)**")
    h_bar = alt.Chart(home7).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("team:N", sort="-x", title=None),
        x=alt.X("home7_fit_score:Q", title="Home-7 fit index"),
        color=alt.Color("venue_archetype:N", title="Home archetype"),
        tooltip=["team", "home_venue_short", "venue_archetype", "home_par", "home_mid_spin_adv", "home_dew_shift", "home7_fit_score", "home_recommendation"],
    ).properties(height=340)
    st.altair_chart(h_bar, width="stretch")

st.dataframe(
    home7[["team", "home_venue_short", "venue_archetype", "home_par", "home_mid_spin_adv", "home_dew_shift", "home7_fit_score", "home_recommendation"]],
    hide_index=True, width="stretch",
    column_config={
        "team": "Team", "home_venue_short": "Home Venue", "venue_archetype": "Archetype",
        "home_par": N("1st Inns Par", format="%.1f"),
        "home_mid_spin_adv": N("Mid Spin Adv", format="%+.2f"),
        "home_dew_shift": N("Dew Shift", format="%+.2f"),
        "home7_fit_score": N("Home-7 Fit", format="%.1f"),
        "home_recommendation": "Strategic Recommendation",
    },
)

st_splits = pillar_csv("p2", "venue_start_time_splits.csv")
st.markdown("**Afternoon (Day) vs. Evening (Night / Dew) Venue Splits (IPL 2020–2026)**")
st.dataframe(
    st_splits, hide_index=True, width="stretch", height=320,
    column_config={
        "venue": "Venue", "start_slot": "Start Time", "matches": N("Matches", format="%d"),
        "avg_1st_total": N("Avg 1st Total", format="%.1f"),
        "rpo_1st": N("1st RPO", format="%.2f"), "rpo_2nd": N("2nd RPO", format="%.2f"),
        "dew_shift_rpo": N("Dew Shift", format="%+.2f"),
        "chase_win_pct": N("Chase Win %", format="%.1f%%"),
        "pace_econ": N("Pace Econ", format="%.2f"), "spin_econ": N("Spin Econ", format="%.2f"),
        "spin_econ_adv": N("Spin Adv", format="%+.2f"),
    },
)

fu_splits = pillar_csv("p2", "venue_fresh_vs_used_splits.csv")
st.markdown("**Fresh (Games 1–3) vs. Used (Games 4+) Surface Lifecycle (IPL 2020–2026)**")
st.dataframe(
    fu_splits, hide_index=True, width="stretch", height=320,
    column_config={
        "venue": "Venue", "surface_stage": "Surface Stage", "matches": N("Matches", format="%d"),
        "avg_1st_total": N("Avg 1st Total", format="%.1f"),
        "rpo_1st": N("1st RPO", format="%.2f"), "rpo_2nd": N("2nd RPO", format="%.2f"),
        "dew_shift_rpo": N("Dew Shift", format="%+.2f"),
        "chase_win_pct": N("Chase Win %", format="%.1f%%"),
        "pace_econ": N("Pace Econ", format="%.2f"), "spin_econ": N("Spin Econ", format="%.2f"),
        "spin_econ_adv": N("Spin Adv", format="%+.2f"),
    },
)

footer()
