"""Pillar 3 — Post-Match Plan-vs-Execution Review Card (Open Full-Width Light Layout)."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import (
    BLUE, GOOD, MUTED, ORANGE, build_printable_brief_html,
    footer, header, pillar_csv, section_head, tiles,
)

header(
    "Post-match review card",
    "Leave-match-out spell attribution separating Plan Failure vs. Execution Miss vs. Batting Variance across 3 marquee IPL 2026 thrillers.",
    eyebrow="Match Day · Pillar 3",
)

summ = pillar_csv("p3", "match_audit_summary.csv")
spells = pillar_csv("p3", "spell_attribution_2026.csv")
tps = pillar_csv("p3", "turning_points_2026.csv")
zones = pillar_csv("p3", "plan_zone_table_ipl.csv")
N = st.column_config.NumberColumn

tiles([
    ("Matches audited", f"{len(summ)}", "DC vs PBKS · MI vs SRH · RCB vs MI", None, None),
    ("Mean plan execution", f"{spells['execution_pct'].mean():.1f}%", "top-4 repeatable target zones", None, None),
    ("Exec Miss / Unlucky", f"{int((spells['verdict']=='Execution_Miss').sum())} / {int((spells['verdict']=='Variance_Unlucky').sum())}", f"{int((spells['verdict']=='Plan_Held_Good_Exec').sum())} held & executed", None, None),
    ("BCCI ctrl coverage", "0.0%", "honestly flagged — never fabricated", None, None),
], min_w=190)

m_opts = ["All 3 matches"] + summ["match_label"].tolist()
p1, p2, p3 = st.columns([1.8, 1.4, 1.1], vertical_alignment="bottom")
pick = p1.selectbox("Select audited match", m_opts)
sp = spells if pick == "All 3 matches" else spells[spells["match_label"] == pick].copy()
tp = tps if pick == "All 3 matches" else tps[tps["match_label"] == pick].copy()

rev_brief = build_printable_brief_html(
    title=f"24-Hour Post-Match Review Card: {pick}",
    subtitle="Leave-Match-Out Plan-vs-Execution Decomposition · Actual − Planned EV == Execution Cost + Variance/Batting",
    kpis=[
        ("Spells audited", f"{len(sp)}", pick),
        ("Mean execution %", f"{sp['execution_pct'].mean():.1f}%", "top-4 repeatable target zones"),
        ("Exec Miss / Unlucky", f"{int((sp['verdict']=='Execution_Miss').sum())} / {int((sp['verdict']=='Variance_Unlucky').sum())}", f"{int((sp['verdict']=='Plan_Held_Good_Exec').sum())} held & executed"),
        ("BCCI ctrl coverage", "0.0%", "honestly disclosed"),
    ],
    sections=[
        ("Spell Accountability Table", "Separates execution misses from batting variance.", sp[["bowler", "bowling_team", "runs_conceded", "wkts", "econ", "execution_pct", "exec_cost_runs", "variance_batting_runs", "actual_val_runs", "verdict"]].round(2)),
        ("Highest-Leverage Turning Points", "Ranked by absolute Bowler WPA.", tp[["innings", "over", "ball_in_over", "bowler", "batter", "length", "line", "runs", "bowler_wkt", "b_wpa_pct", "in_plan"]].head(12).round(2)),
    ],
    footnote="Pillar 3 Post-Match Review Card · Note: BCCI IPL 2026 ctrl coverage is 0.0% (never fabricated) · Jagadish Alavala",
)
p2.download_button("Download 1-Page Review Card (HTML)", rev_brief.encode("utf-8"), file_name=f"post_match_review_{pick.lower().replace(' ', '_')}.html", mime="text/html", icon=":material/print:")
p3.download_button("Download Spells (CSV)", sp.to_csv(index=False).encode("utf-8"), file_name="spell_attribution.csv", mime="text/csv", icon=":material/download:")

# ---------------------------------------------------------------- 1. 3-Way Spell Attribution (Open)
section_head("1. 3-Way Spell Attribution", "Exact identity: Actual Value − Planned Zone EV == Execution Cost + Variance & Batting")

ch_l, ch_r = st.columns(2)
with ch_l:
    st.markdown("**Execution % vs. Actual Value Saved (Quadrant View)**")
    quad = alt.Chart(sp).mark_circle(size=120, opacity=0.88, stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("execution_pct:Q", title="Plan execution % (legal balls in top-4 target band)"),
        y=alt.Y("actual_val_runs:Q", title="Actual value saved (b_raa + 10·b_waa, runs)"),
        color=alt.Color("verdict:N", title="Coaching verdict"),
        tooltip=["match_label", "bowler", "bowling_team", "runs_conceded", "wkts", "execution_pct", "exec_cost_runs", "variance_batting_runs", "actual_val_runs", "verdict"],
    )
    v_line = alt.Chart(pd.DataFrame({"x": [40]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(x="x:Q")
    h_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
    st.altair_chart((v_line + h_line + quad).properties(height=340), width="stretch")

with ch_r:
    st.markdown("**Execution Cost vs. Batting Variance Decomposition**")
    bar_sp = sp.sort_values("actual_val_runs").head(14) if pick == "All 3 matches" else sp
    long_df = bar_sp.melt(
        id_vars=["bowler", "bowling_team", "verdict"],
        value_vars=["exec_cost_runs", "variance_batting_runs"],
        var_name="Component", value_name="Runs",
    )
    long_df["Component"] = long_df["Component"].map({
        "exec_cost_runs": "Execution cost (Delivered − Planned EV)",
        "variance_batting_runs": "Variance & batting (Actual − Delivered EV)",
    })
    long_df["Label"] = long_df["bowler"] + " (" + long_df["bowling_team"] + ")"
    ch = alt.Chart(long_df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Label:N", title=None),
        yOffset="Component:N",
        x=alt.X("Runs:Q", title="Runs value (+ = good for bowling team)"),
        color=alt.Color("Component:N", scale=alt.Scale(range=[ORANGE, BLUE]), legend=alt.Legend(orient="top")),
        tooltip=["Label", "Component", "Runs", "verdict"],
    ).properties(height=340)
    st.altair_chart(ch, width="stretch")

sp_disp = sp.copy()
sp_disp["verdict"] = sp_disp["verdict"].str.replace("_", " ")
st.dataframe(
    sp_disp[["match_label", "bowler", "bowling_team", "style", "runs_conceded", "wkts", "econ", "execution_pct", "exec_cost_runs", "variance_batting_runs", "actual_val_runs", "most_bowled_zone", "verdict"]],
    hide_index=True, width="stretch", height=360,
    column_config={
        "match_label": "Match", "bowler": "Bowler", "bowling_team": "Team", "style": "Style",
        "runs_conceded": N("Runs", format="%d"), "wkts": N("Wkts", format="%d"),
        "econ": N("Econ", format="%.2f"), "execution_pct": N("Exec %", format="%.1f%%"),
        "exec_cost_runs": N("Exec Cost", format="%+.2f"),
        "variance_batting_runs": N("Variance", format="%+.2f"),
        "actual_val_runs": N("Actual Val", format="%+.2f"),
        "most_bowled_zone": "Most Bowled Zone", "verdict": "Coaching Verdict",
    },
)

# ---------------------------------------------------------------- 2. Turning-Point Deliveries (Open)
section_head("2. Highest-Leverage Turning-Point Deliveries", "Ranked by absolute Bowler WPA for immediate morning-after video review")
st.dataframe(
    tp[["match_label", "innings", "over", "ball_in_over", "bowler", "batter", "length", "line", "shot", "runs", "bowler_wkt", "b_wpa_pct", "in_plan"]],
    hide_index=True, width="stretch", height=290,
    column_config={
        "match_label": "Match", "innings": N("Inns", format="%d"), "over": N("Ov", format="%d"),
        "ball_in_over": N("Ball", format="%d"), "bowler": "Bowler", "batter": "Batter",
        "length": "Length", "line": "Line", "shot": "Shot",
        "runs": N("Runs", format="%d"), "bowler_wkt": N("Wkt", format="%d"),
        "b_wpa_pct": N("Bowler WPA %", format="%+.1f%%"), "in_plan": "In Plan?",
    },
)

# ---------------------------------------------------------------- 3. Leave-Match-Out Pitch-Map Priors (Open)
section_head("3. Leave-Match-Out Pitch-Map Priors", "Historical IPL expected value per 100 balls used to define each top-4 repeatable target band")
z1, z2, z3 = st.columns(3)
k_pick = z1.radio("Bowling kind", ["Pace", "Spin"], horizontal=True)
h_pick = z2.radio("Batter hand", ["Right", "Left"], horizontal=True)
ph_pick = z3.selectbox("Phase", ["PP", "Mid1", "Mid2", "Slog"])

zsub = zones[(zones["kind"] == k_pick) & (zones["bat_hand"] == h_pick) & (zones["phase"] == ph_pick)].copy()
if len(zsub):
    hm = alt.Chart(zsub).mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
        x=alt.X("line:N", sort=["Wide off", "Outside off", "Stumps", "Leg", "Wide leg"], title="Line"),
        y=alt.Y("length:N", sort=["Yorker", "Full toss", "Full", "Good", "Back of length", "Short"], title="Length"),
        color=alt.Color("exp_val_100:Q", title="EV / 100b", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
        tooltip=["length", "line", "balls", "exp_val_100", "is_planned_zone"],
    )
    tx = alt.Chart(zsub).mark_text(fontSize=11, fontWeight="bold", color="#0f172a").encode(
        x=alt.X("line:N", sort=["Wide off", "Outside off", "Stumps", "Leg", "Wide leg"]),
        y=alt.Y("length:N", sort=["Yorker", "Full toss", "Full", "Good", "Back of length", "Short"]),
        text=alt.Text("exp_val_100:Q", format="+.0f"),
    )
    st.altair_chart((hm + tx).properties(height=300), width="stretch")
    st.dataframe(
        zsub.sort_values("exp_val_100", ascending=False)[["length", "line", "balls", "exp_val_100", "is_planned_zone"]],
        hide_index=True, width="stretch",
        column_config={
            "length": "Length", "line": "Line", "balls": N("Balls", format="%d"),
            "exp_val_100": N("EV / 100b", format="%+.1f"), "is_planned_zone": "Target Zone?",
        },
    )

st.info("Data honesty note: BCCI IPL 2026 commentary carries 87.9% length, 89.7% line, and 94.6% shot coverage, but 0.0% shot-control (`ctrl`) tags. This review audits strictly from verified length/line execution and leave-match-out priors without fabricating control%.")
footer()
