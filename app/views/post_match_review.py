"""Pillar 3 — Post-Match Plan-vs-Execution Review Card."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import BAD, BLUE, GOOD, ORANGE, WARN, build_printable_brief_html, footer, header, pillar_csv, tiles

header(
    "Post-match review card",
    "Leave-match-out spell attribution separating Plan Failure vs. Execution Miss vs. Variance across 3 marquee IPL 2026 thrillers.",
    eyebrow="Match Day & Tactics · Pillar 3",
)

summ = pillar_csv("p3", "match_audit_summary.csv")
spells = pillar_csv("p3", "spell_attribution_2026.csv")
tps = pillar_csv("p3", "turning_points_2026.csv")
zones = pillar_csv("p3", "plan_zone_table_ipl.csv")

tiles([
    ("Matches audited", f"{len(summ)}", "DC vs PBKS · MI vs SRH · RCB vs MI", None, None),
    ("Mean plan execution", f"{spells['execution_pct'].mean():.1f}%", "top-4 repeatable target zones", None, None),
    ("Exec Miss / Unlucky", f"{int((spells['verdict']=='Execution_Miss').sum())} / {int((spells['verdict']=='Variance_Unlucky').sum())}", f"{int((spells['verdict']=='Plan_Held_Good_Exec').sum())} held & executed", None, None),
    ("BCCI ctrl coverage", "0.0%", "honestly flagged — never fabricated", None, None),
], min_w=190)

m_opts = ["All 3 matches"] + summ["match_label"].tolist()
pick = st.selectbox("Select audited match", m_opts)
sp = spells if pick == "All 3 matches" else spells[spells["match_label"] == pick].copy()
tp = tps if pick == "All 3 matches" else tps[tps["match_label"] == pick].copy()

t1, t2, t3 = st.tabs(["3-way spell attribution", "Pitch-map priors", "Turning-point WPA"])

with t1:
    st.markdown("**Exact identity:** `Actual Value − Planned Zone EV == Execution Cost + Variance & Batting`")
    if pick != "All 3 matches":
        long_df = sp.melt(
            id_vars=["bowler", "bowling_team", "verdict"],
            value_vars=["exec_cost_runs", "variance_batting_runs"],
            var_name="Component", value_name="Runs",
        )
        long_df["Component"] = long_df["Component"].map({
            "exec_cost_runs": "Execution cost (Delivered − Planned EV)",
            "variance_batting_runs": "Variance & batting (Actual − Delivered EV)",
        })
        long_df["Label"] = long_df["bowler"] + " (" + long_df["bowling_team"] + ")"
        ch = alt.Chart(long_df).mark_bar().encode(
            y=alt.Y("Label:N", title=None),
            yOffset="Component:N",
            x=alt.X("Runs:Q", title="Runs value (+ = good for bowling team)"),
            color=alt.Color("Component:N", scale=alt.Scale(range=[ORANGE, BLUE])),
            tooltip=["Label", "Component", "Runs", "verdict"],
        ).properties(height=360)
        st.altair_chart(ch, width="stretch")

    # Quadrant scatter
    quad = alt.Chart(sp).mark_circle(size=110, opacity=0.88, stroke="#f0efec", strokeWidth=0.6).encode(
        x=alt.X("execution_pct:Q", title="Plan execution % (% tracked legal balls in target band)"),
        y=alt.Y("actual_val_runs:Q", title="Actual value saved (b_raa + 10·b_waa, runs)"),
        color=alt.Color("verdict:N", title="Coaching verdict"),
        tooltip=["match_label", "bowler", "bowling_team", "runs_conceded", "wkts", "execution_pct", "exec_cost_runs", "variance_batting_runs", "actual_val_runs", "verdict"],
    )
    v_line = alt.Chart(pd.DataFrame({"x": [40]})).mark_rule(strokeDash=[4, 4], color="#898781").encode(x="x:Q")
    h_line = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color="#898781").encode(y="y:Q")
    st.altair_chart((v_line + h_line + quad).properties(height=340), width="stretch")

    st.dataframe(
        sp[["match_label", "bowler", "bowling_team", "style", "runs_conceded", "wkts", "econ", "execution_pct", "exec_cost_runs", "variance_batting_runs", "actual_val_runs", "most_bowled_zone", "verdict"]],
        hide_index=True, width="stretch",
    )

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
    st.download_button(
        "Download 1-Page Post-Match Review Card (Printable HTML)",
        rev_brief.encode("utf-8"),
        file_name=f"post_match_review_{pick.lower().replace(' ', '_')}.html",
        mime="text/html",
        icon=":material/print:",
    )

with t2:
    c1, c2, c3 = st.columns(3)
    k_pick = c1.radio("Bowling kind", ["Pace", "Spin"], horizontal=True)
    h_pick = c2.radio("Batter hand", ["Right", "Left"], horizontal=True)
    ph_pick = c3.selectbox("Phase", ["PP", "Mid1", "Mid2", "Slog"])

    zsub = zones[(zones["kind"] == k_pick) & (zones["bat_hand"] == h_pick) & (zones["phase"] == ph_pick)].copy()
    if len(zsub):
        hm = alt.Chart(zsub).mark_rect(cornerRadius=4, stroke="#1a1a19", strokeWidth=1.5).encode(
            x=alt.X("line:N", sort=["Wide off", "Outside off", "Stumps", "Leg", "Wide leg"], title="Line"),
            y=alt.Y("length:N", sort=["Yorker", "Full toss", "Full", "Good", "Back of length", "Short"], title="Length"),
            color=alt.Color("exp_val_100:Q", title="EV / 100b", scale=alt.Scale(scheme="redyellowgreen", domainMid=0)),
            tooltip=["length", "line", "balls", "exp_val_100", "is_planned_zone"],
        )
        tx = alt.Chart(zsub).mark_text(fontSize=11, fontWeight="bold", color="#0b1220").encode(
            x=alt.X("line:N", sort=["Wide off", "Outside off", "Stumps", "Leg", "Wide leg"]),
            y=alt.Y("length:N", sort=["Yorker", "Full toss", "Full", "Good", "Back of length", "Short"]),
            text=alt.Text("exp_val_100:Q", format="+.0f"),
        )
        st.altair_chart((hm + tx).properties(height=320), width="stretch")
        st.dataframe(zsub.sort_values("exp_val_100", ascending=False)[["length", "line", "balls", "exp_val_100", "is_planned_zone"]], hide_index=True, width="stretch")

with t3:
    st.subheader("Highest-leverage turning-point deliveries (|Bowler WPA|)")
    st.dataframe(
        tp[["match_label", "innings", "over", "ball_in_over", "bowler", "batter", "length", "line", "shot", "runs", "bowler_wkt", "b_wpa_pct", "in_plan"]],
        hide_index=True, width="stretch",
    )

st.info("Data honesty note: BCCI IPL 2026 commentary carries 87.9% length, 89.7% line, and 94.6% shot coverage, but 0.0% shot-control (`ctrl`) tags. This review audits strictly from verified length/line execution and leave-match-out priors without fabricating control%.")
footer()
