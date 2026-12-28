"""Pillar 4 — WPL Domestic Scouting Watchlist (Open Full-Width Light Layout)."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import BLUE, GOOD, ORANGE, footer, header, pillar_csv, section_head, tiles

header(
    "WPL domestic scouting watchlist",
    "2026 Senior Women's T20 Elite, Inter-Zonal & Plate prospects benchmarked strictly against Women's-specific tier × phase baselines with exact video-review innings cues.",
    eyebrow="Auction & Squad · Pillar 4",
)

cov = pillar_csv("p4", "archive_coverage_audit.csv")
base = pillar_csv("p4", "women_tier_phase_baselines.csv")
bat = pillar_csv("p4", "wpl_domestic_batting_watchlist_2026.csv")
bowl = pillar_csv("p4", "wpl_domestic_bowling_watchlist_2026.csv")
N = st.column_config.NumberColumn
PURPLE = "#7c3aed"

n_unc_bat = int(((bat["wpl_status"] == "Uncapped_Prospect") & (bat["primary_tier"] != "Domestic_Plate")).sum())
n_unc_bowl = int(((bowl["wpl_status"] == "Uncapped_Prospect") & (bowl["primary_tier"] != "Domestic_Plate")).sum())

tiles([
    ("Women's T20 archive", "54,976 balls", "237 matches (WPL + 2026 domestic)", None, None),
    ("WPL coverage", "88 / 88", "100% across WPL 2023–2026", GOOD, None),
    ("Uncapped batters", f"{n_unc_bat}", "2026 Elite & Inter-Zonal (≥60b)", None, None),
    ("Uncapped bowlers", f"{n_unc_bowl}", "2026 Elite & Inter-Zonal (≥72b)", None, None),
], min_w=190)

# ---------------------------------------------------------------- 1. Domestic Batting Watchlist (Open)
section_head("1. Domestic Women's T20 Batting Watchlist (2026)", "Middle-overs strike rotation vs. boundary power, deduplicated against WPL history")

b1, b2, b3, b4 = st.columns([1.3, 1.2, 1.2, 1.1])
bq = b1.text_input("Search batter or team", placeholder="e.g. Tanisha, Delhi, Kamalini…")
st_f = b2.multiselect("WPL status", ["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], default=["Uncapped_Prospect", "WPL_Fringe"])
tr_f = b3.multiselect("Domestic tier", ["Domestic_Elite", "Domestic_InterZonal", "Domestic_Plate"], default=["Domestic_Elite", "Domestic_InterZonal"])
pr_f = b4.multiselect("Profile", sorted(bat["profile"].dropna().unique()), placeholder="All profiles")

sb = bat[bat["wpl_status"].isin(st_f) & bat["primary_tier"].isin(tr_f)].copy()
if pr_f:
    sb = sb[sb["profile"].isin(pr_f)]
if bq.strip():
    pat = bq.strip().lower()
    sb = sb[sb["batter"].str.lower().str.contains(pat, na=False) | sb["team"].astype(str).str.lower().str.contains(pat, na=False)]

mid_sb = sb[sb["mid_balls"] >= 24].copy()
if len(mid_sb):
    sc = alt.Chart(mid_sb).mark_circle(opacity=0.86, stroke="#ffffff", strokeWidth=0.9).encode(
        x=alt.X("mid_rotate_pct:Q", title="Middle-overs (7–15) strike rotation % (1s/2s/3s)"),
        y=alt.Y("mid_bnd_pct:Q", title="Middle-overs (7–15) boundary %"),
        size=alt.Size("mid_balls:Q", title="Mid balls", scale=alt.Scale(range=[55, 290])),
        color=alt.Color("wpl_status:N", scale=alt.Scale(domain=["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], range=[ORANGE, PURPLE, BLUE]), title="WPL status"),
        tooltip=["batter", "team", "primary_tier", "wpl_status", "profile", "balls", "raw_sr", "mid_rotate_pct", "mid_bnd_pct", "scout_score", "video_review_innings"],
    ).properties(height=330)
    st.altair_chart(sc, width="stretch")

sb_disp = sb[["batter", "team", "primary_tier", "wpl_status", "profile", "balls", "runs", "raw_sr", "rotate_pct", "bnd_pct", "scout_score", "score_sd", "video_review_innings"]].copy()
sb_disp["primary_tier"] = sb_disp["primary_tier"].str.replace("Domestic_", "")
sb_disp["wpl_status"] = sb_disp["wpl_status"].str.replace("_", " ")
sb_disp["profile"] = sb_disp["profile"].str.replace("_", " ")
st.dataframe(
    sb_disp, hide_index=True, width="stretch", height=360,
    column_config={
        "batter": "Batter", "team": "Team", "primary_tier": "Tier", "wpl_status": "WPL Status", "profile": "Profile",
        "balls": N("Balls", format="%d"), "runs": N("Runs", format="%d"),
        "raw_sr": N("SR", format="%.1f"), "rotate_pct": N("Rot %", format="%.1f%%"),
        "bnd_pct": N("Bnd %", format="%.1f%%"), "scout_score": N("Scout Score", format="%.1f"),
        "score_sd": N("SE", format="%.1f"), "video_review_innings": "Video Review Innings",
    },
)
dl_b, cap_b = st.columns([1.2, 4.0], vertical_alignment="center")
dl_b.download_button("Download Batting Watchlist (CSV)", sb_disp.to_csv(index=False).encode("utf-8"), file_name="wpl_batting_watchlist.csv", mime="text/csv", icon=":material/download:")
cap_b.caption("Guardrail: observed dot balls do not prove a missed single — inspect the Video Review Innings on tape before finalizing trials. Plate stats carry a 0.70 caution discount.")

# ---------------------------------------------------------------- 2. Domestic Bowling Watchlist (Open)
section_head("2. Domestic Women's T20 Bowling Watchlist (2026)", "Economy saved vs. Women's tier × phase par paired with wickets above par per 4-over spell")

w1, w2, w3 = st.columns([1.4, 1.3, 1.3])
wq = w1.text_input("Search bowler", placeholder="e.g. Priti, Nandani, Nidhi…")
bw_st = w2.multiselect("Bowler WPL status", ["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], default=["Uncapped_Prospect", "WPL_Fringe"])
bw_tr = w3.multiselect("Bowler tier", ["Domestic_Elite", "Domestic_InterZonal", "Domestic_Plate"], default=["Domestic_Elite", "Domestic_InterZonal"])

sw = bowl[bowl["wpl_status"].isin(bw_st) & bowl["primary_tier"].isin(bw_tr)].copy()
if wq.strip():
    sw = sw[sw["bowler"].str.lower().str.contains(wq.strip().lower(), na=False)]

if len(sw):
    sc_w = alt.Chart(sw).mark_circle(opacity=0.86, stroke="#ffffff", strokeWidth=0.9).encode(
        x=alt.X("econ_saved:Q", title="Economy saved vs Women's tier × phase par (RPO, + tighter)"),
        y=alt.Y("wkt_edge_24:Q", title="Wickets above par per 4-over spell"),
        size=alt.Size("balls:Q", title="Legal balls", scale=alt.Scale(range=[55, 290])),
        color=alt.Color("wpl_status:N", scale=alt.Scale(domain=["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], range=[ORANGE, PURPLE, BLUE]), title="WPL status"),
        tooltip=["bowler", "primary_tier", "wpl_status", "balls", "wkts", "econ", "dot_pct", "econ_saved", "wkt_edge_24", "scout_score"],
    ).properties(height=330)
    st.altair_chart(sc_w, width="stretch")

sw_disp = sw[["bowler", "primary_tier", "wpl_status", "balls", "wkts", "econ", "dot_pct", "econ_saved", "wkt_edge_24", "scout_score"]].copy()
sw_disp["primary_tier"] = sw_disp["primary_tier"].str.replace("Domestic_", "")
sw_disp["wpl_status"] = sw_disp["wpl_status"].str.replace("_", " ")
st.dataframe(
    sw_disp, hide_index=True, width="stretch", height=360,
    column_config={
        "bowler": "Bowler", "primary_tier": "Tier", "wpl_status": "WPL Status",
        "balls": N("Balls", format="%d"), "wkts": N("Wkts", format="%d"),
        "econ": N("Econ", format="%.2f"), "dot_pct": N("Dot %", format="%.1f%%"),
        "econ_saved": N("Econ Saved", format="%+.2f"),
        "wkt_edge_24": N("Wkt Edge / 4ov", format="%+.2f"),
        "scout_score": N("Scout Score", format="%.1f"),
    },
)
st.download_button("Download Bowling Watchlist (CSV)", sw_disp.to_csv(index=False).encode("utf-8"), file_name="wpl_bowling_watchlist.csv", mime="text/csv", icon=":material/download:")

# ---------------------------------------------------------------- 3. Baselines & Coverage Audit (Full-Width Stacked)
section_head("3. Women's Tier × Phase Baselines & Archive Coverage Audit", "2024–2025 domestic missingness is explicitly disclosed rather than pooled")

st.markdown("**Women's Tier × Phase Scoring Baselines**")
bch = alt.Chart(base).mark_bar(cornerRadiusEnd=3).encode(
    x=alt.X("phase:N", sort=["PP", "MID", "DEATH"], title="Phase"),
    xOffset="tier:N",
    y=alt.Y("sr:Q", title="Baseline strike rate (runs / 100 balls)"),
    color=alt.Color("tier:N", title="Tier"),
    tooltip=["tier", "phase", "balls", "sr", "dot_pct", "rotate_pct", "bnd_pct", "wkt_per_100"],
).properties(height=300)
st.altair_chart(bch, width="stretch")

st.markdown("**Archive Coverage & Missingness Audit (2023–2026)**")
st.dataframe(cov, hide_index=True, width="stretch")

footer()
