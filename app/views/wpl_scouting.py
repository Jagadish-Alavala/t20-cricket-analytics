"""Pillar 4 — WPL Domestic Scouting Watchlist (Women's T20 Archive)."""
import altair as alt
import pandas as pd
import streamlit as st
from lib import BLUE, GOOD, ORANGE, footer, header, pillar_csv, tiles

header(
    "WPL domestic scouting watchlist",
    "2026 Senior Women's T20 Elite, Inter-Zonal & Plate prospects benchmarked strictly against Women's-specific tier × phase baselines with match/venue video review cues.",
    eyebrow="GM & Auction · Pillar 4",
)

cov = pillar_csv("p4", "archive_coverage_audit.csv")
base = pillar_csv("p4", "women_tier_phase_baselines.csv")
bat = pillar_csv("p4", "wpl_domestic_batting_watchlist_2026.csv")
bowl = pillar_csv("p4", "wpl_domestic_bowling_watchlist_2026.csv")

n_unc_bat = int(((bat["wpl_status"] == "Uncapped_Prospect") & (bat["primary_tier"] != "Domestic_Plate")).sum())
n_unc_bowl = int(((bowl["wpl_status"] == "Uncapped_Prospect") & (bowl["primary_tier"] != "Domestic_Plate")).sum())

tiles([
    ("Women's T20 archive", "54,976 balls", "237 matches (WPL + 2026 domestic)", None, None),
    ("WPL coverage", "88 / 88", "100% across WPL 2023–2026", None, None),
    ("Uncapped batters", f"{n_unc_bat}", "2026 Elite & Inter-Zonal (≥60b)", None, None),
    ("Uncapped bowlers", f"{n_unc_bowl}", "2026 Elite & Inter-Zonal (≥72b)", None, None),
], min_w=190)

t1, t2, t3 = st.tabs(["Batting watchlist", "Bowling watchlist", "Baselines & coverage audit"])

with t1:
    c1, c2, c3 = st.columns(3)
    st_f = c1.multiselect("WPL status", ["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], default=["Uncapped_Prospect", "WPL_Fringe"])
    tr_f = c2.multiselect("Domestic tier", ["Domestic_Elite", "Domestic_InterZonal", "Domestic_Plate"], default=["Domestic_Elite", "Domestic_InterZonal"])
    pr_f = c3.multiselect("Profile", sorted(bat["profile"].dropna().unique()), placeholder="All profiles")

    sb = bat[bat["wpl_status"].isin(st_f) & bat["primary_tier"].isin(tr_f)].copy()
    if pr_f:
        sb = sb[sb["profile"].isin(pr_f)]

    mid_sb = sb[sb["mid_balls"] >= 24].copy()
    if len(mid_sb):
        sc = alt.Chart(mid_sb).mark_circle(opacity=0.86, stroke="#f0efec", strokeWidth=0.6).encode(
            x=alt.X("mid_rotate_pct:Q", title="Middle-overs (7–15) strike rotation % (1s/2s/3s)"),
            y=alt.Y("mid_bnd_pct:Q", title="Middle-overs (7–15) boundary %"),
            size=alt.Size("mid_balls:Q", title="Mid balls", scale=alt.Scale(range=[50, 280])),
            color=alt.Color("wpl_status:N", scale=alt.Scale(domain=["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], range=[ORANGE, "#a78bfa", BLUE])),
            tooltip=["batter", "primary_tier", "wpl_status", "profile", "balls", "raw_sr", "mid_rotate_pct", "mid_bnd_pct", "scout_score", "video_review_innings"],
        ).properties(height=360)
        st.altair_chart(sc, width="stretch")

    st.dataframe(
        sb[["batter", "primary_tier", "wpl_status", "profile", "balls", "raw_sr", "rotate_pct", "bnd_pct", "scout_score", "score_sd", "video_review_innings"]].rename(columns={
            "batter": "Batter", "primary_tier": "Tier", "wpl_status": "WPL status", "profile": "Profile",
            "balls": "Balls", "raw_sr": "SR", "rotate_pct": "Rot %", "bnd_pct": "Bnd %",
            "scout_score": "Scout score", "score_sd": "SE", "video_review_innings": "Video review innings",
        }),
        hide_index=True, width="stretch",
    )
    st.caption("Scouting guardrail: observed dot balls do not prove a batter missed an available single — use the Video review innings column directly on tape before finalizing trials. Plate statistics carry an explicit 0.70 caution discount.")

with t2:
    c1, c2 = st.columns(2)
    bw_st = c1.multiselect("Bowler WPL status", ["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], default=["Uncapped_Prospect", "WPL_Fringe"])
    bw_tr = c2.multiselect("Bowler tier", ["Domestic_Elite", "Domestic_InterZonal", "Domestic_Plate"], default=["Domestic_Elite", "Domestic_InterZonal"])
    sw = bowl[bowl["wpl_status"].isin(bw_st) & bowl["primary_tier"].isin(bw_tr)].copy()

    if len(sw):
        sc_w = alt.Chart(sw).mark_circle(opacity=0.86, stroke="#f0efec", strokeWidth=0.6).encode(
            x=alt.X("econ_saved:Q", title="Economy saved vs Women's tier × phase par (RPO, + tighter)"),
            y=alt.Y("wkt_edge_24:Q", title="Wickets above par per 4-over spell"),
            size=alt.Size("balls:Q", title="Legal balls", scale=alt.Scale(range=[50, 280])),
            color=alt.Color("wpl_status:N", scale=alt.Scale(domain=["Uncapped_Prospect", "WPL_Fringe", "WPL_Capped"], range=[ORANGE, "#a78bfa", BLUE])),
            tooltip=["bowler", "primary_tier", "wpl_status", "balls", "econ", "dot_pct", "econ_saved", "wkt_edge_24", "scout_score"],
        ).properties(height=360)
        st.altair_chart(sc_w, width="stretch")

    st.dataframe(
        sw[["bowler", "primary_tier", "wpl_status", "balls", "econ", "dot_pct", "econ_saved", "wkt_edge_24", "scout_score"]],
        hide_index=True, width="stretch",
    )

with t3:
    st.subheader("Women's-specific tier × phase scoring baselines")
    bch = alt.Chart(base).mark_bar().encode(
        x=alt.X("phase:N", sort=["PP", "MID", "DEATH"], title="Phase"),
        xOffset="tier:N",
        y=alt.Y("sr:Q", title="Baseline strike rate (runs / 100 balls)"),
        color=alt.Color("tier:N", title="Competition tier"),
        tooltip=["tier", "phase", "balls", "sr", "dot_pct", "rotate_pct", "bnd_pct", "wkt_per_100"],
    ).properties(height=320)
    st.altair_chart(bch, width="stretch")

    st.subheader("Archive coverage & missingness audit (2023–2026)")
    st.dataframe(cov, hide_index=True, width="stretch")
    st.caption("2024–2025 domestic Senior Women's T20 coverage is sparse (7/126 and 4/134 matches), so this watchlist locks strictly onto the near-complete 2026 campaign.")

footer()
