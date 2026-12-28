"""Executive Franchise Analytics Dashboard — live data up front, zero clutter."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from lib import (
    BLUE, GOOD, ORANGE, balls_path, data, footer, header, is_local,
    pillar_csv, section_head, tiles,
)

header(
    "T20 Franchise Analytics War Room",
    "Live ball-by-ball intelligence across auction valuation, MILP bowling gameplans, post-match accountability, and WPL domestic scouting. Use the top bar to jump into any workspace.",
    eyebrow="Jagadish Alavala · Cricket Decision Intelligence",
)

has_balls = balls_path() is not None
sm = json.loads((Path(__file__).parents[1] / "data" / "summary.json").read_text())
bat = data("batting_seasons.csv")
bowl = data("bowling_seasons.csv")
val = pillar_csv("p1", "valuation_2027.csv")
bt = pillar_csv("p1", "market_model_backtest.csv")
rot_sum = pillar_csv("p2", "bowling_rotation_case_studies.csv")
home7 = pillar_csv("p2", "home7_squad_fit_2026.csv")
spells = pillar_csv("p3", "spell_attribution_2026.csv")
wpl_bat = pillar_csv("p4", "wpl_domestic_batting_watchlist_2026.csv")
wpl_bowl = pillar_csv("p4", "wpl_domestic_bowling_watchlist_2026.csv")

N = st.column_config.NumberColumn

# ---------------------------------------------------------------- 1. Executive KPI Strip
tiles([
    ("Men's T20 archive", f"{sm['matches']:,}", f"{sm['first_year']}–{sm['last_year']} · updated to {sm['latest_match']}", None, None),
    ("Contextual deliveries", f"{sm['deliveries'] / 1e6:.2f}M", f"{bat.league.nunique()} leagues · 7.55M multi-format lake", None, None),
    ("Auction backtest", f"r = {bt['spearman_r'].mean():.3f}", f"{bt['band_70_coverage'].mean()*100:.1f}% coverage on 70% bands (802 sales)", None, None),
    ("MILP bowling edge", f"+{rot_sum['gain_vs_naive_runs'].mean():.1f} r", f"range +{rot_sum['gain_vs_naive_runs'].min():.1f} to +{rot_sum['gain_vs_naive_runs'].max():.1f} vs naive template", GOOD, None),
    ("WP calibration", "0.0034 ECE", "0.811 AUC · 5× tighter than baseline", None, None),
], min_w=175)

# ---------------------------------------------------------------- 2. Live Season Leaders (open on Home)
section_head("Live Season Leaders", "Situation-adjusted Impact, RAA, and WPA from the daily-refreshed ball-by-ball engine")
f1, f2, f3, f4 = st.columns([1.4, 1.0, 1.0, 1.4], vertical_alignment="bottom")
leagues = sorted(bat["league"].dropna().unique())
default_lg = "IPL" if "IPL" in leagues else leagues[0]
lg_pick = f1.selectbox("League", leagues, index=leagues.index(default_lg))
lg_years = sorted(bat.loc[bat["league"] == lg_pick, "year"].dropna().unique().astype(int), reverse=True)
yr_pick = f2.selectbox("Season", lg_years, index=0)
min_b = f3.number_input("Min balls", 30, 300, 100, 10)
with f4:
    st.page_link("views/player_value.py", label="Open full Player Value leaderboards →", icon=":material/leaderboard:")

b_sub = bat[(bat["league"] == lg_pick) & (bat["year"] == yr_pick) & (bat["balls"] >= min_b)].sort_values("impact", ascending=False).head(10)
w_sub = bowl[(bowl["league"] == lg_pick) & (bowl["year"] == yr_pick) & (bowl["balls"] >= min_b)].sort_values("impact", ascending=False).head(10)

st.markdown(f"**Top 10 Batters · {lg_pick} {yr_pick}** (min {min_b}b, sorted by Impact)")
st.dataframe(
    b_sub[["player", "inns", "balls", "runs", "sr", "raa", "waa", "impact", "adj_impact_100", "wpa"]],
    hide_index=True, width="stretch",
    column_config={
        "player": "Batter", "inns": N("Inns", format="%d"), "balls": N("Balls", format="%d"),
        "runs": N("Runs", format="%d"), "sr": N("SR", format="%.1f"),
        "raa": N("RAA", format="%+.1f"), "waa": N("WAA", format="%+.2f"),
        "impact": N("Impact", format="%+.1f"), "adj_impact_100": N("Adj Imp/100", format="%+.1f"),
        "wpa": N("WPA", format="%+.2f"),
    },
)

st.markdown(f"**Top 10 Bowlers · {lg_pick} {yr_pick}** (min {min_b}b, sorted by Impact)")
st.dataframe(
    w_sub[["player", "inns", "balls", "runs", "wkts", "econ", "raa", "waa", "impact", "adj_impact_100", "wpa"]],
    hide_index=True, width="stretch",
    column_config={
        "player": "Bowler", "inns": N("Inns", format="%d"), "balls": N("Balls", format="%d"),
        "runs": N("Runs", format="%d"), "wkts": N("Wkts", format="%d"),
        "econ": N("Econ", format="%.2f"), "raa": N("RAA", format="%+.1f"),
        "waa": N("WAA", format="%+.2f"), "impact": N("Impact", format="%+.1f"),
        "adj_impact_100": N("Adj Imp/100", format="%+.1f"), "wpa": N("WPA", format="%+.2f"),
    },
)

# ---------------------------------------------------------------- 3. Auction Bargains & WPL Uncapped Standouts
section_head("GM & Scouting Desk", "IPL 2027 positive-surplus auction targets and 2026 uncapped WPL domestic standouts")

h_l1, h_l2 = st.columns([3.5, 1.3], vertical_alignment="center")
h_l1.markdown("**Top IPL Auction Bargains (Fair Value vs Paid)**")
h_l2.page_link("views/auction_war_room.py", label="Open Auction War Room →", icon=":material/gavel:")
auc_top = val[val["status"] == "Bought"].copy()
auc_top["Fair_Cr"] = auc_top["fair_value_lakh"] / 100.0
auc_top["Paid_Cr"] = auc_top["ref_price_lakh"] / 100.0
auc_top["Surplus_Cr"] = auc_top["surplus_lakh"] / 100.0
auc_top["Origin"] = np.where(auc_top["is_overseas"] == 1, "Overseas", "Indian")
auc_top = auc_top.sort_values("Surplus_Cr", ascending=False).head(8)
st.dataframe(
    auc_top[["name", "team", "slot", "Origin", "involvement_balls", "war_p50", "war_ce", "Fair_Cr", "Paid_Cr", "Surplus_Cr"]],
    hide_index=True, width="stretch",
    column_config={
        "name": "Player", "team": "Team", "slot": "Slot", "Origin": "Origin",
        "involvement_balls": N("Exp Balls", format="%d"),
        "war_p50": N("WAR", format="%.2f"), "war_ce": N("Risk-Adj WAR", format="%.2f"),
        "Fair_Cr": N("Fair (₹ Cr)", format="₹%.2f"),
        "Paid_Cr": N("Paid (₹ Cr)", format="₹%.2f"),
        "Surplus_Cr": N("Surplus (₹ Cr)", format="%+.2f"),
    },
)

h_r1, h_r2 = st.columns([3.5, 1.3], vertical_alignment="center")
h_r1.markdown("**Top Uncapped WPL 2026 Domestic Elite Prospects**")
h_r2.page_link("views/wpl_scouting.py", label="Open WPL Watchlist →", icon=":material/workspace_premium:")
wb_u = wpl_bat[(wpl_bat["wpl_status"] == "Uncapped_Prospect") & (wpl_bat["primary_tier"] != "Domestic_Plate")].head(4)
ww_u = wpl_bowl[(wpl_bowl["wpl_status"] == "Uncapped_Prospect") & (wpl_bowl["primary_tier"] != "Domestic_Plate")].head(4)
wpl_comb = pd.concat([
    pd.DataFrame({
        "Player": wb_u["batter"], "Role": "Batter", "Tier": wb_u["primary_tier"].str.replace("Domestic_", ""),
        "Team": wb_u["team"], "Volume": wb_u["balls"].astype(int).astype(str) + "b",
        "Headline": wb_u["raw_sr"].map(lambda x: f"{x:.1f} SR") + " · " + wb_u["rotate_pct"].map(lambda x: f"{x:.0f}% rot"),
        "Scout Score": wb_u["scout_score"],
        "Video Review": wb_u["video_review_innings"],
    }),
    pd.DataFrame({
        "Player": ww_u["bowler"], "Role": "Bowler", "Tier": ww_u["primary_tier"].str.replace("Domestic_", ""),
        "Team": "Domestic Elite", "Volume": ww_u["balls"].astype(int).astype(str) + "b",
        "Headline": ww_u["econ"].map(lambda x: f"{x:.2f} Econ") + " · " + ww_u["dot_pct"].map(lambda x: f"{x:.0f}% dots"),
        "Scout Score": ww_u["scout_score"],
        "Video Review": "—",
    }),
], ignore_index=True)
st.dataframe(
    wpl_comb, hide_index=True, width="stretch",
    column_config={"Scout Score": N("Scout Score", format="%.1f")},
)

# ---------------------------------------------------------------- 4. Match-Day MILP & Post-Match Accountability
section_head("Match-Day Tactics & Post-Match Accountability", "Exact MILP bowling optimization, Home-7 venue alignment, and 24-hour spell attribution")

h_m1, h_m2 = st.columns([3.5, 1.3], vertical_alignment="center")
h_m1.markdown("**Exact MILP 20-Over Bowling Rotations (6 IPL 2026 Matchups)**")
h_m2.page_link("views/tactical_milp.py", label="Open Tactical MILP →", icon=":material/schema:")
rot_disp = rot_sum.copy()
rot_disp["Matchup"] = rot_disp["matchup"].str.replace("_", " ")
st.dataframe(
    rot_disp[["Matchup", "venue_short", "optimal_val_runs", "naive_val_runs", "gain_vs_naive_runs", "gain_ci_low", "gain_ci_high", "gain_vs_random_runs"]],
    hide_index=True, width="stretch",
    column_config={
        "venue_short": "Venue",
        "optimal_val_runs": N("MILP Value", format="%+.2f r"),
        "naive_val_runs": N("Naive Value", format="%+.2f r"),
        "gain_vs_naive_runs": N("Gain vs Naive", format="%+.2f r"),
        "gain_ci_low": N("95% CI Low", format="%+.1f"),
        "gain_ci_high": N("95% CI High", format="%+.1f"),
        "gain_vs_random_runs": N("Gain vs Random", format="%+.2f r"),
    },
)

h_p1, h_p2 = st.columns([3.5, 1.3], vertical_alignment="center")
h_p1.markdown("**24-Hour Post-Match Spell Attribution (33 Spells · 3 IPL 2026 Thrillers)**")
h_p2.page_link("views/post_match_review.py", label="Open Review Card →", icon=":material/fact_check:")
v_sum = (
    spells.groupby("verdict", as_index=False)
    .agg(
        Spells=("bowler", "size"),
        Mean_Exec=("execution_pct", "mean"),
        Mean_Exec_Cost=("exec_cost_runs", "mean"),
        Mean_Variance=("variance_batting_runs", "mean"),
        Mean_Actual=("actual_val_runs", "mean"),
    )
    .sort_values("Spells", ascending=False)
)
v_sum["verdict"] = v_sum["verdict"].str.replace("_", " ")
st.dataframe(
    v_sum, hide_index=True, width="stretch",
    column_config={
        "verdict": "Coaching Verdict",
        "Spells": N("Spells", format="%d"),
        "Mean_Exec": N("Avg Plan Exec %", format="%.1f%%"),
        "Mean_Exec_Cost": N("Avg Exec Cost", format="%+.2f r"),
        "Mean_Variance": N("Avg Variance / Batting", format="%+.2f r"),
        "Mean_Actual": N("Avg Actual Value", format="%+.2f r"),
    },
)

# ---------------------------------------------------------------- 5. Quick-Jump Bar to Other Tools
section_head("More Workspaces", "All pages are also accessible from the top navigation bar")
q_cols = st.columns(5)
if has_balls:
    q_cols[0].page_link("views/batter_explorer.py", label="Batter explorer", icon=":material/person_search:")
    q_cols[1].page_link("views/bowler_explorer.py", label="Bowler explorer", icon=":material/radar:")
    q_cols[2].page_link("views/match_pack.py", label="Opposition match pack", icon=":material/assignment:")
    q_cols[3].page_link("views/venue_brief.py", label="Venue & conditions", icon=":material/stadium:")
    q_cols[4].page_link("views/stat_builder.py", label="Stat builder", icon=":material/tune:")
q2 = st.columns(5)
q2[0].page_link("views/dugout_sim.py", label="Dugout WP simulator", icon=":material/speed:")
q2[1].page_link("views/compare.py", label="Compare players", icon=":material/compare_arrows:")
q2[2].page_link("views/impact_player.py", label="Impact Player study", icon=":material/query_stats:")
q2[3].page_link("views/methods.py", label="Methods & validation", icon=":material/verified:")
q2[4].page_link("views/glossary.py", label="Metrics guide", icon=":material/menu_book:")

if sm.get("sparse_ca"):
    st.caption(f"Senior men's T20 archive · {sm['sparse_ca']:,} CA deliveries have incomplete source fields. Women's T20 watchlist uses 54,976 verified deliveries.")
footer()
