import json
from pathlib import Path
import streamlit as st
from lib import balls_path, data, footer, header, is_local, tiles

header("T20 Franchise Analytics War Room",
       "Ball-by-ball analytics for GMs, coaches, scouts, and analysts. Organized by franchise department: "
       "auction valuation, match-day gameplans, post-match accountability, and WPL scouting.",
       eyebrow="Jagadish Alavala · cricket analytics")

has_balls = balls_path() is not None
local_only = is_local()

st.markdown("<div class='app-eyebrow'>Franchise Decision Benchmarks</div>", unsafe_allow_html=True)
tiles([
    ("Auction valuation", "r = 0.640", "74.7% coverage on 70% walk-forward bands", None, None),
    ("MILP bowling gain", "+15.7–26.4 r", "saved per match vs naive rotation template", None, None),
    ("WP calibration (ECE)", "0.0034", "0.811 AUC · 5× tighter than baseline", None, None),
    ("Analytics archive", "7.55M balls", "1.28M contextual T20 · 335 MB Parquet lake", None, None),
], min_w=180)

with st.container(border=True):
    g1, g2 = st.columns([3.2, 1.3], vertical_alignment="center")
    g1.markdown("**New to RAA, Impact, Adjusted Impact, WPA, or Leverage?** Read plain-English definitions with "
                "real match examples and good-number benchmarks before diving in.")
    g2.page_link("views/glossary.py", label="Open Metrics guide", icon=":material/menu_book:")

cols = st.columns(3)
with cols[0]:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/gavel: GM & Auction")
        st.caption("Walk-away auction ceilings, cheap substitutes, season value leaderboards, and WPL scouting.")
        st.page_link("views/auction_war_room.py", label="Auction war room", icon=":material/gavel:")
        st.page_link("views/player_value.py", label="Player value", icon=":material/leaderboard:")
        if has_balls:
            st.page_link("views/role_scout.py", label="Role & replacement scout", icon=":material/manage_search:")
        st.page_link("views/compare.py", label="Compare players", icon=":material/compare_arrows:")
        st.page_link("views/wpl_scouting.py", label="WPL scouting watchlist", icon=":material/workspace_premium:")
with cols[1]:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/sports_cricket: Match Day & Tactics")
        st.caption("Exact 20-over MILP rotations, Home-7 venue fit, live dugout WP simulator, and post-match review cards.")
        st.page_link("views/tactical_milp.py", label="Tactical MILP & Home-7", icon=":material/schema:")
        if has_balls:
            st.page_link("views/match_pack.py", label="Opposition match pack", icon=":material/assignment:")
            st.page_link("views/venue_brief.py", label="Venue & conditions", icon=":material/stadium:")
            st.page_link("views/bowling_rotation.py", label="20-over bowling planner", icon=":material/timeline:")
        st.page_link("views/post_match_review.py", label="Post-match review card", icon=":material/fact_check:")
        st.page_link("views/dugout_sim.py", label="Dugout win-prob & par", icon=":material/speed:")
        if has_balls:
            st.page_link("views/batter_explorer.py", label="Batter explorer", icon=":material/person_search:")
            st.page_link("views/bowler_explorer.py", label="Bowler explorer", icon=":material/radar:")
            st.page_link("views/stat_builder.py", label="Stat builder", icon=":material/tune:")
        if local_only:
            st.page_link("views/teams.py", label="Team profiles & phases", icon=":material/groups:")
            st.page_link("views/form_guide.py", label="Form guide", icon=":material/trending_up:")
with cols[2]:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/science: Research & Sandbox")
        st.caption("Rule studies, Primer cross-check, 2020–24 tactical sandbox, and local research labs.")
        st.page_link("views/impact_player.py", label="Impact Player study", icon=":material/query_stats:")
        st.page_link("views/methods.py", label="Methods & validation", icon=":material/verified:")
        st.page_link("views/batter_plan.py", label="Plan for a batter (2020–24)", icon=":material/target:")
        st.page_link("views/bowler_plan.py", label="Use a bowler (2020–24)", icon=":material/sports_cricket:")
        st.page_link("views/batting_order.py", label="Who bats next (2020–24)", icon=":material/format_list_numbered:")
        if local_only:
            st.page_link("views/replacement_lab.py", label="Global replacement finder", icon=":material/person_search:")
            st.page_link("views/global_lab.py", label="Global T20 translation", icon=":material/public:")
            st.page_link("views/newcomer_lab.py", label="IPL newcomers", icon=":material/person_search:")
            st.page_link("views/bayesian_lab.py", label="Bayesian projections", icon=":material/ssid_chart:")
            st.page_link("views/translation_lab.py", label="Domestic to IPL", icon=":material/sports_cricket:")
            st.page_link("views/skill_lab.py", label="Player skill", icon=":material/model_training:")
            st.page_link("views/metric_lab.py", label="Delivery walkthrough", icon=":material/functions:")

st.write("")
bat = data("batting_seasons.csv")
st.markdown("<div class='app-eyebrow'>The data</div>", unsafe_allow_html=True)
sm = json.loads((Path(__file__).parents[1] / "data" / "summary.json").read_text())  # refreshed with the data
tiles([("Men's T20 matches", f"{sm['matches']:,}", f"{sm['first_year']}–{sm['last_year']} · to {sm['latest_match']}", None, None),
       ("Non-wide deliveries", f"{sm['deliveries'] / 1e6:.2f} million", "ball by ball", None, None),
       ("Leagues", f"{bat.league.nunique()}", "IPL, BBL, Blast, CPL, T20Is…", None, None),
       ("Player-role seasons", f"{len(bat) + len(data('bowling_seasons.csv')):,}", "batting and bowling", None, None)],
      min_w=180)
st.caption("Senior men's T20 • First two innings • Historical contributions. Scouting profiles use a separate 2020–24 sample.")
if sm.get("sparse_ca"):
    st.caption(f"{sm['sparse_ca']:,} CA deliveries have incomplete source fields. Some results use commentary labels.")
footer()
